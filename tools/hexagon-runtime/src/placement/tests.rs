//! Model-free controls for immutable placement and actual prepared CPU routing.

use std::{cell::Cell, collections::BTreeMap, rc::Rc, sync::Arc};

use bonsai_prism_runtime::kernels::{MatvecBackend, MatvecScratch};

use super::*;

struct Executor {
    calls: Rc<Cell<usize>>,
    remaining: u64,
    fail: bool,
    count: Option<u64>,
    value: f32,
}

impl Pq2ProjectionExecutor for Executor {
    fn identity(&self) -> &'static str {
        "placement-control"
    }

    fn supports(&self, _: &Tensor) -> bool {
        true
    }

    fn supports_q8(&self, _: &Tensor) -> bool {
        true
    }

    fn operation_capacity(&self) -> Option<u64> {
        Some(self.remaining)
    }

    fn operation_count(&self, _: &Tensor) -> Option<u64> {
        self.count
    }

    fn project(
        &mut self,
        tensor: &Tensor,
        _: &[Q8KBlock],
        _: bool,
        output: &mut Vec<f32>,
    ) -> Result<()> {
        self.calls.set(self.calls.get() + 1);
        output.resize(tensor.dimensions[1], self.value);
        if self.fail {
            return Err(invalid("submitted placement control failure"));
        }
        self.remaining -= 2;
        Ok(())
    }

    fn project_q8(
        &mut self,
        tensor: &Tensor,
        _: &[Q8Block],
        pinned: bool,
        output: &mut Vec<f32>,
    ) -> Result<()> {
        self.project(tensor, &[], pinned, output)
    }
}

fn executor() -> Executor {
    Executor {
        calls: Rc::new(Cell::new(0)),
        remaining: 8,
        fail: false,
        count: Some(2),
        value: 42.0,
    }
}

fn tensor(name: &str, kind: u32, columns: usize) -> Tensor {
    let bytes = if kind == 143 { 28 } else { 34 };
    let mut data = vec![0x55; columns / 128 * bytes];
    for block in data.chunks_exact_mut(bytes) {
        let offset = if kind == 143 { 26 } else { 0 };
        block[offset..offset + 2].copy_from_slice(&0x3c00_u16.to_le_bytes());
    }
    Tensor {
        name: name.into(),
        kind,
        dimensions: vec![columns, 1],
        data: Arc::<[u8]>::from(data).into(),
    }
}

fn model() -> Model {
    let tensors = [
        tensor("blk.0.ffn_up.weight", 142, 256),
        tensor("blk.0.ffn_gate.weight", 142, 256),
        tensor("blk.0.ssm_out.weight", 142, 128),
        tensor("output.weight", 143, 256),
    ];
    Model {
        identity: "verified-placement-model".into(),
        metadata: BTreeMap::new(),
        tensors: tensors
            .into_iter()
            .map(|tensor| (tensor.name.clone(), tensor))
            .collect(),
    }
}

#[test]
fn placement_rejects_unknown_duplicate_empty_and_missing_bounded_counts() {
    let model = model();
    for names in [
        Vec::new(),
        vec!["missing"],
        vec!["blk.0.ffn_up.weight", "blk.0.ffn_up.weight"],
    ] {
        let mut inner = executor();
        assert!(PlacedProjectionExecutor::new(&mut inner, &model, &names).is_err());
        assert_eq!(inner.calls.get(), 0);
    }
    for count in [None, Some(0)] {
        let mut inner = executor();
        inner.count = count;
        assert!(
            PlacedProjectionExecutor::new(&mut inner, &model, &["blk.0.ffn_up.weight"]).is_err()
        );
        assert_eq!(inner.calls.get(), 0);
    }
}

#[test]
fn placement_identity_is_order_independent_and_binds_model_and_selection() -> Result<()> {
    let mut model = model();
    let identity = |model: &Model, names: &[&str]| -> Result<String> {
        let mut inner = executor();
        Ok(PlacedProjectionExecutor::new(&mut inner, model, names)?
            .identity()
            .into())
    };
    let both = ["blk.0.ffn_up.weight", "output.weight"];
    let expected = identity(&model, &both)?;
    assert_eq!(expected, identity(&model, &[both[1], both[0]])?);
    assert_ne!(expected, identity(&model, &[both[0]])?);
    model.identity.push('2');
    assert_ne!(expected, identity(&model, &both)?);
    Ok(())
}

#[test]
fn placement_matches_immutable_storage_geometry_and_original_activation_route() -> Result<()> {
    let model = model();
    let mut inner = executor();
    let names = [
        "blk.0.ffn_up.weight",
        "blk.0.ssm_out.weight",
        "output.weight",
    ];
    let placed = PlacedProjectionExecutor::new(&mut inner, &model, &names)?;
    for &name in &names {
        let tensor = &model.tensors[name];
        assert_eq!(placed.operation_count(tensor), Some(2));
        let q8k = tensor.kind == 142 && tensor.dimensions[0].is_multiple_of(256);
        assert_eq!(placed.supports(tensor), q8k);
        assert_eq!(placed.supports_q8(tensor), !q8k);
        assert_eq!(placed.supports(&tensor.clone()), q8k);
        let mut changed = tensor.clone();
        changed.data = Arc::<[u8]>::from(tensor.data.to_vec()).into();
        assert!(!placed.supports(&changed));
        assert!(!placed.supports_q8(&changed));
        changed = tensor.clone();
        changed.dimensions[1] += 1;
        assert_eq!(placed.operation_count(&changed), None);
    }
    let unselected = &model.tensors["blk.0.ffn_gate.weight"];
    assert!(!placed.supports(unselected));
    assert_eq!(placed.operation_count(unselected), None);
    assert_eq!(placed.operation_capacity(), Some(8));
    Ok(())
}

#[test]
fn prepared_projection_routes_unselected_work_to_cpu_before_any_submission() -> Result<()> {
    let model = model();
    let mut inner = executor();
    let calls = inner.calls.clone();
    let mut placed = PlacedProjectionExecutor::new(&mut inner, &model, &["blk.0.ffn_up.weight"])?;
    let selected = &model.tensors["blk.0.ffn_up.weight"];
    let unselected = &model.tensors["blk.0.ffn_gate.weight"];
    let input = vec![1.0; 256];
    let mut scratch = MatvecScratch::with_backend(MatvecBackend::Scalar);
    let mut prepared = scratch.prepare(selected, &input)?;
    let mut output = vec![99.0];
    prepared.matvec_with_executor(unselected, &mut output, &mut placed)?;
    assert_eq!(output, [0.0]);
    assert_eq!(calls.get(), 0);
    prepared.matvec_with_executor(selected, &mut output, &mut placed)?;
    assert_eq!(output, [42.0]);
    assert_eq!(calls.get(), 1);
    assert_eq!(placed.operation_capacity(), Some(6));
    Ok(())
}

#[test]
fn submitted_failure_clears_output_and_permanently_closes_placement() -> Result<()> {
    let model = model();
    for name in ["blk.0.ffn_up.weight", "output.weight"] {
        let mut inner = executor();
        inner.fail = true;
        let calls = inner.calls.clone();
        let mut placed = PlacedProjectionExecutor::new(&mut inner, &model, &[name])?;
        let tensor = &model.tensors[name];
        let mut output = vec![99.0];
        for _ in 0..2 {
            let result = if tensor.kind == 143 {
                placed.project_q8(tensor, &[], true, &mut output)
            } else {
                placed.project(tensor, &[], true, &mut output)
            };
            assert!(result.is_err());
            assert_eq!(output, Vec::<f32>::new());
            assert!(placed.is_faulted());
            assert_eq!(placed.operation_capacity(), Some(0));
        }
        assert_eq!(calls.get(), 1);
    }
    Ok(())
}

fn graph_model() -> Model {
    use bonsai_gguf::MetadataValue;

    let mut model = Model {
        identity: "partial-graph-placement-control".into(),
        metadata: BTreeMap::new(),
        tensors: BTreeMap::new(),
    };
    model
        .metadata
        .insert("general.architecture".into(), "qwen35".into());
    for (key, value) in [
        ("block_count", 1_u64),
        ("context_length", 16),
        ("embedding_length", 256),
        ("feed_forward_length", 2),
        ("attention.head_count", 1),
        ("attention.head_count_kv", 1),
        ("attention.key_length", 2),
        ("attention.value_length", 2),
        ("rope.dimension_count", 2),
        ("ssm.state_size", 2),
        ("ssm.group_count", 1),
        ("ssm.time_step_rank", 1),
        ("ssm.inner_size", 2),
        ("ssm.conv_kernel", 2),
        ("full_attention_interval", 1),
    ] {
        model.metadata.insert(format!("qwen35.{key}"), value.into());
    }
    model.metadata.insert(
        "qwen35.attention.layer_norm_rms_epsilon".into(),
        MetadataValue::from(0.000_001_f32),
    );
    model.metadata.insert(
        "qwen35.rope.freq_base".into(),
        MetadataValue::from(10000.0_f32),
    );
    model.metadata.insert(
        "qwen35.rope.dimension_sections".into(),
        vec![1_u64, 0, 0, 0].into(),
    );
    model.metadata.insert(
        "qwen35.attention.recurrent_layers".into(),
        vec![false].into(),
    );
    for (name, dimensions, value) in [
        ("token_embd.weight", vec![256, 2], 1.0_f32),
        ("output.weight", vec![256, 2], 0.01),
        ("output_norm.weight", vec![256], 1.0),
        ("blk.0.attn_norm.weight", vec![256], 1.0),
        ("blk.0.post_attention_norm.weight", vec![256], 1.0),
        ("blk.0.attn_q.weight", vec![256, 4], 0.0),
        ("blk.0.attn_k.weight", vec![256, 2], 0.0),
        ("blk.0.attn_v.weight", vec![256, 2], 0.01),
        ("blk.0.attn_output.weight", vec![2, 256], 0.01),
        ("blk.0.attn_q_norm.weight", vec![2], 1.0),
        ("blk.0.attn_k_norm.weight", vec![2], 1.0),
        ("blk.0.ffn_down.weight", vec![2, 256], 0.0),
    ] {
        let tensor = Tensor {
            name: name.into(),
            kind: 0,
            data: Arc::<[u8]>::from(value.to_le_bytes().repeat(dimensions.iter().product())).into(),
            dimensions,
        };
        model.tensors.insert(name.into(), tensor);
    }
    for name in ["blk.0.ffn_up.weight", "blk.0.ffn_gate.weight"] {
        let mut tensor = tensor(name, 142, 256);
        tensor.dimensions[1] = 2;
        tensor.data = Arc::<[u8]>::from(tensor.data.repeat(2)).into();
        model.tensors.insert(name.into(), tensor);
    }
    model
}

#[test]
fn actual_graph_admits_only_selected_work_and_preserves_logits_and_state() -> Result<()> {
    use bonsai_prism_runtime::{Decoder, graph::Qwen35};

    let bits = |graph: &Qwen35| -> Result<Vec<u32>> {
        let mut bits = Vec::new();
        graph.visit_state(&mut |_, _, values| {
            bits.extend(values.iter().map(|value| value.to_bits()));
            Ok(())
        })?;
        Ok(bits)
    };
    let model = graph_model();
    let mut inner = executor();
    inner.remaining = 2;
    inner.value = 0.0;
    let calls = inner.calls.clone();
    let mut placed = PlacedProjectionExecutor::new(&mut inner, &model, &["blk.0.ffn_up.weight"])?;
    let mut graph = Qwen35::new(model, 16)?.with_projection_executor(&mut placed)?;
    let mut control = Qwen35::new(graph_model(), 16)?;
    let before = bits(graph.decoder())?;
    assert!(graph.admit_work(0, 2).is_err());
    assert_eq!(calls.get(), 0);
    assert_eq!(bits(graph.decoder())?, before);
    assert!(!graph.is_faulted());
    assert!(graph.admit_work(0, 1).is_ok());
    assert_eq!(
        graph
            .evaluate(0)?
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        control
            .evaluate(0)?
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    );
    assert_eq!(calls.get(), 1);
    assert_eq!(bits(graph.decoder())?, bits(&control)?);
    let before = bits(graph.decoder())?;
    assert!(graph.evaluate(1).is_err());
    assert_eq!(calls.get(), 1);
    assert_eq!(bits(graph.decoder())?, before);
    assert!(!graph.is_faulted());
    graph.reset()?;
    assert!(graph.admit_work(0, 1).is_err());
    Ok(())
}

struct F32GroupExecutor {
    calls: usize,
    fail: bool,
}

impl Pq2ProjectionExecutor for F32GroupExecutor {
    fn identity(&self) -> &'static str {
        "f32-group-placement-control"
    }

    fn supports(&self, _: &Tensor) -> bool {
        false
    }

    fn supports_f32(&self, tensor: &Tensor) -> bool {
        tensor.kind == 142
    }

    fn supports_f32_group(&self, tensors: &[&Tensor]) -> bool {
        matches!(tensors.len(), 2 | 3) && tensors.iter().all(|&t| self.supports_f32(t))
    }

    fn project(
        &mut self,
        _: &Tensor,
        _: &[Q8KBlock],
        _: bool,
        output: &mut Vec<f32>,
    ) -> Result<()> {
        output.clear();
        Err(invalid("unexpected Q8_K call"))
    }

    fn project_f32_group(
        &mut self,
        tensors: &[&Tensor],
        activation: &[f32],
        _: bool,
        outputs: &mut [&mut Vec<f32>],
    ) -> Result<()> {
        self.calls += 1;
        for (member, output) in outputs.iter_mut().enumerate() {
            output.resize(tensors[member].dimensions[1], activation[0]);
        }
        if self.fail {
            return Err(invalid("group placement failure"));
        }
        Ok(())
    }

    fn project_f32_triple_tokens(
        &mut self,
        tensors: [&Tensor; 3],
        activations: &[Vec<f32>],
        _: bool,
        outputs_a: &mut [Vec<f32>],
        outputs_b: &mut [Vec<f32>],
        outputs_c: &mut [Vec<f32>],
    ) -> Result<()> {
        self.calls += 1;
        for (tok, activation) in activations.iter().enumerate() {
            outputs_a[tok].resize(tensors[0].dimensions[1], activation[0]);
            outputs_b[tok].resize(tensors[1].dimensions[1], activation[0] + 1.0);
            outputs_c[tok].resize(tensors[2].dimensions[1], activation[0] + 2.0);
        }
        if self.fail {
            return Err(invalid("triple token placement failure"));
        }
        Ok(())
    }

    fn supports_f32_ffn_chain(&self, tensors: [&Tensor; 3]) -> bool {
        tensors.iter().all(|&t| self.supports_f32(t))
    }

    fn project_f32_ffn_chain(
        &mut self,
        tensors: [&Tensor; 3],
        activation: &[f32],
        residual: Option<&[f32]>,
        hadamard_block_size: Option<u32>,
        _: bool,
        output: &mut Vec<f32>,
    ) -> Result<()> {
        self.calls += 1;
        let res_val = residual.and_then(|r| r.first().copied()).unwrap_or(0.0);
        let had_val = f32::from(u16::try_from(hadamard_block_size.unwrap_or(0)).unwrap_or(0));
        output.resize(tensors[2].dimensions[1], activation[0] + res_val + had_val);
        if self.fail {
            return Err(invalid("ffn chain placement failure"));
        }
        Ok(())
    }
}

#[test]
fn placement_f32_groups_require_explicit_opt_in_and_full_member_selection() -> Result<()> {
    let model = model();
    let up = &model.tensors["blk.0.ffn_up.weight"];
    let gate = &model.tensors["blk.0.ffn_gate.weight"];
    let ssm = &model.tensors["blk.0.ssm_out.weight"];

    let mut inner = F32GroupExecutor {
        calls: 0,
        fail: false,
    };
    let placed_default = PlacedProjectionExecutor::new(
        &mut inner,
        &model,
        &["blk.0.ffn_up.weight", "blk.0.ffn_gate.weight"],
    )?;
    assert!(!placed_default.supports_f32_group(&[up, gate]));

    let mut inner = F32GroupExecutor {
        calls: 0,
        fail: false,
    };
    let mut placed = PlacedProjectionExecutor::new(
        &mut inner,
        &model,
        &["blk.0.ffn_up.weight", "blk.0.ffn_gate.weight"],
    )?
    .with_f32_groups(true);
    assert!(placed.supports_f32_group(&[up, gate]));
    assert!(!placed.supports_f32_group(&[up, ssm]));

    let mut out0 = Vec::new();
    let mut out1 = Vec::new();
    placed.project_f32_group(
        &[up, gate],
        &vec![3.5_f32; 256],
        true,
        &mut [&mut out0, &mut out1],
    )?;
    assert_eq!(out0, [3.5]);
    assert_eq!(out1, [3.5]);
    assert_eq!(inner.calls, 1);

    let mut inner = F32GroupExecutor {
        calls: 0,
        fail: false,
    };
    let mut placed_triple = PlacedProjectionExecutor::new(
        &mut inner,
        &model,
        &[
            "blk.0.ffn_up.weight",
            "blk.0.ffn_gate.weight",
            "blk.0.ssm_out.weight",
        ],
    )?
    .with_f32_groups(true);
    let mut tri_a = vec![Vec::new(), Vec::new()];
    let mut tri_b = vec![Vec::new(), Vec::new()];
    let mut tri_c = vec![Vec::new(), Vec::new()];
    placed_triple.project_f32_triple_tokens(
        [up, gate, ssm],
        &[vec![2.0_f32; 256], vec![5.0_f32; 256]],
        true,
        &mut tri_a,
        &mut tri_b,
        &mut tri_c,
    )?;
    assert_eq!(tri_a, [vec![2.0], vec![5.0]]);
    assert_eq!(tri_b, [vec![3.0], vec![6.0]]);
    assert_eq!(tri_c, [vec![4.0], vec![7.0]]);

    assert!(placed_triple.supports_f32_ffn_chain([gate, up, ssm]));
    let mut chain_out = Vec::new();
    placed_triple.project_f32_ffn_chain(
        [gate, up, ssm],
        &vec![2.0_f32; 256],
        Some(&[10.0_f32]),
        Some(64),
        true,
        &mut chain_out,
    )?;
    assert_eq!(chain_out, [76.0]);
    assert_eq!(inner.calls, 2);
    Ok(())
}

#[test]
fn placement_admits_ptq1_f32_when_supported_and_falls_back_to_q8_only_without_f32() -> Result<()> {
    struct DualPtq1Executor {
        f32_enabled: bool,
        f32_calls: usize,
        q8_calls: usize,
    }

    impl Pq2ProjectionExecutor for DualPtq1Executor {
        fn identity(&self) -> &'static str {
            "dual-ptq1-control"
        }

        fn supports(&self, _: &Tensor) -> bool {
            false
        }

        fn supports_f32(&self, tensor: &Tensor) -> bool {
            self.f32_enabled && tensor.kind == 143 && tensor.dimensions[0].is_multiple_of(128)
        }

        fn supports_q8(&self, tensor: &Tensor) -> bool {
            tensor.kind == 143
        }

        fn project(
            &mut self,
            _: &Tensor,
            _: &[Q8KBlock],
            _: bool,
            output: &mut Vec<f32>,
        ) -> Result<()> {
            output.clear();
            Err(invalid("unexpected Q8K call"))
        }

        fn project_f32(
            &mut self,
            tensor: &Tensor,
            _: &[f32],
            _: bool,
            output: &mut Vec<f32>,
        ) -> Result<()> {
            self.f32_calls += 1;
            output.resize(tensor.dimensions[1], 7.0);
            Ok(())
        }

        fn project_q8(
            &mut self,
            tensor: &Tensor,
            _: &[Q8Block],
            _: bool,
            output: &mut Vec<f32>,
        ) -> Result<()> {
            self.q8_calls += 1;
            output.resize(tensor.dimensions[1], 3.0);
            Ok(())
        }
    }

    let mut ptq1_model = model();
    let ptq1_up = tensor("blk.0.ffn_up.weight", 143, 256);
    ptq1_model.tensors.insert(ptq1_up.name.clone(), ptq1_up);
    let target = &ptq1_model.tensors["blk.0.ffn_up.weight"];

    // 1. When supports_f32 is true for kind == 143, Route::F32 takes precedence over Route::Q8.
    let mut f32_inner = DualPtq1Executor {
        f32_enabled: true,
        f32_calls: 0,
        q8_calls: 0,
    };
    let mut placed_f32 =
        PlacedProjectionExecutor::new(&mut f32_inner, &ptq1_model, &["blk.0.ffn_up.weight"])?;
    assert!(placed_f32.supports_f32(target));
    assert!(!placed_f32.supports_q8(target));
    assert!(!placed_f32.supports(target));
    let mut out = Vec::new();
    placed_f32.project_f32(target, &vec![1.0_f32; 256], true, &mut out)?;
    assert_eq!(out, [7.0]);
    assert!(placed_f32.project_q8(target, &[], true, &mut out).is_err());
    assert_eq!(f32_inner.f32_calls, 1);
    assert_eq!(f32_inner.q8_calls, 0);

    // 2. When supports_f32 is false, kind == 143 falls back cleanly to Route::Q8.
    let mut q8_inner = DualPtq1Executor {
        f32_enabled: false,
        f32_calls: 0,
        q8_calls: 0,
    };
    let mut placed_q8 =
        PlacedProjectionExecutor::new(&mut q8_inner, &ptq1_model, &["blk.0.ffn_up.weight"])?;
    assert!(!placed_q8.supports_f32(target));
    assert!(placed_q8.supports_q8(target));
    placed_q8.project_q8(target, &[], true, &mut out)?;
    assert_eq!(out, [3.0]);
    assert_eq!(q8_inner.q8_calls, 1);
    Ok(())
}

#[test]
fn placed_native_q2_executor_routes_ptq1_via_f32() -> Result<()> {
    struct Ptq1Submitter {
        calls: usize,
    }
    impl hexagon_native_rpc::NativeQ2Submitter for Ptq1Submitter {
        fn submit(
            &mut self,
            columns: usize,
            rows: usize,
            weights: &[u8],
            activation: &[f32],
            output: &mut [f32],
        ) -> std::result::Result<(), hexagon_native_rpc::Error> {
            assert_eq!(columns, 256);
            assert_eq!(rows, 32);
            assert_eq!(weights.len(), 2304);
            assert_eq!(activation.len(), 256);
            self.calls += 1;
            output.fill(5.5);
            Ok(())
        }
    }

    let mut ptq1_32 = tensor("blk.0.ptq1_up.weight", 143, 256);
    ptq1_32.dimensions[1] = 32;
    ptq1_32.data = Arc::<[u8]>::from(ptq1_32.data.repeat(32)).into();
    let mut ptq1_model = model();
    ptq1_model.tensors.insert(ptq1_32.name.clone(), ptq1_32);
    let target_32 = &ptq1_model.tensors["blk.0.ptq1_up.weight"];
    let limits = hexagon_native_rpc::NativeQ2ProjectionLimits::new(
        256,
        32,
        16,
        std::time::Duration::from_secs(4),
    )
    .map_err(|_| invalid("limits"))?;
    let mut native = crate::NativeQ2Executor::new(Ptq1Submitter { calls: 0 }, limits, 1024 * 1024);
    let mut placed_native =
        PlacedProjectionExecutor::new(&mut native, &ptq1_model, &["blk.0.ptq1_up.weight"])?;
    assert!(placed_native.supports_f32(target_32));
    assert!(!placed_native.supports_q8(target_32));
    let mut out = Vec::new();
    placed_native.project_f32(target_32, &vec![1.0_f32; 256], true, &mut out)?;
    assert_eq!(out, [5.5; 32]);
    assert_eq!(native.statistics().projections_completed, 1);
    Ok(())
}

#[test]
fn warmup_ubatch_fallback_halves_down_to_floor_and_respects_explicit_override() -> Result<()> {
    let mut seen = Vec::new();
    let cfg = WarmupUbatchFallback::new(64, 8, false)?;
    let (val, report) = run_with_ubatch_fallback(cfg, |u| {
        seen.push(u);
        if u > 16 {
            Err(invalid("htp buffer map failed"))
        } else {
            Ok(u * 10)
        }
    })?;
    assert_eq!(val, 160);
    assert_eq!(seen, vec![64, 32, 16]);
    assert_eq!(report.attempted_ubatches, vec![64, 32, 16]);
    assert_eq!(report.effective_ubatch, 16);
    assert_eq!(report.retries, 2);

    let explicit = WarmupUbatchFallback::new(64, 8, true)?;
    let mut explicit_seen = Vec::new();
    assert!(
        run_with_ubatch_fallback(explicit, |u| {
            explicit_seen.push(u);
            Err::<usize, _>(invalid("pinned failure"))
        })
        .is_err()
    );
    assert_eq!(explicit_seen, vec![64]);
    Ok(())
}
