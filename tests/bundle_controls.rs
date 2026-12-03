#![forbid(unsafe_code)]
//! Standalone release-bundle unwind, drain, and scoped-context controls.

use std::collections::BTreeMap;

use bonsai_gguf::{Metadata, MetadataArray, MetadataValue};
#[cfg(feature = "parallel-rows")]
use bonsai_prism_runtime::kernels::RowParallelism;
#[cfg(feature = "cli")]
use bonsai_prism_runtime::swift_session::{
    CpuPrefill, CpuSpeculation, NON_CONTEXT_MEMORY_BYTES, STATE_MEMORY_BYTES,
    context_token_memory_bytes, kv_token_memory_bytes, max_context_tokens, selected_state_budget,
    state_limit_bytes, validate_context_capacity_with_kv, validate_execution_capacity_with_kv,
};
use bonsai_prism_runtime::{
    Result,
    backend::{Argument, CpuBackend, GraphId, Observation, TensorId, threadpool::CpuThreadPool},
    graph::{KvCachePolicy, MAX_STATE_BYTES, Qwen35, swift_state_control},
    kernels::MatvecBackend,
    model::{Model, swift},
};

fn matrix_graph(
    backend: &mut CpuBackend,
    width: usize,
    rows: usize,
    packed: bool,
) -> Result<(GraphId, TensorId)> {
    let matrix = backend.tensor(0, if packed { 2 } else { 0 }, [width, rows, 1, 1])?;
    let input = backend.tensor(0, 0, [width, 1, 1, 1])?;
    backend.set_values(matrix, &vec![1.0; width * rows])?;
    backend.set_values(input, &vec![2.0; width])?;
    let Observation::Tensor(Some(output)) = backend.call(
        "ggml_mul_mat",
        &[
            Argument::Context(0),
            Argument::Tensor(matrix),
            Argument::Tensor(input),
        ],
    )?
    else {
        return Err(std::io::Error::other("expected matrix tensor").into());
    };
    let Observation::Graph(graph) = backend.call("ggml_new_graph", &[Argument::Context(0)])? else {
        return Err(std::io::Error::other("expected graph").into());
    };
    backend.call(
        "ggml_build_forward_expand",
        &[Argument::Graph(graph), Argument::Tensor(output)],
    )?;
    Ok((graph, output))
}

fn swift_metadata() -> Metadata {
    [
        ("qwen35.block_count", 64),
        ("qwen35.context_length", 262_144_u64),
        ("qwen35.embedding_length", 5_120),
        ("qwen35.feed_forward_length", 17_408),
        ("qwen35.attention.head_count", 24),
        ("qwen35.attention.head_count_kv", 4),
        ("qwen35.attention.key_length", 256),
        ("qwen35.ssm.conv_kernel", 4),
        ("qwen35.ssm.state_size", 128),
        ("qwen35.ssm.group_count", 16),
        ("qwen35.ssm.time_step_rank", 48),
        ("qwen35.full_attention_interval", 4),
    ]
    .into_iter()
    .map(|(key, value)| (key.to_owned(), MetadataValue::U64(value)))
    .collect()
}

#[cfg(feature = "parallel-rows")]
#[test]
#[expect(
    clippy::panic,
    reason = "Inject a worker unwind to verify its completion guard and joined scope."
)]
fn tiled_parallel_rows_worker_panic_cannot_strand_caller() -> Result<()> {
    let policy = RowParallelism::new(2)?;
    let mut outputs = vec![Vec::with_capacity(2); 1];
    let mut blocks = 0;
    let failure = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        policy.fill_tile_for_control::<1>(
            &[0, 1],
            1,
            &mut outputs,
            &mut blocks,
            &|| Ok(()),
            |_, _| panic!("injected tile worker unwind"),
        )
    }));
    assert!(failure.is_err());
    Ok(())
}

#[test]
fn failed_worker_group_drains_before_the_plan_is_reused() -> Result<()> {
    let mut backend = CpuBackend::new();
    let (graph, output) = matrix_graph(&mut backend, 3, 5, false)?;
    let input = TensorId(1);
    backend.set_values(input, &[f32::INFINITY, 2.0, 2.0])?;
    let pool = CpuThreadPool::new(4)?;
    let plan = pool.plan(&backend, graph, 4)?;
    assert!(pool.compute(&mut backend, &plan).is_err());
    backend.set_values(input, &[2.0, 2.0, 2.0])?;
    pool.compute(&mut backend, &plan)?;
    assert_eq!(backend.values(output)?, vec![6.0; 5]);
    Ok(())
}

#[test]
fn full_context_state_scope_is_geometry_derived_and_preserves_generic_cap() -> Result<()> {
    let metadata = swift_metadata();
    assert_eq!(swift_state_control::SWIFT_KV_TOKEN_BYTES, 16_896);
    assert_eq!(swift_state_control::SWIFT_RECURRENT_BYTES, 156_893_184);
    assert_eq!(
        swift_state_control::SWIFT_RSQ4_FULL_STATE_BYTES,
        4_644_798_464
    );
    assert_eq!(MAX_STATE_BYTES, 4 * 1024 * 1024 * 1024);
    for identity in [
        swift::BONSAI_2_5_PQ2_SHA256,
        swift::BONSAI_2_5_PTQ1_SHA256,
        swift::NARIQ_2_5BPW_SHA256,
        swift::NARIQ_3_0BPW_SHA256,
        swift::NARIQ_2_0BPW_SHA256,
    ] {
        for cache in [
            KvCachePolicy::Rotated4,
            KvCachePolicy::Rotated4FittedValues,
            KvCachePolicy::Rotated4FittedKv,
        ] {
            assert_eq!(
                swift_state_control::ceiling(
                    identity,
                    &metadata,
                    swift_state_control::CONTEXT_TOKENS,
                    cache,
                )?,
                swift_state_control::SWIFT_RSQ4_FULL_STATE_BYTES
            );
            for tokens in [
                0,
                swift_state_control::CONTEXT_TOKENS + 1,
                swift_state_control::CONTEXT_TOKENS + 256,
                usize::MAX,
            ] {
                assert!(swift_state_control::ceiling(identity, &metadata, tokens, cache).is_err());
            }
        }
    }
    assert!(
        swift_state_control::ceiling(
            "other model",
            &metadata,
            swift_state_control::CONTEXT_TOKENS,
            KvCachePolicy::Rotated4,
        )
        .is_err()
    );
    for cache in [KvCachePolicy::F16, KvCachePolicy::Rotated4Keys3Values] {
        assert!(
            swift_state_control::ceiling(
                swift::BONSAI_2_5_PQ2_SHA256,
                &metadata,
                swift_state_control::CONTEXT_TOKENS,
                cache,
            )
            .is_err()
        );
    }
    Ok(())
}

#[test]
fn state_scope_rejects_changed_counts_recurrence_and_mtp() {
    let original = swift_metadata();
    for key in original.keys() {
        let mut changed = original.clone();
        changed.insert(key.clone(), MetadataValue::U64(1));
        assert!(
            swift_state_control::ceiling(
                swift::BONSAI_2_5_PQ2_SHA256,
                &changed,
                swift_state_control::CONTEXT_TOKENS,
                KvCachePolicy::Rotated4,
            )
            .is_err()
        );
    }
    let mut changed = original.clone();
    changed.insert("qwen35.nextn_predict_layers".into(), MetadataValue::U64(1));
    assert!(
        swift_state_control::ceiling(
            swift::BONSAI_2_5_PQ2_SHA256,
            &changed,
            swift_state_control::CONTEXT_TOKENS,
            KvCachePolicy::Rotated4,
        )
        .is_err()
    );
    changed = original;
    changed.insert(
        "qwen35.attention.recurrent_layers".into(),
        MetadataValue::Array(MetadataArray::Bool(vec![true; 64])),
    );
    assert!(
        swift_state_control::ceiling(
            swift::BONSAI_2_5_PQ2_SHA256,
            &changed,
            swift_state_control::CONTEXT_TOKENS,
            KvCachePolicy::Rotated4,
        )
        .is_err()
    );
}

#[test]
fn generic_constructors_and_excess_selected_budgets_reject_before_tensor_loading() -> Result<()> {
    let model = || Model {
        identity: swift::BONSAI_2_5_PQ2_SHA256.to_owned(),
        metadata: swift_metadata(),
        tensors: BTreeMap::new(),
    };
    for cache in [
        KvCachePolicy::F16,
        KvCachePolicy::Rotated4,
        KvCachePolicy::Rotated4Keys3Values,
    ] {
        let error = Qwen35::with_state_budget_and_kv(
            model(),
            swift_state_control::CONTEXT_TOKENS,
            MAX_STATE_BYTES + 1,
            MatvecBackend::Scalar,
            cache,
        )
        .err()
        .ok_or("generic graph unexpectedly accepted extended state")?;
        assert_eq!(
            error.to_string(),
            "invalid native live-state payload budget"
        );
    }
    let error = Qwen35::with_state_budget_and_adapters_scope(
        model(),
        swift_state_control::CONTEXT_TOKENS,
        swift_state_control::SWIFT_RSQ4_FULL_STATE_BYTES + 1,
        MatvecBackend::Scalar,
        KvCachePolicy::Rotated4,
        None,
    )
    .err()
    .ok_or("Swift graph unexpectedly accepted excess state")?;
    assert_eq!(
        error.to_string(),
        "invalid native live-state payload budget"
    );
    Ok(())
}

#[cfg(feature = "cli")]
#[test]
fn selected_cache_capacity_covers_packed_geometry_and_staged_windows() -> Result<()> {
    for (cache, ceiling) in [
        (KvCachePolicy::F16, 62_720),
        (KvCachePolicy::Rotated4, 262_144),
        (KvCachePolicy::Rotated4FittedValues, 262_144),
        (KvCachePolicy::Rotated4FittedKv, 262_144),
        (KvCachePolicy::Rotated4Keys3Values, 262_144),
    ] {
        // The graph codec independently computes packed records and scales.
        assert_eq!(
            kv_token_memory_bytes(cache),
            cache.layer_payload_bytes(256, 4, 1)? * 16
        );
        assert_eq!(max_context_tokens(cache), ceiling);
        for context in [4_352, 8_192, ceiling] {
            let memory = NON_CONTEXT_MEMORY_BYTES
                + u64::try_from(context)? * context_token_memory_bytes(cache);
            validate_context_capacity_with_kv(context, memory, cache)?;
            assert!(validate_context_capacity_with_kv(context, memory - 1, cache).is_err());
            let state = selected_state_budget(context, cache)?;
            assert!(state >= STATE_MEMORY_BYTES);
            assert!(state <= state_limit_bytes(cache));
        }
        assert!(validate_context_capacity_with_kv(0, u64::MAX, cache).is_err());
        assert!(validate_context_capacity_with_kv(ceiling + 1, u64::MAX, cache).is_err());
        assert!(validate_context_capacity_with_kv(usize::MAX, u64::MAX, cache).is_err());
    }
    for context in [65_536, 131_072] {
        let memory = NON_CONTEXT_MEMORY_BYTES + u64::try_from(context)? * 34_016;
        validate_context_capacity_with_kv(context, memory, KvCachePolicy::Rotated4)?;
        assert!(validate_context_capacity_with_kv(context, u64::MAX, KvCachePolicy::F16).is_err());
    }
    let packed_8k_memory = NON_CONTEXT_MEMORY_BYTES + 8_192 * 34_016;
    validate_context_capacity_with_kv(8_192, packed_8k_memory, KvCachePolicy::Rotated4)?;
    assert!(
        validate_context_capacity_with_kv(8_192, packed_8k_memory, KvCachePolicy::F16).is_err()
    );
    Ok(())
}

#[cfg(feature = "cli")]
#[test]
fn selected_cache_speculation_reserves_full_scaled_checkpoint() -> Result<()> {
    for context in [131_072, 262_144] {
        let cache = KvCachePolicy::Rotated4;
        let tile = CpuPrefill::new(8, 64 * 1024 * 1024)?;
        let checkpoint = selected_state_budget(context, cache)?;
        let scratch = 16 * 1024 * 1024;
        let selection = CpuSpeculation::new(4, scratch, checkpoint)?;
        let required = NON_CONTEXT_MEMORY_BYTES
            + u64::try_from(context)? * context_token_memory_bytes(cache)
            + u64::try_from(tile.scratch_bytes() + scratch + checkpoint)?;
        validate_execution_capacity_with_kv(context, required, Some(tile), Some(selection), cache)?;
        assert!(
            validate_execution_capacity_with_kv(
                context,
                required - 1,
                Some(tile),
                Some(selection),
                cache,
            )
            .is_err()
        );
        let undersized = CpuSpeculation::new(4, scratch, checkpoint - 1)?;
        assert!(
            validate_execution_capacity_with_kv(
                context,
                u64::MAX,
                Some(tile),
                Some(undersized),
                cache,
            )
            .is_err()
        );
        assert!(selected_state_budget(context, cache)? <= state_limit_bytes(cache));
    }
    Ok(())
}
