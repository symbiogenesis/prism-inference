//! Independent mathematical observations for explicitly migrated source routes.
//!
//! This module never calls the production Rust runtime or a native bridge. It
//! supplies no native execution, model arithmetic, backend, ABI or performance
//! observations.

use serde::Deserialize;
use serde_json::{Value, json};

use super::{MTP_ID, Result, invalid};

const SOURCE_SHA256: &str = "c8cad0219bc9c8c11c04574d3020876646835966412cc9e39eaae5aca805d92d";
const TEST_SHA256: &str = "48d136ab03706c888eb393a771a6e1c7ec0c4ac0be1d7581d58a35bb57f1aae0";

#[derive(Deserialize)]
#[serde(rename_all = "PascalCase", deny_unknown_fields)]
struct Request {
    schema_version: u32,
    operations: Vec<Operation>,
}

#[derive(Deserialize)]
#[serde(rename_all = "PascalCase", deny_unknown_fields)]
struct Operation {
    kind: String,
    batch: i32,
    catchup: i32,
    sequences: i32,
}

// Derive admission by reserving anchors from a nonnegative capacity, then
// comparing the catch-up demand with the remainder. This differs from both
// production implementations' widened signed addition and handles the entire
// i32 input domain without overflow, floating arithmetic or fixture lookup.
fn first_decode_fits(batch: i32, catchup: i32, anchors: i32) -> bool {
    let (Ok(capacity), Ok(demand), Ok(reserved)) = (
        u32::try_from(batch),
        u32::try_from(catchup),
        u32::try_from(anchors),
    ) else {
        return false;
    };
    capacity != 0
        && capacity
            .checked_sub(reserved)
            .is_some_and(|left| demand <= left)
}

fn dispatch_reference(value: &Value) -> Option<Result<Value>> {
    if super::reference_mtmd_chunks::handles(value) {
        return Some(super::reference_mtmd_chunks::execute(value));
    }
    if super::reference_dspark_logsnr::handles(value) {
        return Some(super::reference_dspark_logsnr::execute(value));
    }
    if super::reference_optimizer::handles(value) {
        return Some(super::reference_optimizer::execute(value));
    }
    if super::reference_gguf::handles(value) {
        return Some(super::reference_gguf::execute(value));
    }
    if super::reference_grammar_parser::handles(value) {
        return Some(super::reference_grammar_parser::execute(value));
    }
    if super::reference_jinja::handles(value) {
        return Some(super::reference_jinja::execute(value));
    }
    if super::reference_chat_templates::handles(value) {
        return Some(super::reference_chat_templates::execute(value));
    }
    if super::reference_chat_analysis::handles(value) {
        return Some(super::reference_chat_analysis::execute(value));
    }
    if super::reference_grammar::handles(value) {
        return Some(super::reference_grammar::execute(value));
    }
    if super::reference_json_schema::handles(value) {
        return Some(super::reference_json_schema::execute(value));
    }
    if super::reference_logging::handles(value) {
        return Some(super::reference_logging::execute(value));
    }
    if super::reference_mtmd::handles(value) {
        return Some(super::reference_mtmd::execute(value));
    }
    if super::reference_reasoning::handles(value) {
        return Some(super::reference_reasoning::execute(value));
    }
    if super::reference_sampling::handles(value) {
        return Some(super::reference_sampling::execute(value));
    }
    if super::reference_allocation::handles(value) {
        return Some(super::reference_allocation::execute(value));
    }
    if super::reference_batch_allocator::handles(value) {
        return Some(super::reference_batch_allocator::execute(value));
    }
    if super::reference_threadpool::handles(value) {
        return Some(super::reference_threadpool::execute(value));
    }
    if super::reference_quantization::handles(value) {
        return Some(super::reference_quantization::execute(value));
    }
    if super::reference_unicode::handles(value) {
        return Some(super::reference_unicode::execute(value));
    }
    if super::reference_arena_graph::handles(value) {
        return Some(super::reference_arena_graph::execute(value));
    }
    if super::reference_tensor_graph::handles(value) {
        return Some(super::reference_tensor_graph::execute(value));
    }
    if super::reference_public_c_abi::handles(value) {
        return Some(super::reference_public_c_abi::execute(value));
    }
    if super::reference_arg_parser::handles(value) {
        return Some(super::reference_arg_parser::execute(value));
    }
    if super::reference_model_resolution::handles(value) {
        return Some(super::reference_model_resolution::execute(value));
    }
    if super::reference_codec::handles(value) {
        return Some(super::reference_codec::execute(value));
    }
    if super::reference_codec_buffers::handles(value) {
        return Some(super::reference_codec_buffers::execute(value));
    }
    if super::reference_peg::handles(value) {
        return Some(super::reference_peg::execute(value));
    }
    if super::reference_chat_parser::handles(value) {
        return Some(super::reference_chat_parser::execute(value));
    }
    if super::reference_chat_auto::handles(value) {
        return Some(super::reference_chat_auto::execute(value));
    }
    if super::reference_chat::handles(value) {
        return Some(super::reference_chat::execute(value));
    }
    if super::reference_backend_ops::handles(value) {
        return Some(super::reference_backend_ops::execute(value));
    }
    if super::reference_vocab::handles(value) {
        return Some(super::reference_vocab::execute(value));
    }
    None
}

pub(super) fn execute(value: &Value) -> Result<Value> {
    if let Some(result) = dispatch_reference(value) {
        return result;
    }
    if !value["Operations"]
        .as_array()
        .is_some_and(|operations| (1..=128).contains(&operations.len()))
    {
        return Err(invalid(
            "independent MTP operations must number 1 through 128",
        ));
    }
    let request: Request = serde_json::from_value(value.clone())?;
    if request.schema_version != 1
        || request
            .operations
            .iter()
            .any(|operation| operation.kind != "mtp-first-decode-fits")
    {
        return Err(invalid(
            "unsupported independent Rust reference operation or schema",
        ));
    }
    // Validate the complete typed batch above before computing observations.
    let results = request.operations.into_iter().map(|operation| {
        json!({"Fits": first_decode_fits(operation.batch, operation.catchup, operation.sequences)})
    }).collect::<Vec<_>>();
    Ok(json!({"SchemaVersion": 1, "Results": results}))
}

pub(super) fn supports(id: &str) -> bool {
    id == MTP_ID
        || id == super::reference_reasoning::ID
        || id == super::reference_sampling::ID
        || id == super::reference_logging::ID
        || id == super::reference_mtmd::ID
        || id == super::reference_mtmd_chunks::ID
        || id == super::reference_dspark_logsnr::ID
        || id == super::reference_optimizer::ID
        || id == super::reference_gguf::ID
        || id == super::reference_grammar_parser::ID
        || id == super::reference_jinja::ID
        || id == super::reference_chat_templates::ID
        || id == super::reference_chat_analysis::ID
        || super::reference_grammar::IDS.contains(&id)
        || super::reference_json_schema::IDS.contains(&id)
        || id == super::reference_threadpool::ID
        || id == super::reference_batch_allocator::ID
        || id == super::reference_allocation::ID
        || id == super::reference_quantization::ID
        || id == super::reference_unicode::ID
        || id == super::reference_arena_graph::ID
        || super::reference_tensor_graph::IDS.contains(&id)
        || id == super::reference_public_c_abi::ID
        || id == super::reference_arg_parser::ID
        || super::reference_model_resolution::supports(id)
        || super::reference_codec::IDS.contains(&id)
        || super::reference_codec_buffers::IDS.contains(&id)
        || super::reference_peg::IDS.contains(&id)
        || id == super::reference_chat_parser::ID
        || id == super::reference_chat_auto::ID
        || id == super::reference_chat::ID
        || id == super::reference_llguidance::ID
        || super::reference_backend_ops::IDS.contains(&id)
        || super::reference_vocab::IDS.contains(&id)
        || super::reference_model_runtime::IDS.contains(&id)
        || super::reference_ggml::IDS.contains(&id)
}

pub(super) fn handles(value: &Value) -> bool {
    super::reference_logging::handles(value)
        || super::reference_mtmd::handles(value)
        || super::reference_mtmd_chunks::handles(value)
        || super::reference_dspark_logsnr::handles(value)
        || super::reference_optimizer::handles(value)
        || super::reference_gguf::handles(value)
        || super::reference_grammar_parser::handles(value)
        || super::reference_jinja::handles(value)
        || super::reference_chat_templates::handles(value)
        || super::reference_chat_analysis::handles(value)
        || super::reference_grammar::handles(value)
        || super::reference_json_schema::handles(value)
        || super::reference_reasoning::handles(value)
        || super::reference_sampling::handles(value)
        || super::reference_threadpool::handles(value)
        || super::reference_batch_allocator::handles(value)
        || super::reference_allocation::handles(value)
        || super::reference_quantization::handles(value)
        || super::reference_unicode::handles(value)
        || super::reference_arena_graph::handles(value)
        || super::reference_tensor_graph::handles(value)
        || super::reference_public_c_abi::handles(value)
        || super::reference_arg_parser::handles(value)
        || super::reference_model_resolution::handles(value)
        || super::reference_codec::handles(value)
        || super::reference_codec_buffers::handles(value)
        || super::reference_peg::handles(value)
        || super::reference_chat_parser::handles(value)
        || super::reference_chat_auto::handles(value)
        || super::reference_chat::handles(value)
        || super::reference_backend_ops::handles(value)
        || super::reference_vocab::handles(value)
        || value["Operations"].as_array().is_some_and(|operations| {
            !operations.is_empty()
                && operations
                    .iter()
                    .all(|operation| operation["Kind"] == "mtp-first-decode-fits")
        })
}

pub(super) fn identity() -> Value {
    let mut supported_ids = vec![
        MTP_ID,
        super::reference_reasoning::ID,
        super::reference_sampling::ID,
        super::reference_logging::ID,
        super::reference_mtmd::ID,
        super::reference_mtmd_chunks::ID,
        super::reference_dspark_logsnr::ID,
        super::reference_optimizer::ID,
        super::reference_gguf::ID,
        super::reference_grammar_parser::ID,
        super::reference_jinja::ID,
        super::reference_chat_templates::ID,
        super::reference_chat_analysis::ID,
        super::reference_grammar::IDS[0],
        super::reference_grammar::IDS[1],
        super::reference_json_schema::IDS[0],
        super::reference_json_schema::IDS[1],
        super::reference_threadpool::ID,
        super::reference_batch_allocator::ID,
        super::reference_allocation::ID,
        super::reference_quantization::ID,
        super::reference_unicode::ID,
        super::reference_arena_graph::ID,
        super::reference_tensor_graph::IDS[0],
        super::reference_tensor_graph::IDS[1],
        super::reference_tensor_graph::IDS[2],
        super::reference_public_c_abi::ID,
        super::reference_arg_parser::ID,
        super::reference_model_resolution::ID,
        super::reference_codec::IDS[0],
        super::reference_codec::IDS[1],
        super::reference_codec_buffers::IDS[0],
        super::reference_codec_buffers::IDS[1],
        super::reference_peg::IDS[0],
        super::reference_peg::IDS[1],
        super::reference_peg::IDS[2],
        super::reference_peg::IDS[3],
        super::reference_peg::IDS[4],
        super::reference_peg::IDS[5],
        super::reference_peg::IDS[6],
        super::reference_chat_parser::ID,
        super::reference_chat_auto::ID,
        super::reference_chat::ID,
        super::reference_llguidance::ID,
    ];
    supported_ids.extend_from_slice(super::reference_vocab::IDS);
    supported_ids.extend_from_slice(super::reference_backend_ops::IDS);
    supported_ids.extend_from_slice(super::reference_model_runtime::IDS);
    supported_ids.extend_from_slice(&super::reference_ggml::IDS);
    json!({"Kind": "independent-rust-reference", "SupportedSourceIds": supported_ids,
        "UpstreamCommit": super::UPSTREAM,
        "ProductionSource": {"Path": "common/speculative.cpp", "Bytes": 183_232, "Sha256": SOURCE_SHA256},
        "AssertionSource": {"Path": MTP_ID, "Bytes": 812, "Sha256": TEST_SHA256},
        "Arithmetic": "nonnegative-capacity-minus-reserved-anchors-v1",
        "AdditionalProviders": [super::reference_reasoning::identity(), super::reference_sampling::identity(), super::reference_logging::identity(), super::reference_mtmd::identity(), super::reference_mtmd_chunks::identity(), super::reference_dspark_logsnr::identity(), super::reference_optimizer::identity(), super::reference_gguf::identity(), super::reference_grammar_parser::identity(), super::reference_jinja::identity(), super::reference_chat_templates::identity(), super::reference_chat_analysis::identity(), super::reference_grammar::identity(), super::reference_json_schema::identity(), super::reference_threadpool::identity(), super::reference_batch_allocator::identity(), super::reference_allocation::identity(), super::reference_quantization::identity(), super::reference_unicode::identity(), super::reference_arena_graph::identity(), super::reference_tensor_graph::identity(), super::reference_public_c_abi::identity(), super::reference_arg_parser::identity(), super::reference_model_resolution::identity(), super::reference_codec::identity(), super::reference_codec_buffers::identity(), super::reference_peg::identity(), super::reference_chat_parser::identity(), super::reference_chat_auto::identity(), super::reference_chat::identity(), super::reference_vocab::identity(), super::reference_backend_ops::identity(), super::reference_llguidance::identity(), super::reference_model_runtime::identity(), super::reference_ggml::identity()],
        "NativeReferenceReplay": false, "ProductionRuntimeCalled": false,
        "CompleteSourceGate": false, "NativeRetirementQualified": false})
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{Engine, Target};

    #[test]
    fn independent_mtp_provider_preserves_all_six_source_assertions_and_signed_boundaries()
    -> Result<()> {
        let engine = Engine::new(Target::RustReference, None, None, None)?;
        let report = crate::common::run_mtp(&engine)?;
        assert_eq!(report["Id"], MTP_ID);
        assert_eq!(report["Status"], "pass", "{report}");
        let reference_arm = Engine::new(Target::Cpp, None, None, None)?;
        assert_eq!(crate::common::run_mtp(&reference_arm)?, report);
        for (batch, demand, anchors, expected) in [
            (1, 0, 0, true),
            (1, 0, 1, true),
            (1, 1, 1, false),
            (17, 11, 6, true),
            (17, 12, 6, false),
            (i32::MAX, i32::MAX, 0, true),
            (i32::MAX, 0, i32::MAX, true),
            (i32::MAX, i32::MAX, i32::MAX, false),
            (i32::MIN, 0, 0, false),
            (1, i32::MIN, 0, false),
            (1, 0, i32::MIN, false),
        ] {
            assert_eq!(first_decode_fits(batch, demand, anchors), expected);
        }
        let provider = identity();
        assert_eq!(provider["NativeReferenceReplay"], false);
        assert_eq!(provider["CompleteSourceGate"], false);
        assert_eq!(provider["NativeRetirementQualified"], false);
        Ok(())
    }

    #[test]
    fn independent_mtp_provider_rejects_unsupported_or_coerced_requests() {
        let valid = json!({"SchemaVersion": 1, "Operations": [{"Kind": "mtp-first-decode-fits",
            "Batch": 32, "Catchup": 31, "Sequences": 1}]});
        for (field, value) in [
            ("Kind", json!("backend-graph")),
            ("Batch", json!(true)),
            ("Batch", json!(i64::from(i32::MAX) + 1)),
            ("Catchup", json!(31.0)),
            ("Sequences", Value::Null),
            ("Unknown", json!(0)),
        ] {
            let mut request = valid.clone();
            request["Operations"][0][field] = value;
            assert!(execute(&request).is_err());
        }
        for operations in [json!([]), json!(vec![valid["Operations"][0].clone(); 129])] {
            let mut request = valid.clone();
            request["Operations"] = operations;
            assert!(execute(&request).is_err());
        }
        for version in [json!(0), json!(2), json!(true)] {
            let mut request = valid.clone();
            request["SchemaVersion"] = version;
            assert!(execute(&request).is_err());
        }
    }

    #[test]
    fn independent_mtp_provider_selection_cannot_replace_native_full_source_acceptance()
    -> Result<()> {
        assert!(supports(super::super::PQ2_ID));
        assert!(supports(super::super::PTQ1_ID));
        let mut options = crate::Options {
            target: Target::RustReference,
            case: crate::CASES.iter().find(|case| case.id == MTP_ID),
            benchmark: None,
            diagnostic: None,
            evidence_directory: None,
            source_directory: None,
            asset_directory: None,
            output: std::env::temp_dir().join("independent-mtp-unused-report.json"),
        };
        options.validate()?;
        options.case = None;
        assert!(options.validate().is_err());
        options.case = crate::CASES.iter().find(|case| !supports(case.id));
        assert!(options.validate().is_err());
        options.case = crate::CASES.iter().find(|case| case.id == MTP_ID);
        options.benchmark = Some(&crate::BENCHMARKS[0]);
        assert!(options.validate().is_err());
        options.benchmark = None;
        options.diagnostic = Some(std::env::temp_dir().join("unused-diagnostic.json"));
        assert!(options.validate().is_err());
        Ok(())
    }
}
