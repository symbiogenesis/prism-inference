//! Parsing, validation, and loading support for W8.2 selective compacted FFN plans and recovery factors.

use std::collections::BTreeSet;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use bonsai_native_hash::Hasher;
use bonsai_prism_runtime::Result;
use bonsai_prism_runtime::graph::weight_patch::{
    COMPACTED_FFN_GROUP_COUNT, COMPACTED_FFN_GROUP_WIDTH,
    COMPACTED_FFN_ORIGINAL_INTERMEDIATE_WIDTH, CompactedFfnPlan, FACTOR_APPLICATION_ARITHMETIC,
    FfnCompensation, GROUP_OMISSION_PROFILE, LayerFfnCompaction,
};
use bonsai_prism_runtime::model::swift::Representation;
use serde::Deserialize;
use serde_json::Value;

use super::reject;

const MAX_PLAN_BYTES: u64 = 4 * 1024 * 1024;
const MAX_COMPENSATION_BYTES: u64 = 8 * 1024 * 1024;
const SWIFT_HIDDEN_WIDTH: usize = 5_120;
const SWIFT_DOWN_SIGN_OFFSET: u64 = 11_264;
const SIGN_PAYLOAD_ARITHMETIC: &str =
    "complete metadata sign_values array in original order, I32-le +/-1";
const SIGN_BINDING_RECIPE: &str = concat!(
    "SHA256(domain bonsai-ffn-model-bound-signs-v1 NUL || ",
    "modelSha256 ASCII || layer U32-le || fullSignsSha256 ASCII || ",
    "downSignOffset U32-le || downSignCount U32-le)"
);
const COMPOSITION_KIND: &str = "retained-ffn-branch-plus-normalized-input-low-rank-compensation";
const COMPENSATION_FORMULA: &str =
    "retained_branch + sum_k b[k] * dot(a[k], normalized_original_basis_student_input)";
const FIT_TARGET_ARITHMETIC: &str = "F64(teacherTarget F32) - F64(retainedBranch F32)";

#[derive(Clone, Debug, PartialEq, Eq)]
#[expect(
    clippy::redundant_pub_crate,
    reason = "Private submodule shares items with parent example crate root while satisfying unreachable_pub."
)]
pub(super) struct CompactedFfnSelection {
    pub(super) plan_path: PathBuf,
    pub(super) compensation_path: Option<PathBuf>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[expect(
    clippy::redundant_pub_crate,
    reason = "Private submodule shares items with parent example crate root while satisfying unreachable_pub."
)]
pub(super) struct CompactedFfnMetadata {
    pub(super) saved_bytes: usize,
    pub(super) selective_loading_identity: String,
}

fn read_bounded_regular(path: &Path, limit: u64, label: &str) -> Result<Vec<u8>> {
    if !path.is_absolute() {
        return Err(reject(&format!("{label} requires an absolute path")));
    }
    let file = File::open(path)?;
    if !file.metadata()?.is_file() {
        return Err(reject(&format!("{label} must be a regular file")));
    }
    let mut bytes = Vec::new();
    file.take(limit + 1).read_to_end(&mut bytes)?;
    if u64::try_from(bytes.len())? > limit {
        return Err(reject(&format!("{label} exceeds its byte bound")));
    }
    Ok(bytes)
}

fn parse_omitted_groups_array(value: &Value, allow_empty: bool) -> Result<Vec<usize>> {
    let entries = value
        .as_array()
        .ok_or_else(|| reject("compacted FFN omittedGroups must be a JSON array"))?;
    if entries.is_empty() {
        if allow_empty {
            return Ok(Vec::new());
        }
        return Err(reject(
            "compacted FFN omittedGroups must contain 1..=16 group indices",
        ));
    }
    if entries.len() >= COMPACTED_FFN_GROUP_COUNT {
        return Err(reject(
            "compacted FFN omittedGroups must retain at least one group",
        ));
    }
    let mut groups = Vec::with_capacity(entries.len());
    for entry in entries {
        let raw = entry
            .as_u64()
            .ok_or_else(|| reject("compacted FFN omittedGroups entries must be integers"))?;
        let group = usize::try_from(raw)?;
        if group >= COMPACTED_FFN_GROUP_COUNT {
            return Err(reject("compacted FFN omittedGroups index out of 0..17"));
        }
        if groups.last().is_some_and(|&prev| prev >= group) {
            return Err(reject(
                "compacted FFN omittedGroups must be strictly ascending and distinct",
            ));
        }
        groups.push(group);
    }
    Ok(groups)
}

fn validate_plan_representation(root: &Value, representation: Representation) -> Result<()> {
    if representation.is_nariq() {
        return Err(reject("compacted FFN supports Bonsai 2.5 PQ2 or PTQ1 only"));
    }
    if let Some(rep_val) = root.get("weightRepresentation") {
        let rep = rep_val.as_str().ok_or_else(|| {
            reject("compacted FFN plan weightRepresentation must be a JSON string")
        })?;
        let expected_matches = match representation {
            Representation::Bonsai25Pq2 => matches!(rep, "PQ2_0" | "Bonsai-2.5-PQ2_0"),
            Representation::Bonsai25Ptq1 => {
                matches!(rep, "current-repacked-PTQ1_0" | "Bonsai-2.5-PTQ1_0")
            }
            Representation::NariQ2_5Bpw
            | Representation::NariQ3_0Bpw
            | Representation::NariQ2_0Bpw => false,
        };
        if !expected_matches {
            return Err(reject(
                "compacted FFN plan weightRepresentation mismatches selected representation",
            ));
        }
    }
    if let Some(schema_val) = root.get("schemaVersion") {
        let version = schema_val
            .as_u64()
            .ok_or_else(|| reject("compacted FFN plan schemaVersion must be an integer"))?;
        if !matches!(version, 1 | 2) {
            return Err(reject("compacted FFN plan schemaVersion must be 1 or 2"));
        }
    }
    Ok(())
}

#[expect(
    clippy::redundant_pub_crate,
    reason = "Private submodule shares items with parent example crate root while satisfying unreachable_pub."
)]
pub(super) fn parse_plan_json(
    bytes: &[u8],
    representation: Representation,
) -> Result<Vec<LayerFfnCompaction>> {
    let root: Value = serde_json::from_slice(bytes)?;
    let obj = root
        .as_object()
        .ok_or_else(|| reject("compacted FFN plan JSON must be an object"))?;
    validate_plan_representation(&root, representation)?;

    let present_keys: Vec<&str> = ["selectedFfnSites", "sites", "layers"]
        .into_iter()
        .filter(|key| obj.contains_key(*key))
        .collect();
    let (array_key, allow_uncompacted_zero_rank) = match present_keys.as_slice() {
        ["selectedFfnSites"] => ("selectedFfnSites", true),
        ["sites"] => ("sites", false),
        ["layers"] => ("layers", false),
        _ => {
            return Err(reject(
                "compacted FFN plan JSON must contain exactly one of selectedFfnSites, sites, or layers",
            ));
        }
    };

    let entries = obj
        .get(array_key)
        .and_then(Value::as_array)
        .ok_or_else(|| reject("compacted FFN plan site list must be a JSON array"))?;
    if entries.is_empty() {
        return Err(reject("compacted FFN plan site list cannot be empty"));
    }

    let mut seen_layers = BTreeSet::new();
    let mut layers = Vec::new();
    for entry in entries {
        let entry_obj = entry
            .as_object()
            .ok_or_else(|| reject("compacted FFN plan site entry must be a JSON object"))?;
        let layer_raw = entry_obj
            .get("layer")
            .and_then(Value::as_u64)
            .ok_or_else(|| reject("compacted FFN plan site entry requires integer layer"))?;
        let layer = usize::try_from(layer_raw)?;
        if !seen_layers.insert(layer) {
            return Err(reject("duplicate layer in compacted FFN plan JSON"));
        }

        let groups_val = match (
            entry_obj.get("omittedGroups"),
            entry_obj.get("omitted_groups"),
        ) {
            (Some(val), None) => val,
            (None, Some(val)) if array_key == "layers" => val,
            _ => {
                return Err(reject(
                    "compacted FFN plan site entry requires omittedGroups",
                ));
            }
        };
        let omitted_groups = parse_omitted_groups_array(groups_val, allow_uncompacted_zero_rank)?;
        if omitted_groups.is_empty() {
            let zero_rank = entry_obj
                .get("recoveryRank")
                .and_then(Value::as_u64)
                .is_some_and(|rank| rank == 0);
            if !zero_rank {
                return Err(reject(
                    "compacted FFN v2 site with empty omittedGroups requires recoveryRank 0",
                ));
            }
            continue;
        }
        layers.push(LayerFfnCompaction {
            layer,
            omitted_groups,
            compensation: None,
        });
    }

    if layers.is_empty() {
        return Err(reject(
            "compacted FFN plan must compact at least one FFN layer",
        ));
    }
    Ok(layers)
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct CompensationFactors {
    layout: String,
    a: Vec<Vec<f32>>,
    b: Vec<Vec<f32>>,
    a_sha256: String,
    b_sha256: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "Mirrors the frozen experimental-structured-ffn-compensation-v2 schema."
)]
struct CompensationArtifact {
    schema_version: u32,
    kind: String,
    enabled: bool,
    qualification: String,
    source: Value,
    student_execution: Value,
    capture_sha256: String,
    site: Value,
    omission: Value,
    model_bound_sign_sha256: String,
    sign_payload_arithmetic: String,
    sign_binding_recipe: String,
    composition: String,
    teacher_and_retained_targets_include_standard_adapter: bool,
    apply_standard_adapter_again: bool,
    formula: String,
    factor_application_arithmetic: String,
    fit_target_arithmetic: String,
    fit_input_sha256: String,
    controls: Value,
    rank: usize,
    factors: CompensationFactors,
    development_screen: Value,
    exported_factor_f64_development_screen: Value,
    source_order_f32_development_screen: Value,
    source_authenticated: bool,
    changed_prefix_drift_recovery_qualified: bool,
    runtime_implemented: bool,
    runtime_implemented_scope: String,
    behavior_qualified: bool,
}

const fn lower_hex(byte: u8) -> bool {
    byte.is_ascii_digit() || matches!(byte, b'a'..=b'f')
}

fn canonical_digest(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(lower_hex)
}

fn encode_digest(bytes: [u8; 32]) -> Result<String> {
    let mut hex_bytes = [0_u8; 64];
    hex::encode_to_slice(bytes, &mut hex_bytes).map_err(|_| reject("sha256 digest length"))?;
    let mut result = String::new();
    result.try_reserve_exact(hex_bytes.len())?;
    for byte in hex_bytes {
        result.push(char::from(byte));
    }
    Ok(result)
}

fn matrix_hash(values: &[Vec<f32>]) -> Result<String> {
    let mut hash = Hasher::new()?;
    for value in values.iter().flatten() {
        hash.update(&value.to_le_bytes())?;
    }
    encode_digest(hash.finish()?)
}

fn sign_binding(source: &Value, site: &Value, omission: &Value) -> Result<String> {
    let mut hash = Hasher::new()?;
    hash.update(b"bonsai-ffn-model-bound-signs-v1\0")?;
    hash.update(
        source["modelSha256"]
            .as_str()
            .ok_or_else(|| reject("FFN compensation missing source.modelSha256"))?
            .as_bytes(),
    )?;
    let layer = u32::try_from(
        site["layer"]
            .as_u64()
            .ok_or_else(|| reject("FFN compensation missing site.layer"))?,
    )?;
    hash.update(&layer.to_le_bytes())?;
    hash.update(
        omission["signIdentity"]["fullSignsSha256"]
            .as_str()
            .ok_or_else(|| {
                reject("FFN compensation missing omission.signIdentity.fullSignsSha256")
            })?
            .as_bytes(),
    )?;
    hash.update(&u32::try_from(SWIFT_DOWN_SIGN_OFFSET)?.to_le_bytes())?;
    hash.update(&u32::try_from(COMPACTED_FFN_ORIGINAL_INTERMEDIATE_WIDTH)?.to_le_bytes())?;
    encode_digest(hash.finish()?)
}

fn fixed_screen(screen: &Value) -> bool {
    screen["kind"] == "algebraic-development-screen-only"
        && screen["passed"] == true
        && screen["maximumDevelopmentRelativeSquaredError"] == 0.1
        && screen["maximumDevelopmentMinusFitRelativeSquaredError"] == 0.05
        && screen["requireNoWorseThanUncompensatedDevelopment"] == true
        && screen["rejectionReasons"]
            .as_array()
            .is_some_and(Vec::is_empty)
        && screen["thresholdsAreDesignChoices"] == true
        && screen["answerQualityQualified"] == false
        && screen["changedPrefixDriftRecoveryQualified"] == false
}

#[expect(
    clippy::redundant_pub_crate,
    reason = "Private submodule shares items with parent example crate root while satisfying unreachable_pub."
)]
pub(super) fn parse_compensation_json(
    bytes: &[u8],
    representation: Representation,
) -> Result<(usize, Vec<usize>, FfnCompensation)> {
    let artifact: CompensationArtifact = serde_json::from_slice(bytes)?;
    if artifact.schema_version != 2
        || artifact.kind != "experimental-structured-ffn-compensation-v2"
        || artifact.enabled
        || artifact.qualification != "unqualified-research-only"
        || artifact.source["modelSha256"].as_str() != Some(representation.model_sha256())
        || artifact.site["inputBasis"] != "original-ffn-normalized-input"
        || artifact.site["targetBasis"] != "teacher-minus-retained-ffn-branch"
        || artifact.site["inputWidth"] != u64::try_from(SWIFT_HIDDEN_WIDTH)?
        || artifact.site["outputWidth"] != u64::try_from(SWIFT_HIDDEN_WIDTH)?
        || artifact.omission["groupWidth"] != u64::try_from(COMPACTED_FFN_GROUP_WIDTH)?
        || artifact.omission["originalHiddenWidth"]
            != u64::try_from(COMPACTED_FFN_ORIGINAL_INTERMEDIATE_WIDTH)?
        || artifact.omission["transform"] != "independent-contiguous-1024-signed-hadamard-v1"
        || artifact.omission["signIdentity"]["downSignOffset"] != SWIFT_DOWN_SIGN_OFFSET
        || artifact.omission["signIdentity"]["downSignCount"]
            != u64::try_from(COMPACTED_FFN_ORIGINAL_INTERMEDIATE_WIDTH)?
        || !artifact.omission["signIdentity"]["fullSignsSha256"]
            .as_str()
            .is_some_and(canonical_digest)
        || artifact.student_execution["executionProfile"] != GROUP_OMISSION_PROFILE
        || artifact.student_execution["graphIdentity"]
            .as_str()
            .is_none_or(str::is_empty)
        || !artifact.student_execution["prefixPolicySha256"]
            .as_str()
            .is_some_and(canonical_digest)
        || artifact.model_bound_sign_sha256
            != sign_binding(&artifact.source, &artifact.site, &artifact.omission)?
        || artifact.sign_payload_arithmetic != SIGN_PAYLOAD_ARITHMETIC
        || artifact.sign_binding_recipe != SIGN_BINDING_RECIPE
        || artifact.composition != COMPOSITION_KIND
        || !artifact.teacher_and_retained_targets_include_standard_adapter
        || artifact.apply_standard_adapter_again
        || artifact.formula != COMPENSATION_FORMULA
        || artifact.factor_application_arithmetic != FACTOR_APPLICATION_ARITHMETIC
        || artifact.fit_target_arithmetic != FIT_TARGET_ARITHMETIC
        || !canonical_digest(&artifact.capture_sha256)
        || !canonical_digest(&artifact.fit_input_sha256)
        || artifact.source_authenticated
        || artifact.changed_prefix_drift_recovery_qualified
        || artifact.runtime_implemented
        || artifact.runtime_implemented_scope != "released-serving-and-selective-loading"
        || artifact.behavior_qualified
        || !fixed_screen(&artifact.development_screen)
        || artifact.development_screen["requireExportedFactorF64Screen"] != true
        || artifact.development_screen["requireSourceOrderF32Screen"] != true
        || artifact.development_screen["factorApplicationArithmetic"]
            != FACTOR_APPLICATION_ARITHMETIC
        || !fixed_screen(&artifact.exported_factor_f64_development_screen)
        || !fixed_screen(&artifact.source_order_f32_development_screen)
        || !(1..=16).contains(&artifact.rank)
        || artifact.factors.layout != "rank-major-f32-le"
        || artifact.factors.a.len() != artifact.rank
        || artifact.factors.b.len() != artifact.rank
        || artifact.controls["rank"]
            .as_u64()
            .is_none_or(|rank| rank < u64::try_from(artifact.rank).unwrap_or(u64::MAX) || rank > 16)
    {
        return Err(reject(
            "FFN compensation artifact failed schema, sign, model, or development-screen validation",
        ));
    }

    let layer_raw = artifact.site["layer"]
        .as_u64()
        .ok_or_else(|| reject("FFN compensation missing integer site.layer"))?;
    let layer = usize::try_from(layer_raw)?;
    let omitted_groups = parse_omitted_groups_array(&artifact.omission["omittedGroups"], false)?;

    if artifact
        .factors
        .a
        .iter()
        .chain(&artifact.factors.b)
        .any(|row| row.len() != SWIFT_HIDDEN_WIDTH)
        || artifact.factors.a_sha256 != matrix_hash(&artifact.factors.a)?
        || artifact.factors.b_sha256 != matrix_hash(&artifact.factors.b)?
    {
        return Err(reject(
            "FFN compensation factors differ from their rank-major F32 identities",
        ));
    }

    let compensation = FfnCompensation::new(artifact.factors.a, artifact.factors.b)?;
    Ok((layer, omitted_groups, compensation))
}

#[expect(
    clippy::redundant_pub_crate,
    reason = "Private submodule shares items with parent example crate root while satisfying unreachable_pub."
)]
pub(super) fn build_compacted_ffn_plan(
    selection: &CompactedFfnSelection,
    representation: Representation,
) -> Result<CompactedFfnPlan> {
    let plan_bytes =
        read_bounded_regular(&selection.plan_path, MAX_PLAN_BYTES, "compacted FFN plan")?;
    let mut layers = parse_plan_json(&plan_bytes, representation)?;

    if let Some(comp_path) = &selection.compensation_path {
        let comp_bytes =
            read_bounded_regular(comp_path, MAX_COMPENSATION_BYTES, "FFN compensation")?;
        let (comp_layer, comp_omitted, compensation) =
            parse_compensation_json(&comp_bytes, representation)?;
        let target_layer = layers
            .iter_mut()
            .find(|entry| entry.layer == comp_layer)
            .ok_or_else(|| {
                reject("FFN compensation site.layer is absent from compacted FFN plan")
            })?;
        if target_layer.omitted_groups != comp_omitted {
            return Err(reject(
                "FFN compensation omission.omittedGroups disagrees with compacted FFN plan",
            ));
        }
        target_layer.compensation = Some(compensation);
    }

    CompactedFfnPlan::new(layers)
}

#[cfg(test)]
mod tests {
    use super::{
        COMPENSATION_FORMULA, COMPOSITION_KIND, FACTOR_APPLICATION_ARITHMETIC,
        FIT_TARGET_ARITHMETIC, GROUP_OMISSION_PROFILE, SIGN_BINDING_RECIPE,
        SIGN_PAYLOAD_ARITHMETIC, SWIFT_HIDDEN_WIDTH, matrix_hash, parse_compensation_json,
        parse_plan_json, sign_binding,
    };
    use bonsai_prism_runtime::Result;
    use bonsai_prism_runtime::model::swift::Representation;
    use serde_json::{Value, json};

    fn compensation_fixture(model_sha256: &str, layer: usize, omitted: &[usize]) -> Result<Value> {
        let mut a = vec![0.0_f32; SWIFT_HIDDEN_WIDTH];
        a[0] = 1.0;
        let a = vec![a];
        let b = vec![vec![0.001_f32; SWIFT_HIDDEN_WIDTH]];
        let source = json!({
            "modelSha256": model_sha256,
            "runtimeSha256": "2".repeat(64),
            "runtimeSourceCommit": "3".repeat(40),
            "adapterSha256": Value::Null,
            "adapterScaleBits": "00000000",
            "weightRepresentation": "Bonsai-2.5-PQ2_0",
            "executionProfile": "experimental-ffn-cpu-scalar-unfused-v1",
            "graphIdentity": "teacher",
        });
        let site = json!({
            "layer": layer,
            "inputBasis": "original-ffn-normalized-input",
            "targetBasis": "teacher-minus-retained-ffn-branch",
            "inputWidth": SWIFT_HIDDEN_WIDTH,
            "outputWidth": SWIFT_HIDDEN_WIDTH,
        });
        let omission = json!({
            "groupWidth": 1024,
            "originalHiddenWidth": 17408,
            "omittedGroups": omitted,
            "transform": "independent-contiguous-1024-signed-hadamard-v1",
            "retainedAdapterPolicy": "zero-omitted-original-hidden-before-standard-adapter",
            "signIdentity": {
                "fullSignsSha256": "4".repeat(64),
                "downSignOffset": 11264,
                "downSignCount": 17408,
            },
        });
        let screen = json!({
            "kind": "algebraic-development-screen-only",
            "passed": true,
            "maximumDevelopmentRelativeSquaredError": 0.1,
            "maximumDevelopmentMinusFitRelativeSquaredError": 0.05,
            "requireNoWorseThanUncompensatedDevelopment": true,
            "rejectionReasons": [],
            "thresholdsAreDesignChoices": true,
            "answerQualityQualified": false,
            "changedPrefixDriftRecoveryQualified": false,
        });
        let mut dev_screen = screen.clone();
        dev_screen["requireExportedFactorF64Screen"] = json!(true);
        dev_screen["requireSourceOrderF32Screen"] = json!(true);
        dev_screen["factorApplicationArithmetic"] = json!(FACTOR_APPLICATION_ARITHMETIC);
        Ok(json!({
            "schemaVersion": 2,
            "kind": "experimental-structured-ffn-compensation-v2",
            "enabled": false,
            "qualification": "unqualified-research-only",
            "source": source,
            "studentExecution": {
                "executionProfile": GROUP_OMISSION_PROFILE,
                "graphIdentity": "omitted",
                "prefixPolicySha256": "5".repeat(64),
            },
            "captureSha256": "6".repeat(64),
            "site": site,
            "omission": omission,
            "modelBoundSignSha256": sign_binding(&source, &site, &omission)?,
            "signPayloadArithmetic": SIGN_PAYLOAD_ARITHMETIC,
            "signBindingRecipe": SIGN_BINDING_RECIPE,
            "composition": COMPOSITION_KIND,
            "teacherAndRetainedTargetsIncludeStandardAdapter": true,
            "applyStandardAdapterAgain": false,
            "formula": COMPENSATION_FORMULA,
            "factorApplicationArithmetic": FACTOR_APPLICATION_ARITHMETIC,
            "fitTargetArithmetic": FIT_TARGET_ARITHMETIC,
            "fitInputSha256": "7".repeat(64),
            "controls": {"rank": 1, "ridge": 0.001, "timeBudgetMilliseconds": 5000},
            "rank": 1,
            "factors": {
                "layout": "rank-major-f32-le",
                "aSha256": matrix_hash(&a)?,
                "bSha256": matrix_hash(&b)?,
                "a": a,
                "b": b,
            },
            "developmentScreen": dev_screen,
            "exportedFactorF64DevelopmentScreen": screen,
            "sourceOrderF32DevelopmentScreen": screen,
            "sourceAuthenticated": false,
            "changedPrefixDriftRecoveryQualified": false,
            "runtimeImplemented": false,
            "runtimeImplementedScope": "released-serving-and-selective-loading",
            "behaviorQualified": false,
        }))
    }

    #[test]
    fn parses_runner_ffn_plan_v1_and_v2_formats_and_rejects_malformed() -> Result<()> {
        let v1_bytes = serde_json::to_vec(&json!({
            "schemaVersion": 1,
            "kind": "experimental-structured-ffn-payload-plan-v1",
            "weightRepresentation": "PQ2_0",
            "sites": [
                {"layer": 3, "omittedGroups": [0, 16], "recoveryRank": 4},
                {"layer": 0, "omittedGroups": [1, 5], "recoveryRank": 2}
            ]
        }))?;
        let parsed_v1 = parse_plan_json(&v1_bytes, Representation::Bonsai25Pq2)?;
        assert_eq!(parsed_v1.len(), 2);
        assert_eq!(parsed_v1[0].layer, 3);
        assert_eq!(parsed_v1[0].omitted_groups, vec![0, 16]);

        let v2_bytes = serde_json::to_vec(&json!({
            "schemaVersion": 2,
            "weightRepresentation": "current-repacked-PTQ1_0",
            "selectedFfnSites": [
                {"layer": 0, "target": "blk.0.ffn", "omittedGroups": [], "recoveryRank": 0},
                {"layer": 2, "target": "blk.2.ffn", "omittedGroups": [2, 14], "recoveryRank": 4}
            ]
        }))?;
        let parsed_v2 = parse_plan_json(&v2_bytes, Representation::Bonsai25Ptq1)?;
        assert_eq!(parsed_v2.len(), 1);
        assert_eq!(parsed_v2[0].layer, 2);
        assert_eq!(parsed_v2[0].omitted_groups, vec![2, 14]);

        // Mismatched representation fails closed.
        assert!(parse_plan_json(&v1_bytes, Representation::Bonsai25Ptq1).is_err());
        assert!(parse_plan_json(&v1_bytes, Representation::NariQ2_5Bpw).is_err());

        // Malformed plans: duplicate layers, unsorted groups, out-of-range group, all groups omitted, empty v1.
        for bad in [
            json!({"sites": []}),
            json!({"sites": [{"layer": 0, "omittedGroups": []}]}),
            json!({"sites": [{"layer": 0, "omittedGroups": [5, 2]}]}),
            json!({"sites": [{"layer": 0, "omittedGroups": [2, 2]}]}),
            json!({"sites": [{"layer": 0, "omittedGroups": [17]}]}),
            json!({"sites": [{"layer": 0, "omittedGroups": (0..17).collect::<Vec<_>>()}]}),
            json!({"sites": [{"layer": 1, "omittedGroups": [0]}, {"layer": 1, "omittedGroups": [1]}]}),
            json!({"selectedFfnSites": [{"layer": 0, "omittedGroups": [], "recoveryRank": 1}]}),
            json!({"selectedFfnSites": [{"layer": 0, "omittedGroups": [], "recoveryRank": 0}]}),
            json!({"sites": [{"layer": 0, "omittedGroups": [0]}], "layers": [{"layer": 0, "omittedGroups": [0]}]}),
        ] {
            let bytes = serde_json::to_vec(&bad)?;
            assert!(
                parse_plan_json(&bytes, Representation::Bonsai25Pq2).is_err(),
                "expected rejection for {bad}"
            );
        }
        Ok(())
    }

    #[test]
    fn parses_compensation_v2_and_rejects_model_or_screen_tampering() -> Result<()> {
        let artifact =
            compensation_fixture(Representation::Bonsai25Pq2.model_sha256(), 4, &[0, 16])?;
        let bytes = serde_json::to_vec(&artifact)?;
        let (layer, omitted, comp) = parse_compensation_json(&bytes, Representation::Bonsai25Pq2)?;
        assert_eq!(layer, 4);
        assert_eq!(omitted, vec![0, 16]);
        assert_eq!(comp.identity().len(), 64);

        // Wrong model representation fails closed.
        assert!(parse_compensation_json(&bytes, Representation::Bonsai25Ptq1).is_err());

        // Tampered screen or factor digest fails closed.
        let mut bad_screen = artifact.clone();
        bad_screen["developmentScreen"]["passed"] = json!(false);
        assert!(
            parse_compensation_json(
                &serde_json::to_vec(&bad_screen)?,
                Representation::Bonsai25Pq2,
            )
            .is_err()
        );

        let mut bad_hash = artifact;
        bad_hash["factors"]["aSha256"] = json!("0".repeat(64));
        assert!(
            parse_compensation_json(&serde_json::to_vec(&bad_hash)?, Representation::Bonsai25Pq2)
                .is_err()
        );
        Ok(())
    }
}
