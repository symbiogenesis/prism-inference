//! Parsing, validation, and loading support for W8.2 selective compacted FFN plans and recovery factors.

use std::path::PathBuf;

use bonsai_prism_runtime::Result;
use bonsai_prism_runtime::graph::weight_patch::{
    CompactedFfnPlan, load_compacted_ffn_plan_from_paths,
};
use bonsai_prism_runtime::model::swift::Representation;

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

#[expect(
    clippy::redundant_pub_crate,
    reason = "Private submodule shares items with parent example crate root while satisfying unreachable_pub."
)]
pub(super) fn build_compacted_ffn_plan(
    selection: &CompactedFfnSelection,
    representation: Representation,
) -> Result<CompactedFfnPlan> {
    load_compacted_ffn_plan_from_paths(
        &selection.plan_path,
        selection.compensation_path.as_deref(),
        representation,
    )
}

#[cfg(test)]
mod tests {
    use super::super::reject;
    use bonsai_native_hash::Hasher;
    use bonsai_prism_runtime::Result;
    use bonsai_prism_runtime::graph::weight_patch::{
        COMPACTED_FFN_ORIGINAL_INTERMEDIATE_WIDTH, FACTOR_APPLICATION_ARITHMETIC,
        GROUP_OMISSION_PROFILE, parse_compacted_ffn_plan_json as parse_plan_json,
        parse_ffn_compensation_json as parse_compensation_json,
    };
    use bonsai_prism_runtime::model::swift::Representation;
    use serde_json::{Value, json};

    const SWIFT_HIDDEN_WIDTH: usize = 5_120;
    const SWIFT_DOWN_SIGN_OFFSET: u64 = 11_264;
    const SIGN_PAYLOAD_ARITHMETIC: &str =
        "complete metadata sign_values array in original order, I32-le +/-1";
    const SIGN_BINDING_RECIPE: &str = concat!(
        "SHA256(domain bonsai-ffn-model-bound-signs-v1 NUL || ",
        "modelSha256 ASCII || layer U32-le || fullSignsSha256 ASCII || ",
        "downSignOffset U32-le || downSignCount U32-le)"
    );
    const COMPOSITION_KIND: &str =
        "retained-ffn-branch-plus-normalized-input-low-rank-compensation";
    const COMPENSATION_FORMULA: &str =
        "retained_branch + sum_k b[k] * dot(a[k], normalized_original_basis_student_input)";
    const FIT_TARGET_ARITHMETIC: &str = "F64(teacherTarget F32) - F64(retainedBranch F32)";

    fn encode_digest(bytes: [u8; 32]) -> Result<String> {
        let mut hex_bytes = [0_u8; 64];
        const_hex::encode_to_slice(bytes, &mut hex_bytes)
            .map_err(|_| reject("sha256 digest length"))?;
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
    fn loads_multi_site_recovery_and_rejects_mismatched_inventory() -> Result<()> {
        use bonsai_prism_runtime::graph::weight_patch::load_compacted_ffn_plan_from_paths;
        fn bytes_hash(bytes: &[u8]) -> Result<String> {
            let mut hash = Hasher::new()?;
            hash.update(bytes)?;
            encode_digest(hash.finish()?)
        }
        let rep = Representation::Bonsai25Pq2;
        let member = |layer: usize| -> Result<Value> {
            let artifact = compensation_fixture(rep.model_sha256(), layer, &[1, 2])?;
            Ok(json!({
                "artifactSha256":bytes_hash(&serde_json::to_vec(&artifact)?)?,
                "replayReceiptSha256":format!("{layer:064x}"),
                "artifact":artifact,
            }))
        };
        let directory = std::env::temp_dir().join(format!(
            "Prism-Ffn-Set-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos()
        ));
        std::fs::create_dir(&directory)?;
        let plan_path = directory.join("plan.json");
        let recovery_path = directory.join("recovery.json");
        let mut plan = json!({"schemaVersion":1,"weightRepresentation":"PQ2_0","sites":[
            {"layer":1,"omittedGroups":[1,2],"recoveryRank":1},
            {"layer":2,"omittedGroups":[2],"recoveryRank":0},
            {"layer":5,"omittedGroups":[1,2],"recoveryRank":1}
        ]});
        let plan_bytes = serde_json::to_vec(&plan)?;
        std::fs::write(&plan_path, &plan_bytes)?;
        let mut set = json!({"schemaVersion":3,"kind":"experimental-structured-ffn-recovery-set-v1",
            "compactedPlanSha256":bytes_hash(&plan_bytes)?,"sites":[member(1)?,member(5)?]});
        let load = |value: &Value| {
            std::fs::write(&recovery_path, serde_json::to_vec(value)?)?;
            load_compacted_ffn_plan_from_paths(&plan_path, Some(&recovery_path), rep)
        };
        let loaded = load(&set)?;
        assert_eq!(loaded.layers().len(), 3);
        assert!(loaded.layers()[0].compensation.is_some());
        assert!(loaded.layers()[1].compensation.is_none());
        assert!(loaded.layers()[2].compensation.is_some());
        for wrong in [
            json!([member(1)?]),
            json!([member(1)?, member(1)?]),
            json!([member(5)?, member(1)?]),
            json!([member(1)?, member(5)?, member(6)?]),
        ] {
            let mut changed = set.clone();
            changed["sites"] = wrong;
            assert!(load(&changed).is_err());
        }
        let mut changed = set.clone();
        changed["sites"][1]["artifact"]["source"]["adapterScaleBits"] = json!("3f800000");
        assert!(load(&changed).is_err());
        changed["sites"][1]["artifactSha256"] = json!(bytes_hash(&serde_json::to_vec(
            &changed["sites"][1]["artifact"]
        )?)?);
        assert!(load(&changed).is_err());
        plan["sites"][0]["recoveryRank"] = json!(2);
        let plan_bytes = serde_json::to_vec(&plan)?;
        std::fs::write(&plan_path, &plan_bytes)?;
        assert!(load(&set).is_err());
        set["compactedPlanSha256"] = json!(bytes_hash(&plan_bytes)?);
        assert!(load(&set).is_err());
        std::fs::remove_file(&plan_path)?;
        std::fs::remove_file(&recovery_path)?;
        std::fs::remove_dir(&directory)?;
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
