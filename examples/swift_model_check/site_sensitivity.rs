//! Leave-one-out per-site KL-gap and Softmax-Fisher sensitivity for `DaisyRose` rank reallocation.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use bonsai_native_hash::Hasher;
use bonsai_prism_runtime::graph::{KvCachePolicy, Qwen35};
use bonsai_prism_runtime::kernels::{MatvecBackend, RowParallelism};
use bonsai_prism_runtime::model::Model;
use bonsai_prism_runtime::model::lora::{MultiRankAdapter, MultiRankPolicy, ResidualProjection};
use bonsai_prism_runtime::model::swift::{self, Representation};
use bonsai_prism_runtime::{Decoder, Result};
use serde::Serialize;
use serde_json::json;

use super::compacted_ffn::{CompactedFfnSelection, build_compacted_ffn_plan};
use super::{
    MultiRankAdapterSelection, ResidualDirectionSelection, attach_compacted_ffn_json_fields,
    attach_multi_rank_json_fields, emit, emit_multi_rank_loaded, hash_adapter_file,
    model_budget_for, parse_backend_label, reject, valid_tokens, validate_expanded_abs_path,
};

const MAX_SENSITIVITY_TOKENS: usize = 64;

#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
#[expect(
    clippy::redundant_pub_crate,
    reason = "Private submodule shares items with parent example crate root while satisfying unreachable_pub."
)]
pub(super) struct SiteSensitivityEntry {
    pub(super) target: String,
    pub(super) reasoning_kl_gap: f64,
    pub(super) softmax_fisher_weight: f64,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ReallocateRanksOutput<'a> {
    expected_input_sha256: &'a str,
    diagnostic_prompt_sha256s: &'a [String],
    site_sensitivities: &'a [SiteSensitivityEntry],
}

fn count_as_f64(count: usize) -> Result<f64> {
    Ok(f64::from(u32::try_from(count)?))
}

#[expect(
    clippy::redundant_pub_crate,
    reason = "Private submodule shares items with parent example crate root while satisfying unreachable_pub."
)]
pub(super) fn log_softmax_f64(logits: &[f64]) -> Result<Vec<f64>> {
    if logits.is_empty() {
        return Err(reject("log_softmax requires at least one logit"));
    }
    let mut max_logit = f64::NEG_INFINITY;
    for &value in logits {
        if !value.is_finite() {
            return Err(reject("logit must be finite"));
        }
        if value > max_logit {
            max_logit = value;
        }
    }
    let sum_exp: f64 = logits.iter().map(|&value| (value - max_logit).exp()).sum();
    if !sum_exp.is_finite() || sum_exp <= 0.0 {
        return Err(reject("log_softmax normalizer must be positive and finite"));
    }
    let shifted_log_z = sum_exp.ln();
    Ok(logits
        .iter()
        .map(|&value| (value - max_logit) - shifted_log_z)
        .collect())
}

#[expect(
    clippy::redundant_pub_crate,
    reason = "Private submodule shares items with parent example crate root while satisfying unreachable_pub."
)]
pub(super) fn softmax_fisher_from_log_p(log_p: &[f64]) -> Result<f64> {
    if log_p.is_empty() {
        return Err(reject(
            "softmax Fisher requires non-empty log-probabilities",
        ));
    }
    let mut argmax = 0_usize;
    let mut best_lp = f64::NEG_INFINITY;
    for (idx, &lp) in log_p.iter().enumerate() {
        if !lp.is_finite() {
            return Err(reject("log-probability must be finite"));
        }
        if lp > best_lp {
            best_lp = lp;
            argmax = idx;
        }
    }
    let probs: Vec<f64> = log_p.iter().copied().map(f64::exp).collect();
    let rest_sum: f64 = probs
        .iter()
        .enumerate()
        .filter(|&(idx, _)| idx != argmax)
        .map(|(_, &p)| p)
        .sum();
    let fisher: f64 = probs[argmax].mul_add(
        rest_sum,
        probs
            .iter()
            .enumerate()
            .filter(|&(idx, _)| idx != argmax)
            .map(|(_, &p)| p * (1.0 - p))
            .sum::<f64>(),
    );
    if !fisher.is_finite() {
        return Err(reject("softmax Fisher weight overflowed finite bounds"));
    }
    Ok(fisher.clamp(0.0, 1.0))
}

#[expect(
    clippy::redundant_pub_crate,
    reason = "Private submodule shares items with parent example crate root while satisfying unreachable_pub."
)]
pub(super) fn kl_divergence_from_log_p_and_logits(
    teacher_log_p: &[f64],
    student_logits: &[f64],
) -> Result<f64> {
    if teacher_log_p.is_empty() || teacher_log_p.len() != student_logits.len() {
        return Err(reject("KL logit vocabulary length mismatch"));
    }
    let log_q = log_softmax_f64(student_logits)?;
    let mut kl = 0.0_f64;
    for (&lp, &lq) in teacher_log_p.iter().zip(&log_q) {
        let p = lp.exp();
        if p > 0.0 {
            kl = p.mul_add(lp - lq, kl);
        }
    }
    if !kl.is_finite() {
        return Err(reject("KL divergence overflowed finite bounds"));
    }
    Ok(kl.max(0.0))
}

#[expect(
    clippy::redundant_pub_crate,
    reason = "Private submodule shares items with parent example crate root while satisfying unreachable_pub."
)]
pub(super) fn weighted_mean_kl_divergence(kl_values: &[f64], weights: &[f64]) -> Result<f64> {
    if kl_values.is_empty() || kl_values.len() != weights.len() {
        return Err(reject(
            "weighted mean KL requires matching non-empty vectors",
        ));
    }
    let mut weight_sum = 0.0_f64;
    let mut weighted_sum = 0.0_f64;
    let mut raw_sum = 0.0_f64;
    for (&kl, &w) in kl_values.iter().zip(weights) {
        if !kl.is_finite() || kl < 0.0 {
            return Err(reject("KL value must be finite and non-negative"));
        }
        if !w.is_finite() || w < 0.0 {
            return Err(reject(
                "Softmax-Fisher weight must be finite and non-negative",
            ));
        }
        weight_sum += w;
        weighted_sum = w.mul_add(kl, weighted_sum);
        raw_sum += kl;
    }
    if !weight_sum.is_finite() || !weighted_sum.is_finite() || !raw_sum.is_finite() {
        return Err(reject("weighted KL aggregation overflowed finite bounds"));
    }
    if weight_sum == 0.0 {
        return Ok(raw_sum / count_as_f64(kl_values.len())?);
    }
    Ok(weighted_sum / weight_sum)
}

#[cfg(test)]
fn compute_site_sensitivity_entry(
    target: &str,
    baseline_logits: &[Vec<f64>],
    ablated_logits: &[Vec<f64>],
) -> Result<SiteSensitivityEntry> {
    if baseline_logits.is_empty() || baseline_logits.len() != ablated_logits.len() {
        return Err(reject(
            "site sensitivity requires matching non-empty token logit rows",
        ));
    }
    let mut log_ps = Vec::with_capacity(baseline_logits.len());
    let mut weights = Vec::with_capacity(baseline_logits.len());
    for row in baseline_logits {
        let lp = log_softmax_f64(row)?;
        weights.push(softmax_fisher_from_log_p(&lp)?);
        log_ps.push(lp);
    }
    let mut kls = Vec::with_capacity(baseline_logits.len());
    for (lp, abl) in log_ps.iter().zip(ablated_logits) {
        kls.push(kl_divergence_from_log_p_and_logits(lp, abl)?);
    }
    let reasoning_kl_gap = weighted_mean_kl_divergence(&kls, &weights)?;
    let softmax_fisher_weight = weights.iter().sum::<f64>() / count_as_f64(weights.len())?;
    Ok(SiteSensitivityEntry {
        target: target.to_owned(),
        reasoning_kl_gap,
        softmax_fisher_weight,
    })
}

fn prompt_tokens_sha256(tokens: &[u32]) -> Result<String> {
    let mut hasher = Hasher::new()?;
    hasher.update(b"prism-site-sensitivity-tokens-v1\0")?;
    hasher.update(&u64::try_from(tokens.len())?.to_le_bytes())?;
    for &token in tokens {
        hasher.update(&token.to_le_bytes())?;
    }
    Ok(hex::encode(hasher.finish()?))
}

fn write_create_new_atomic(output_path: &Path, bytes: &[u8]) -> Result<()> {
    if output_path.exists() {
        return Err(reject("site-sensitivity output path already exists"));
    }
    let parent = output_path
        .parent()
        .filter(|dir| dir.is_dir())
        .ok_or_else(|| reject("site-sensitivity output parent directory must exist"))?;
    let file_name = output_path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| reject("site-sensitivity output path must end with a UTF-8 file name"))?;
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let tmp_path = parent.join(format!(".{file_name}.tmp.{}.{nonce}", std::process::id()));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp_path)?;
    let result = (|| -> Result<()> {
        file.write_all(bytes)?;
        file.sync_all()?;
        drop(file);
        fs::hard_link(&tmp_path, output_path)?;
        Ok(())
    })();
    let _ = fs::remove_file(&tmp_path);
    result
}

fn clone_model(model: &Model) -> Model {
    Model {
        metadata: model.metadata.clone(),
        tensors: model.tensors.clone(),
        identity: model.identity.clone(),
    }
}

fn load_residual_if_selected(
    selection: Option<&ResidualDirectionSelection>,
    representation: Representation,
    embedding_dim: usize,
    layer_count: usize,
) -> Result<Option<(ResidualProjection, ResidualDirectionSelection)>> {
    let Some(sel) = selection else {
        return Ok(None);
    };
    let _ = representation;
    let (bytes, sha256) = hash_adapter_file(&sel.path)?;
    let loaded = ResidualProjection::from_file_verified_auto(
        &sel.path,
        bytes,
        &sha256,
        embedding_dim,
        layer_count,
    )?;
    Ok(Some((
        loaded,
        ResidualDirectionSelection {
            path: sel.path.clone(),
            config: sel.config,
        },
    )))
}

#[expect(
    clippy::too_many_arguments,
    reason = "Graph builder for leave-one-out sensitivity passes keeps all verified runtime inputs explicit."
)]
fn build_graph_for_pass(
    model_path: &Path,
    cached_base_model: Option<&Model>,
    backend: MatvecBackend,
    representation: Representation,
    adapter: Option<(MultiRankAdapter, f32)>,
    residual: Option<(&ResidualProjection, super::ResidualProjectionConfig)>,
    compacted_ffn: Option<&CompactedFfnSelection>,
    parallelism: RowParallelism,
) -> Result<Qwen35> {
    let mut graph = if let Some(comp_sel) = compacted_ffn {
        let plan = build_compacted_ffn_plan(comp_sel, representation)?;
        let compacted = Model::load_verified_compacted_ffn(
            model_path,
            representation.model_bytes(),
            representation.model_sha256(),
            model_budget_for(representation),
            plan,
        )?;
        Qwen35::from_compacted_ffn(
            compacted,
            swift::CONTEXT_TOKENS,
            1024 * 1024 * 1024,
            backend,
            adapter,
            KvCachePolicy::F16,
        )?
    } else {
        let base = if let Some(model) = cached_base_model {
            clone_model(model)
        } else {
            let (model, _) = swift::load_representation(
                model_path,
                model_budget_for(representation),
                representation,
            )?;
            model
        };
        Qwen35::with_adapters_and_kv(
            base,
            swift::CONTEXT_TOKENS,
            1024 * 1024 * 1024,
            backend,
            adapter,
            KvCachePolicy::F16,
        )?
    };
    if let Some((proj, cfg)) = residual {
        graph = graph.with_residual_projection(proj.clone(), cfg)?;
    }
    graph.set_row_parallelism(parallelism);
    Ok(graph)
}

fn evaluate_tokens_log_p_and_fisher(
    graph: &mut Qwen35,
    tokens: &[u32],
) -> Result<(Vec<Vec<f64>>, Vec<f64>)> {
    let mut logits_f32 = Vec::new();
    let mut logits_f64 = Vec::new();
    let mut log_ps = Vec::with_capacity(tokens.len());
    let mut weights = Vec::with_capacity(tokens.len());
    for &token in tokens {
        graph.evaluate_into(token, &mut logits_f32)?;
        logits_f64.clear();
        logits_f64.reserve(logits_f32.len());
        logits_f64.extend(logits_f32.iter().copied().map(f64::from));
        let lp = log_softmax_f64(&logits_f64)?;
        weights.push(softmax_fisher_from_log_p(&lp)?);
        log_ps.push(lp);
    }
    Ok((log_ps, weights))
}

fn evaluate_tokens_kl(
    graph: &mut Qwen35,
    tokens: &[u32],
    baseline_log_ps: &[Vec<f64>],
) -> Result<Vec<f64>> {
    let mut logits_f32 = Vec::new();
    let mut logits_f64 = Vec::new();
    let mut kls = Vec::with_capacity(tokens.len());
    for (idx, &token) in tokens.iter().enumerate() {
        graph.evaluate_into(token, &mut logits_f32)?;
        logits_f64.clear();
        logits_f64.reserve(logits_f32.len());
        logits_f64.extend(logits_f32.iter().copied().map(f64::from));
        kls.push(kl_divergence_from_log_p_and_logits(
            &baseline_log_ps[idx],
            &logits_f64,
        )?);
    }
    Ok(kls)
}

#[expect(
    clippy::too_many_lines,
    reason = "Keep intake, baseline run, leave-one-out loop, and receipt publication auditable together."
)]
#[expect(
    clippy::redundant_pub_crate,
    reason = "Private submodule shares items with parent example crate root while satisfying unreachable_pub."
)]
pub(super) fn run(
    path: &Path,
    arguments: &[String],
    representation: Representation,
    multi_rank_adapter: Option<&MultiRankAdapterSelection>,
    residual_direction: Option<&ResidualDirectionSelection>,
    compacted_ffn: Option<&CompactedFfnSelection>,
    row_workers: usize,
) -> Result<()> {
    let parallelism = RowParallelism::new(row_workers)?;
    let mr_sel = multi_rank_adapter
        .ok_or_else(|| reject("site-sensitivity requires --multi-rank-adapter"))?;
    let (backend, output_path, tokens_arg): (MatvecBackend, Option<PathBuf>, &str) = match arguments
    {
        [backend_arg, tokens_arg] => (parse_backend_label(backend_arg)?, None, tokens_arg),
        [backend_arg, out_arg, tokens_arg] => (
            parse_backend_label(backend_arg)?,
            Some(validate_expanded_abs_path(
                out_arg,
                "site-sensitivity output path",
            )?),
            tokens_arg,
        ),
        _ => {
            return Err(reject(
                "site-sensitivity requires backend, optional output path, and 1..64 token IDs",
            ));
        }
    };
    if let Some(ref out_path) = output_path
        && out_path.exists()
    {
        return Err(reject("site-sensitivity output path already exists"));
    }
    let tokens = tokens_arg
        .split(',')
        .map(str::parse::<u32>)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    if !valid_tokens(&tokens) || tokens.len() > MAX_SENSITIVITY_TOKENS {
        return Err(reject("site-sensitivity requires 1..64 valid token IDs"));
    }

    let (adapter_bytes, adapter_sha256) = hash_adapter_file(&mr_sel.path)?;
    let (cached_base_model, mut baseline_adapter, compacted_meta) =
        if let Some(comp_sel) = compacted_ffn {
            let plan = build_compacted_ffn_plan(comp_sel, representation)?;
            let compacted = Model::load_verified_compacted_ffn(
                path,
                representation.model_bytes(),
                representation.model_sha256(),
                model_budget_for(representation),
                plan,
            )?;
            let selective_loading_identity = compacted.loading_identity().to_owned();
            let saved_bytes = compacted.omitted_payload_bytes();
            let loaded = MultiRankAdapter::load_verified_for_compacted_ffn(
                &compacted,
                &mr_sel.path,
                adapter_bytes,
                &adapter_sha256,
                512 * 1024 * 1024,
                MultiRankPolicy::NpuFriendly,
                mr_sel.execution_mode,
            )?;
            (
                None,
                loaded,
                Some(super::CompactedFfnMetadata {
                    saved_bytes,
                    selective_loading_identity,
                }),
            )
        } else {
            let (model, receipt) =
                swift::load_representation(path, model_budget_for(representation), representation)?;
            super::report("weights-loaded", receipt, representation)?;
            let loaded = MultiRankAdapter::load_verified_with_mode(
                &model,
                &mr_sel.path,
                adapter_bytes,
                &adapter_sha256,
                512 * 1024 * 1024,
                MultiRankPolicy::NpuFriendly,
                mr_sel.execution_mode,
            )?;
            (Some(model), loaded, None)
        };

    if !mr_sel.excluded_sites.is_empty() {
        let refs: Vec<&str> = mr_sel.excluded_sites.iter().map(String::as_str).collect();
        baseline_adapter = baseline_adapter.without_sites(&refs)?;
    }
    let multi_metadata = emit_multi_rank_loaded(
        representation,
        &baseline_adapter,
        adapter_sha256.clone(),
        mr_sel.scale,
    )?;

    let mut baseline_graph = build_graph_for_pass(
        path,
        cached_base_model.as_ref(),
        backend,
        representation,
        Some((baseline_adapter.clone(), mr_sel.scale)),
        None,
        compacted_ffn,
        parallelism.clone(),
    )?;
    let residual_loaded = load_residual_if_selected(
        residual_direction,
        representation,
        baseline_graph.embedding_dim(),
        baseline_graph.layer_count(),
    )?;
    if let Some((ref proj, ref cfg_sel)) = residual_loaded {
        baseline_graph = baseline_graph.with_residual_projection(proj.clone(), cfg_sel.config)?;
    }
    let residual_ref = residual_loaded
        .as_ref()
        .map(|(proj, sel)| (proj, sel.config));
    let compacted_saved_bytes = baseline_graph.compacted_ffn_saved_bytes();
    let (baseline_log_ps, fisher_weights) =
        evaluate_tokens_log_p_and_fisher(&mut baseline_graph, &tokens)?;
    drop(baseline_graph);

    let mean_fisher = fisher_weights.iter().sum::<f64>() / count_as_f64(fisher_weights.len())?;
    let targets: Vec<String> = baseline_adapter.targets().map(str::to_owned).collect();
    let mut sensitivities = Vec::with_capacity(targets.len());

    for target in &targets {
        let ablated_adapter = if targets.len() == 1 {
            None
        } else {
            Some((
                baseline_adapter.without_sites(&[target.as_str()])?,
                mr_sel.scale,
            ))
        };
        let mut ablated_graph = build_graph_for_pass(
            path,
            cached_base_model.as_ref(),
            backend,
            representation,
            ablated_adapter,
            residual_ref,
            compacted_ffn,
            parallelism.clone(),
        )?;
        let site_kls = evaluate_tokens_kl(&mut ablated_graph, &tokens, &baseline_log_ps)?;
        drop(ablated_graph);
        let kl_gap = weighted_mean_kl_divergence(&site_kls, &fisher_weights)?;
        sensitivities.push(SiteSensitivityEntry {
            target: target.clone(),
            reasoning_kl_gap: kl_gap,
            softmax_fisher_weight: mean_fisher,
        });
    }

    let prompt_digests = vec![prompt_tokens_sha256(&tokens)?];
    if let Some(ref out_path) = output_path {
        let payload = ReallocateRanksOutput {
            expected_input_sha256: &adapter_sha256,
            diagnostic_prompt_sha256s: &prompt_digests,
            site_sensitivities: &sensitivities,
        };
        let bytes = serde_json::to_vec_pretty(&payload)?;
        write_create_new_atomic(out_path, &bytes)?;
    }

    let mut event = json!({
        "event": "site-sensitivity",
        "weight_representation": representation.name(),
        "model_sha256": representation.model_sha256(),
        "multi_rank_adapter_sha256": adapter_sha256,
        "multi_rank_max_rank": multi_metadata.max_rank,
        "multi_rank_scale_bits": format!("{:08x}", mr_sel.scale.to_bits()),
        "token_count": tokens.len(),
        "site_count": sensitivities.len(),
        "expectedInputSha256": adapter_sha256,
        "diagnosticPromptSha256s": prompt_digests,
        "siteSensitivities": sensitivities,
    });
    if let Some(ref out_path) = output_path {
        event["output_path"] = json!(out_path.to_string_lossy());
    }
    attach_multi_rank_json_fields(&mut event, Some(&multi_metadata));
    attach_compacted_ffn_json_fields(&mut event, compacted_saved_bytes, compacted_meta.as_ref());
    emit(&event)
}

#[cfg(test)]
mod tests {
    use super::{
        SiteSensitivityEntry, compute_site_sensitivity_entry, kl_divergence_from_log_p_and_logits,
        log_softmax_f64, softmax_fisher_from_log_p, weighted_mean_kl_divergence,
    };
    use bonsai_prism_runtime::Result;

    #[test]
    fn kl_gap_and_softmax_fisher_match_reference_identities() -> Result<()> {
        // Identical logits yield zero KL gap and exact uniform Softmax-Fisher 1 - 1/V.
        let uniform = vec![0.0_f64, 0.0, 0.0, 0.0];
        let lp_uniform = log_softmax_f64(&uniform)?;
        let fisher_uniform = softmax_fisher_from_log_p(&lp_uniform)?;
        assert!((fisher_uniform - 0.75).abs() < 1e-12);
        assert!(kl_divergence_from_log_p_and_logits(&lp_uniform, &uniform)?.abs() < 1e-12);

        // Shift invariance: adding constant +1000.0 preserves KL and Fisher.
        let shifted = vec![1000.0_f64, 1000.0, 1000.0, 1000.0];
        let lp_shifted = log_softmax_f64(&shifted)?;
        assert!((softmax_fisher_from_log_p(&lp_shifted)? - 0.75).abs() < 1e-12);
        assert!(kl_divergence_from_log_p_and_logits(&lp_uniform, &shifted)?.abs() < 1e-12);

        // Near-deterministic one-hot token has Fisher ~ 0 and falls back cleanly.
        let det = vec![1000.0_f64, 0.0, 0.0, 0.0];
        let lp_det = log_softmax_f64(&det)?;
        assert!(softmax_fisher_from_log_p(&lp_det)?.abs() < 1e-12);
        assert!((weighted_mean_kl_divergence(&[0.2, 0.6], &[0.0, 0.0])? - 0.4).abs() < 1e-12);

        // Exact analytic 2-token Fisher-weighted KL gap:
        // Token 0: p = [0.8, 0.2] => fisher_0 = 2 * 0.8 * 0.2 = 0.32
        // Token 1: p = [0.5, 0.5] => fisher_1 = 2 * 0.5 * 0.5 = 0.50
        let baseline = vec![vec![0.8_f64.ln(), 0.2_f64.ln()], vec![0.0_f64, 0.0_f64]];
        let ablated = vec![
            vec![0.5_f64.ln(), 0.5_f64.ln()],
            vec![0.25_f64.ln(), 0.75_f64.ln()],
        ];
        let entry = compute_site_sensitivity_entry("blk.0.attn_q.weight", &baseline, &ablated)?;
        let kl0 = 0.2_f64.mul_add((0.2_f64 / 0.5).ln(), 0.8 * (0.8_f64 / 0.5).ln());
        let kl1 = 0.5_f64.mul_add((0.5_f64 / 0.75).ln(), 0.5 * (0.5_f64 / 0.25).ln());
        let expected_kl = 0.50_f64.mul_add(kl1, 0.32 * kl0) / (0.32 + 0.50);
        let expected_fisher = f64::midpoint(0.32, 0.50);
        assert!((entry.reasoning_kl_gap - expected_kl).abs() < 1e-12);
        assert!((entry.softmax_fisher_weight - expected_fisher).abs() < 1e-12);

        // Serialized SiteSensitivityEntry uses exact Runner reallocate-ranks camelCase keys.
        let serialized: serde_json::Value = serde_json::to_value(SiteSensitivityEntry {
            target: "blk.0.attn_q.weight".into(),
            reasoning_kl_gap: 0.125,
            softmax_fisher_weight: 0.41,
        })?;
        let obj = serialized
            .as_object()
            .ok_or("expected JSON object for SiteSensitivityEntry")?;
        assert_eq!(obj.len(), 3);
        assert_eq!(obj["target"], "blk.0.attn_q.weight");
        assert_eq!(obj["reasoningKlGap"], 0.125);
        assert_eq!(obj["softmaxFisherWeight"], 0.41);

        // Non-finite and mismatched inputs fail closed.
        assert!(log_softmax_f64(&[]).is_err());
        assert!(log_softmax_f64(&[f64::NAN]).is_err());
        assert!(kl_divergence_from_log_p_and_logits(&lp_uniform, &[0.0]).is_err());
        assert!(weighted_mean_kl_divergence(&[-0.1], &[1.0]).is_err());
        Ok(())
    }
}
