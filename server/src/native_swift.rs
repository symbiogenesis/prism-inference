//! Explicit native Swift adapter behind the existing authorized request policy.
//!
//! This synchronous boundary owns no listener, process or task. The caller keeps
//! existing authentication, reservation, process-memory and ownership policies.
//! Borrowing a mutable session permits only one active native generation.

use std::time::Instant;

use bonsai_prism_runtime::{
    model::lora::ResidualProjectionConfig,
    runtime::{Cancellation, Completion},
    sampling::SwiftSamplerConfig,
    swift_chat::ReasoningEffort,
    swift_session::{PreparedChat, RichTextEvent, SwiftRequestOptions, SwiftSession, TextEvent},
};
use serde::Deserialize;

use crate::{AdmittedChat, PendingChat, Rejection};

/// Exact-count admission bound to the same prepared input used for completion.
pub struct NativeChat {
    admitted: AdmittedChat,
    prompt: PreparedChat,
}

impl NativeChat {
    /// Canonical authorized request retained for the response policy.
    #[must_use]
    pub const fn admitted(&self) -> &AdmittedChat {
        &self.admitted
    }

    /// Exact rendered prompt count used by context admission.
    #[must_use]
    pub const fn prompt_tokens(&self) -> usize {
        self.prompt.prompt_tokens()
    }

    /// Thinking mode used to render the exact counted prompt.
    #[must_use]
    pub const fn thinking_enabled(&self) -> bool {
        self.prompt.thinking_enabled()
    }

    /// Validated prepared prompt bound to this admitted request.
    #[must_use]
    pub(crate) const fn prompt(&self) -> &PreparedChat {
        &self.prompt
    }
}

pub(crate) struct CanonicalRequest<'a> {
    pub(crate) messages: &'a serde_json::Value,
    pub(crate) output_tokens: usize,
    pub(crate) enable_thinking: bool,
    pub(crate) reasoning_effort: ReasoningEffort,
    pub(crate) multi_rank_scale: Option<f32>,
    pub(crate) extra_multi_rank_scales: Vec<(usize, f32)>,
    pub(crate) residual_projection: Option<ResidualProjectionConfig>,
    pub(crate) speculative_max_draft: Option<usize>,
    pub(crate) sampler: SwiftSamplerConfig,
}

fn parse_f32_or_default(
    value: &serde_json::Value,
    key: &str,
    default: f32,
) -> Result<f32, Rejection> {
    Ok(parse_optional_f32(value, key)?.unwrap_or(default))
}

fn parse_optional_f32(value: &serde_json::Value, key: &str) -> Result<Option<f32>, Rejection> {
    let Some(raw) = value.get(key) else {
        return Ok(None);
    };
    let val = f32::deserialize(raw).map_err(|_| Rejection::ChatSchema)?;
    if !val.is_finite() || (val == 0.0 && val.is_sign_negative()) {
        return Err(Rejection::ChatSchema);
    }
    Ok(Some(val))
}

fn parse_optional_u32(value: &serde_json::Value, key: &str) -> Result<Option<u32>, Rejection> {
    let Some(raw) = value.get(key) else {
        return Ok(None);
    };
    raw.as_u64()
        .and_then(|n| u32::try_from(n).ok())
        .map(Some)
        .ok_or(Rejection::ChatSchema)
}

fn parse_speculative_max_draft(value: &serde_json::Value) -> Result<Option<usize>, Rejection> {
    let Some(raw) = value.get("speculative") else {
        return Ok(None);
    };
    let obj = raw.as_object().ok_or(Rejection::ChatSchema)?;
    if obj.len() != 1 {
        return Err(Rejection::ChatSchema);
    }
    let n_max = obj
        .get("n_max")
        .and_then(serde_json::Value::as_u64)
        .and_then(|n| usize::try_from(n).ok())
        .filter(|&n| n <= bonsai_prism_runtime::speculative::MAX_SPECULATIVE_DRAFT_TOKENS)
        .ok_or(Rejection::ChatSchema)?;
    Ok(Some(n_max))
}

#[cfg(test)]
pub(crate) fn parse_canonical_request(
    value: &serde_json::Value,
    has_multi_rank: bool,
    has_residual_projection: bool,
) -> Result<CanonicalRequest<'_>, Rejection> {
    parse_canonical_request_with_residual_defaults(
        value,
        has_multi_rank,
        has_residual_projection,
        false,
        false,
    )
}

#[cfg(any(windows, test))]
#[expect(
    clippy::fn_params_excessive_bools,
    reason = "Independent capability flags keep request-parsing call sites concise and explicit."
)]
pub(crate) fn parse_canonical_request_with_residual_defaults(
    value: &serde_json::Value,
    has_multi_rank: bool,
    has_residual_projection: bool,
    default_norm_preserving: bool,
    residual_projection_is_v2: bool,
) -> Result<CanonicalRequest<'_>, Rejection> {
    parse_canonical_request_with_stacked_adapters(
        value,
        has_multi_rank,
        0,
        has_residual_projection,
        default_norm_preserving,
        residual_projection_is_v2,
    )
}

#[expect(
    clippy::fn_params_excessive_bools,
    reason = "Independent capability flags keep request-parsing call sites concise and explicit."
)]
pub(crate) fn parse_canonical_request_with_stacked_adapters(
    value: &serde_json::Value,
    has_primary_lora: bool,
    extra_lora_count: usize,
    has_residual_projection: bool,
    default_norm_preserving: bool,
    residual_projection_is_v2: bool,
) -> Result<CanonicalRequest<'_>, Rejection> {
    let messages = value.get("messages").ok_or(Rejection::ChatSchema)?;
    let kwargs = value
        .get("chat_template_kwargs")
        .ok_or(Rejection::ChatSchema)?;
    let enable_thinking = kwargs
        .get("enable_thinking")
        .and_then(serde_json::Value::as_bool)
        .ok_or(Rejection::ChatSchema)?;
    let reasoning_effort = match kwargs.get("reasoning_effort") {
        None => ReasoningEffort::XHigh,
        Some(raw) => {
            let text = raw.as_str().ok_or(Rejection::ChatSchema)?;
            ReasoningEffort::parse(text).map_err(|_| Rejection::ChatSchema)?
        }
    };
    let output_tokens = value
        .get("max_completion_tokens")
        .and_then(serde_json::Value::as_u64)
        .and_then(|n| usize::try_from(n).ok())
        .ok_or(Rejection::CompletionLimit)?;
    let (multi_rank_scale, extra_multi_rank_scales) =
        parse_stacked_adapter_scales(value, has_primary_lora, extra_lora_count)?;
    let residual_projection = parse_residual_projection(
        value,
        has_residual_projection,
        default_norm_preserving,
        residual_projection_is_v2,
    )?;
    let speculative_max_draft = parse_speculative_max_draft(value)?;
    let defaults = SwiftSamplerConfig::default();
    let top_k = match value.get("top_k") {
        None => defaults.top_k,
        Some(raw) => raw
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .ok_or(Rejection::ChatSchema)?,
    };
    let logprobs = match value.get("logprobs") {
        None => None,
        Some(raw) => Some(raw.as_bool().ok_or(Rejection::ChatSchema)?),
    };
    let top_logprobs_raw = match value.get("top_logprobs") {
        None => None,
        Some(raw) => Some(
            raw.as_u64()
                .and_then(|n| u8::try_from(n).ok())
                .ok_or(Rejection::ChatSchema)?,
        ),
    };
    let top_logprobs = match (logprobs, top_logprobs_raw) {
        (Some(true), Some(n)) => Some(n),
        (Some(true), None) => Some(1),
        (None | Some(false), None) => None,
        (None | Some(false), Some(_)) => return Err(Rejection::ChatSchema),
    };
    let mut sampler = SwiftSamplerConfig {
        temperature: parse_f32_or_default(value, "temperature", defaults.temperature)?,
        top_p: parse_f32_or_default(value, "top_p", defaults.top_p)?,
        top_k,
        min_p: parse_f32_or_default(value, "min_p", defaults.min_p)?,
        presence_penalty: parse_f32_or_default(
            value,
            "presence_penalty",
            defaults.presence_penalty,
        )?,
        frequency_penalty: parse_f32_or_default(
            value,
            "frequency_penalty",
            defaults.frequency_penalty,
        )?,
        repeat_penalty: parse_f32_or_default(value, "repeat_penalty", defaults.repeat_penalty)?,
        reasoning_budget: parse_optional_u32(value, "reasoning_budget")?,
        top_logprobs,
        ..defaults
    };
    if let Some(mult) = parse_optional_f32(value, "dry_multiplier")? {
        sampler.dry_multiplier = mult;
    }
    if let Some(base) = parse_optional_f32(value, "dry_base")? {
        sampler.dry_base = base;
    }
    if let Some(allowed) = parse_optional_u32(value, "dry_allowed_length")? {
        sampler.dry_allowed_length = usize::try_from(allowed).map_err(|_| Rejection::ChatSchema)?;
    }
    if let Some(last_n) = parse_optional_u32(value, "dry_penalty_last_n")? {
        sampler.dry_penalty_last_n = usize::try_from(last_n).map_err(|_| Rejection::ChatSchema)?;
    }
    sampler.validate().map_err(|_| Rejection::ChatSchema)?;
    Ok(CanonicalRequest {
        messages,
        output_tokens,
        enable_thinking,
        reasoning_effort,
        multi_rank_scale,
        extra_multi_rank_scales,
        residual_projection,
        speculative_max_draft,
        sampler,
    })
}

/// Render, tokenize and admit an already authenticated strict broker request.
///
/// The existing broker canonicalization validates sampling, cognitive controls
/// and thinking. Counting and execution share the prepared token allocation,
/// and preserve the existing conservative template margin in addition to exact accounting.
///
/// # Errors
/// Returns value-free schema/count/context rejection; no prompt escapes in errors.
pub fn prepare(session: &SwiftSession, pending: PendingChat) -> Result<NativeChat, Rejection> {
    let mut prepared = None;
    let admitted = pending.admit_with_context(session.context_tokens(), |body| {
        let value: serde_json::Value =
            serde_json::from_slice(body).map_err(|_| Rejection::ChatSchema)?;
        let request = parse_canonical_request_with_stacked_adapters(
            &value,
            session.secondary_adapter_identity().is_some(),
            session.extra_adapter_count(),
            session.residual_projection_sha256().is_some(),
            session.residual_projection_default_norm_preserving(),
            session.residual_projection_is_v2(),
        )?;
        let options = SwiftRequestOptions {
            enable_thinking: request.enable_thinking,
            reasoning_effort: request.reasoning_effort,
            multi_rank_scale: request.multi_rank_scale,
            extra_multi_rank_scales: request.extra_multi_rank_scales,
            residual_projection: request.residual_projection,
            speculative_max_draft: request.speculative_max_draft,
            sampler: request.sampler,
        };
        let prompt = session
            .prepare_with_options(request.messages, request.output_tokens, &options)
            .map_err(|error| classify_preparation_error(error.as_ref()))?;
        let count = prompt.prompt_tokens();
        prepared = Some(prompt);
        Ok(count)
    })?;
    let prompt = prepared.ok_or(Rejection::TokenCountUnavailable)?;
    Ok(NativeChat { admitted, prompt })
}

fn parse_scale_value(raw_val: &serde_json::Value) -> Result<f32, Rejection> {
    let raw = f64::deserialize(raw_val).map_err(|_| Rejection::ChatSchema)?;
    if !(0.0..=f64::from(f32::MAX)).contains(&raw) {
        return Err(Rejection::ChatSchema);
    }
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "Scale is validated finite and within [0.0, f32::MAX] before narrowing to binary32."
    )]
    let scale = raw as f32;
    Ok(scale)
}

#[cfg(test)]
pub(crate) fn parse_adapter_scales(
    value: &serde_json::Value,
    has_multi_rank: bool,
) -> Result<Option<f32>, Rejection> {
    parse_stacked_adapter_scales(value, has_multi_rank, 0).map(|(primary, _)| primary)
}

pub(crate) type ParsedAdapterScales = (Option<f32>, Vec<(usize, f32)>);

pub(crate) fn parse_stacked_adapter_scales(
    value: &serde_json::Value,
    has_primary_lora: bool,
    extra_lora_count: usize,
) -> Result<ParsedAdapterScales, Rejection> {
    if extra_lora_count > bonsai_prism_runtime::graph::MAX_EXTRA_MULTI_RANK_ADAPTERS {
        return Err(Rejection::ChatSchema);
    }
    let mut primary = has_primary_lora.then_some(0.0);
    let mut extras: Vec<(usize, f32)> = (1..=extra_lora_count).map(|id| (id, 0.0)).collect();
    let Some(lora) = value.get("lora") else {
        return Ok((primary, extras));
    };
    let Some(entries) = lora.as_array() else {
        return Err(Rejection::ChatSchema);
    };
    let loaded_slots = usize::from(has_primary_lora) + extra_lora_count;
    if entries.is_empty() || loaded_slots == 0 || entries.len() > loaded_slots {
        return Err(Rejection::ChatSchema);
    }
    let mut seen = [false; 4];
    for entry in entries {
        let obj = entry.as_object().ok_or(Rejection::ChatSchema)?;
        if obj.len() != 2 {
            return Err(Rejection::ChatSchema);
        }
        let id_u64 = obj
            .get("id")
            .and_then(serde_json::Value::as_u64)
            .ok_or(Rejection::ChatSchema)?;
        let slot = usize::try_from(id_u64).map_err(|_| Rejection::ChatSchema)?;
        let scale_val = obj.get("scale").ok_or(Rejection::ChatSchema)?;
        let scale = parse_scale_value(scale_val)?;
        if slot == 0 {
            if !has_primary_lora || seen[0] {
                return Err(Rejection::ChatSchema);
            }
            seen[0] = true;
            primary = Some(scale);
        } else if (1..=extra_lora_count).contains(&slot) {
            if seen[slot] {
                return Err(Rejection::ChatSchema);
            }
            seen[slot] = true;
            extras[slot - 1].1 = scale;
        } else {
            return Err(Rejection::ChatSchema);
        }
    }
    Ok((primary, extras))
}

fn parse_residual_projection(
    value: &serde_json::Value,
    has_residual_projection: bool,
    default_norm_preserving: bool,
    residual_projection_is_v2: bool,
) -> Result<Option<ResidualProjectionConfig>, Rejection> {
    let Some(raw) = value.get("residual_projection") else {
        return Ok(has_residual_projection.then_some(ResidualProjectionConfig::disabled()));
    };
    if !has_residual_projection {
        return Err(Rejection::ChatSchema);
    }
    let obj = raw.as_object().ok_or(Rejection::ChatSchema)?;
    for key in obj.keys() {
        if !matches!(
            key.as_str(),
            "scale" | "norm_preserving" | "layer_min" | "layer_max" | "threshold"
        ) {
            return Err(Rejection::ChatSchema);
        }
    }
    let scale_val = obj.get("scale").ok_or(Rejection::ChatSchema)?;
    let scale = parse_scale_value(scale_val)?;
    if !(0.0..=2.0).contains(&scale) {
        return Err(Rejection::ChatSchema);
    }
    let norm_preserving = match obj.get("norm_preserving") {
        None => default_norm_preserving,
        Some(flag) if flag.is_null() => default_norm_preserving,
        Some(flag) => flag.as_bool().ok_or(Rejection::ChatSchema)?,
    };
    let parse_layer = |key: &str| -> Result<Option<usize>, Rejection> {
        let Some(entry) = obj.get(key) else {
            return Ok(None);
        };
        if entry.is_null() {
            return Ok(None);
        }
        entry
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&n| n < 64)
            .map(Some)
            .ok_or(Rejection::ChatSchema)
    };
    let layer_min = parse_layer("layer_min")?;
    let layer_max = parse_layer("layer_max")?;
    let threshold = parse_threshold_value(obj.get("threshold"))?;
    if residual_projection_is_v2 && threshold.is_some() {
        return Err(Rejection::ChatSchema);
    }
    let cfg = ResidualProjectionConfig {
        alpha: scale,
        norm_preserving,
        layer_min,
        layer_max,
        threshold,
        ..ResidualProjectionConfig::default()
    };
    cfg.validate(64)
        .map(Some)
        .map_err(|_| Rejection::ChatSchema)
}

fn parse_threshold_value(raw_opt: Option<&serde_json::Value>) -> Result<Option<f32>, Rejection> {
    let Some(entry) = raw_opt else {
        return Ok(None);
    };
    if entry.is_null() {
        return Ok(None);
    }
    let raw = f64::deserialize(entry).map_err(|_| Rejection::ChatSchema)?;
    if !raw.is_finite() || raw.is_sign_negative() || !(0.0..=1000.0).contains(&raw) {
        return Err(Rejection::ChatSchema);
    }
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "Threshold is validated finite and within [0.0, 1000.0] before narrowing to binary32."
    )]
    let tau = raw as f32;
    if !tau.is_finite() || tau.is_sign_negative() || !(0.0..=1000.0).contains(&tau) {
        return Err(Rejection::ChatSchema);
    }
    Ok(Some(tau))
}

pub(crate) fn classify_preparation_error(
    error: &(dyn std::error::Error + Send + Sync + 'static),
) -> Rejection {
    if error.is::<bonsai_prism_runtime::TokenLimitExceeded>() {
        Rejection::ContextLimit
    } else {
        Rejection::TokenCountUnavailable
    }
}

/// Stream one admitted request on its original verified native session.
///
/// The owner propagates disconnects through `cancellation` or callback errors,
/// and supplies the same optional deadline used during HTTP intake and admission.
/// Deltas remain provisional until terminal completion succeeds. Failed terminal
/// delivery requires a successful session reset before another request.
///
/// # Errors
/// Returns bounded session, cancellation, deadline, execution or delivery errors.
pub fn complete(
    session: &mut SwiftSession,
    chat: &NativeChat,
    cancellation: &Cancellation,
    deadline: impl Into<Option<Instant>>,
    emit: impl FnMut(TextEvent<'_>) -> bonsai_prism_runtime::Result<()>,
) -> bonsai_prism_runtime::Result<Completion> {
    session.complete(&chat.prompt, cancellation, deadline, emit)
}

/// Complete with value-free phase attribution retained on returned failures.
///
/// Uses the same ownership, cancellation and delivery contract as [`complete`].
/// Loading, request rendering and outer HTTP delivery remain outside this record.
///
/// # Errors
/// Returns the errors of [`complete`]; CPU speculation does not support attribution.
pub fn complete_with_timings(
    session: &mut SwiftSession,
    chat: &NativeChat,
    cancellation: &Cancellation,
    deadline: impl Into<Option<Instant>>,
    timings: &mut bonsai_prism_runtime::runtime::GenerationTimings,
    emit: impl FnMut(TextEvent<'_>) -> bonsai_prism_runtime::Result<()>,
) -> bonsai_prism_runtime::Result<Completion> {
    session.complete_with_timings(&chat.prompt, cancellation, deadline, timings, emit)
}

/// Complete with optional per-token raw log-probability telemetry.
///
/// # Errors
/// Returns the errors of [`complete`] with the same recovery semantics.
pub fn complete_rich(
    session: &mut SwiftSession,
    chat: &NativeChat,
    cancellation: &Cancellation,
    deadline: impl Into<Option<Instant>>,
    emit: impl FnMut(RichTextEvent<'_>) -> bonsai_prism_runtime::Result<()>,
) -> bonsai_prism_runtime::Result<Completion> {
    session.complete_rich(&chat.prompt, cancellation, deadline, emit)
}

/// Complete with value-free phase attribution and optional per-token raw log-probability telemetry.
///
/// # Errors
/// Returns the errors of [`complete_with_timings`] with the same recovery semantics.
pub fn complete_rich_with_timings(
    session: &mut SwiftSession,
    chat: &NativeChat,
    cancellation: &Cancellation,
    deadline: impl Into<Option<Instant>>,
    timings: &mut bonsai_prism_runtime::runtime::GenerationTimings,
    emit: impl FnMut(RichTextEvent<'_>) -> bonsai_prism_runtime::Result<()>,
) -> bonsai_prism_runtime::Result<Completion> {
    session.complete_rich_with_timings(&chat.prompt, cancellation, deadline, timings, emit)
}

/// Pre-ingest an admitted text prompt prefix into a reusable checkpoint without
/// evaluating terminal output logits.
///
/// # Errors
/// Rejects faulted admission, multimodal prompts, disabled checkpoint
/// retention, cancellation, deadline expiration, and runtime errors.
pub fn warm_prefix(
    session: &mut SwiftSession,
    chat: &NativeChat,
    cancellation: &Cancellation,
    deadline: impl Into<Option<Instant>>,
) -> bonsai_prism_runtime::Result<usize> {
    session.warm_prefix(&chat.prompt, cancellation, deadline)
}

#[cfg(test)]
mod tests {
    use super::{
        classify_preparation_error, parse_adapter_scales, parse_canonical_request,
        parse_stacked_adapter_scales,
    };
    use crate::Rejection;
    use serde_json::json;

    #[test]
    fn parse_adapter_scales_defaults_daisyrose_to_zero_and_validates_id() {
        assert_eq!(parse_adapter_scales(&json!({}), false), Ok(None));
        assert_eq!(parse_adapter_scales(&json!({}), true), Ok(Some(0.0)));
        assert_eq!(
            parse_adapter_scales(&json!({"lora": [{"id": 0, "scale": 0.75}]}), true),
            Ok(Some(0.75))
        );
        for (body, mr) in [
            (json!({"lora": [{"id": 1, "scale": 0.5}]}), true),
            (
                json!({"lora": [{"id": 0, "scale": 1.3}, {"id": 1, "scale": 0.5}]}),
                true,
            ),
            (json!({"lora": [{"id": 0, "scale": 0.5}]}), false),
        ] {
            assert_eq!(
                parse_adapter_scales(&body, mr),
                Err(Rejection::ChatSchema),
                "expected rejection for {body} (mr={mr})"
            );
        }
    }

    #[test]
    fn parse_adapter_scale_validates_f64_before_binary32_narrowing() {
        assert_eq!(
            parse_adapter_scales(&json!({"lora": [{"id": 0, "scale": 0.0}]}), true),
            Ok(Some(0.0))
        );
        assert_eq!(
            parse_adapter_scales(&json!({"lora": [{"id": 0, "scale": 1.25}]}), true),
            Ok(Some(1.25))
        );
        for invalid in [
            json!({"lora": null}),
            json!({"lora": []}),
            json!({"lora": [{"id": 0}]}),
            json!({"lora": [{"id": 0, "scale": null}]}),
            json!({"lora": [{"id": 0, "scale": "1.0"}]}),
            json!({"lora": [{"id": 0, "scale": -0.001}]}),
            json!({"lora": [{"id": 0, "scale": -1.0}]}),
            json!({"lora": [{"id": 0, "scale": 1e39}]}),
            json!({"lora": [{"id": 0, "scale": 3.402_823_6e38_f64}]}),
        ] {
            assert_eq!(
                parse_adapter_scales(&invalid, true),
                Err(Rejection::ChatSchema),
                "unexpected acceptance for {invalid}"
            );
        }
    }

    #[test]
    fn native_swift_context_classification_requires_concrete_token_limit_error() {
        assert_eq!(
            classify_preparation_error(&bonsai_prism_runtime::TokenLimitExceeded),
            Rejection::ContextLimit
        );
        for message in [
            "token output exceeds token limit",
            "invalid UTF-8",
            "missing byte vocabulary",
            "byte limit exceeded",
            "allocation failed",
        ] {
            assert_eq!(
                classify_preparation_error(&std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    message
                )),
                Rejection::TokenCountUnavailable
            );
        }
        let bytes = std::hint::black_box([u8::MAX]);
        let utf8 = std::str::from_utf8(&bytes).err();
        assert!(utf8.is_some());
        if let Some(error) = utf8 {
            assert_eq!(
                classify_preparation_error(&error),
                Rejection::TokenCountUnavailable
            );
        }
    }

    #[test]
    fn canonical_request_parses_and_bounds_speculative_n_max() {
        let base = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 16,
            "chat_template_kwargs": {"enable_thinking": false}
        });
        let plain = parse_canonical_request(&base, false, false);
        assert!(matches!(plain, Ok(ref req) if req.speculative_max_draft.is_none()));

        for n in [0_usize, 3, 8] {
            let mut body = base.clone();
            body["speculative"] = json!({"n_max": n});
            let parsed = parse_canonical_request(&body, false, false);
            assert!(matches!(parsed, Ok(ref req) if req.speculative_max_draft == Some(n)));
        }

        for bad in [
            json!(null),
            json!([]),
            json!({}),
            json!({"n_max": 9}),
            json!({"n_max": -1}),
            json!({"n_max": "1"}),
            json!({"n_max": 1, "extra": true}),
        ] {
            let mut body = base.clone();
            body["speculative"] = bad;
            assert!(matches!(
                parse_canonical_request(&body, false, false),
                Err(Rejection::ChatSchema)
            ));
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Covers canonical residual-projection parsing and bounds in one test."
    )]
    fn canonical_request_parses_and_bounds_residual_projection() {
        let base = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 16,
            "chat_template_kwargs": {"enable_thinking": false}
        });
        let omitted_loaded = parse_canonical_request(&base, false, true);
        assert!(matches!(
            omitted_loaded,
            Ok(ref req) if req.residual_projection == Some(super::ResidualProjectionConfig::disabled())
        ));

        let mut active = base.clone();
        active["residual_projection"] = json!({
            "scale": 1.0,
            "norm_preserving": true,
            "layer_min": 8,
            "layer_max": 56
        });
        assert!(matches!(
            parse_canonical_request(&active, false, false),
            Err(Rejection::ChatSchema)
        ));
        let parsed = parse_canonical_request(&active, false, true);
        assert!(matches!(
            parsed,
            Ok(ref req) if req.residual_projection == Some(super::ResidualProjectionConfig {
                alpha: 1.0,
                norm_preserving: true,
                layer_min: Some(8),
                layer_max: Some(56),
                ..super::ResidualProjectionConfig::default()
            })
        ));

        for bad in [
            json!(null),
            json!({}),
            json!({"scale": -0.1}),
            json!({"scale": 2.1}),
            json!({"scale": 1.0, "layer_min": 64}),
            json!({"scale": 1.0, "layer_min": 10, "layer_max": 5}),
            json!({"scale": 1.0, "extra": 1}),
            json!({"scale": 1.0, "threshold": -0.1}),
            json!({"scale": 1.0, "threshold": 1000.1}),
            json!({"scale": 1.0, "threshold": "bad"}),
            json!({"scale": 1.0, "threshold": -0.0_f64}),
        ] {
            let mut body = base.clone();
            body["residual_projection"] = bad;
            assert!(matches!(
                parse_canonical_request(&body, false, true),
                Err(Rejection::ChatSchema)
            ));
        }

        let mut with_tau = base.clone();
        with_tau["residual_projection"] = json!({"scale": 1.0, "threshold": 0.5});
        assert!(matches!(
            parse_canonical_request(&with_tau, false, true),
            Ok(ref req) if req.residual_projection == Some(super::ResidualProjectionConfig {
                alpha: 1.0,
                threshold: Some(0.5),
                ..super::ResidualProjectionConfig::default()
            })
        ));

        let mut with_zero_tau = base.clone();
        with_zero_tau["residual_projection"] = json!({"scale": 1.0, "threshold": 0.0});
        assert!(matches!(
            parse_canonical_request(&with_zero_tau, false, true),
            Ok(ref req) if req.residual_projection == Some(super::ResidualProjectionConfig {
                alpha: 1.0,
                threshold: Some(0.0),
                ..super::ResidualProjectionConfig::default()
            })
        ));

        let mut with_null_tau = base.clone();
        with_null_tau["residual_projection"] = json!({"scale": 1.0, "threshold": null});
        assert!(matches!(
            parse_canonical_request(&with_null_tau, false, true),
            Ok(ref req) if req.residual_projection == Some(super::ResidualProjectionConfig {
                alpha: 1.0,
                threshold: None,
                ..super::ResidualProjectionConfig::default()
            })
        ));

        let mut omitted_np = base.clone();
        omitted_np["residual_projection"] = json!({"scale": 1.0});
        assert!(matches!(
            super::parse_canonical_request_with_residual_defaults(&omitted_np, false, true, true, true),
            Ok(ref req) if req.residual_projection == Some(super::ResidualProjectionConfig {
                alpha: 1.0,
                norm_preserving: true,
                ..super::ResidualProjectionConfig::default()
            })
        ));

        let mut null_np_default_true = base.clone();
        null_np_default_true["residual_projection"] =
            json!({"scale": 1.0, "norm_preserving": null});
        assert!(matches!(
            super::parse_canonical_request_with_residual_defaults(&null_np_default_true, false, true, true, true),
            Ok(ref req) if req.residual_projection == Some(super::ResidualProjectionConfig {
                alpha: 1.0,
                norm_preserving: true,
                ..super::ResidualProjectionConfig::default()
            })
        ));

        let mut null_np_default_false = base.clone();
        null_np_default_false["residual_projection"] =
            json!({"scale": 1.0, "norm_preserving": null});
        assert!(matches!(
            super::parse_canonical_request_with_residual_defaults(&null_np_default_false, false, true, false, true),
            Ok(ref req) if req.residual_projection == Some(super::ResidualProjectionConfig {
                alpha: 1.0,
                norm_preserving: false,
                ..super::ResidualProjectionConfig::default()
            })
        ));

        let mut explicit_false_np = base;
        explicit_false_np["residual_projection"] = json!({"scale": 1.0, "norm_preserving": false});
        assert!(matches!(
            super::parse_canonical_request_with_residual_defaults(&explicit_false_np, false, true, true, true),
            Ok(ref req) if req.residual_projection == Some(super::ResidualProjectionConfig {
                alpha: 1.0,
                norm_preserving: false,
                ..super::ResidualProjectionConfig::default()
            })
        ));

        assert!(matches!(
            super::parse_canonical_request_with_residual_defaults(
                &with_tau, false, true, true, true
            ),
            Err(Rejection::ChatSchema)
        ));
    }

    #[test]
    fn parse_stacked_adapter_scales_supports_multi_slot_and_rejects_duplicates_unloaded_and_oob() {
        // Omitted lora defaults all loaded slots to 0.0.
        assert_eq!(
            parse_stacked_adapter_scales(&json!({}), true, 2),
            Ok((Some(0.0), vec![(1, 0.0), (2, 0.0)]))
        );
        assert_eq!(
            parse_stacked_adapter_scales(&json!({}), false, 2),
            Ok((None, vec![(1, 0.0), (2, 0.0)]))
        );

        // Multi-slot selection leaves omitted loaded slots at 0.0.
        assert_eq!(
            parse_stacked_adapter_scales(
                &json!({"lora": [{"id": 2, "scale": 1.25}, {"id": 0, "scale": 0.5}]}),
                true,
                3
            ),
            Ok((Some(0.5), vec![(1, 0.0), (2, 1.25), (3, 0.0)]))
        );
        assert_eq!(
            parse_stacked_adapter_scales(&json!({"lora": [{"id": 1, "scale": 0.75}]}), false, 1),
            Ok((None, vec![(1, 0.75)]))
        );

        // Rejects duplicates, unloaded slots, out-of-range IDs, and extra fields.
        for (body, has_primary, extra_count) in [
            (
                json!({"lora": [{"id": 1, "scale": 0.5}, {"id": 1, "scale": 0.75}]}),
                true,
                2,
            ),
            (json!({"lora": [{"id": 0, "scale": 0.5}]}), false, 2),
            (json!({"lora": [{"id": 3, "scale": 0.5}]}), true, 2),
            (json!({"lora": [{"id": 4, "scale": 0.5}]}), true, 3),
            (
                json!({"lora": [{"id": 1, "scale": 0.5, "extra": true}]}),
                true,
                2,
            ),
            (json!({"lora": []}), true, 2),
        ] {
            assert_eq!(
                parse_stacked_adapter_scales(&body, has_primary, extra_count),
                Err(Rejection::ChatSchema),
                "expected ChatSchema rejection for {body} (primary={has_primary}, extra={extra_count})"
            );
        }
    }
}
