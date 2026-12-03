//! A larger aggregate state scope only for the exact Swift K4/V4 geometry.
use super::{KvCachePolicy, Metadata, integer, optional_integer};
use crate::{Result, invalid, model::swift};

pub(super) const CONTEXT_TOKENS: usize = 262_144;
pub(super) const KV_TOKEN_BYTES: usize = 16 * 2 * 4 * (256 / 2 + 4);
pub(super) const RECURRENT_BYTES: usize = 48 * (128 * 128 * 48 + 3 * (2 * 128 * 16 + 128 * 48)) * 4;
const STATE_TOKEN_BYTES: usize = KV_TOKEN_BYTES + 24 * 4 + 128;

// Complete selected live/checkpoint allowance, including sequential scores and
// bookkeeping, rather than a new cap on any individual allocation or scratch.
pub(super) const SWIFT_RSQ4_FULL_STATE_BYTES: usize =
    CONTEXT_TOKENS * STATE_TOKEN_BYTES + RECURRENT_BYTES;

pub(super) fn ceiling(
    identity: &str,
    metadata: &Metadata,
    context_tokens: usize,
    cache: KvCachePolicy,
) -> Result<usize> {
    if !matches!(
        identity,
        swift::BONSAI_2_5_PQ2_SHA256
            | swift::BONSAI_2_5_PTQ1_SHA256
            | swift::NARIQ_2_5BPW_SHA256
            | swift::NARIQ_3_0BPW_SHA256
            | swift::NARIQ_2_0BPW_SHA256
    ) || !matches!(
        cache,
        KvCachePolicy::Rotated4
            | KvCachePolicy::Rotated4FittedValues
            | KvCachePolicy::Rotated4FittedKv
    ) || !(1..=CONTEXT_TOKENS).contains(&context_tokens)
        || optional_integer(metadata, "qwen35.nextn_predict_layers", 0)? != 0
    {
        return Err(invalid("extended Swift state scope rejected"));
    }
    for (key, expected) in [
        ("qwen35.block_count", 64),
        ("qwen35.context_length", CONTEXT_TOKENS),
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
    ] {
        if integer(metadata, key)? != expected {
            return Err(invalid("extended Swift state geometry rejected"));
        }
    }
    if let Some(flags) = metadata.get("qwen35.attention.recurrent_layers") {
        let flags = flags
            .as_array()
            .ok_or_else(|| invalid("extended Swift recurrence map rejected"))?;
        if flags.len() != 64
            || flags
                .iter()
                .enumerate()
                .any(|(index, value)| value.as_bool() != Some(!(index + 1).is_multiple_of(4)))
        {
            return Err(invalid("extended Swift recurrence map rejected"));
        }
    }
    // All multiplicands are bounded above by the exact compiled geometry.
    Ok(context_tokens * STATE_TOKEN_BYTES + RECURRENT_BYTES)
}
