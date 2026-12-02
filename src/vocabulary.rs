//! Bounded, byte-preserving output pieces for the pinned GPT-2/Qwen35 vocabulary.
//!
//! This module only reverses the serialized byte alphabet. It does not tokenize
//! prompts, apply merges or chat templates, or decide which generated IDs stop a
//! request. A piece can end partway through a UTF-8 sequence; callers must retain
//! those bytes across token boundaries before interpreting text.

use bonsai_gguf::{Metadata, MetadataArray};

use crate::{Result, invalid};

/// Maximum admitted output vocabulary, independent of untrusted metadata counts.
pub const MAX_VOCABULARY_TOKENS: usize = 1_000_000;
/// Maximum retained decoded piece bytes, excluding the bounded entry table.
pub const MAX_VOCABULARY_BYTES: usize = 64 * 1024 * 1024;
/// Maximum decoded bytes in one output piece.
pub const MAX_PIECE_BYTES: usize = 1024 * 1024;

#[derive(Clone, Copy, Debug)]
enum TokenType {
    Normal,
    Unknown,
    Control,
    UserDefined,
    Unused,
    Byte,
}

impl TokenType {
    fn from_i32(value: i32) -> Result<Self> {
        match value {
            1 => Ok(Self::Normal),
            2 => Ok(Self::Unknown),
            3 => Ok(Self::Control),
            4 => Ok(Self::UserDefined),
            5 => Ok(Self::Unused),
            6 => Ok(Self::Byte),
            _ => Err(invalid(format!(
                "unsupported vocabulary token type {value}"
            ))),
        }
    }
}

#[derive(Debug)]
struct Entry {
    end: u32,
    kind: TokenType,
}

const _: () = assert!(size_of::<Entry>() == 8);
const _: () = assert!(MAX_VOCABULARY_BYTES <= 0xFFFF_FFFF);

/// Validated output pieces with one bounded, contiguous byte allocation.
///
/// Normal pieces use the inverse GPT-2 byte alphabet. Control and user-defined
/// pieces retain literal UTF-8 bytes; byte pieces use strict `<0xHH>` notation.
/// Unknown and unused IDs are retained but cannot be rendered. Control pieces
/// are never silently omitted: [`Self::is_control`] lets the caller explicitly
/// choose its display policy without guessing from a token's spelling.
#[derive(Debug)]
pub struct Vocabulary {
    entries: Vec<Entry>,
    bytes: Vec<u8>,
}

/// Fully checked metadata, without allocating decoded output pieces.
///
/// The private slices have equal, bounded lengths and every renderable piece
/// obeys the same spelling and decoded-size contract as [`Vocabulary`].
pub(crate) struct ValidatedVocabulary<'a> {
    tokens: &'a [String],
    types: &'a [i32],
    decoded_bytes: usize,
}

fn validate_vocabulary_slices(
    metadata: &Metadata,
    vocab_size: usize,
) -> Result<(&[String], &[i32])> {
    for (key, expected) in [
        ("tokenizer.ggml.model", "gpt2"),
        ("tokenizer.ggml.pre", "qwen35"),
    ] {
        if metadata.get(key).and_then(|value| value.as_str()) != Some(expected) {
            return Err(invalid(format!("vocabulary requires {key}={expected}")));
        }
    }
    if vocab_size == 0 || vocab_size > MAX_VOCABULARY_TOKENS {
        return Err(invalid("vocabulary size exceeds supported bounds"));
    }
    let Some(MetadataArray::String(tokens)) = metadata
        .get("tokenizer.ggml.tokens")
        .and_then(|value| value.as_array())
    else {
        return Err(invalid("vocabulary requires a STRING token array"));
    };
    let Some(MetadataArray::I32(types)) = metadata
        .get("tokenizer.ggml.token_type")
        .and_then(|value| value.as_array())
    else {
        return Err(invalid("vocabulary requires an INT32 token type array"));
    };
    if tokens.len() != vocab_size || types.len() != vocab_size {
        return Err(invalid("vocabulary counts do not match graph output size"));
    }
    Ok((tokens, types))
}

impl<'a> ValidatedVocabulary<'a> {
    pub(crate) fn from_metadata(metadata: &'a Metadata, vocab_size: usize) -> Result<Self> {
        let (tokens, types) = validate_vocabulary_slices(metadata, vocab_size)?;
        let mut required = 0_usize;
        for (token, &kind) in tokens.iter().zip(types) {
            let length = piece_length(token, TokenType::from_i32(kind)?)?;
            required = required
                .checked_add(length)
                .filter(|&bytes| bytes <= MAX_VOCABULARY_BYTES)
                .ok_or_else(|| invalid("vocabulary exceeds decoded byte limit"))?;
        }
        Ok(Self {
            tokens,
            types,
            decoded_bytes: required,
        })
    }

    pub(crate) const fn len(&self) -> usize {
        self.tokens.len()
    }

    pub(crate) fn entries(&self) -> impl ExactSizeIterator<Item = (&'a str, i32)> + use<'a> {
        self.tokens
            .iter()
            .map(String::as_str)
            .zip(self.types.iter().copied())
    }
}

fn decode_token_into(token: &str, kind: TokenType, bytes: &mut Vec<u8>) -> Result<()> {
    match kind {
        TokenType::Normal => {
            if token.is_empty() {
                return Err(invalid("vocabulary piece has invalid decoded length"));
            }
            // Every valid GPT-2 alphabet char is at most 2 UTF-8 bytes, so decoded bytes >= len/2.
            let min_decoded = token.len().div_ceil(2);
            if min_decoded > MAX_PIECE_BYTES {
                return Err(invalid("vocabulary piece exceeds decoded byte limit"));
            }
            if bytes
                .len()
                .checked_add(min_decoded)
                .is_none_or(|total| total > MAX_VOCABULARY_BYTES)
            {
                return Err(invalid("vocabulary exceeds decoded byte limit"));
            }
            bytes.try_reserve(min_decoded)?;
            let start = bytes.len();
            for character in token.chars() {
                let decoded = decode_character(character)?;
                if bytes.len() - start >= MAX_PIECE_BYTES {
                    return Err(invalid("vocabulary piece exceeds decoded byte limit"));
                }
                if bytes.len() >= MAX_VOCABULARY_BYTES {
                    return Err(invalid("vocabulary exceeds decoded byte limit"));
                }
                if bytes.len() == bytes.capacity() {
                    bytes.try_reserve(1)?;
                }
                bytes.push(decoded);
            }
        }
        TokenType::Control | TokenType::UserDefined => {
            if token.is_empty() || token.len() > MAX_PIECE_BYTES {
                return Err(invalid("vocabulary piece has invalid decoded length"));
            }
            if bytes
                .len()
                .checked_add(token.len())
                .is_none_or(|total| total > MAX_VOCABULARY_BYTES)
            {
                return Err(invalid("vocabulary exceeds decoded byte limit"));
            }
            bytes.try_reserve(token.len())?;
            bytes.extend_from_slice(token.as_bytes());
        }
        TokenType::Byte => {
            let decoded = decode_byte(token)?;
            if bytes.len() >= MAX_VOCABULARY_BYTES {
                return Err(invalid("vocabulary exceeds decoded byte limit"));
            }
            if bytes.len() == bytes.capacity() {
                bytes.try_reserve(1)?;
            }
            bytes.push(decoded);
        }
        TokenType::Unknown | TokenType::Unused => {}
    }
    Ok(())
}

impl Vocabulary {
    /// Validates the pinned `gpt2` / `qwen35` output vocabulary against the graph.
    ///
    /// Requires string tokens and GGUF `INT32` token types with exactly
    /// `vocab_size` elements each. Construction validates and decodes every
    /// renderable piece in a single pass. At most [`MAX_VOCABULARY_TOKENS`]
    /// entries, [`MAX_VOCABULARY_BYTES`] decoded bytes, and [`MAX_PIECE_BYTES`]
    /// bytes per piece are admitted. The entry table additionally retains at
    /// most `MAX_VOCABULARY_TOKENS * size_of::<Entry>()` bytes.
    ///
    /// # Errors
    /// Rejects unsupported tokenizer metadata, graph/count mismatches, invalid
    /// token types, malformed byte alphabet or byte notation, empty renderable
    /// pieces, resource limits, and allocation failures.
    pub fn from_metadata(metadata: &Metadata, vocab_size: usize) -> Result<Self> {
        let (tokens, types) = validate_vocabulary_slices(metadata, vocab_size)?;
        let mut entries = Vec::new();
        entries.try_reserve_exact(vocab_size)?;
        let mut bytes = Vec::new();
        for (token, &kind) in tokens.iter().zip(types) {
            let kind = TokenType::from_i32(kind)?;
            decode_token_into(token, kind, &mut bytes)?;
            entries.push(Entry {
                end: u32::try_from(bytes.len())?,
                kind,
            });
        }
        Ok(Self { entries, bytes })
    }

    pub(crate) fn from_validated(vocabulary: &ValidatedVocabulary<'_>) -> Result<Self> {
        let mut entries = Vec::new();
        entries.try_reserve_exact(vocabulary.len())?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(vocabulary.decoded_bytes)?;
        for (token, kind) in vocabulary.entries() {
            let kind = TokenType::from_i32(kind)?;
            decode_token_into(token, kind, &mut bytes)?;
            entries.push(Entry {
                end: u32::try_from(bytes.len())?,
                kind,
            });
        }
        Ok(Self { entries, bytes })
    }

    /// Number of output IDs, exactly matching the validated graph output size.
    #[must_use]
    pub const fn vocab_size(&self) -> usize {
        self.entries.len()
    }

    /// Borrows an output piece without interpreting UTF-8 or omitting controls.
    ///
    /// # Errors
    /// Rejects out-of-range, unknown and unused IDs. A returned byte slice can
    /// contain any byte, including NUL or an incomplete UTF-8 sequence.
    pub fn piece(&self, id: u32) -> Result<&[u8]> {
        let index = usize::try_from(id)?;
        let entry = self.entry(index)?;
        if matches!(entry.kind, TokenType::Unknown | TokenType::Unused) {
            return Err(invalid(format!("vocabulary token {id} has no text piece")));
        }
        let start = match index.checked_sub(1) {
            Some(previous) => usize::try_from(self.entries[previous].end)?,
            None => 0,
        };
        let end = usize::try_from(entry.end)?;
        Ok(&self.bytes[start..end])
    }

    /// Reports the declared control type, without inspecting the token text.
    ///
    /// # Errors
    /// Rejects IDs outside the validated output vocabulary.
    pub fn is_control(&self, id: u32) -> Result<bool> {
        Ok(matches!(
            self.entry(usize::try_from(id)?)?.kind,
            TokenType::Control
        ))
    }

    fn entry(&self, index: usize) -> Result<&Entry> {
        self.entries
            .get(index)
            .ok_or_else(|| invalid("output token ID exceeds validated vocabulary"))
    }
}

fn piece_length(token: &str, kind: TokenType) -> Result<usize> {
    let length = match kind {
        TokenType::Normal => {
            let mut length = 0_usize;
            for character in token.chars() {
                decode_character(character)?;
                length += 1;
                if length > MAX_PIECE_BYTES {
                    return Err(invalid("vocabulary piece exceeds decoded byte limit"));
                }
            }
            length
        }
        TokenType::Control | TokenType::UserDefined => token.len(),
        TokenType::Byte => {
            decode_byte(token)?;
            1
        }
        TokenType::Unknown | TokenType::Unused => return Ok(0),
    };
    if length == 0 || length > MAX_PIECE_BYTES {
        return Err(invalid("vocabulary piece has invalid decoded length"));
    }
    Ok(length)
}

pub(crate) fn decode_character(character: char) -> Result<u8> {
    let scalar = u32::from(character);
    let byte = match scalar {
        33..=126 | 161..=172 | 174..=255 => scalar,
        256..=288 => scalar - 256,
        289..=322 => scalar - 162,
        323 => 173,
        _ => return Err(invalid("normal token contains a non-GPT-2 byte character")),
    };
    Ok(u8::try_from(byte)?)
}

fn decode_byte(token: &str) -> Result<u8> {
    let Some(hex) = token
        .strip_prefix("<0x")
        .and_then(|value| value.strip_suffix('>'))
        .filter(|value| value.len() == 2 && value.bytes().all(|byte| byte.is_ascii_hexdigit()))
    else {
        return Err(invalid("byte token requires exact <0xHH> notation"));
    };
    Ok(u8::from_str_radix(hex, 16)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use bonsai_gguf::MetadataValue;

    #[test]
    fn compact_entry_offset_bounds_and_piece_slicing() -> Result<()> {
        assert_eq!(size_of::<Entry>(), 8);
        assert!(MAX_VOCABULARY_BYTES <= usize::try_from(u32::MAX)?);

        let metadata = Metadata::from([
            ("tokenizer.ggml.model".to_owned(), "gpt2".into()),
            ("tokenizer.ggml.pre".to_owned(), "qwen35".into()),
            (
                "tokenizer.ggml.tokens".to_owned(),
                vec!["<unk>", "Ġhi", "", "<|eos|>", "<0xFF>"].into(),
            ),
            (
                "tokenizer.ggml.token_type".to_owned(),
                vec![2_i32, 1, 5, 3, 6].into(),
            ),
        ]);
        let vocab = Vocabulary::from_metadata(&metadata, 5)?;
        assert_eq!(vocab.vocab_size(), 5);
        assert!(vocab.piece(0).is_err());
        assert_eq!(vocab.piece(1)?, b" hi");
        assert!(vocab.piece(2).is_err());
        assert_eq!(vocab.piece(3)?, b"<|eos|>");
        assert!(vocab.is_control(3)?);
        assert_eq!(vocab.piece(4)?, &[0xff]);
        assert!(vocab.piece(5).is_err());
        assert!(vocab.piece(u32::MAX).is_err());

        let max_chunks = MAX_VOCABULARY_BYTES / MAX_PIECE_BYTES;
        let at_limit = Metadata::from([
            ("tokenizer.ggml.model".to_owned(), "gpt2".into()),
            ("tokenizer.ggml.pre".to_owned(), "qwen35".into()),
            (
                "tokenizer.ggml.tokens".to_owned(),
                vec!["a".repeat(MAX_PIECE_BYTES); max_chunks].into(),
            ),
            (
                "tokenizer.ggml.token_type".to_owned(),
                MetadataValue::Array(MetadataArray::I32(vec![4; max_chunks])),
            ),
        ]);
        let full = Vocabulary::from_metadata(&at_limit, max_chunks)?;
        assert_eq!(
            full.piece(u32::try_from(max_chunks - 1)?)?.len(),
            MAX_PIECE_BYTES
        );

        let mut over_limit = at_limit;
        if let Some(MetadataValue::Array(MetadataArray::String(tokens))) =
            over_limit.get_mut("tokenizer.ggml.tokens")
        {
            tokens.push("b".to_owned());
        }
        if let Some(MetadataValue::Array(MetadataArray::I32(types))) =
            over_limit.get_mut("tokenizer.ggml.token_type")
        {
            types.push(4);
        }
        assert!(Vocabulary::from_metadata(&over_limit, max_chunks + 1).is_err());
        Ok(())
    }

    #[test]
    fn validated_vocabulary_entries_iterator_outlives_wrapper() -> Result<()> {
        let metadata = Metadata::from([
            ("tokenizer.ggml.model".to_owned(), "gpt2".into()),
            ("tokenizer.ggml.pre".to_owned(), "qwen35".into()),
            (
                "tokenizer.ggml.tokens".to_owned(),
                vec!["Ġhi", "<|eos|>"].into(),
            ),
            (
                "tokenizer.ggml.token_type".to_owned(),
                vec![1_i32, 3].into(),
            ),
        ]);
        let entries = {
            let validated = ValidatedVocabulary::from_metadata(&metadata, 2)?;
            validated.entries()
        };
        let collected: Vec<(&str, i32)> = entries.collect();
        assert_eq!(collected, [("Ġhi", 1), ("<|eos|>", 3)]);
        Ok(())
    }

    #[test]
    fn single_pass_vocabulary_rejects_empty_oversized_and_invalid_pieces() {
        let base = |tokens: Vec<&str>, types: Vec<i32>| {
            Metadata::from([
                ("tokenizer.ggml.model".to_owned(), "gpt2".into()),
                ("tokenizer.ggml.pre".to_owned(), "qwen35".into()),
                ("tokenizer.ggml.tokens".to_owned(), tokens.into()),
                ("tokenizer.ggml.token_type".to_owned(), types.into()),
            ])
        };
        assert!(Vocabulary::from_metadata(&base(vec![""], vec![1]), 1).is_err());
        assert!(Vocabulary::from_metadata(&base(vec![""], vec![3]), 1).is_err());
        assert!(Vocabulary::from_metadata(&base(vec!["<0xZZ>"], vec![6]), 1).is_err());
        let oversized_normal = "Ġ".repeat(MAX_PIECE_BYTES + 1);
        let over_meta = Metadata::from([
            ("tokenizer.ggml.model".to_owned(), "gpt2".into()),
            ("tokenizer.ggml.pre".to_owned(), "qwen35".into()),
            (
                "tokenizer.ggml.tokens".to_owned(),
                vec![oversized_normal].into(),
            ),
            ("tokenizer.ggml.token_type".to_owned(), vec![1_i32].into()),
        ]);
        assert!(Vocabulary::from_metadata(&over_meta, 1).is_err());
    }
}
