#![forbid(unsafe_code)]
//! Focused end-to-end plain-text tokenizer composition regressions.

#[path = "support/tokenization_fixture.rs"]
mod tokenization_fixture;

#[path = "tokenizer/bpe.rs"]
mod bpe;
#[cfg(feature = "cli")]
#[path = "tokenizer/cli_capabilities.rs"]
mod cli_capabilities;
#[cfg(feature = "cli")]
#[path = "tokenizer/cli_tokenize.rs"]
mod cli_tokenize;
#[path = "tokenizer/grammar_runtime.rs"]
mod grammar_runtime;
#[cfg(feature = "cli")]
#[path = "tokenizer/jinja_capabilities.rs"]
mod jinja_capabilities;
#[path = "tokenizer/pretokenizer.rs"]
mod pretokenizer;
#[path = "tokenizer/prompt_input.rs"]
mod prompt_input;
#[path = "tokenizer/qwen4_reference.rs"]
mod qwen4_reference;
#[path = "tokenizer/special_input.rs"]
mod special_input;
#[path = "tokenizer/special_tokens.rs"]
mod special_tokens;
#[cfg(feature = "cli")]
#[path = "tokenizer/token_client.rs"]
mod token_client;
#[path = "tokenizer/token_input.rs"]
mod token_input;
#[cfg(feature = "cli")]
#[path = "tokenizer/token_worker.rs"]
mod token_worker;
#[path = "tokenizer/tokenization.rs"]
mod tokenization;
#[path = "tokenizer/vocabulary.rs"]
mod vocabulary;
#[path = "tokenizer/vocabulary_contract.rs"]
mod vocabulary_contract;

use bonsai_gguf::{Metadata, MetadataValue};
use bonsai_prism_runtime::Result;
use bonsai_prism_runtime::bpe::MAX_BPE_INPUT_BYTES;
use bonsai_prism_runtime::special_input::SpecialInputPolicy;
use bonsai_prism_runtime::special_tokens::SpecialTokens;
use bonsai_prism_runtime::tokenizer::Tokenizer;
use bonsai_prism_runtime::vocabulary::Vocabulary;

fn metadata() -> Result<Metadata> {
    let mut next = 256_u32;
    let mut tokens = (u8::MIN..=u8::MAX)
        .map(|byte| {
            let scalar = if (b'!'..=b'~').contains(&byte)
                || (0xa1..=0xac).contains(&byte)
                || (0xae..=0xff).contains(&byte)
            {
                u32::from(byte)
            } else {
                let scalar = next;
                next += 1;
                scalar
            };
            char::from_u32(scalar)
                .map(|character| character.to_string())
                .ok_or_else(|| "invalid fixture byte alphabet".into())
        })
        .collect::<Result<Vec<_>>>()?;
    tokens.extend(["ab", "a!", "<stop>", "<tag>"].map(str::to_owned));
    let mut kinds = vec![1_i32; 258];
    kinds.extend([3, 4]);
    Ok(Metadata::from([
        ("tokenizer.ggml.model".to_owned(), "gpt2".into()),
        ("tokenizer.ggml.pre".to_owned(), "qwen35".into()),
        ("tokenizer.ggml.tokens".to_owned(), tokens.into()),
        ("tokenizer.ggml.token_type".to_owned(), kinds.into()),
        (
            "tokenizer.ggml.merges".to_owned(),
            vec!["a b", "a !"].into(),
        ),
        (
            "tokenizer.ggml.bos_token_id".to_owned(),
            MetadataValue::U32(259),
        ),
        (
            "tokenizer.ggml.eos_token_id".to_owned(),
            MetadataValue::U32(258),
        ),
        ("tokenizer.ggml.add_bos_token".to_owned(), true.into()),
        ("tokenizer.ggml.add_eos_token".to_owned(), true.into()),
    ]))
}

fn decoded(vocabulary: &Vocabulary, tokens: &[u32]) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    for &token in tokens {
        bytes.extend_from_slice(vocabulary.piece(token)?);
    }
    Ok(bytes)
}

#[test]
fn text_encoding_respects_pretokenizer_boundaries_and_never_inserts_tokens() -> Result<()> {
    let tokenizer = Tokenizer::from_metadata(&metadata()?, 260)?;
    assert_eq!(
        tokenizer.encode("ab a!", 4, SpecialInputPolicy::Literal)?,
        [256, 32, 97, 33]
    );
    assert_eq!(tokenizer.encode("ab", 1, SpecialInputPolicy::Parse)?, [256]);
    assert!(
        tokenizer
            .encode("a!", 1, SpecialInputPolicy::Literal)
            .is_err()
    );
    assert_eq!(
        tokenizer.encode("", 0, SpecialInputPolicy::Literal)?,
        Vec::<u32>::new()
    );
    Ok(())
}

#[test]
fn text_encoding_specials_require_explicit_opt_in_and_preserve_surrounding_bytes() -> Result<()> {
    let values = metadata()?;
    let tokenizer = Tokenizer::from_metadata(&values, 260)?;
    let vocabulary = Vocabulary::from_metadata(&values, 260)?;
    let text = "ab<stop><tag>a!";
    let parsed = tokenizer.encode(text, 5, SpecialInputPolicy::Parse)?;
    assert_eq!(parsed, [256, 258, 259, 97, 33]);
    assert_eq!(decoded(&vocabulary, &parsed)?, text.as_bytes());
    let literal = tokenizer.encode(text, text.len(), SpecialInputPolicy::Literal)?;
    assert!(!literal.contains(&258));
    assert!(!literal.contains(&259));
    assert_eq!(decoded(&vocabulary, &literal)?, text.as_bytes());
    assert!(
        tokenizer
            .encode(text, 4, SpecialInputPolicy::Parse)
            .is_err()
    );
    // A rejected call must not retain a partial token stream or mutate rules.
    assert_eq!(
        tokenizer.encode(text, 5, SpecialInputPolicy::Parse)?,
        parsed
    );
    Ok(())
}

#[test]
fn text_encoding_windowed_specials_preserve_ids_bounds_and_failure_precedence() -> Result<()> {
    let values = metadata()?;
    let tokenizer = Tokenizer::from_metadata(&values, 260)?;
    let vocabulary = Vocabulary::from_metadata(&values, 260)?;
    for offset in 0..8 {
        let prefix = "ab ".repeat(1364) + &"x".repeat(offset);
        let suffix = "\u{3bb}\u{1f980}ab a!";
        let text = format!("{prefix}<stop><tag>{suffix}");
        let mut expected = tokenizer.encode(&prefix, prefix.len(), SpecialInputPolicy::Literal)?;
        expected.extend([258, 259]);
        expected.extend(tokenizer.encode(suffix, suffix.len(), SpecialInputPolicy::Literal)?);
        let actual = tokenizer.encode(&text, expected.len(), SpecialInputPolicy::Parse)?;
        assert_eq!(actual, expected);
        assert_eq!(decoded(&vocabulary, &actual)?, text.as_bytes());
        assert!(
            tokenizer
                .encode(&text, expected.len() - 1, SpecialInputPolicy::Parse)
                .is_err_and(|error| error.is::<bonsai_prism_runtime::TokenLimitExceeded>())
        );
        assert_eq!(
            tokenizer.encode(&text, expected.len(), SpecialInputPolicy::Parse)?,
            expected
        );
    }
    // Segmentation rejects a full-input bound before a zero token allowance.
    // Windowed recognition must not expose partial encoding or change that order.
    let too_many = "<stop>".repeat(65_537);
    assert!(
        tokenizer
            .encode(&too_many, 0, SpecialInputPolicy::Parse)
            .is_err_and(|error| !error.is::<bonsai_prism_runtime::TokenLimitExceeded>())
    );
    assert_eq!(
        tokenizer.encode("<stop><tag>ab", 3, SpecialInputPolicy::Parse)?,
        [258, 259, 256]
    );
    Ok(())
}

#[test]
fn text_token_capacity_is_typed_without_reclassifying_byte_safety_limits() -> Result<()> {
    let values = metadata()?;
    let tokenizer = Tokenizer::from_metadata(&values, 260)?;
    let special = SpecialTokens::from_metadata(&values, 260)?;
    for (text, limit) in [("a!", 1), ("<stop><tag>", 1)] {
        assert!(
            tokenizer
                .encode(text, limit, SpecialInputPolicy::Parse)
                .is_err_and(|error| error.is::<bonsai_prism_runtime::TokenLimitExceeded>())
        );
    }
    assert!(
        tokenizer
            .encode_with_special_tokens("", 1, SpecialInputPolicy::Parse, &special)
            .is_err_and(|error| error.is::<bonsai_prism_runtime::TokenLimitExceeded>())
    );
    assert!(
        tokenizer
            .encode(
                &"a".repeat(MAX_BPE_INPUT_BYTES + 1),
                0,
                SpecialInputPolicy::Parse
            )
            .is_err_and(|error| !error.is::<bonsai_prism_runtime::TokenLimitExceeded>())
    );
    assert_eq!(tokenizer.encode("ab", 1, SpecialInputPolicy::Parse)?, [256]);
    Ok(())
}

#[test]
fn text_encoding_unicode_and_control_bytes_round_trip_with_bounded_output() -> Result<()> {
    let values = metadata()?;
    let tokenizer = Tokenizer::from_metadata(&values, 260)?;
    let vocabulary = Vocabulary::from_metadata(&values, 260)?;
    for text in [
        " café\n\t\0",
        "λ🦀 中文",
        "I'LL revise １２３.",
        "a\u{301}\u{85}\u{a0}",
    ] {
        for policy in [SpecialInputPolicy::Literal, SpecialInputPolicy::Parse] {
            let tokens = tokenizer.encode(text, text.len(), policy)?;
            assert_eq!(decoded(&vocabulary, &tokens)?, text.as_bytes());
            assert!(tokenizer.encode(text, 0, policy).is_err());
        }
    }
    assert!(
        tokenizer
            .encode(
                &"a".repeat(MAX_BPE_INPUT_BYTES + 1),
                usize::MAX,
                SpecialInputPolicy::Literal
            )
            .is_err()
    );
    Ok(())
}

#[test]
fn text_encoding_charges_piece_limits_across_special_boundaries() -> Result<()> {
    let tokenizer = Tokenizer::from_metadata(&metadata()?, 260)?;
    let text = "1".repeat(65_536) + "<stop>1";
    let error = tokenizer
        .encode(&text, text.len(), SpecialInputPolicy::Parse)
        .err()
        .ok_or("global piece limit must include all ordinary and special segments")?;
    assert!(error.to_string().contains("total piece count"), "{error}");
    let exact = "1".repeat(65_534) + "<stop>1";
    assert_eq!(
        tokenizer
            .encode(&exact, 65_536, SpecialInputPolicy::Parse)?
            .len(),
        65_536
    );
    assert!(
        tokenizer
            .encode(&(exact + "1"), 65_537, SpecialInputPolicy::Parse)
            .is_err_and(|error| error.to_string().contains("total piece count"))
    );
    Ok(())
}

#[test]
fn text_encoding_keeps_unequal_pieces_independent_across_special_boundaries() -> Result<()> {
    let tokenizer = Tokenizer::from_metadata(&metadata()?, 260)?;
    let text = "abababab1a<stop>ab ab1";
    let expected = [256, 256, 256, 256, 49, 97, 258, 256, 32, 256, 49];
    assert_eq!(
        tokenizer.encode(text, expected.len(), SpecialInputPolicy::Parse)?,
        expected
    );
    assert!(
        tokenizer
            .encode(text, expected.len() - 1, SpecialInputPolicy::Parse)
            .is_err()
    );
    assert_eq!(
        tokenizer.encode(text, usize::MAX, SpecialInputPolicy::Parse)?,
        expected
    );
    Ok(())
}

#[test]
fn repeated_piece_preparation_preserves_special_boundaries_unicode_and_limits() -> Result<()> {
    let values = metadata()?;
    let tokenizer = Tokenizer::from_metadata(&values, 260)?;
    let vocabulary = Vocabulary::from_metadata(&values, 260)?;
    let unit = "ab ab ab<stop>ab ab 🌱 🌱";
    let text = unit.repeat(16);
    let expected_unit = [
        256, 32, 256, 32, 256, 258, 256, 32, 256, 32, 240, 159, 140, 177, 32, 240, 159, 140, 177,
    ];
    let expected = expected_unit.repeat(16);
    assert_eq!(
        tokenizer.encode(&text, expected.len(), SpecialInputPolicy::Parse)?,
        expected
    );
    assert_eq!(decoded(&vocabulary, &expected)?, text.as_bytes());
    assert!(
        tokenizer
            .encode(&text, expected.len() - 1, SpecialInputPolicy::Parse)
            .is_err_and(|error| error.is::<bonsai_prism_runtime::TokenLimitExceeded>())
    );
    assert_eq!(
        tokenizer.encode(&text, expected.len(), SpecialInputPolicy::Parse)?,
        expected
    );
    let literal = tokenizer.encode(&text, text.len(), SpecialInputPolicy::Literal)?;
    assert!(!literal.contains(&258));
    assert_eq!(decoded(&vocabulary, &literal)?, text.as_bytes());
    Ok(())
}

#[test]
fn model_insertion_requires_explicit_true_flags_and_encode_stays_unchanged() -> Result<()> {
    for beginning in [None, Some(false), Some(true)] {
        for end in [None, Some(false), Some(true)] {
            let mut values = metadata()?;
            for (key, flag) in [
                ("tokenizer.ggml.add_bos_token", beginning),
                ("tokenizer.ggml.add_eos_token", end),
            ] {
                values.remove(key);
                if let Some(flag) = flag {
                    values.insert(key.to_owned(), flag.into());
                }
            }
            let tokenizer = Tokenizer::from_metadata(&values, 260)?;
            let special_tokens = SpecialTokens::from_metadata(&values, 260)?;
            let mut expected = Vec::new();
            if beginning == Some(true) {
                expected.push(259);
            }
            expected.push(256);
            if end == Some(true) {
                expected.push(258);
            }
            assert_eq!(
                tokenizer.encode_with_special_tokens(
                    "ab",
                    expected.len(),
                    SpecialInputPolicy::Literal,
                    &special_tokens,
                )?,
                expected
            );
            assert!(
                tokenizer
                    .encode_with_special_tokens(
                        "ab",
                        expected.len() - 1,
                        SpecialInputPolicy::Literal,
                        &special_tokens,
                    )
                    .is_err()
            );
            assert_eq!(
                tokenizer.encode("ab", 1, SpecialInputPolicy::Literal)?,
                [256]
            );
        }
    }
    Ok(())
}

#[test]
fn model_insertion_charges_both_boundaries_to_the_exact_output_limit() -> Result<()> {
    let values = metadata()?;
    let tokenizer = Tokenizer::from_metadata(&values, 260)?;
    let special_tokens = SpecialTokens::from_metadata(&values, 260)?;
    for limit in 0..3 {
        assert!(
            tokenizer
                .encode_with_special_tokens(
                    "ab",
                    limit,
                    SpecialInputPolicy::Literal,
                    &special_tokens
                )
                .is_err()
        );
    }
    for limit in [3, usize::MAX] {
        assert_eq!(
            tokenizer.encode_with_special_tokens(
                "ab",
                limit,
                SpecialInputPolicy::Literal,
                &special_tokens,
            )?,
            [259, 256, 258]
        );
    }
    Ok(())
}

#[test]
fn model_insertion_handles_empty_input_with_and_without_declared_boundaries() -> Result<()> {
    let mut values = metadata()?;
    let tokenizer = Tokenizer::from_metadata(&values, 260)?;
    let special_tokens = SpecialTokens::from_metadata(&values, 260)?;
    for policy in [SpecialInputPolicy::Literal, SpecialInputPolicy::Parse] {
        assert_eq!(
            tokenizer.encode_with_special_tokens("", 2, policy, &special_tokens)?,
            [259, 258]
        );
        assert!(
            tokenizer
                .encode_with_special_tokens("", 1, policy, &special_tokens)
                .is_err()
        );
    }
    values.remove("tokenizer.ggml.add_bos_token");
    values.remove("tokenizer.ggml.add_eos_token");
    let special_tokens = SpecialTokens::from_metadata(&values, 260)?;
    assert_eq!(
        tokenizer.encode_with_special_tokens(
            "",
            0,
            SpecialInputPolicy::Literal,
            &special_tokens
        )?,
        Vec::<u32>::new()
    );
    Ok(())
}

#[test]
fn model_insertion_preserves_parsed_boundary_duplicates_and_literal_policy() -> Result<()> {
    let values = metadata()?;
    let tokenizer = Tokenizer::from_metadata(&values, 260)?;
    let special_tokens = SpecialTokens::from_metadata(&values, 260)?;
    let text = "<tag>ab<stop>";
    assert_eq!(
        tokenizer.encode_with_special_tokens(
            text,
            5,
            SpecialInputPolicy::Parse,
            &special_tokens
        )?,
        [259, 259, 256, 258, 258]
    );
    let literal = tokenizer.encode(text, text.len(), SpecialInputPolicy::Literal)?;
    let mut expected = vec![259];
    expected.extend_from_slice(&literal);
    expected.push(258);
    assert_eq!(
        tokenizer.encode_with_special_tokens(
            text,
            expected.len(),
            SpecialInputPolicy::Literal,
            &special_tokens,
        )?,
        expected
    );
    Ok(())
}

#[test]
fn model_insertion_retains_both_boundaries_when_bos_and_eos_alias() -> Result<()> {
    let mut values = metadata()?;
    values.insert(
        "tokenizer.ggml.bos_token_id".to_owned(),
        MetadataValue::U32(258),
    );
    let tokenizer = Tokenizer::from_metadata(&values, 260)?;
    let special_tokens = SpecialTokens::from_metadata(&values, 260)?;
    assert_eq!(
        tokenizer.encode_with_special_tokens(
            "",
            2,
            SpecialInputPolicy::Literal,
            &special_tokens
        )?,
        [258, 258]
    );
    assert_eq!(
        tokenizer.encode_with_special_tokens(
            "<stop>",
            3,
            SpecialInputPolicy::Parse,
            &special_tokens,
        )?,
        [258, 258, 258]
    );
    Ok(())
}

#[test]
fn ordinary_encoding_does_not_require_the_model_insertion_contract() -> Result<()> {
    let mut values = metadata()?;
    values.remove("tokenizer.ggml.eos_token_id");
    values.insert(
        "tokenizer.ggml.add_bos_token".to_owned(),
        MetadataValue::U32(1),
    );
    let tokenizer = Tokenizer::from_metadata(&values, 260)?;
    assert_eq!(
        tokenizer.encode("ab", 1, SpecialInputPolicy::Literal)?,
        [256]
    );
    assert!(SpecialTokens::from_metadata(&values, 260).is_err());
    Ok(())
}

#[test]
fn model_insertion_rejects_different_validated_vocabulary_sizes() -> Result<()> {
    let values = metadata()?;
    let tokenizer = Tokenizer::from_metadata(&values, 260)?;
    for vocab_size in [261, 262] {
        let special_tokens = SpecialTokens::from_metadata(&values, vocab_size)?;
        assert!(
            tokenizer
                .encode_with_special_tokens("", 2, SpecialInputPolicy::Literal, &special_tokens)
                .is_err()
        );
    }
    Ok(())
}

#[test]
fn model_insertion_failure_does_not_retain_partial_output_or_rules() -> Result<()> {
    let values = metadata()?;
    let tokenizer = Tokenizer::from_metadata(&values, 260)?;
    let special_tokens = SpecialTokens::from_metadata(&values, 260)?;
    for text in ["ab<stop>", "a!"] {
        assert!(
            tokenizer
                .encode_with_special_tokens(text, 3, SpecialInputPolicy::Parse, &special_tokens)
                .is_err()
        );
        assert_eq!(
            tokenizer.encode_with_special_tokens(
                "ab",
                3,
                SpecialInputPolicy::Parse,
                &special_tokens,
            )?,
            [259, 256, 258]
        );
    }
    Ok(())
}
