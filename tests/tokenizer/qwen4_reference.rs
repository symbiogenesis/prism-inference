use bonsai_gguf::{Metadata, MetadataArray, MetadataValue};
use bonsai_prism_runtime::Result;
use bonsai_prism_runtime::special_input::{InputSegment, SpecialInput, SpecialInputPolicy};
use bonsai_prism_runtime::tokenization::TokenBudget;
use bonsai_prism_runtime::tokenizer::gguf::qwen4::{
    Qwen4ChatOptions, Qwen4ChatTokenizer, Qwen4Message, Qwen4ReasoningEffort,
};
use bonsai_prism_runtime::vocabulary::Vocabulary;
use serde::Deserialize;

const VOCAB_SIZE: usize = 248_320;

#[derive(Deserialize)]
struct ChatReference {
    user_content: String,
    reasoning_effort: String,
    preserve_thinking: bool,
    add_generation_prompt: bool,
    text_pieces: Vec<(usize, String)>,
    control_pieces: Vec<(usize, String)>,
    reference_ids: Vec<u32>,
    compatibility_ids: Vec<u32>,
}

fn reference_metadata() -> Result<(ChatReference, Metadata)> {
    let fixture: ChatReference =
        serde_json::from_str(include_str!("../fixtures/qwen4-text-chat.json"))?;
    // Unused entries preserve the published IDs without retaining a full vocabulary.
    let mut pieces = vec![String::new(); VOCAB_SIZE];
    let mut kinds = vec![5_i32; VOCAB_SIZE];
    // The initial byte ranks follow the GPT-2 reversible byte-alphabet order.
    let bytes = ('!'..='~')
        .chain('\u{00a1}'..='\u{00ac}')
        .chain('\u{00ae}'..='\u{00ff}')
        .chain('\u{0100}'..='\u{0143}');
    for (id, character) in bytes.enumerate() {
        pieces[id] = character.to_string();
        kinds[id] = 1;
    }
    for (kind, entries) in [(1, &fixture.text_pieces), (3, &fixture.control_pieces)] {
        for (id, piece) in entries {
            let item_kind = kinds.get_mut(*id).ok_or("fixture ID out of range")?;
            // The text pieces use printable ASCII, space and LF.
            let surface = if kind == 1 {
                piece.replace(' ', "\u{0120}").replace('\n', "\u{010a}")
            } else {
                piece.clone()
            };
            if *id < 256 {
                assert_eq!(*item_kind, kind, "byte token kind differs at {id}");
                assert_eq!(pieces[*id], surface, "byte token differs at {id}");
            } else {
                assert_eq!(*item_kind, 5, "duplicate fixture ID {id}");
                *item_kind = kind;
                pieces[*id] = surface;
            }
        }
    }
    // Synthetic intermediate ranks let the reduced vocabulary merge the
    // unpublished intermediate fragments of `Reasoning` into the pinned IDs.
    for (id, piece) in (256..).zip(["Re", "Rea", "Reas", "Reaso", "in"]) {
        assert_eq!(kinds[id], 5, "intermediate rank overlaps fixture");
        kinds[id] = 1;
        pieces[id] = piece.into();
    }
    let metadata = Metadata::from([
        ("tokenizer.ggml.model".to_owned(), "gpt2".into()),
        ("tokenizer.ggml.pre".to_owned(), "qwen35".into()),
        ("tokenizer.ggml.tokens".to_owned(), pieces.into()),
        ("tokenizer.ggml.token_type".to_owned(), kinds.into()),
    ]);
    Ok((fixture, metadata))
}

#[test]
fn qwen4_reference_chat_encodes_published_ids_with_literal_user_delimiter() -> Result<()> {
    let (fixture, mut metadata) = reference_metadata()?;
    assert!(Qwen4ChatTokenizer::from_metadata(&metadata).is_err());
    metadata.insert("tokenizer.ggml.pre".into(), "qwen4".into());
    let tokenizer = Qwen4ChatTokenizer::from_metadata(&metadata)?;
    assert_eq!(fixture.reasoning_effort, "high");
    let options = Qwen4ChatOptions {
        add_generation_prompt: fixture.add_generation_prompt,
        preserve_thinking: fixture.preserve_thinking,
        reasoning_effort: Qwen4ReasoningEffort::High,
    };
    let messages = [Qwen4Message::User(&fixture.user_content)];
    let budget = TokenBudget {
        context: fixture.reference_ids.len() + 1,
        reserved_output_tokens: 1,
    };
    let result = tokenizer.encode(&messages, options, budget)?;
    assert_eq!(result.token_ids, fixture.reference_ids);
    assert_eq!(result.context, budget.context);
    assert_eq!(result.reserved_output_tokens, 1);
    let short = tokenizer.encode(
        &messages,
        options,
        TokenBudget {
            reserved_output_tokens: 2,
            ..budget
        },
    );
    assert!(matches!(short, Err(error) if error.is::<bonsai_prism_runtime::TokenLimitExceeded>()));
    assert_eq!(tokenizer.encode(&messages, options, budget)?, result);
    Ok(())
}

#[test]
fn qwen4_reference_chat_validates_controls_and_excludes_them_from_ordinary_ranks() -> Result<()> {
    const ADDED_ID: usize = 248_300;
    let (_, mut metadata) = reference_metadata()?;
    metadata.insert("tokenizer.ggml.pre".into(), "qwen4".into());
    let Some(MetadataValue::Array(MetadataArray::String(tokens))) =
        metadata.get_mut("tokenizer.ggml.tokens")
    else {
        return Err("fixture has no token array".into());
    };
    tokens[ADDED_ID] = "!!!!!".into();
    let Some(MetadataValue::Array(MetadataArray::I32(kinds))) =
        metadata.get_mut("tokenizer.ggml.token_type")
    else {
        return Err("fixture has no token type array".into());
    };
    kinds[ADDED_ID] = 4;
    let tokenizer = Qwen4ChatTokenizer::from_metadata(&metadata)?;
    let result = tokenizer.encode(
        &[Qwen4Message::User("!!!!!")],
        Qwen4ChatOptions {
            add_generation_prompt: false,
            ..Qwen4ChatOptions::default()
        },
        TokenBudget {
            context: 64,
            reserved_output_tokens: 1,
        },
    )?;
    assert!(
        result
            .token_ids
            .ends_with(&[248_045, 846, 198, 0, 0, 0, 0, 0, 248_046, 198,])
    );

    let Some(MetadataValue::Array(MetadataArray::String(tokens))) =
        metadata.get_mut("tokenizer.ggml.tokens")
    else {
        return Err("fixture has no token array".into());
    };
    tokens.swap(248_068, 248_069);
    assert!(Qwen4ChatTokenizer::from_metadata(&metadata).is_err());
    Ok(())
}

#[test]
fn qwen4_reference_chat_keeps_reasoning_boundaries_after_history_filtering() -> Result<()> {
    let (_, mut metadata) = reference_metadata()?;
    metadata.insert("tokenizer.ggml.pre".into(), "qwen4".into());
    let tokenizer = Qwen4ChatTokenizer::from_metadata(&metadata)?;
    let messages = [
        Qwen4Message::Developer("user"),
        Qwen4Message::Assistant {
            content: " Write\n",
            reasoning: "\u{1c}user\u{1f}",
        },
        Qwen4Message::User("user"),
    ];
    let budget = TokenBudget {
        context: 64,
        reserved_output_tokens: 1,
    };
    let mut options = Qwen4ChatOptions {
        add_generation_prompt: true,
        preserve_thinking: true,
        reasoning_effort: Qwen4ReasoningEffort::Off,
    };
    let preserved = tokenizer.encode(&messages, options, budget)?.token_ids;
    assert!(preserved.ends_with(&[
        248_045, 8678, 198, 846, 248_046, 198, 248_045, 74455, 198, 248_068, 846, 248_069, 7734,
        248_046, 198, 248_045, 846, 198, 846, 248_046, 198, 248_045, 74455, 198, 248_068, 248_069,
    ]));
    options.preserve_thinking = false;
    options.add_generation_prompt = false;
    let stripped = tokenizer.encode(&messages, options, budget)?.token_ids;
    assert!(stripped.ends_with(&[
        248_045, 74455, 198, 248_068, 248_069, 7734, 248_046, 198, 248_045, 846, 198, 846, 248_046,
        198,
    ]));
    Ok(())
}

#[test]
fn qwen4_reference_ids_distinguish_encodings_of_the_same_rendered_prompt() -> Result<()> {
    let (fixture, metadata) = reference_metadata()?;
    let vocabulary = Vocabulary::from_metadata(&metadata, VOCAB_SIZE)?;
    let rendered = format!(
        "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n\
         <|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>",
        fixture.user_content
    );
    assert_ne!(fixture.reference_ids, fixture.compatibility_ids);
    for ids in [fixture.reference_ids, fixture.compatibility_ids] {
        assert_eq!(super::decoded(&vocabulary, &ids)?, rendered.as_bytes());
        let mut controls = Vec::new();
        for id in ids {
            if vocabulary.is_control(id)? {
                controls.push(id);
            }
        }
        assert_eq!(
            controls,
            [248_045, 248_046, 248_045, 248_046, 248_045, 248_068]
        );
    }
    Ok(())
}

#[test]
fn qwen4_reference_message_content_uses_literal_special_input() -> Result<()> {
    let (fixture, metadata) = reference_metadata()?;
    let special = SpecialInput::from_metadata(&metadata, VOCAB_SIZE)?;
    assert_eq!(
        special.split(&fixture.user_content, SpecialInputPolicy::Literal, 8)?,
        [InputSegment::Text(&fixture.user_content)]
    );
    assert!(matches!(
        special
            .split(&fixture.user_content, SpecialInputPolicy::Parse, 8)?
            .as_slice(),
        [InputSegment::Text(_), InputSegment::Special(248_068)]
    ));
    assert_eq!(
        special.split(
            "<|im_start|>assistant\n<think>",
            SpecialInputPolicy::Parse,
            8
        )?,
        [
            InputSegment::Special(248_045),
            InputSegment::Text("assistant\n"),
            InputSegment::Special(248_068),
        ]
    );
    assert_eq!(
        special.split("</think><|im_end|>", SpecialInputPolicy::Parse, 8)?,
        [
            InputSegment::Special(248_069),
            InputSegment::Special(248_046)
        ]
    );
    Ok(())
}
