use bonsai_gguf::Metadata;
use bonsai_prism_runtime::Result;
use bonsai_prism_runtime::special_input::{InputSegment, SpecialInput, SpecialInputPolicy};
use bonsai_prism_runtime::vocabulary::Vocabulary;
use serde::Deserialize;

const VOCAB_SIZE: usize = 248_320;

#[derive(Deserialize)]
struct ChatReference {
    user_content: String,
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
    for (kind, entries) in [(1, &fixture.text_pieces), (3, &fixture.control_pieces)] {
        for (id, piece) in entries {
            let item_kind = kinds.get_mut(*id).ok_or("fixture ID out of range")?;
            assert_eq!(*item_kind, 5, "duplicate fixture ID {id}");
            *item_kind = kind;
            // The text pieces use printable ASCII, space and LF.
            let surface = if kind == 1 {
                piece.replace(' ', "\u{0120}").replace('\n', "\u{010a}")
            } else {
                piece.clone()
            };
            *pieces.get_mut(*id).ok_or("fixture ID out of range")? = surface;
        }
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
