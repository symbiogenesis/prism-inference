//! Native Qwen 4 plain-text chat encoding for the published tokenizer protocol.
//!
//! The text protocol and rank rules follow Qwen/Qwen4-35B-A3B revision
//! `849378c8db0d4537b7c6731738147378729d8920`. The caller supplies the tokenizer
//! metadata and separately establishes its artifact identity. This API accepts
//! plain-text turns and emits token IDs directly from the protocol boundaries.

use std::collections::HashMap;

use bonsai_gguf::Metadata;

use super::super::charge_pieces;
use super::{GgufTokenizer, MergeScratch, text};
use crate::bpe::MAX_BPE_INPUT_BYTES;
use crate::pretokenizer::Qwen35PreTokenizer;
use crate::tokenization::{TokenBudget, TokenizationResult};
use crate::vocabulary::decode_character;
use crate::{Result, TokenLimitExceeded, invalid};

pub(super) const VOCAB_SIZE: usize = 248_320;
const FIRST_SPECIAL: usize = 248_044;
const MAX_MESSAGES: usize = 1024;
const MESSAGE_START: u32 = 248_045;
const MESSAGE_END: u32 = 248_046;
const THINK_START: u32 = 248_068;
const THINK_END: u32 = 248_069;

/// A turn in the Qwen 4 plain-text subset.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Qwen4Message<'a> {
    /// A system instruction.
    System(&'a str),
    /// An instruction encoded as a system turn.
    Developer(&'a str),
    /// Literal user text, preserving whitespace.
    User(&'a str),
    /// A historical assistant turn. Both fields lose outer whitespace.
    Assistant {
        /// Visible response text.
        content: &'a str,
        /// Separate reasoning text, which can be empty.
        reasoning: &'a str,
    },
}

/// Reasoning effort encoded in the leading system instruction.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Qwen4ReasoningEffort {
    /// Extended thinking.
    XHigh,
    /// Default thinking.
    #[default]
    High,
    /// Reduced thinking.
    Low,
    /// Prefill an empty think block for generation.
    Off,
}

impl Qwen4ReasoningEffort {
    const fn instruction(self) -> &'static str {
        match self {
            Self::XHigh => "Reasoning effort is set to xhigh.",
            Self::High => "Reasoning effort is set to high.",
            Self::Low => "Reasoning effort is set to low.",
            Self::Off => "Reasoning effort is set to off.",
        }
    }
}

/// Explicit Qwen 4 chat formatting options.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Qwen4ChatOptions {
    /// Add the assistant's generation prefix after the supplied turns.
    pub add_generation_prompt: bool,
    /// Keep historical reasoning before the last user turn.
    pub preserve_thinking: bool,
    /// Select the reasoning instruction and generation mode.
    pub reasoning_effort: Qwen4ReasoningEffort,
}

impl Default for Qwen4ChatOptions {
    fn default() -> Self {
        Self {
            add_generation_prompt: true,
            preserve_thinking: true,
            reasoning_effort: Qwen4ReasoningEffort::default(),
        }
    }
}

/// Immutable, opt-in Qwen 4 chat tokenizer built from GGUF metadata.
#[derive(Debug)]
pub struct Qwen4ChatTokenizer {
    tokenizer: GgufTokenizer,
}

impl Qwen4ChatTokenizer {
    /// Validate Qwen 4 tokenizer identity, ordinary ranks and chat controls.
    ///
    /// # Errors
    /// Rejects unsupported metadata, malformed vocabulary or missing canonical
    /// controls and byte tokens. Successful construction does not authenticate
    /// the full vocabulary as belonging to a particular release.
    pub fn from_metadata(metadata: &Metadata) -> Result<Self> {
        if text(metadata, "pre") != Some("qwen4") {
            return Err(invalid("Qwen 4 chat requires tokenizer.ggml.pre=qwen4"));
        }
        let tokenizer = GgufTokenizer::from_metadata(metadata, VOCAB_SIZE)?;
        for (id, spelling) in [
            (MESSAGE_START, "<|im_start|>"),
            (MESSAGE_END, "<|im_end|>"),
            (THINK_START, "<think>"),
            (THINK_END, "</think>"),
        ] {
            let index = usize::try_from(id)?;
            if tokenizer.tokens[index] != spelling || !matches!(tokenizer.types[index], 3 | 4) {
                return Err(invalid(format!("Qwen 4 chat control mismatch at ID {id}")));
            }
        }
        Ok(Self { tokenizer })
    }

    /// Encode the chat directly to IDs with an explicit context allowance.
    ///
    /// Message content and reasoning use ordinary BPE, including text spelling
    /// any delimiter. Only protocol framing contributes special IDs. The shared
    /// 1 MiB byte and 65,536 piece limits include framing, with up to 1024 turns.
    ///
    /// # Errors
    /// Rejects byte, piece or context bounds and allocation failures. An output
    /// capacity overflow has the concrete [`TokenLimitExceeded`] error type.
    pub fn encode(
        &self,
        messages: &[Qwen4Message<'_>],
        options: Qwen4ChatOptions,
        budget: TokenBudget,
    ) -> Result<TokenizationResult> {
        let limit = budget.prompt_token_limit()?;
        if messages.len() > MAX_MESSAGES {
            return Err(invalid("Qwen 4 chat message count exceeds limit"));
        }
        // Charge all supplied bytes, including trimmed and discarded reasoning.
        let input_bytes = messages.iter().try_fold(0, |total, &message| {
            let (content, reasoning) = match message {
                Qwen4Message::Assistant { content, reasoning } => (content, reasoning),
                Qwen4Message::System(text)
                | Qwen4Message::Developer(text)
                | Qwen4Message::User(text) => (text, ""),
            };
            charge_bytes(charge_bytes(total, content.len())?, reasoning.len())
        })?;
        let mut writer = ChatWriter {
            tokenizer: &self.tokenizer,
            ids: Vec::new(),
            scratch: MergeScratch::default(),
            limit,
            input_bytes,
            pieces: 0,
        };
        writer.start("system\n")?;
        writer.framing(options.reasoning_effort.instruction())?;
        writer.end()?;
        let last_user = messages
            .iter()
            .rposition(|m| matches!(m, Qwen4Message::User(_)));
        for (index, message) in messages.iter().enumerate() {
            match *message {
                Qwen4Message::System(text) | Qwen4Message::Developer(text) => {
                    writer.start("system\n")?;
                    writer.text(text)?;
                }
                Qwen4Message::User(text) => {
                    writer.start("user\n")?;
                    writer.text(text)?;
                }
                Qwen4Message::Assistant { content, reasoning } => {
                    writer.start("assistant\n")?;
                    writer.control(THINK_START)?;
                    if options.preserve_thinking || last_user.is_none_or(|user| index >= user) {
                        writer.text(trim_assistant(reasoning))?;
                    }
                    writer.control(THINK_END)?;
                    writer.text(trim_assistant(content))?;
                }
            }
            writer.end()?;
        }
        if options.add_generation_prompt {
            writer.start("assistant\n")?;
            writer.control(THINK_START)?;
            if options.reasoning_effort == Qwen4ReasoningEffort::Off {
                writer.control(THINK_END)?;
            }
        }
        Ok(TokenizationResult {
            token_ids: writer.ids,
            context: budget.context,
            reserved_output_tokens: budget.reserved_output_tokens,
        })
    }
}

struct ChatWriter<'a> {
    tokenizer: &'a GgufTokenizer,
    ids: Vec<u32>,
    scratch: MergeScratch,
    limit: usize,
    input_bytes: usize,
    pieces: usize,
}

impl ChatWriter<'_> {
    fn start(&mut self, role: &str) -> Result<()> {
        self.control(MESSAGE_START)?;
        self.framing(role)
    }

    fn end(&mut self) -> Result<()> {
        self.control(MESSAGE_END)?;
        self.framing("\n")
    }

    fn control(&mut self, id: u32) -> Result<()> {
        let spelling = &self.tokenizer.tokens[usize::try_from(id)?];
        self.input_bytes = charge_bytes(self.input_bytes, spelling.len())?;
        charge_pieces(&mut self.pieces, 1)?;
        if self.ids.len() == self.limit {
            return Err(TokenLimitExceeded.into());
        }
        self.ids.try_reserve(1)?;
        self.ids.push(id);
        Ok(())
    }

    fn framing(&mut self, text: &str) -> Result<()> {
        self.input_bytes = charge_bytes(self.input_bytes, text.len())?;
        self.text(text)
    }

    fn text(&mut self, text: &str) -> Result<()> {
        self.tokenizer.encode_qwen4_text(
            text,
            self.limit,
            &mut self.ids,
            &mut self.scratch,
            &mut self.pieces,
        )
    }
}

fn trim_assistant(text: &str) -> &str {
    // The reference's text trim includes four ASCII information separators.
    text.trim_matches(|ch: char| ch.is_whitespace() || matches!(ch, '\u{1c}'..='\u{1f}'))
}

fn charge_bytes(total: usize, bytes: usize) -> Result<usize> {
    total
        .checked_add(bytes)
        .filter(|&size| size <= MAX_BPE_INPUT_BYTES)
        .ok_or_else(|| invalid("Qwen 4 chat input exceeds byte limit"))
}

pub(super) fn validate_token(index: usize, token: &str, kind: i32) -> Result<()> {
    if kind == 1 {
        if index >= FIRST_SPECIAL || token.is_empty() {
            return Err(invalid("invalid Qwen 4 ordinary token rank or spelling"));
        }
        for ch in token.chars() {
            decode_character(ch)?;
        }
    } else if index < FIRST_SPECIAL && kind != 5 {
        return Err(invalid("Qwen 4 special token overlaps the ordinary ranks"));
    }
    Ok(())
}

pub(super) fn validate_bytes(lookup: &HashMap<String, u32>, alphabet: &[char; 256]) -> Result<()> {
    for &ch in alphabet {
        let mut bytes = [0; 4];
        let spelling: &str = ch.encode_utf8(&mut bytes);
        if !lookup.contains_key(spelling) {
            return Err(invalid("Qwen 4 is missing an ordinary byte token"));
        }
    }
    Ok(())
}

impl GgufTokenizer {
    pub(super) fn encode_qwen4_text(
        &self,
        text: &str,
        limit: usize,
        output: &mut Vec<u32>,
        scratch: &mut MergeScratch,
        pieces: &mut usize,
    ) -> Result<()> {
        let mut encoded = String::new();
        for piece in Qwen35PreTokenizer::new().pieces(text)? {
            let piece = piece?;
            charge_pieces(pieces, 1)?;
            if output.len() == limit {
                return Err(TokenLimitExceeded.into());
            }
            encoded.clear();
            encoded.try_reserve(piece.len() * 2)?;
            encoded.extend(
                piece
                    .bytes()
                    .map(|byte| self.byte_alphabet[usize::from(byte)]),
            );
            // The reference checks the whole ordinary piece before doing any
            // merges. If it misses, each adjacent span's token ID is its rank.
            if let Some(&id) = self.lookup.get(encoded.as_str()) {
                output.try_reserve(1)?;
                output.push(id);
            } else {
                output.try_reserve(piece.len())?;
                self.merge_with_scratch(&encoded, true, output, scratch)?;
                if output.len() > limit {
                    return Err(TokenLimitExceeded.into());
                }
            }
        }
        Ok(())
    }
}
