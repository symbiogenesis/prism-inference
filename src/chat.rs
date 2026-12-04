//! Production chat template rendering built on the reusable Jinja runtime.
//!
//! MIT-licensed upstream contracts: `common/chat.cpp` at
//! `b87ca7225456b06b0975b8239c66b5aecf07e37c`, attribution in
//! `tools/prism/upstream/LICENSE`.
use crate::{
    Result, invalid,
    jinja::{PathSegment, Template},
};
use serde_json::{Value, json};
use std::{borrow::Cow, collections::BTreeMap};
#[path = "chat_legacy.rs"]
mod legacy;
#[path = "chat_message.rs"]
mod message;
pub use message::{ChatMessage, ContentPart, MessageDiff, ToolCall};
#[path = "chat_mapper.rs"]
mod mapper;
pub use mapper::map_captures;
#[path = "chat_json.rs"]
pub(crate) mod json;

/// Registered legacy formatter names in the source map's lexical order.
#[must_use]
pub const fn builtin_template_names() -> &'static [&'static str] {
    legacy::NAMES
}
/// Render a recognized legacy template name or detected template source.
///
/// # Errors
/// Returns an error for unrecognized formats or message/output bound violations.
pub fn render_legacy(source: &str, messages: &[Message], add_generation: bool) -> Result<String> {
    legacy::render(source, messages, add_generation)
}

/// A plain text chat turn.
#[derive(Clone, Debug)]
pub struct Message {
    /// Source role, such as system, user or assistant.
    pub role: String,
    /// Source content, preserving whitespace.
    pub content: String,
}
/// Parsed chat source and its observed role capability.
pub struct ChatTemplate {
    program: Template,
    bos: String,
    eos: String,
    supports_system: bool,
    map_developer: bool,
}
impl ChatTemplate {
    /// Parse the template and observe whether it consumes a system message.
    ///
    /// # Errors
    /// Returns an error for malformed or oversized template syntax.
    pub fn new(source: &str, bos: &str, eos: &str) -> Result<Self> {
        let program = Template::parse(source)?;
        let probe=program.execute(r#"{"messages":[{"role":"system","content":"System message"},{"role":"user","content":"User message"}],"tools":[],"bos_token":"","eos_token":"","add_generation_prompt":true}"#)?;
        let supports_system = probe.used(&[
            PathSegment::Key("messages".into()),
            PathSegment::Index(0),
            PathSegment::Key("content".into()),
        ]);
        Ok(Self {
            program,
            bos: bos.into(),
            eos: eos.into(),
            supports_system,
            map_developer: !source.contains("<|channel|>"),
        })
    }
    /// Render plain text turns using the source role workarounds.
    ///
    /// # Errors
    /// Returns an error for invalid values, a template exception, or resource bounds.
    pub fn render(&self, messages: &[Message], add_generation: bool) -> Result<String> {
        let messages = messages
            .iter()
            .map(|message| json!({"role":message.role,"content":message.content}))
            .collect();
        self.render_json(
            Value::Array(messages),
            add_generation,
            &Value::Object(serde_json::Map::new()),
        )
    }
    /// Render structured messages with additional template variables.
    ///
    /// # Errors
    /// Returns an error for invalid message shapes, a template exception or bounds.
    pub fn render_json(
        &self,
        messages: Value,
        add_generation: bool,
        extra: &Value,
    ) -> Result<String> {
        self.render_json_inner(Cow::Owned(messages), add_generation, extra)
    }

    pub(crate) fn render_json_borrowed(
        &self,
        messages: &Value,
        add_generation: bool,
        extra: &Value,
    ) -> Result<String> {
        self.render_json_inner(Cow::Borrowed(messages), add_generation, extra)
    }

    fn render_json_inner(
        &self,
        mut messages: Cow<'_, Value>,
        add_generation: bool,
        extra: &Value,
    ) -> Result<String> {
        let values = messages
            .as_array()
            .ok_or_else(|| invalid("chat messages must be an array"))?;
        if values.len() > 1024 {
            return Err(invalid("chat message count bound exceeded"));
        }
        let is_developer =
            |message: &Value| message.get("role").and_then(Value::as_str) == Some("developer");
        let map_developer = self.map_developer && values.iter().any(is_developer);
        let first_role = values
            .first()
            .and_then(|message| message.get("role"))
            .and_then(Value::as_str);
        let merge_system = !self.supports_system
            && (first_role == Some("system")
                || self.map_developer && first_role == Some("developer"));
        if map_developer || merge_system {
            let values = messages
                .to_mut()
                .as_array_mut()
                .ok_or_else(|| invalid("chat messages must be an array"))?;
            if map_developer {
                for message in &mut *values {
                    if is_developer(message) {
                        message["role"] = json!("system");
                    }
                }
            }
            if merge_system {
                let system = values.remove(0);
                if let Some(next) = values.first_mut() {
                    let before = system
                        .get("content")
                        .and_then(Value::as_str)
                        .ok_or_else(|| invalid("chat system content must be a string"))?;
                    let after = next
                        .get("content")
                        .and_then(Value::as_str)
                        .ok_or_else(|| invalid("chat content must be a string"))?;
                    next["content"] = json!(format!("{before}\n{after}"));
                }
            }
        }
        let bos = json!(self.bos);
        let eos = json!(self.eos);
        let enabled = Value::Bool(true);
        let mut variables = BTreeMap::from([
            ("messages", messages.as_ref()),
            ("bos_token", &bos),
            ("eos_token", &eos),
            ("enable_thinking", &enabled),
        ]);
        if add_generation {
            variables.insert("add_generation_prompt", &enabled);
        }
        let extra = extra
            .as_object()
            .ok_or_else(|| invalid("chat extra variables must be an object"))?;
        variables.extend(extra.iter().map(|(key, value)| (key.as_str(), value)));
        let result = self.program.execute(&serde_json::to_string(&variables)?)?;
        if let Some(error) = result.error {
            return Err(invalid(error));
        }
        String::from_utf8(result.bytes()).map_err(Into::into)
    }
}

#[cfg(test)]
mod tests {
    use super::{ChatTemplate, Result, json};

    #[test]
    fn borrowed_rendering_preserves_role_rewrites_and_overrides() -> Result<()> {
        let template = ChatTemplate::new(
            concat!(
                "{% for m in messages %}{% if m.role != 'system' %}",
                "{{ m.role }}:{{ m.content }}{% endif %}{% endfor %}",
                "{{ bos_token }}{% if add_generation_prompt is defined %}gen{% endif %}",
            ),
            "original",
            "",
        )?;
        let extra = json!({"bos_token":"!", "add_generation_prompt":false});
        for (messages, expected) in [
            (
                json!([{"role":"user", "content":"שלום\n\"hi\""}]),
                "user:שלום\n\"hi\"!gen",
            ),
            (
                json!([{"role":"developer", "content":"policy"},{"role":"user", "content":"prompt"}]),
                "user:policy\nprompt!gen",
            ),
        ] {
            assert_eq!(
                template.render_json_borrowed(&messages, false, &extra)?,
                expected
            );
            assert_eq!(template.render_json(messages, false, &extra)?, expected);
        }
        Ok(())
    }
}
