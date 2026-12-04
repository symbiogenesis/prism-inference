//! Persistent vocabulary transport over the selected production runtime.
//! All source schedules and predicates remain in the original adapters.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::Write as _;
use std::path::Path;
use std::sync::{Arc, Mutex, RwLock};

use bonsai_gguf::{MetadataArray, MetadataValue};
use bonsai_prism_runtime::tokenizer::gguf::GgufTokenizer;
use bonsai_prism_runtime::unicode::{codepoint_to_utf8, codepoints_from_utf8};
use serde_json::{Value, json};

use super::super::engine::Engine;
use super::super::llama_grammar::{array, exact_fields, field, uint};
use super::super::model_session::{self as native, Reply};
use super::super::{Result, invalid};

pub(in super::super) struct RustState {
    resources: RwLock<Resources>,
    transcript: Mutex<Transcript>,
    directory: std::path::PathBuf,
}

struct Resources {
    models: HashMap<u64, Arc<GgufTokenizer>>,
    contexts: HashMap<u64, Arc<GgufTokenizer>>,
    next: u64,
    closed: bool,
}

struct Transcript {
    requests: u64,
    request_bytes: usize,
    response_bytes: usize,
    input: File,
    output: File,
}

#[derive(Clone)]
pub(in super::super) enum Client {
    Native(native::Client),
    Rust(Arc<RustState>),
}

pub(in super::super) enum ModelSession {
    Native(native::ModelSession),
    Rust(Arc<RustState>),
}

fn boolean(value: &Value, key: &str) -> Result<bool> {
    field(value, key)?
        .as_bool()
        .ok_or_else(|| invalid(format!("vocabulary {key} must be BOOL")))
}

fn hex(bytes: &[u8]) -> String {
    const_hex::encode(bytes)
}

fn unhex(value: &Value) -> Result<Vec<u8>> {
    let input = value
        .as_str()
        .ok_or_else(|| invalid("vocabulary input must be hex text"))?;
    if input.len() > 2 * 1024 * 1024
        || input.len() % 2 != 0
        || !input
            .bytes()
            .all(|value| value.is_ascii_digit() || (b'a'..=b'f').contains(&value))
    {
        return Err(invalid("vocabulary hex outside bounds"));
    }
    Ok(const_hex::decode(input)?)
}

impl ModelSession {
    pub(in super::super) fn open(engine: &Engine, name: &str) -> Result<Option<Self>> {
        if let Some(session) = native::ModelSession::open(engine, name)? {
            return Ok(Some(Self::Native(session)));
        }
        let directory = engine.evidence_path(name)?;
        Ok(Some(Self::Rust(Arc::new(RustState {
            resources: RwLock::new(Resources {
                models: HashMap::new(),
                contexts: HashMap::new(),
                next: 1,
                closed: false,
            }),
            transcript: Mutex::new(Transcript {
                requests: 0,
                request_bytes: 0,
                response_bytes: 0,
                input: File::create(directory.join("requests.jsonl"))?,
                output: File::create(directory.join("responses.jsonl"))?,
            }),
            directory,
        }))))
    }

    pub(in super::super) fn client(&self) -> Client {
        match self {
            Self::Native(session) => Client::Native(session.client()),
            Self::Rust(state) => Client::Rust(Arc::clone(state)),
        }
    }

    pub(in super::super) fn finish(self) -> Result<()> {
        match self {
            Self::Native(session) => session.finish(),
            Self::Rust(state) => {
                let mut resources = state
                    .resources
                    .write()
                    .map_err(|_| invalid("Rust vocabulary resources lock poisoned"))?;
                if !resources.models.is_empty()
                    || !resources.contexts.is_empty()
                    || resources.closed
                {
                    return Err(invalid(
                        "Rust vocabulary session has live handles or is closed",
                    ));
                }
                resources.closed = true;
                let path = state.directory.join("session.json");
                let requests = state.transcript()?.requests;
                let record = serde_json::to_vec_pretty(
                    &json!({"SchemaVersion":1,"Runtime":"safe-rust-production-vocabulary","Requests":requests,"Completed":true}),
                )?;
                drop(resources);
                fs::write(path, record)?;
                Ok(())
            }
        }
    }
}

impl Client {
    pub(in super::super) fn call(
        &self,
        worker: u32,
        operation: Value,
        progress: Option<fn(f32) -> bool>,
    ) -> Result<Reply> {
        match self {
            Self::Native(client) => client.call(worker, operation, progress),
            Self::Rust(state) => {
                if worker >= 16 || progress.is_some() {
                    return Err(invalid(
                        "Rust vocabulary session worker/callback unsupported",
                    ));
                }
                state.call(worker, &operation)
            }
        }
    }
}

impl RustState {
    fn transcript(&self) -> Result<std::sync::MutexGuard<'_, Transcript>> {
        self.transcript
            .lock()
            .map_err(|_| invalid("Rust vocabulary transcript lock poisoned"))
    }

    fn call(&self, worker: u32, operation: &Value) -> Result<Reply> {
        if let Some(
            op @ ("vocab-tokenize"
            | "vocab-detokenize"
            | "raw-vocab-detokenize"
            | "unicode-encode"
            | "unicode-decode"),
        ) = operation.get("Op").and_then(Value::as_str)
        {
            // Pure batches share immutable tokenizers. Keep the resource guard
            // through logging so release and finish wait for complete exchanges.
            let resources = self
                .resources
                .read()
                .map_err(|_| invalid("Rust vocabulary resources lock poisoned"))?;
            self.exchange(worker, operation, resources.closed, || {
                resources.batch(operation, op)
            })
        } else {
            let mut resources = self
                .resources
                .write()
                .map_err(|_| invalid("Rust vocabulary resources lock poisoned"))?;
            self.exchange(worker, operation, resources.closed, || {
                resources.execute(operation)
            })
        }
    }

    fn exchange(
        &self,
        worker: u32,
        operation: &Value,
        closed: bool,
        execute: impl FnOnce() -> Result<Value>,
    ) -> Result<Reply> {
        let request = {
            let mut transcript = self.transcript()?;
            if closed || transcript.requests >= 65536 {
                return Err(invalid("Rust vocabulary session is closed or exhausted"));
            }
            transcript.request(worker, operation)?
        };
        let value = execute()?;
        let frame = serde_json::to_vec(&json!({"Id":request,"Result":value}))?;
        // Concurrent replies retain their request identity and are logged in
        // completion order, as in the native transport.
        self.transcript()?.response(&frame)?;
        Ok(Reply {
            value,
            progress: Vec::new(),
        })
    }
}

impl Transcript {
    fn request(&mut self, worker: u32, operation: &Value) -> Result<u64> {
        self.requests += 1;
        let request = self.requests;
        let frame =
            serde_json::to_vec(&json!({"Id":request,"Worker":worker,"Operation":operation}))?;
        if frame.len() > 16 * 1024 * 1024 || self.request_bytes + frame.len() > 64 * 1024 * 1024 {
            return Err(invalid(
                "Rust vocabulary request frame/stream bound exceeded",
            ));
        }
        self.request_bytes += frame.len();
        self.input.write_all(&frame)?;
        self.input.write_all(b"\n")?;
        Ok(request)
    }

    fn response(&mut self, frame: &[u8]) -> Result<()> {
        if frame.len() > 16 * 1024 * 1024 || self.response_bytes + frame.len() > 64 * 1024 * 1024 {
            return Err(invalid(
                "Rust vocabulary response frame/stream bound exceeded",
            ));
        }
        self.response_bytes += frame.len();
        self.output.write_all(frame)?;
        self.output.write_all(b"\n")?;
        Ok(())
    }
}

impl Resources {
    fn handle(&mut self) -> Result<u64> {
        if self.next > 1_000_000 || self.models.len() + self.contexts.len() >= 256 {
            return Err(invalid("Rust vocabulary handles exceed bound"));
        }
        let value = self.next;
        self.next += 1;
        Ok(value)
    }

    fn execute(&mut self, operation: &Value) -> Result<Value> {
        let op = field(operation, "Op")?
            .as_str()
            .ok_or_else(|| invalid("vocabulary operation name missing"))?;
        match op {
            "backend-init" | "backend-free" => {
                exact_fields(operation, &["Op"])?;
                Ok(Value::Null)
            }
            "hardware-concurrency" => {
                exact_fields(operation, &["Op"])?;
                Ok(json!({"Count":std::thread::available_parallelism()?.get()}))
            }
            "model-load" => {
                exact_fields(
                    operation,
                    &["Op", "Path", "Base", "Params", "Overrides", "Progress"],
                )?;
                exact_fields(&operation["Overrides"], &["VocabOnly"])?;
                if operation["Overrides"]["VocabOnly"] != true
                    || operation["Base"] != "default"
                    || !operation["Params"].is_null()
                    || operation["Progress"] != false
                {
                    return Err(invalid(
                        "Rust vocabulary session requires vocabulary-only model load",
                    ));
                }
                let path = Path::new(
                    field(operation, "Path")?
                        .as_str()
                        .ok_or_else(|| invalid("vocabulary model path missing"))?,
                );
                if !path.is_absolute() {
                    return Err(invalid("vocabulary model path must be absolute"));
                }
                let metadata = super::super::engine_vocab::metadata(path)?;
                let Some(MetadataArray::String(tokens)) = metadata
                    .get("tokenizer.ggml.tokens")
                    .and_then(MetadataValue::as_array)
                else {
                    return Err(invalid("vocabulary token metadata missing"));
                };
                let tokenizer = Arc::new(GgufTokenizer::from_metadata(&metadata, tokens.len())?);
                let handle = self.handle()?;
                self.models.insert(handle, tokenizer);
                Ok(json!({"Model":handle}))
            }
            "context" => {
                exact_fields(operation, &["Op", "Model", "Params", "Overrides"])?;
                if !operation["Params"].is_null()
                    || !operation["Overrides"].is_object()
                    || operation["Overrides"]
                        .as_object()
                        .is_some_and(|v| v.keys().any(|key| key != "Context"))
                {
                    return Err(invalid("Rust vocabulary context parameters unsupported"));
                }
                let model = self
                    .models
                    .get(&uint(operation, "Model")?)
                    .cloned()
                    .ok_or_else(|| invalid("unknown Rust vocabulary model handle"))?;
                let handle = self.handle()?;
                self.contexts.insert(handle, model);
                Ok(json!({"Context":handle}))
            }
            "vocab" => {
                exact_fields(operation, &["Op", "Model"])?;
                let model = self
                    .models
                    .get(&uint(operation, "Model")?)
                    .ok_or_else(|| invalid("unknown vocabulary handle"))?;
                Ok(
                    json!({"Count":model.vocab_size(),"Bos":model.bos_token().map_or(-1, i64::from),"Type":model.vocabulary_type()}),
                )
            }
            "release" => {
                exact_fields(operation, &["Op", "Kind", "Handle"])?;
                let table = match field(operation, "Kind")?.as_str() {
                    Some("model") => &mut self.models,
                    Some("context") => &mut self.contexts,
                    _ => return Err(invalid("Rust vocabulary release kind unsupported")),
                };
                table
                    .remove(&uint(operation, "Handle")?)
                    .ok_or_else(|| invalid("Rust vocabulary release handle missing"))?;
                Ok(Value::Null)
            }
            other => Err(invalid(format!(
                "Rust vocabulary session operation {other} unsupported"
            ))),
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Keep primitive request validation and per-item error framing together"
    )]
    fn batch(&self, operation: &Value, op: &str) -> Result<Value> {
        let key = match op {
            "vocab-tokenize" => {
                exact_fields(
                    operation,
                    &["Op", "Context", "InputsHex", "AddSpecial", "ParseSpecial"],
                )?;
                "InputsHex"
            }
            "vocab-detokenize" => {
                exact_fields(operation, &["Op", "Context", "TokenLists", "Special"])?;
                "TokenLists"
            }
            "raw-vocab-detokenize" => {
                exact_fields(
                    operation,
                    &[
                        "Op",
                        "Context",
                        "TokenLists",
                        "RemoveSpecial",
                        "UnparseSpecial",
                    ],
                )?;
                "TokenLists"
            }
            "unicode-encode" => {
                exact_fields(operation, &["Op", "CodePoints"])?;
                "CodePoints"
            }
            _ => {
                exact_fields(operation, &["Op", "InputsHex"])?;
                "InputsHex"
            }
        };
        let tokenizer = if op.starts_with("vocab-") || op == "raw-vocab-detokenize" {
            Some(
                self.contexts
                    .get(&uint(operation, "Context")?)
                    .ok_or_else(|| invalid("Rust vocabulary context missing"))?,
            )
        } else {
            None
        };
        let items = array(operation, key)?;
        if items.len() > 512 {
            return Err(invalid("Rust vocabulary batch exceeds512"));
        }
        let mut values = Vec::new();
        let mut errors = Vec::new();
        let mut supplied = 0;
        let mut returned = 0;
        for item in items {
            let result = (|| -> Result<Value> {
                let value = match op {
                    "unicode-encode" => json!(hex(&codepoint_to_utf8(u32::try_from(
                        item.as_u64()
                            .ok_or_else(|| invalid("Unicode point must be unsigned"))?
                    )?)?)),
                    "unicode-decode" => {
                        let bytes = unhex(item)?;
                        supplied += bytes.len();
                        json!(codepoints_from_utf8(&bytes)?)
                    }
                    "vocab-tokenize" => {
                        let bytes = unhex(item)?;
                        supplied += bytes.len();
                        json!(
                            tokenizer
                                .ok_or_else(|| invalid("tokenizer missing"))?
                                .encode(
                                    &bytes,
                                    boolean(operation, "AddSpecial")?,
                                    boolean(operation, "ParseSpecial")?
                                )?
                        )
                    }
                    _ => {
                        let tokens = item
                            .as_array()
                            .ok_or_else(|| invalid("vocabulary token list missing"))?;
                        if tokens.len() > 65536 {
                            return Err(invalid("vocabulary token list exceeds bound"));
                        }
                        supplied += tokens.len() * 4;
                        let tokens =
                            tokens
                                .iter()
                                .map(|id| {
                                    u32::try_from(id.as_u64().ok_or_else(|| {
                                        invalid("vocabulary token must be unsigned")
                                    })?)
                                    .map_err(Into::into)
                                })
                                .collect::<Result<Vec<_>>>()?;
                        let (remove, special) = if op == "vocab-detokenize" {
                            (false, boolean(operation, "Special")?)
                        } else {
                            (
                                boolean(operation, "RemoveSpecial")?,
                                boolean(operation, "UnparseSpecial")?,
                            )
                        };
                        json!(hex(&tokenizer
                            .ok_or_else(|| invalid("tokenizer missing"))?
                            .decode(&tokens, remove, special)?))
                    }
                };
                if supplied > 1024 * 1024 {
                    return Err(invalid("vocabulary supplied payload exceeds bound"));
                }
                returned += serde_json::to_vec(&value)?.len();
                if returned > 8 * 1024 * 1024 {
                    return Err(invalid("vocabulary returned payload exceeds bound"));
                }
                Ok(value)
            })();
            match result {
                Ok(value) => {
                    values.push(value);
                    errors.push(Value::Null);
                }
                Err(error) => {
                    values.push(Value::Null);
                    errors.push(json!({"Kind":"standard","Message":error.to_string()}));
                }
            }
        }
        Ok(json!({"Values":values,"Errors":errors}))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unicode_batch_runs_under_a_shared_resource_guard_and_retains_evidence() -> Result<()> {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos();
        let evidence = std::env::temp_dir().join(format!(
            "Prism-tokenizer-concurrent-{}-{nonce}",
            std::process::id()
        ));
        let engine = Engine::new(
            super::super::super::engine::Target::Rust,
            Some(evidence.clone()),
            None,
            None,
        )?;
        let session =
            ModelSession::open(&engine, "unicode")?.ok_or("Vocabulary session missing")?;
        let ModelSession::Rust(state) = &session else {
            return Err(invalid("Expected the Rust vocabulary session"));
        };
        let directory = state.directory.clone();
        let client = session.client();
        let operation = json!({"Op":"unicode-encode","CodePoints":[0,128_640]});
        let reply = std::thread::scope(|scope| -> Result<_> {
            let resources = state
                .resources
                .read()
                .map_err(|_| invalid("Rust vocabulary resources lock poisoned"))?;
            let (send, recv) = std::sync::mpsc::sync_channel(1);
            let batch_client = client.clone();
            let batch_operation = operation.clone();
            let worker = scope.spawn(move || {
                send.send(batch_client.call(1, batch_operation, None))
                    .map_err(|_| invalid("Unicode batch result receiver closed"))
            });
            let reply = recv.recv_timeout(std::time::Duration::from_secs(5));
            drop(resources);
            worker
                .join()
                .map_err(|_| invalid("Unicode batch worker panicked"))??;
            reply?
        })?;
        let expected = json!({"Values":["00","f09f9a80"],"Errors":[null,null]});
        assert_eq!(reply.value, expected);
        session.finish()?;
        assert!(client.call(1, operation.clone(), None).is_err());
        drop(client);

        let request: Value = serde_json::from_slice(&fs::read(directory.join("requests.jsonl"))?)?;
        assert_eq!(request, json!({"Id":1,"Worker":1,"Operation":operation}));
        let response: Value =
            serde_json::from_slice(&fs::read(directory.join("responses.jsonl"))?)?;
        assert_eq!(response, json!({"Id":1,"Result":expected}));
        let receipt: Value = serde_json::from_slice(&fs::read(directory.join("session.json"))?)?;
        assert_eq!(receipt["Completed"], true);
        assert_eq!(receipt["Requests"], 1);
        fs::remove_dir_all(evidence)?;
        Ok(())
    }

    #[test]
    #[ignore = "requires immutable original vocabulary fixtures in PRISM_TOKENIZER_SOURCE"]
    fn focused_production_vocabulary_session() -> Result<()> {
        let source = std::env::var("PRISM_TOKENIZER_SOURCE")?;
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos();
        let evidence = std::env::temp_dir().join(format!(
            "Prism-tokenizer-session-{}-{nonce}",
            std::process::id()
        ));
        fs::create_dir(&evidence)?;
        let engine = Engine::new(
            super::super::super::engine::Target::Rust,
            Some(evidence),
            Some(source.clone().into()),
            None,
        )?;
        for name in ["gpt-2", "llama-spm", "aquila"] {
            let session =
                ModelSession::open(&engine, name)?.ok_or("Rust vocabulary session missing")?;
            let client = session.client();
            let call = |operation| -> Result<Value> { Ok(client.call(0, operation, None)?.value) };
            call(json!({"Op":"backend-init"}))?;
            let path = Path::new(&source).join(format!("models/ggml-vocab-{name}.gguf"));
            let model = call(json!({"Op":"model-load","Path":path,"Base":"default","Params":null,"Overrides":{"VocabOnly":true},"Progress":false}))?["Model"].as_u64().ok_or("model missing")?;
            let context = call(json!({"Op":"context","Model":model,"Params":null,"Overrides":{}}))?
                ["Context"]
                .as_u64()
                .ok_or("context missing")?;
            let encoded = call(
                json!({"Op":"vocab-tokenize","Context":context,"InputsHex":[hex(b"Hello world")],"AddSpecial":false,"ParseSpecial":false}),
            )?;
            assert_eq!(encoded["Errors"], json!([null]));
            let decoded = call(
                json!({"Op":"vocab-detokenize","Context":context,"TokenLists":encoded["Values"],"Special":true}),
            )?;
            assert_eq!(decoded["Values"], json!([hex(b"Hello world")]));
            if name == "llama-spm" {
                let encoded = call(
                    json!({"Op":"vocab-tokenize","Context":context,"InputsHex":["80"],"AddSpecial":false,"ParseSpecial":true}),
                )?;
                assert_eq!(encoded["Errors"], json!([null]));
                let decoded = call(
                    json!({"Op":"vocab-detokenize","Context":context,"TokenLists":encoded["Values"],"Special":true}),
                )?;
                assert_eq!(decoded["Values"], json!(["80"]));
            }
            assert_eq!(
                call(json!({"Op":"unicode-decode","InputsHex":["c080","edb080"]}))?["Values"],
                json!([[0], [0xdc00]])
            );
            call(json!({"Op":"release","Kind":"context","Handle":context}))?;
            call(json!({"Op":"release","Kind":"model","Handle":model}))?;
            call(json!({"Op":"backend-free"}))?;
            session.finish()?;
        }
        Ok(())
    }
}
