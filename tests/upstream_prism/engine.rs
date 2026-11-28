//! Production operation adapters; inputs and assertions remain in Rust.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use bonsai_prism_runtime::kernels::{matvec, row};
use bonsai_prism_runtime::model::Tensor;
use serde_json::Value;

use super::{Result, invalid};

// Leave the supervising runner time to collect evidence and reap the harness.
const BRIDGE_TIMEOUT: Duration = Duration::from_secs(90);

#[derive(Clone, Copy)]
pub(super) enum Target {
    Cpp,
    Rust,
    RustReference,
}

pub(super) struct Pq2Input {
    pub(super) k: usize,
    pub(super) m: usize,
    pub(super) n: usize,
    pub(super) packed: Vec<u8>,
    pub(super) activations: Vec<f32>,
}

pub(super) enum Request {
    Pq2(Pq2Input),
    Ptq1(Vec<[u8; 28]>),
}

type Outcome = std::result::Result<Vec<f32>, String>;

pub(super) enum Output {
    Pq2(Outcome),
    Ptq1(Vec<Outcome>),
}

pub(super) struct Engine {
    target: Target,
    evidence_directory: Option<PathBuf>,
    source_directory: Option<PathBuf>,
    asset_directory: Option<PathBuf>,
}

pub(super) struct ModelSessionSpec {
    pub(super) evidence_directory: PathBuf,
}

impl Engine {
    pub(super) const fn is_rust(&self) -> bool {
        matches!(self.target, Target::Rust)
    }

    pub(super) const fn has_evidence_directory(&self) -> bool {
        self.evidence_directory.is_some()
    }

    pub(super) const fn reasoning_provider(&self) -> &'static str {
        if matches!(self.target, Target::Rust) {
            "production-rust"
        } else {
            "independent-rust-state-machine; nativeReferenceReplay=false"
        }
    }

    pub(super) const fn grammar_parser_provider(&self) -> &'static str {
        if matches!(self.target, Target::Rust) {
            "production-rust"
        } else {
            "independent-rust-syntax-tree-and-lowering; nativeReferenceReplay=false"
        }
    }

    pub(super) fn new(
        target: Target,
        evidence_directory: Option<PathBuf>,
        source_directory: Option<PathBuf>,
        asset_directory: Option<PathBuf>,
    ) -> Result<Self> {
        if let Some(path) = &evidence_directory {
            if !path.is_absolute() {
                return Err(invalid("bridge evidence directory must be absolute"));
            }
            fs::create_dir_all(path)?;
        }
        let engine = Self {
            target,
            evidence_directory,
            source_directory,
            asset_directory,
        };
        if engine.source_directory.is_some() {
            let root = engine.source_path("")?;
            if !root.is_absolute() || !root.is_dir() {
                return Err(invalid(
                    "upstream source directory must be an existing absolute directory",
                ));
            }
        }
        if engine.asset_directory.is_some() {
            let root = engine.asset_path("")?;
            if !root.is_absolute() || !root.is_dir() {
                return Err(invalid(
                    "model asset directory must be an existing absolute directory",
                ));
            }
        }
        Ok(engine)
    }

    pub(super) fn source_path(&self, relative: &str) -> Result<PathBuf> {
        Self::relative_path(
            self.source_directory.as_deref(),
            relative,
            "--source-directory",
        )
    }

    pub(super) fn asset_path(&self, relative: &str) -> Result<PathBuf> {
        Self::relative_path(
            self.asset_directory.as_deref(),
            relative,
            "--asset-directory",
        )
    }

    fn relative_path(root: Option<&Path>, relative: &str, option: &str) -> Result<PathBuf> {
        let path = Path::new(relative);
        if path
            .components()
            .any(|component| !matches!(component, std::path::Component::Normal(_)))
        {
            return Err(invalid(
                "upstream asset path must contain only relative normal components",
            ));
        }
        Ok(root
            .ok_or_else(|| invalid(format!("selected source requires {option}")))?
            .join(path))
    }

    pub(super) fn evidence_path(&self, name: &str) -> Result<PathBuf> {
        if name.is_empty()
            || !name
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
        {
            return Err(invalid("invalid native evidence name"));
        }
        let evidence = self
            .evidence_directory
            .as_ref()
            .ok_or_else(|| invalid("native bridge evidence directory is missing"))?;
        let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let directory = evidence.join(format!("{name}-{}-{nonce}", std::process::id()));
        fs::create_dir(&directory)?;
        Ok(directory)
    }

    pub(super) fn model_session_spec(&self, name: &str) -> Result<Option<ModelSessionSpec>> {
        if matches!(self.target, Target::Rust) {
            return Ok(None);
        }
        Ok(Some(ModelSessionSpec {
            evidence_directory: self.evidence_path(
                &name
                    .chars()
                    .map(|character| {
                        if character.is_ascii_alphanumeric() {
                            character
                        } else {
                            '-'
                        }
                    })
                    .collect::<String>(),
            )?,
        }))
    }

    pub(super) fn execute(&self, _name: &str, requests: &[Request]) -> Result<Vec<Output>> {
        match self.target {
            Target::Cpp | Target::RustReference => super::reference_ggml::execute(requests),
            Target::Rust => Ok(requests.iter().map(rust_operation).collect()),
        }
    }

    // None denotes a missing Rust production API. The suite must report that
    // as a failed contract, never substitute a test-only implementation.
    pub(super) fn execute_common(&self, name: &str, request: &Value) -> Result<Option<Value>> {
        self.execute_common_with_timeout(name, request, BRIDGE_TIMEOUT)
    }

    pub(super) fn execute_common_with_timeout(
        &self,
        name: &str,
        request: &Value,
        timeout: Duration,
    ) -> Result<Option<Value>> {
        if timeout.is_zero() || timeout > Duration::from_hours(1) {
            return Err(invalid(
                "common bridge timeout must be positive and at most one hour",
            ));
        }
        let backend_request = request.as_object().is_some_and(|object| object.len() == 2)
            && request["SchemaVersion"] == 1
            && request["Operations"].as_array().is_some_and(|operations| {
                operations.len() == 1 && operations[0]["Kind"] == "backend-graph"
            });
        if timeout > BRIDGE_TIMEOUT
            && (!backend_request
                || std::env::var("GITHUB_ACTIONS").as_deref() != Ok("true")
                || std::env::var("GITHUB_REF").as_deref() != Ok("refs/heads/main"))
        {
            return Err(invalid(
                "extended graph-controller deadlines require the main CI backend lane",
            ));
        }
        if matches!(self.target, Target::Cpp) && super::reference_provider::handles(request) {
            return super::reference_provider::execute(request).map(Some);
        }
        if matches!(self.target, Target::RustReference) {
            return super::reference_provider::execute(request).map(Some);
        }
        if matches!(self.target, Target::Rust) {
            if let Some(response) = super::engine_schema::execute(request)? {
                return Ok(Some(response));
            }
            if let Some(response) = super::engine_unicode::execute(request)? {
                return Ok(Some(response));
            }
            if let Some(response) = super::mtmd_chunks::execute_runtime(request)? {
                return Ok(Some(response));
            }
            if let Some(response) = super::peg::execute(request)? {
                return Ok(Some(response));
            }
            if let Some(response) = super::gguf::execute_runtime(request)? {
                return Ok(Some(response));
            }
            if let Some(response) = super::quant_selection::execute_runtime(request)? {
                return Ok(Some(response));
            }
            if let Some(response) = super::optimizer::execute_runtime(request)? {
                return Ok(Some(response));
            }
            if let Some(response) = super::engine_runtime::execute(request)? {
                return Ok(Some(response));
            }
            if let Some(response) = super::reasoning_budget::execute_runtime(request)? {
                return Ok(Some(response));
            }
            if let Some(response) = super::sampling::execute_runtime(request)? {
                return Ok(Some(response));
            }
            if let Some(response) = super::batch_allocator::execute_runtime(request)? {
                return Ok(Some(response));
            }
            if let Some(response) = super::backend_ops::execute(request)? {
                return Ok(Some(response));
            }
            if let Some(response) = super::llama_grammar::execute_runtime(request)? {
                return Ok(Some(response));
            }
            if let Some(response) = super::jinja::execute(request)? {
                return Ok(Some(response));
            }
            if let Some(response) = super::chat_template::execute(request)? {
                return Ok(Some(response));
            }
            if let Some(response) = super::chat_peg::execute_operations(request)? {
                return Ok(Some(response));
            }
            return super::engine_vocab::execute(request);
        }
        let _ = (name, timeout);
        Err(invalid("unsupported common operation"))
    }

    pub(super) fn execute_codec(&self, name: &str, request: &Value) -> Result<Option<Value>> {
        match self.target {
            Target::Cpp => self.execute_common(name, request),
            Target::Rust => super::engine_codec::execute(request),
            Target::RustReference => super::reference_provider::execute(request).map(Some),
        }
    }
}

fn rust_operation(request: &Request) -> Output {
    match request {
        Request::Pq2(input) => {
            let tensor = Tensor {
                name: "upstream-pq2-weights".to_owned(),
                kind: 142,
                dimensions: vec![input.k, input.m],
                data: Arc::<[u8]>::from(input.packed.clone()).into(),
            };
            // The runtime CPU API takes one activation column per call.
            // Preserve all upstream N columns and the original output order.
            let mut values = Vec::with_capacity(input.m * input.n);
            for activation in input.activations.chunks_exact(input.k) {
                match matvec(&tensor, activation) {
                    Ok(column) => values.extend(column),
                    Err(error) => return Output::Pq2(Err(error.to_string())),
                }
            }
            Output::Pq2(Ok(values))
        }
        Request::Ptq1(blocks) => Output::Ptq1(
            blocks
                .iter()
                .map(|packed| {
                    row(
                        &Tensor {
                            name: "upstream-ptq1-block".to_owned(),
                            kind: 143,
                            dimensions: vec![128],
                            data: Arc::<[u8]>::from(*packed).into(),
                        },
                        0,
                    )
                    .map_err(|error| error.to_string())
                })
                .collect(),
        ),
    }
}
