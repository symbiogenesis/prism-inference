#![forbid(unsafe_code)]
//! Explicit token and plain-text driver for the unqualified CPU reference engine.

use bonsai_prism_runtime::{
    Decoder, MAX_PREFILL_BLOCK_TOKENS, Result,
    graph::{KvCachePolicy, MAX_STATE_BYTES, Qwen35},
    kernels::{MatvecBackend, MatvecDiagnostics, MatvecFallbackReason, MatvecStatistics},
    model::{Model, ModelMetadata},
    prompt_input::read_prompt,
    runtime::{Cancellation, Finish, Generation, Limits, Prefill, Runtime},
    sampling::{FiniteLogits, Greedy, ReferenceSampler, Sampler, Sampling},
    special_input::SpecialInputPolicy,
    special_tokens::SpecialTokens,
    text_output::Utf8Output,
    token_input::read_tokens,
    tokenization::{
        SpecialTokenInsertion, TextTokenizationPolicy, TokenBudget, TokenizationSession,
    },
    tokenizer::Tokenizer,
    vocabulary::Vocabulary,
};
use serde_json::json;
use std::{
    collections::{BTreeMap, btree_map::Entry},
    io::Write,
    path::PathBuf,
    process::ExitCode,
    time::{Duration, Instant},
};

const USAGE: &str = "Native CPU reference; full-model parity and performance are unqualified.\n\
Usage: prism-inference --capabilities\n\
Reports versioned compiled support as one JSON record without loading a model.\n\
Build eligibility and graph contract IDs do not qualify a hardware profile.\n\
Usage: prism-inference --model <absolute-gguf-path> --bytes <u64>\n\
  --sha256 <64-hex> --memory-bytes <usize> --context <1..262144>\n\
  [--mode <generate|tokenize>]\n\
  [--checkpoint-bytes <usize>] [--max-tokens <usize>]\n\
  (--tokens <id,id,...> | --tokens-file <absolute-path|-> |\n\
   --prompt <utf8-text> | --prompt-file <absolute-path|->)\n\
  [--special-input <literal|parse>] [--insert-special <none|model>]\n\
  [--stop-tokens <id,id,...>] [--backend <auto|scalar|neon>]\n\
  [--timeout-seconds <1..3600>] [--output <tokens|text>]\n\
  [--state-bytes <usize>]\n\
  [--kv-cache <f16|rsq4|rsq4vf|rsq4kvf|rsq4k3v>]\n\
  [--prefill-block-tokens <1..256>]\n\
  [--sampling <greedy|reference>] [--seed <u64>]\n\
  [--temperature <positive-f32>] [--top-k <0..1048576>] [--top-p <0..1>]\n\
Mode defaults to generate, which requires checkpoint-bytes and positive max-tokens.\n\
Tokenize verifies the artifact and bounded metadata without loading weights or\n\
constructing a graph, then emits one JSON record with exact input IDs and count.\n\
Its optional max-tokens reserves context for output (default zero); generation-only\n\
checkpoint, stop, backend, timeout, output, state, KV-cache, prefill and sampling options reject.\n\
The memory budget covers retained metadata only in tokenize mode; tokenizer\n\
storage and input/output obey their separate fixed resource bounds.\n\
State budget defaults to 4 GiB for live KV/recurrent element payload only;\n\
model storage, graph scratch, checkpoints and allocator overhead are separate.\n\
KV cache defaults to rsq4kvf (K4/V4) for verified Swift PQ2/PTQ1, f16 for other models.\n\
Use --kv-cache f16 for explicit comparison/recovery. Rotated profiles require\n\
256-channel heads; rsq4k3v remains experimental. Output records identify the graph.\n\
Timeout covers generation after loading. Checks are cooperative between operations;\n\
streamed tokens are provisional until the final completion record.\n\
Backend defaults to auto. NEON requires the experimental-neon feature and\n\
native Windows ARM64 MSVC; unsupported builds, targets and formats use scalar.\n\
Selection is per matrix operation; backend_requested reports only the request.\n\
backend_last_operation records just the latest projection, including scalar fallback.\n\
backend_statistics counts all attempted matrix work, including provisional work.\n\
Prefill blocks default to one token and preserve sequential reference arithmetic.\n\
Input is exact token IDs or bounded plain text; no chat template is applied.\n\
Text BOS/EOS insertion defaults to none; model explicitly follows insertion flags.\n\
Special input spellings stay literal by default; special-input and insert-special\n\
require text input. Prompt files and stdin (-) contain bounded exact UTF-8;\n\
newlines and a UTF-8 BOM are preserved. Input is read before model verification.\n\
Token files and stdin (-) contain a nonempty strict JSON array of u32 IDs,\n\
bounded to 1 MiB and the available prompt context; IDs are preserved exactly.\n\
Text input is experimental; full-model tokenizer parity remains unqualified.\n\
Decoding defaults to greedy. Output is one JSON object per line.\n\
Reference sampling is experimental, requires --seed, and uses temperature, top-k,\n\
then top-p with SplitMix64. Defaults are 1, 20 and 0.95; top-k 0 retains all IDs.\n\
Top-p must be greater than zero. Sampling controls require --sampling reference.\n\
This reference RNG/sampler does not establish Prism sampling or quality parity.\n\
Model-declared EOS/EOT/EOM always stop generation; --stop-tokens adds IDs.\n\
Text output adds lossless token bytes and incremental UTF-8 text (invalid bytes\n\
display as replacement characters). Control token spellings remain visible.\n";

struct CliOptions {
    mode: Mode,
    path: PathBuf,
    bytes: u64,
    sha256: String,
    memory: usize,
    context: usize,
    checkpoint_bytes: usize,
    state_bytes: usize,
    kv_cache: Option<KvCachePolicy>,
    generation: Generation,
    tokens: Vec<u32>,
    prompt: Option<String>,
    special_input: SpecialInputPolicy,
    insert_special: SpecialTokenInsertion,
    backend: MatvecBackend,
    timeout: Option<Duration>,
    prefill: Prefill,
    text_output: bool,
    sampling: SamplingMode,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Mode {
    Generate,
    Tokenize,
}

const fn special_token_insertion_name(insertion: SpecialTokenInsertion) -> &'static str {
    match insertion {
        SpecialTokenInsertion::None => "none",
        SpecialTokenInsertion::Model => "model",
    }
}

#[derive(Clone, Copy)]
enum SamplingMode {
    Greedy,
    Reference { options: Sampling, seed: u64 },
}

impl SamplingMode {
    fn sampler(self) -> Result<CliSampler> {
        match self {
            Self::Greedy => Ok(CliSampler::Greedy(Greedy)),
            Self::Reference { options, seed } => {
                Ok(CliSampler::Reference(ReferenceSampler::new(options, seed)?))
            }
        }
    }

    fn record(self) -> serde_json::Value {
        match self {
            Self::Greedy => json!({"mode": "greedy"}),
            Self::Reference { options, seed } => json!({
                "mode": "reference",
                "rng": "splitmix64",
                "seed": seed,
                "temperature": options.temperature,
                "top_k": options.top_k,
                "top_p": options.top_p,
            }),
        }
    }
}

#[derive(Clone)]
enum CliSampler {
    Greedy(Greedy),
    Reference(ReferenceSampler),
}

impl Sampler for CliSampler {
    fn sample(&mut self, logits: &[f32]) -> Result<u32> {
        match self {
            Self::Greedy(sampler) => sampler.sample(logits),
            Self::Reference(sampler) => sampler.sample(logits),
        }
    }

    fn sample_finite(&mut self, logits: FiniteLogits<'_>) -> Result<u32> {
        match self {
            Self::Greedy(sampler) => sampler.sample_finite(logits),
            Self::Reference(sampler) => sampler.sample_finite(logits),
        }
    }
}

fn invalid_input(message: &'static str) -> bonsai_prism_runtime::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidInput, message).into()
}

fn parse_option_values(
    arguments: impl IntoIterator<Item = String>,
) -> Result<BTreeMap<String, String>> {
    let mut values = BTreeMap::new();
    let mut args = arguments.into_iter();
    while let Some(key) = args.next() {
        if !matches!(
            key.as_str(),
            "--model"
                | "--mode"
                | "--bytes"
                | "--sha256"
                | "--memory-bytes"
                | "--context"
                | "--checkpoint-bytes"
                | "--max-tokens"
                | "--tokens"
                | "--tokens-file"
                | "--prompt"
                | "--prompt-file"
                | "--special-input"
                | "--insert-special"
                | "--stop-tokens"
                | "--backend"
                | "--timeout-seconds"
                | "--state-bytes"
                | "--kv-cache"
                | "--prefill-block-tokens"
                | "--output"
                | "--sampling"
                | "--seed"
                | "--temperature"
                | "--top-k"
                | "--top-p"
        ) {
            return Err(invalid_input("unknown or repeated option"));
        }
        let Entry::Vacant(vacant) = values.entry(key) else {
            return Err(invalid_input("unknown or repeated option"));
        };
        let value = args
            .next()
            .ok_or_else(|| invalid_input("missing option value"))?;
        if value.len() > 4 * 1024 * 1024 {
            return Err(invalid_input("option exceeds bounded input size"));
        }
        vacant.insert(value);
    }
    Ok(values)
}

fn parse_mode(values: &mut BTreeMap<String, String>) -> Result<Mode> {
    let mode = match values.remove("--mode").as_deref().unwrap_or("generate") {
        "generate" => Mode::Generate,
        "tokenize" => Mode::Tokenize,
        _ => return Err(invalid_input("mode must be generate or tokenize")),
    };
    if mode == Mode::Tokenize
        && [
            "--checkpoint-bytes",
            "--stop-tokens",
            "--backend",
            "--timeout-seconds",
            "--output",
            "--state-bytes",
            "--kv-cache",
            "--prefill-block-tokens",
            "--sampling",
            "--seed",
            "--temperature",
            "--top-k",
            "--top-p",
        ]
        .iter()
        .any(|key| values.contains_key(*key))
    {
        return Err(invalid_input(
            "generation-only option is incompatible with tokenize mode",
        ));
    }
    Ok(mode)
}

#[expect(
    clippy::too_many_lines,
    reason = "Validate artifact, resource and immutable numerical policy before accepting input."
)]
fn parse_arguments(arguments: impl IntoIterator<Item = String>) -> Result<CliOptions> {
    let mut values = parse_option_values(arguments)?;
    let mode = parse_mode(&mut values)?;
    let mut required = |key: &str| {
        values
            .remove(key)
            .ok_or_else(|| invalid_input("missing required option"))
    };
    let path = PathBuf::from(required("--model")?);
    if !path.is_absolute() {
        return Err(invalid_input("model path must be absolute"));
    }
    let bytes = required("--bytes")?.parse::<u64>()?;
    let sha256 = required("--sha256")?;
    let memory = required("--memory-bytes")?.parse::<usize>()?;
    let context = required("--context")?.parse::<usize>()?;
    let (checkpoint_bytes, max_tokens) = match mode {
        Mode::Generate => (
            required("--checkpoint-bytes")?.parse::<usize>()?,
            required("--max-tokens")?.parse::<usize>()?,
        ),
        Mode::Tokenize => (
            0,
            values
                .remove("--max-tokens")
                .map(|value| value.parse::<usize>())
                .transpose()?
                .unwrap_or(0),
        ),
    };
    // Reject model-independent errors before opening/hashing a multi-GiB file
    // or allocating model and graph storage. Vocabulary checks still require
    // the verified model and remain the runtime's responsibility.
    if bytes == 0
        || sha256.len() != 64
        || !sha256.bytes().all(|byte| byte.is_ascii_hexdigit())
        || memory == 0
        || !(1..=262_144).contains(&context)
        || (mode == Mode::Generate && (checkpoint_bytes == 0 || max_tokens == 0))
        || max_tokens >= context
    {
        return Err(invalid_input(
            "invalid artifact identity or native resource bounds",
        ));
    }
    let stop_tokens = values
        .remove("--stop-tokens")
        .map(|text| parse_token_ids(&text, 256))
        .transpose()?
        .unwrap_or_default();
    let state_bytes = values
        .remove("--state-bytes")
        .map(|value| value.parse::<usize>())
        .transpose()?
        .unwrap_or(MAX_STATE_BYTES);
    if state_bytes == 0 || state_bytes > MAX_STATE_BYTES {
        return Err(invalid_input("invalid native live-state payload budget"));
    }
    let kv_cache = match values.remove("--kv-cache").as_deref() {
        None => None,
        Some("f16") => Some(KvCachePolicy::F16),
        Some("rsq4") => Some(KvCachePolicy::Rotated4),
        Some("rsq4vf") => Some(KvCachePolicy::Rotated4FittedValues),
        Some("rsq4kvf") => Some(KvCachePolicy::Rotated4FittedKv),
        Some("rsq4k3v") => Some(KvCachePolicy::Rotated4Keys3Values),
        _ => {
            return Err(invalid_input(
                "KV cache must be f16, rsq4, rsq4vf, rsq4kvf or rsq4k3v",
            ));
        }
    };
    let backend = match values.remove("--backend").as_deref().unwrap_or("auto") {
        "auto" => MatvecBackend::Auto,
        "scalar" => MatvecBackend::Scalar,
        "neon" => MatvecBackend::ExperimentalNeon,
        _ => return Err(invalid_input("backend must be auto, scalar or neon")),
    };
    let timeout = values
        .remove("--timeout-seconds")
        .as_deref()
        .map(parse_timeout_seconds)
        .transpose()?;
    let prefill = parse_prefill(values.remove("--prefill-block-tokens").as_deref())?;
    let text_output = match values.remove("--output").as_deref().unwrap_or("tokens") {
        "tokens" => false,
        "text" => true,
        _ => return Err(invalid_input("output must be tokens or text")),
    };
    let sampling = parse_sampling_options(&mut values)?;
    // Validate all non-input options before a possible blocking stdin read.
    let text_input = values.contains_key("--prompt") || values.contains_key("--prompt-file");
    let insert_special = parse_special_token_insertion(&mut values, text_input)?;
    let (tokens, prompt, special_input) = parse_prompt_source(&mut values, context - max_tokens)?;
    if !values.is_empty() {
        return Err(invalid_input("incompatible option"));
    }
    Ok(CliOptions {
        mode,
        path,
        bytes,
        sha256,
        memory,
        context,
        checkpoint_bytes,
        state_bytes,
        kv_cache,
        generation: Generation {
            max_tokens,
            stop_tokens,
        },
        tokens,
        prompt,
        special_input,
        insert_special,
        backend,
        timeout,
        prefill,
        text_output,
        sampling,
    })
}

fn parse_special_token_insertion(
    values: &mut BTreeMap<String, String>,
    text_input: bool,
) -> Result<SpecialTokenInsertion> {
    let insertion = values.remove("--insert-special");
    if insertion.is_some() && !text_input {
        return Err(invalid_input("special token insertion requires text input"));
    }
    match insertion.as_deref().unwrap_or("none") {
        "none" => Ok(SpecialTokenInsertion::None),
        "model" => Ok(SpecialTokenInsertion::Model),
        _ => Err(invalid_input(
            "special token insertion must be none or model",
        )),
    }
}

fn parse_prompt_source(
    values: &mut BTreeMap<String, String>,
    max_tokens: usize,
) -> Result<(Vec<u32>, Option<String>, SpecialInputPolicy)> {
    let tokens = values.remove("--tokens");
    let tokens_file = values.remove("--tokens-file");
    let prompt = values.remove("--prompt");
    let prompt_file = values.remove("--prompt-file");
    let policy = values.remove("--special-input");
    match (tokens, tokens_file, prompt, prompt_file) {
        (Some(tokens), None, None, None) if policy.is_none() => Ok((
            parse_token_ids(&tokens, max_tokens)?,
            None,
            SpecialInputPolicy::Literal,
        )),
        (None, Some(source), None, None) if policy.is_none() => {
            let tokens = if source == "-" {
                read_tokens(&mut std::io::stdin().lock(), max_tokens)?
            } else {
                let path = PathBuf::from(source);
                if !path.is_absolute() {
                    return Err(invalid_input(
                        "token file path must be absolute or - for stdin",
                    ));
                }
                let mut file = std::fs::File::open(path).map_err(|error| {
                    std::io::Error::new(error.kind(), "failed to open raw token input")
                })?;
                read_tokens(&mut file, max_tokens)?
            };
            if tokens.is_empty() {
                return Err(invalid_input("raw token input must not be empty"));
            }
            Ok((tokens, None, SpecialInputPolicy::Literal))
        }
        (None, None, prompt, prompt_file) if prompt.is_some() != prompt_file.is_some() => {
            let policy = match policy.as_deref().unwrap_or("literal") {
                "literal" => SpecialInputPolicy::Literal,
                "parse" => SpecialInputPolicy::Parse,
                _ => return Err(invalid_input("special input must be literal or parse")),
            };
            let prompt = if let Some(prompt) = prompt {
                prompt
            } else {
                let source =
                    prompt_file.ok_or_else(|| invalid_input("missing text input source"))?;
                if source == "-" {
                    read_prompt(&mut std::io::stdin().lock())?
                } else {
                    let path = PathBuf::from(source);
                    if !path.is_absolute() {
                        return Err(invalid_input(
                            "prompt file path must be absolute or - for stdin",
                        ));
                    }
                    read_prompt(&mut std::fs::File::open(path)?)?
                }
            };
            if prompt.is_empty() || prompt.len() > bonsai_prism_runtime::bpe::MAX_BPE_INPUT_BYTES {
                return Err(invalid_input(
                    "text prompt must contain 1 through 1048576 UTF-8 bytes",
                ));
            }
            Ok((Vec::new(), Some(prompt), policy))
        }
        _ => Err(invalid_input(
            "provide exactly one of --tokens, --tokens-file, --prompt or --prompt-file; special input policy requires text input",
        )),
    }
}

fn parse_sampling_options(values: &mut BTreeMap<String, String>) -> Result<SamplingMode> {
    match values.remove("--sampling").as_deref().unwrap_or("greedy") {
        "greedy" => {
            if ["--seed", "--temperature", "--top-k", "--top-p"]
                .iter()
                .any(|key| values.contains_key(*key))
            {
                return Err(invalid_input(
                    "sampling controls require --sampling reference",
                ));
            }
            Ok(SamplingMode::Greedy)
        }
        "reference" => {
            let seed = values
                .remove("--seed")
                .ok_or_else(|| invalid_input("reference sampling requires an explicit seed"))?;
            if seed.is_empty() || !seed.bytes().all(|byte| byte.is_ascii_digit()) {
                return Err(invalid_input("seed must be an unsigned decimal integer"));
            }
            let seed = seed.parse::<u64>()?;
            let defaults = Sampling::default();
            let temperature = values
                .remove("--temperature")
                .map(|value| value.parse::<f32>())
                .transpose()?
                .unwrap_or(defaults.temperature);
            let top_k = values
                .remove("--top-k")
                .map(|value| {
                    if value.is_empty() || !value.bytes().all(|byte| byte.is_ascii_digit()) {
                        return Err(invalid_input("top-k must be an unsigned decimal integer"));
                    }
                    Ok(value.parse::<usize>()?)
                })
                .transpose()?
                .unwrap_or(defaults.top_k);
            let top_p = values
                .remove("--top-p")
                .map(|value| value.parse::<f32>())
                .transpose()?
                .unwrap_or(defaults.top_p);
            let sampling = SamplingMode::Reference {
                options: Sampling {
                    temperature,
                    top_k,
                    top_p,
                },
                seed,
            };
            // Reject configuration errors before model hashing or graph allocation.
            let _validated = sampling.sampler()?;
            Ok(sampling)
        }
        _ => Err(invalid_input("sampling must be greedy or reference")),
    }
}

fn parse_prefill(value: Option<&str>) -> Result<Prefill> {
    let value = value.unwrap_or("1");
    if value.is_empty() || !value.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(invalid_input(
            "prefill block tokens must be from 1 through 256",
        ));
    }
    let block_tokens = value.parse::<usize>()?;
    if !(1..=MAX_PREFILL_BLOCK_TOKENS).contains(&block_tokens) {
        return Err(invalid_input(
            "prefill block tokens must be from 1 through 256",
        ));
    }
    Ok(Prefill { block_tokens })
}

fn parse_timeout_seconds(value: &str) -> Result<Duration> {
    if value.is_empty() || !value.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(invalid_input(
            "timeout seconds must be an integer from 1 through 3600",
        ));
    }
    let seconds = value.parse::<u64>()?;
    if !(1..=3600).contains(&seconds) {
        return Err(invalid_input(
            "timeout seconds must be an integer from 1 through 3600",
        ));
    }
    Ok(Duration::from_secs(seconds))
}

fn parse_token_ids(text: &str, limit: usize) -> Result<Vec<u32>> {
    let mut result = Vec::new();
    for token in text.split(',') {
        if result.len() == limit
            || token.is_empty()
            || !token.bytes().all(|byte| byte.is_ascii_digit())
        {
            return Err(invalid_input("invalid or oversized token sequence"));
        }
        result.try_reserve(1)?;
        result.push(token.parse()?);
    }
    Ok(result)
}

struct PreparedGeneration {
    decoder: Qwen35,
    generation: Generation,
    vocabulary: Option<Vocabulary>,
    tokens: Vec<u32>,
}

fn prepare_generation(arguments: &CliOptions) -> Result<PreparedGeneration> {
    let model = Model::load(
        &arguments.path,
        arguments.bytes,
        &arguments.sha256,
        arguments.memory,
    )?;
    let vocab_size = model
        .tensors
        .get("token_embd.weight")
        .filter(|tensor| tensor.dimensions.len() == 2)
        .and_then(|tensor| tensor.dimensions.get(1))
        .copied()
        .ok_or_else(|| invalid_input("missing token embedding vocabulary dimension"))?;
    let special_tokens = SpecialTokens::from_metadata(&model.metadata, vocab_size)?;
    let generation = special_tokens.generation(
        arguments.generation.max_tokens,
        &arguments.generation.stop_tokens,
    )?;
    let tokens = if let Some(prompt) = &arguments.prompt {
        encode_prompt(
            arguments,
            prompt,
            &model.metadata,
            vocab_size,
            &special_tokens,
        )?
    } else {
        arguments.tokens.clone()
    };
    let vocabulary = arguments
        .text_output
        .then(|| Vocabulary::from_metadata(&model.metadata, vocab_size))
        .transpose()?;
    let kv_cache = resolve_generation_kv_cache(arguments.kv_cache, &model.identity);
    let decoder = Qwen35::with_state_budget_and_kv(
        model,
        arguments.context,
        arguments.state_bytes,
        arguments.backend,
        kv_cache,
    )?;
    Ok(PreparedGeneration {
        decoder,
        generation,
        vocabulary,
        tokens,
    })
}

fn resolve_generation_kv_cache(
    explicit: Option<KvCachePolicy>,
    verified_identity: &str,
) -> KvCachePolicy {
    use bonsai_prism_runtime::model::swift::{BONSAI_2_5_PQ2_SHA256, BONSAI_2_5_PTQ1_SHA256};

    explicit.unwrap_or({
        if matches!(
            verified_identity,
            BONSAI_2_5_PQ2_SHA256 | BONSAI_2_5_PTQ1_SHA256
        ) {
            bonsai_prism_runtime::swift_session::DEFAULT_KV_CACHE
        } else {
            KvCachePolicy::F16
        }
    })
}

fn state_memory_record(memory: bonsai_prism_runtime::graph::StateMemory) -> serde_json::Value {
    json!({
        "position": memory.position,
        "context_tokens": memory.context_tokens,
        "kv_payload_bytes": memory.kv_payload_bytes,
        "full_context_kv_payload_bytes": memory.full_context_kv_payload_bytes,
        "recurrent_payload_bytes": memory.recurrent_payload_bytes,
        "live_state_storage_bytes": memory.live_state_storage_bytes,
        "scope": "live state capacities and metadata; excludes model, workspace, external checkpoints, allocator overhead and process/device memory",
    })
}

fn run_command(arguments: &CliOptions) -> Result<()> {
    if arguments.mode == Mode::Tokenize {
        let record = build_tokenization_record(arguments)?;
        let mut output = std::io::stdout().lock();
        serde_json::to_writer(&mut output, &record)?;
        output.write_all(b"\n")?;
        output.flush()?;
        return Ok(());
    }
    let mut sampler = arguments.sampling.sampler()?;
    let PreparedGeneration {
        decoder,
        generation,
        vocabulary,
        tokens,
    } = prepare_generation(arguments)?;
    let backend_requested = backend_name(decoder.requested_backend());
    let mut runtime = Runtime::new(
        decoder,
        Limits {
            context_tokens: arguments.context,
            checkpoints: 0,
            checkpoint_bytes: arguments.checkpoint_bytes,
        },
    )?;
    let mut output = std::io::stdout().lock();
    let cancellation = Cancellation::default();
    let mut text_output = Utf8Output::default();
    let emit = |token| {
        let record = if let Some(vocabulary) = &vocabulary {
            let bytes = vocabulary.piece(token)?;
            json!({
                "token": token,
                "bytes": bytes,
                "text": text_output.push(bytes)?,
                "special": vocabulary.is_control(token)?,
            })
        } else {
            json!({"token": token})
        };
        serde_json::to_writer(&mut output, &record)?;
        output.write_all(b"\n")?;
        output.flush()?;
        Ok(())
    };
    let result = if let Some(timeout) = arguments.timeout {
        let deadline = Instant::now()
            .checked_add(timeout)
            .ok_or_else(|| invalid_input("generation deadline exceeds monotonic clock bounds"))?;
        runtime.generate_sampled_until(
            &tokens,
            &generation,
            arguments.prefill,
            &cancellation,
            deadline,
            &mut sampler,
            emit,
        )?
    } else {
        runtime.generate_sampled(
            &tokens,
            &generation,
            arguments.prefill,
            &cancellation,
            &mut sampler,
            emit,
        )?
    };
    let mut completion = json!({
        "finish_reason": match result.finish { Finish::Stop => "stop", Finish::Length => "length" },
        "prompt_tokens": result.prompt_tokens,
        "generated_tokens": result.generated_tokens,
        "reused_tokens": result.reused_tokens,
        "backend_requested": backend_requested,
        "state_budget_bytes": arguments.state_bytes,
        "state_memory": state_memory_record(runtime.decoder().state_memory()?),
        "kv_cache": runtime.decoder().kv_cache_policy().name(),
        "graph_identity": runtime.decoder().identity(),
        "prefill_block_tokens": arguments.prefill.block_tokens,
        "stop_tokens": generation.stop_tokens,
        "sampling": arguments.sampling.record(),
        "backend_last_operation": backend_record(runtime.decoder().backend_diagnostics()),
        "backend_statistics": statistics_record(runtime.decoder().backend_statistics()),
    });
    if arguments.text_output {
        completion["text"] = json!(text_output.finish());
    }
    if arguments.prompt.is_some() {
        completion["input_mode"] = json!("text");
        completion["insert_special"] =
            json!(special_token_insertion_name(arguments.insert_special));
        completion["special_input"] = json!(match arguments.special_input {
            SpecialInputPolicy::Literal => "literal",
            SpecialInputPolicy::Parse => "parse",
        });
    }
    serde_json::to_writer(&mut output, &completion)?;
    output.write_all(b"\n")?;
    output.flush()?;
    Ok(())
}

fn build_tokenization_record(arguments: &CliOptions) -> Result<serde_json::Value> {
    let (tokens, identity) = if let Some(prompt) = &arguments.prompt {
        let session = TokenizationSession::load(
            &arguments.path,
            arguments.bytes,
            &arguments.sha256,
            arguments.memory,
        )?;
        let result = session.encode(
            prompt,
            TextTokenizationPolicy {
                special_input: arguments.special_input,
                insert_special: arguments.insert_special,
                budget: TokenBudget {
                    context: arguments.context,
                    reserved_output_tokens: arguments.generation.max_tokens,
                },
            },
        )?;
        (result.token_ids, session.identity().to_owned())
    } else {
        // Preserve raw-ID mode's metadata-only contract: unlike a text session,
        // it does not require a supported pretokenizer or BPE merge metadata.
        let model = ModelMetadata::load(
            &arguments.path,
            arguments.bytes,
            &arguments.sha256,
            arguments.memory,
        )?;
        let _special_tokens = SpecialTokens::from_metadata(&model.metadata, model.vocab_size)?;
        if arguments
            .tokens
            .iter()
            .any(|&token| !usize::try_from(token).is_ok_and(|token| token < model.vocab_size))
        {
            return Err(invalid_input("input token is outside the model vocabulary"));
        }
        (arguments.tokens.clone(), model.identity)
    };
    Ok(json!({
        "mode": "tokenize",
        "input_mode": if arguments.prompt.is_some() { "text" } else { "tokens" },
        "token_count": tokens.len(),
        "token_ids": tokens,
        "special_input": arguments.prompt.as_ref().map(|_| match arguments.special_input {
            SpecialInputPolicy::Literal => "literal",
            SpecialInputPolicy::Parse => "parse",
        }),
        "insert_special": special_token_insertion_name(arguments.insert_special),
        "artifact": { "bytes": arguments.bytes, "sha256": identity },
        "context": arguments.context,
        "reserved_output_tokens": arguments.generation.max_tokens,
    }))
}

fn encode_prompt(
    arguments: &CliOptions,
    prompt: &str,
    metadata: &bonsai_gguf::Metadata,
    vocab_size: usize,
    special_tokens: &SpecialTokens,
) -> Result<Vec<u32>> {
    let tokenizer = Tokenizer::from_metadata(metadata, vocab_size)?;
    let limit = arguments.context - arguments.generation.max_tokens;
    match arguments.insert_special {
        SpecialTokenInsertion::None => tokenizer.encode(prompt, limit, arguments.special_input),
        SpecialTokenInsertion::Model => tokenizer.encode_with_special_tokens(
            prompt,
            limit,
            arguments.special_input,
            special_tokens,
        ),
    }
}

const fn backend_name(backend: MatvecBackend) -> &'static str {
    match backend {
        MatvecBackend::Auto => "auto",
        MatvecBackend::Scalar => "scalar",
        MatvecBackend::ExperimentalNeon => "neon",
    }
}

fn backend_record(diagnostics: MatvecDiagnostics) -> serde_json::Value {
    json!({
        "selected": backend_name(diagnostics.selected_backend),
        "neon_build_eligible": diagnostics.neon_build_eligible,
        "fallback_reason": diagnostics.fallback_reason.map(|reason| match reason {
            MatvecFallbackReason::ScalarRequested => "scalar_requested",
            MatvecFallbackReason::TensorKindUnsupported => "tensor_kind_unsupported",
            MatvecFallbackReason::FeatureDisabled => "feature_disabled",
            MatvecFallbackReason::TargetUnsupported => "target_unsupported",
        }),
        "dispatched": diagnostics.dispatched,
        "succeeded": diagnostics.succeeded,
    })
}

fn statistics_record(statistics: MatvecStatistics) -> serde_json::Value {
    json!({
        "scope": "decoder_lifetime_including_provisional_work",
        "preparations": statistics.preparations,
        "preparation_failures": statistics.preparation_failures,
        "matrix_attempts": statistics.matrix_attempts,
        "matrix_successes": statistics.matrix_successes,
        "rejected_before_dispatch": statistics.rejected_before_dispatch,
        "scalar_operations": statistics.scalar_operations,
        "neon_operations": statistics.neon_operations,
        "fallbacks": {
            "scalar_requested": statistics.scalar_requested,
            "tensor_kind_unsupported": statistics.tensor_kind_unsupported,
            "feature_disabled": statistics.feature_disabled,
            "target_unsupported": statistics.target_unsupported,
        },
    })
}

fn main() -> ExitCode {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() == 1 && args[0] == "--help" {
        return match std::io::stdout().lock().write_all(USAGE.as_bytes()) {
            Ok(()) => ExitCode::SUCCESS,
            Err(_) => ExitCode::FAILURE,
        };
    }
    if args.len() == 1 && args[0] == "--capabilities" {
        let mut output = std::io::stdout().lock();
        return match serde_json::to_writer(
            &mut output,
            &bonsai_prism_runtime::capabilities::RuntimeCapabilities::current(),
        )
        .map_err(std::io::Error::other)
        .and_then(|()| output.write_all(b"\n"))
        {
            Ok(()) => ExitCode::SUCCESS,
            Err(_) => ExitCode::FAILURE,
        };
    }
    match parse_arguments(args).and_then(|arguments| run_command(&arguments)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            // No argument, prompt, token sequence or credential is logged.
            let _written = writeln!(std::io::stderr().lock(), "native runtime failed: {error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        Duration, KvCachePolicy, MAX_STATE_BYTES, MatvecBackend, Mode, Result, SamplingMode,
        SpecialInputPolicy, SpecialTokenInsertion, invalid_input, parse_arguments,
    };

    fn arguments() -> Vec<String> {
        [
            "--model".to_owned(),
            std::env::temp_dir()
                .join("unopened-native-model.gguf")
                .to_string_lossy()
                .into_owned(),
            "--bytes".to_owned(),
            "32".to_owned(),
            "--sha256".to_owned(),
            "ab".repeat(32),
            "--memory-bytes".to_owned(),
            "4096".to_owned(),
            "--context".to_owned(),
            "8".to_owned(),
            "--checkpoint-bytes".to_owned(),
            "4096".to_owned(),
            "--max-tokens".to_owned(),
            "1".to_owned(),
            "--tokens".to_owned(),
            "1,2".to_owned(),
        ]
        .into()
    }

    fn replace(arguments: &mut [String], key: &str, value: &str) -> Result<()> {
        let position = arguments
            .iter()
            .position(|argument| argument == key)
            .ok_or_else(|| invalid_input("missing test argument"))?;
        arguments[position + 1] = value.to_owned();
        Ok(())
    }

    fn tokenize_arguments() -> Vec<String> {
        let mut input = arguments();
        for key in ["--checkpoint-bytes", "--max-tokens"] {
            if let Some(index) = input.iter().position(|value| value == key) {
                input.drain(index..=index + 1);
            }
        }
        input.extend(["--mode", "tokenize"].map(str::to_owned));
        input
    }

    #[test]
    fn cli_prompt_file_options_reject_before_reading_stdin() -> Result<()> {
        for pair in [
            ("--backend", "invalid"),
            ("--kv-cache", "invalid"),
            ("--insert-special", "invalid"),
            ("--special-input", "invalid"),
            ("--prompt", "private prompt sentinel"),
            ("--tokens", "1"),
        ] {
            let mut input = arguments();
            let index = input
                .iter()
                .position(|key| key == "--tokens")
                .ok_or("missing input")?;
            input[index] = "--prompt-file".to_owned();
            input[index + 1] = "-".to_owned();
            input.extend(<[&str; 2]>::from(pair).map(str::to_owned));
            assert!(parse_arguments(input).is_err());
        }
        Ok(())
    }

    #[test]
    fn cli_token_file_options_reject_before_reading_stdin() -> Result<()> {
        for pair in [
            ("--backend", "invalid"),
            ("--kv-cache", "invalid"),
            ("--insert-special", "none"),
            ("--insert-special", "model"),
            ("--special-input", "literal"),
            ("--special-input", "parse"),
            ("--prompt", "private prompt sentinel"),
            ("--prompt-file", "-"),
            ("--tokens", "1"),
            ("--tokens-file", "-"),
        ] {
            let mut input = arguments();
            let index = input
                .iter()
                .position(|key| key == "--tokens")
                .ok_or("missing input")?;
            input[index] = "--tokens-file".to_owned();
            input[index + 1] = "-".to_owned();
            input.extend(<[&str; 2]>::from(pair).map(str::to_owned));
            assert!(parse_arguments(input).is_err());
        }
        Ok(())
    }

    #[test]
    fn cli_mode_defaults_to_generation_and_accepts_explicit_selection() -> Result<()> {
        assert_eq!(parse_arguments(arguments())?.mode, Mode::Generate);
        let mut input = arguments();
        input.extend(["--mode", "generate"].map(str::to_owned));
        assert_eq!(parse_arguments(input)?.mode, Mode::Generate);
        let parsed = parse_arguments(tokenize_arguments())?;
        assert_eq!(parsed.mode, Mode::Tokenize);
        assert_eq!(parsed.generation.max_tokens, 0);
        assert_eq!(parsed.checkpoint_bytes, 0);
        for tail in [
            vec!["--mode"],
            vec!["--mode", ""],
            vec!["--mode", "Tokenize"],
            vec!["--mode", "unknown"],
            vec!["--mode", "generate", "--mode", "tokenize"],
        ] {
            let mut input = arguments();
            input.extend(tail.into_iter().map(str::to_owned));
            assert!(parse_arguments(input).is_err());
        }
        Ok(())
    }

    #[test]
    fn cli_tokenize_reserves_optional_output_and_accepts_full_input_context() -> Result<()> {
        let mut input = tokenize_arguments();
        replace(&mut input, "--tokens", "0,1,2,3,4,5,6,7")?;
        assert_eq!(parse_arguments(input.clone())?.tokens.len(), 8);
        input.extend(["--max-tokens", "0"].map(str::to_owned));
        assert_eq!(parse_arguments(input.clone())?.tokens.len(), 8);
        for reserve in ["1", "8", "9", "18446744073709551616"] {
            replace(&mut input, "--max-tokens", reserve)?;
            assert!(parse_arguments(input.clone()).is_err());
        }
        replace(&mut input, "--tokens", "0,1")?;
        replace(&mut input, "--max-tokens", "6")?;
        assert_eq!(parse_arguments(input.clone())?.generation.max_tokens, 6);
        replace(&mut input, "--max-tokens", "7")?;
        assert!(parse_arguments(input).is_err());
        Ok(())
    }

    #[test]
    fn cli_tokenize_rejects_generation_controls_before_model_loading() {
        for (key, value) in [
            ("--checkpoint-bytes", "4096"),
            ("--stop-tokens", "1"),
            ("--backend", "auto"),
            ("--timeout-seconds", "1"),
            ("--output", "tokens"),
            ("--state-bytes", "4096"),
            ("--kv-cache", "f16"),
            ("--kv-cache", "rsq4"),
            ("--kv-cache", "rsq4vf"),
            ("--kv-cache", "rsq4kvf"),
            ("--kv-cache", "rsq4k3v"),
            ("--prefill-block-tokens", "1"),
            ("--sampling", "greedy"),
            ("--seed", "0"),
            ("--temperature", "1"),
            ("--top-k", "20"),
            ("--top-p", "0.95"),
            ("--unknown", "value"),
        ] {
            let mut input = tokenize_arguments();
            input.extend([key, value].map(str::to_owned));
            assert!(
                parse_arguments(input).is_err(),
                "accepted incompatible {key}"
            );
        }
    }

    #[test]
    fn cli_kv_cache_policy_defaults_to_verified_swift_k4v4_and_preserves_other_models() -> Result<()>
    {
        use bonsai_prism_runtime::model::swift::{BONSAI_2_5_PQ2_SHA256, BONSAI_2_5_PTQ1_SHA256};

        assert_eq!(parse_arguments(arguments())?.kv_cache, None);
        for identity in [BONSAI_2_5_PQ2_SHA256, BONSAI_2_5_PTQ1_SHA256] {
            assert_eq!(
                super::resolve_generation_kv_cache(None, identity),
                KvCachePolicy::Rotated4FittedKv
            );
            assert_eq!(
                super::resolve_generation_kv_cache(Some(KvCachePolicy::F16), identity),
                KvCachePolicy::F16
            );
        }
        assert_eq!(
            super::resolve_generation_kv_cache(None, "generic-model"),
            KvCachePolicy::F16
        );
        for (name, expected) in [
            ("f16", KvCachePolicy::F16),
            ("rsq4", KvCachePolicy::Rotated4),
            ("rsq4vf", KvCachePolicy::Rotated4FittedValues),
            ("rsq4kvf", KvCachePolicy::Rotated4FittedKv),
            ("rsq4k3v", KvCachePolicy::Rotated4Keys3Values),
        ] {
            let mut input = arguments();
            input.extend(["--kv-cache", name].map(str::to_owned));
            assert_eq!(parse_arguments(input.clone())?.kv_cache, Some(expected));
            assert_eq!(
                super::resolve_generation_kv_cache(Some(expected), "generic-model"),
                expected
            );
            input.extend(["--kv-cache", name].map(str::to_owned));
            assert!(parse_arguments(input).is_err());
        }
        for name in ["", "F16", "q4_0", "turboquant", "rsq3", "rsq4 "] {
            let mut input = arguments();
            input.extend(["--kv-cache", name].map(str::to_owned));
            assert!(parse_arguments(input).is_err());
        }
        Ok(())
    }

    #[test]
    fn cli_special_insertion_is_explicit_and_requires_text_in_both_modes() -> Result<()> {
        for mode in ["generate", "tokenize"] {
            for option in ["none", "model"] {
                let mut input = if mode == "generate" {
                    arguments()
                } else {
                    tokenize_arguments()
                };
                input.extend(["--insert-special", option].map(str::to_owned));
                assert!(parse_arguments(input.clone()).is_err());
                let index = input
                    .iter()
                    .position(|value| value == "--tokens")
                    .ok_or("missing fixture input")?;
                input[index] = "--prompt".to_owned();
                input[index + 1] = "ab".to_owned();
                assert_eq!(
                    parse_arguments(input)?.insert_special,
                    if option == "model" {
                        SpecialTokenInsertion::Model
                    } else {
                        SpecialTokenInsertion::None
                    }
                );
            }
        }
        let mut input = arguments();
        let index = input
            .iter()
            .position(|value| value == "--tokens")
            .ok_or("missing fixture input")?;
        input[index] = "--prompt".to_owned();
        input[index + 1] = "ab".to_owned();
        assert_eq!(
            parse_arguments(input.clone())?.insert_special,
            SpecialTokenInsertion::None
        );
        for tail in [
            vec!["--insert-special"],
            vec!["--insert-special", ""],
            vec!["--insert-special", "Model"],
            vec!["--insert-special", "invalid"],
            vec!["--insert-special", "none", "--insert-special", "model"],
        ] {
            let mut invalid = input.clone();
            invalid.extend(tail.into_iter().map(str::to_owned));
            assert!(parse_arguments(invalid).is_err());
        }
        Ok(())
    }

    #[test]
    fn cli_text_input_requires_one_input_and_explicit_special_policy() -> Result<()> {
        let mut input = arguments();
        let position = input
            .iter()
            .position(|key| key == "--tokens")
            .ok_or("missing tokens")?;
        input[position] = "--prompt".to_owned();
        input[position + 1] = "a<stop>".to_owned();
        let parsed = parse_arguments(input.clone())?;
        assert_eq!(parsed.prompt.as_deref(), Some("a<stop>"));
        assert_eq!(parsed.tokens, Vec::<u32>::new());
        assert!(matches!(parsed.special_input, SpecialInputPolicy::Literal));
        input.extend(["--special-input", "parse"].map(str::to_owned));
        assert!(matches!(
            parse_arguments(input)?.special_input,
            SpecialInputPolicy::Parse
        ));
        for tail in [
            vec!["--prompt", "a"],
            vec!["--special-input", "literal"],
            vec!["--special-input", "parse"],
        ] {
            let mut input = arguments();
            input.extend(tail.into_iter().map(str::to_owned));
            assert!(parse_arguments(input).is_err());
        }
        for text in [String::new(), "a".repeat(1_048_577)] {
            let mut input = arguments();
            input[position] = "--prompt".to_owned();
            input[position + 1] = text;
            assert!(parse_arguments(input).is_err());
        }
        let mut input = arguments();
        input.truncate(position);
        assert!(parse_arguments(input.clone()).is_err());
        input.extend(["--prompt", "a", "--special-input", "auto"].map(str::to_owned));
        assert!(parse_arguments(input).is_err());
        Ok(())
    }

    #[test]
    fn cli_sampling_requires_explicit_mode_and_seed_and_records_effective_options() -> Result<()> {
        assert!(matches!(
            parse_arguments(arguments())?.sampling,
            SamplingMode::Greedy
        ));
        let mut input = arguments();
        input.extend(["--sampling", "reference", "--seed", "42"].map(str::to_owned));
        let mode = parse_arguments(input)?.sampling;
        assert_eq!(mode.record()["mode"], "reference");
        assert_eq!(mode.record()["rng"], "splitmix64");
        assert_eq!(mode.record()["seed"], 42);
        assert_eq!(mode.record()["temperature"], 1.0);
        assert_eq!(mode.record()["top_k"], 20);
        assert_eq!(mode.record()["top_p"], serde_json::json!(0.95_f32));
        let mut input = arguments();
        input.extend(
            [
                "--sampling",
                "reference",
                "--seed",
                "18446744073709551615",
                "--temperature",
                "0.7",
                "--top-k",
                "0",
                "--top-p",
                "1",
            ]
            .map(str::to_owned),
        );
        let mode = parse_arguments(input)?.sampling;
        assert_eq!(mode.record()["seed"], u64::MAX);
        assert_eq!(mode.record()["temperature"], serde_json::json!(0.7_f32));
        assert_eq!(mode.record()["top_k"], 0);
        assert_eq!(mode.record()["top_p"], 1.0);
        Ok(())
    }

    #[test]
    fn cli_sampling_rejects_inactive_controls_and_invalid_configuration_before_loading() {
        for tail in [
            vec!["--sampling", "reference"],
            vec!["--sampling", "Reference", "--seed", "1"],
            vec!["--seed", "1"],
            vec!["--sampling", "greedy", "--temperature", "1"],
            vec!["--sampling", "greedy", "--top-k", "1"],
            vec!["--sampling", "greedy", "--top-p", "1"],
            vec!["--sampling", "reference", "--seed", "-1"],
            vec!["--sampling", "reference", "--seed", "+1"],
            vec!["--sampling", "reference", "--seed", "18446744073709551616"],
            vec!["--sampling", "reference", "--seed", "1", "--seed", "2"],
        ] {
            let mut input = arguments();
            input.extend(tail.into_iter().map(str::to_owned));
            assert!(parse_arguments(input).is_err());
        }
        for (key, value) in [
            ("--temperature", "0"),
            ("--temperature", "NaN"),
            ("--temperature", "inf"),
            ("--top-k", "1048577"),
            ("--top-k", "+1"),
            ("--top-k", "-1"),
            ("--top-p", "0"),
            ("--top-p", "1.01"),
            ("--top-p", "NaN"),
        ] {
            let mut input = arguments();
            input.extend(["--sampling", "reference", "--seed", "1", key, value].map(str::to_owned));
            assert!(parse_arguments(input).is_err(), "accepted invalid {key}");
        }
    }

    #[test]
    fn cli_text_output_is_explicit_and_rejects_invalid_options() -> Result<()> {
        assert!(!parse_arguments(arguments())?.text_output);
        for (value, expected) in [("tokens", false), ("text", true)] {
            let mut input = arguments();
            input.extend(["--output".to_owned(), value.to_owned()]);
            assert_eq!(parse_arguments(input)?.text_output, expected);
        }
        for tail in [
            vec!["--output"],
            vec!["--output", ""],
            vec!["--output", "Text"],
            vec!["--output", "text", "--output", "tokens"],
        ] {
            let mut input = arguments();
            input.extend(tail.into_iter().map(str::to_owned));
            assert!(parse_arguments(input).is_err());
        }
        Ok(())
    }

    #[test]
    fn cli_preflight_rejects_invalid_identity_and_resource_bounds() -> Result<()> {
        for (key, value) in [
            ("--bytes", "0"),
            ("--sha256", "invalid_input"),
            ("--sha256", &"z".repeat(64)),
            ("--memory-bytes", "0"),
            ("--context", "0"),
            ("--context", "262145"),
            ("--checkpoint-bytes", "0"),
            ("--max-tokens", "0"),
            ("--max-tokens", "8"),
            ("--max-tokens", &usize::MAX.to_string()),
        ] {
            let mut input = arguments();
            replace(&mut input, key, value)?;
            assert!(parse_arguments(input).is_err(), "accepted invalid {key}");
        }
        Ok(())
    }

    #[test]
    fn cli_preflight_bounds_prompt_and_stop_lists_before_model_loading() -> Result<()> {
        let mut input = arguments();
        replace(&mut input, "--tokens", "0,1,2,3,4,5,6")?;
        assert!(parse_arguments(input.clone()).is_ok());
        replace(&mut input, "--tokens", "0,1,2,3,4,5,6,7")?;
        assert!(parse_arguments(input).is_err());

        for count in [256, 257] {
            let mut input = arguments();
            input.extend(["--stop-tokens".to_owned(), vec!["1"; count].join(",")]);
            assert_eq!(parse_arguments(input).is_ok(), count == 256);
        }
        for tokens in ["", "1,", "-1", "4294967296"] {
            let mut input = arguments();
            replace(&mut input, "--tokens", tokens)?;
            assert!(parse_arguments(input).is_err());
        }
        Ok(())
    }

    #[test]
    fn cli_preflight_accepts_exact_context_boundary_and_uppercase_digest() -> Result<()> {
        let mut input = arguments();
        replace(&mut input, "--sha256", &"AB".repeat(32))?;
        replace(&mut input, "--max-tokens", "6")?;
        let parsed = parse_arguments(input)?;
        assert_eq!(parsed.tokens.len() + parsed.generation.max_tokens, 8);
        assert_eq!(parsed.generation.stop_tokens.len(), 0);
        Ok(())
    }

    #[test]
    fn cli_backend_selection_defaults_to_auto_and_accepts_explicit_requests() -> Result<()> {
        assert_eq!(parse_arguments(arguments())?.backend, MatvecBackend::Auto);
        for (value, expected) in [
            ("auto", MatvecBackend::Auto),
            ("scalar", MatvecBackend::Scalar),
            ("neon", MatvecBackend::ExperimentalNeon),
        ] {
            let mut input = arguments();
            input.extend(["--backend".to_owned(), value.to_owned()]);
            assert_eq!(parse_arguments(input)?.backend, expected);
        }
        Ok(())
    }

    #[test]
    fn cli_prefill_blocks_validate_bounds_before_model_loading() -> Result<()> {
        assert_eq!(parse_arguments(arguments())?.prefill.block_tokens, 1);
        for tokens in ["1", "2", "256"] {
            let mut input = arguments();
            input.extend(["--prefill-block-tokens".to_owned(), tokens.to_owned()]);
            assert_eq!(
                parse_arguments(input)?.prefill.block_tokens,
                tokens.parse::<usize>()?
            );
        }
        for tokens in ["0", "257", "-1", "+1", "1.5", "", "18446744073709551616"] {
            let mut input = arguments();
            input.extend(["--prefill-block-tokens".to_owned(), tokens.to_owned()]);
            assert!(parse_arguments(input).is_err());
        }
        let mut input = arguments();
        input.push("--prefill-block-tokens".to_owned());
        assert!(parse_arguments(input).is_err());
        let mut input = arguments();
        input.extend(
            ["--prefill-block-tokens", "2", "--prefill-block-tokens", "4"].map(str::to_owned),
        );
        assert!(parse_arguments(input).is_err());
        Ok(())
    }

    #[test]
    fn cli_backend_selection_rejects_invalid_repeated_and_missing_values() {
        for value in ["", "NEON", "Scalar", "avx2", "neon ", "--scalar"] {
            let mut input = arguments();
            input.extend(["--backend".to_owned(), value.to_owned()]);
            assert!(
                parse_arguments(input).is_err(),
                "accepted invalid backend {value}"
            );
        }
        let mut input = arguments();
        input.push("--backend".to_owned());
        assert!(parse_arguments(input).is_err());
        for second in ["auto", "scalar", "neon"] {
            let mut input = arguments();
            input.extend(["--backend", "scalar", "--backend", second].map(str::to_owned));
            assert!(parse_arguments(input).is_err());
        }
    }

    #[test]
    fn cli_state_budget_accepts_explicit_bounds_and_preserves_default() -> Result<()> {
        assert_eq!(parse_arguments(arguments())?.state_bytes, MAX_STATE_BYTES);
        for bytes in [1, 4096, MAX_STATE_BYTES] {
            let mut input = arguments();
            input.extend(["--state-bytes".to_owned(), bytes.to_string()]);
            assert_eq!(parse_arguments(input)?.state_bytes, bytes);
        }
        Ok(())
    }

    #[test]
    fn cli_state_budget_rejects_invalid_repeated_and_missing_values() {
        for value in [
            "",
            "0",
            "-1",
            "1.5",
            " 1",
            "4294967297",
            "18446744073709551616",
        ] {
            let mut input = arguments();
            input.extend(["--state-bytes".to_owned(), value.to_owned()]);
            assert!(parse_arguments(input).is_err());
        }
        let mut input = arguments();
        input.push("--state-bytes".to_owned());
        assert!(parse_arguments(input).is_err());
        let mut input = arguments();
        input.extend(["--state-bytes", "4096", "--state-bytes", "8192"].map(str::to_owned));
        assert!(parse_arguments(input).is_err());
    }

    #[test]
    fn cli_timeout_accepts_bounded_seconds_and_preserves_default() -> Result<()> {
        assert_eq!(parse_arguments(arguments())?.timeout, None);
        for seconds in [1, 3600] {
            let mut input = arguments();
            input.extend(["--timeout-seconds".to_owned(), seconds.to_string()]);
            assert_eq!(
                parse_arguments(input)?.timeout,
                Some(Duration::from_secs(seconds))
            );
        }
        Ok(())
    }

    #[test]
    fn cli_timeout_rejects_invalid_repeated_and_missing_values() {
        for value in [
            "",
            "0",
            "3601",
            "-1",
            "+1",
            "1.5",
            " 1",
            "1s",
            "18446744073709551616",
        ] {
            let mut input = arguments();
            input.extend(["--timeout-seconds".to_owned(), value.to_owned()]);
            assert!(parse_arguments(input).is_err());
        }
        let mut input = arguments();
        input.push("--timeout-seconds".to_owned());
        assert!(parse_arguments(input).is_err());
        let mut input = arguments();
        input.extend(["--timeout-seconds", "1", "--timeout-seconds", "2"].map(str::to_owned));
        assert!(parse_arguments(input).is_err());
    }
}
