//! Focused private HTTP and acknowledged worker lifecycle contracts.

use super::*;
use crate::MAX_MULTIMODAL_BODY_BYTES;
use bonsai_prism_runtime::{
    runtime::{Completion, Finish},
    swift_session::TextEvent,
};
use std::{
    sync::{Arc, atomic::AtomicUsize},
    task::Poll,
    time::Duration,
};
use tokio::io::duplex;

type TestResult = Result<(), Box<dyn std::error::Error + Send + Sync>>;
const KEY: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
const COMPOSITE_IDENTITY: &str =
    "composite-projection-v1:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const COMPOSITE_PLAN_IDENTITY: &str = "heterogeneous-3proc-placement-v1:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
const COMPOSITE_GPU_EXECUTOR_IDENTITY: &str = "adreno-vulkan-v2:x1:0123456789abcdef:dot4x8";
const COMPOSITE_GPU_DEVICE_SHA256: &str =
    "0123456789abcdef000000000000000000000000000000000000000000000000";

fn composite_startup(
    npu_resident_tensors: u64,
    gpu_resident_tensors: u64,
    host_metadata_bytes: usize,
) -> profile::ProjectionStartup {
    use profile::{CompositeComponentStartup, ProjectionStartup};

    ProjectionStartup::Composite {
        identity: Arc::from(COMPOSITE_IDENTITY),
        plan_identity: Arc::from(COMPOSITE_PLAN_IDENTITY),
        htp_architecture: 73,
        adreno_identity_sha256: Arc::from(COMPOSITE_GPU_DEVICE_SHA256),
        npu: CompositeComponentStartup {
            executor_identity: Arc::from("hexagon-hvx-native-q2-resident-v1-experimental"),
            layers: 19,
            resident_tensors: npu_resident_tensors,
            resident_weight_bytes: 1_800_000_000,
        },
        gpu: CompositeComponentStartup {
            executor_identity: Arc::from(COMPOSITE_GPU_EXECUTOR_IDENTITY),
            layers: 45,
            resident_tensors: gpu_resident_tensors,
            resident_weight_bytes: 3_800_000_000,
        },
        host_metadata_bytes,
        serial_hybrid_prefill: false,
    }
}

fn pending(stream: bool, max_completion_tokens: u32) -> Result<PendingChat, NativeBackendError> {
    let body = serde_json::to_vec(&json!({"messages":[{"role":"user","content":"A scene."}],"stream":stream,"max_completion_tokens":max_completion_tokens})).map_err(|_|NativeBackendError::Schema)?;
    crate::AuthorizedHead {
        length: body.len(),
        vision: false,
    }
    .prepare(&body)
    .map_err(NativeBackendError::Admission)
}

fn request(route: &str, body: &[u8], authenticated: bool) -> Vec<u8> {
    let method = if route.starts_with("/v1/chat/") || route == "/reset" {
        "POST"
    } else {
        "GET"
    };
    let mut head =
        format!("{method} {route} HTTP/1.1\r\nHost: 127.0.0.1:8080\r\nConnection: close\r\n");
    if authenticated {
        head.push_str("Authorization: Bearer ");
        head.push_str(KEY);
        head.push_str("\r\n");
    }
    if !body.is_empty() {
        head.push_str("Content-Type: application/json\r\nContent-Length: ");
        head.push_str(&body.len().to_string());
        head.push_str("\r\n");
    }
    head.push_str("\r\n");
    let mut bytes = head.into_bytes();
    bytes.extend_from_slice(body);
    bytes
}

fn run(test: impl Future<Output = TestResult>) -> TestResult {
    tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()?
        .block_on(test)
}

async fn together<A: Future, B: Future>(first: A, second: B) -> (A::Output, B::Output) {
    let mut first = pin!(first);
    let mut second = pin!(second);
    let mut a = None;
    let mut b = None;
    poll_fn(|cx| {
        if a.is_none()
            && let Poll::Ready(value) = first.as_mut().poll(cx)
        {
            a = Some(value);
        }
        if b.is_none()
            && let Poll::Ready(value) = second.as_mut().poll(cx)
        {
            b = Some(value);
        }
        match (a.take(), b.take()) {
            (Some(left), Some(right)) => Poll::Ready((left, right)),
            (left, right) => {
                a = left;
                b = right;
                Poll::Pending
            }
        }
    })
    .await
}

struct FakePrepared {
    admitted: crate::AdmittedChat,
    thinking: bool,
}
#[derive(Default, Clone)]
struct Observation {
    worker_initializations: Arc<AtomicUsize>,
    preparations: Arc<AtomicUsize>,
    executions: Arc<AtomicUsize>,
    state: Arc<AtomicUsize>,
    resets: Arc<AtomicUsize>,
    terminated: Arc<AtomicBool>,
    placement: Option<Placement>,
    vision: bool,
    row_workers: Option<usize>,
    prompt_reuse: bonsai_prism_runtime::runtime::PromptReuse,
    prompt_reuse_checkpoints: Option<usize>,
    kv_cache: Option<bonsai_prism_runtime::graph::KvCachePolicy>,
    cpu_prefill: Option<bonsai_prism_runtime::swift_session::CpuPrefill>,
    cpu_speculation: Option<bonsai_prism_runtime::swift_session::CpuSpeculation>,
    startup_graph_identity: Option<Arc<str>>,
    preparation_rejection: Option<(usize, Rejection)>,
    generation_gate: Option<Arc<AtomicBool>>,
    finite_deadlines: Arc<AtomicUsize>,
    generation_cancelled: Arc<AtomicBool>,
    initialization_gate: Option<Arc<AtomicBool>>,
    initialization_failure: Option<NativeBackendError>,
    startup_projection: Option<profile::ProjectionStartup>,
}
struct FakeEngine(Observation);

impl Drop for FakeEngine {
    fn drop(&mut self) {
        self.0.terminated.store(true, Ordering::Release);
    }
}

impl worker::Engine for FakeEngine {
    type Prepared = FakePrepared;
    fn initialize_worker_thread(
        &mut self,
    ) -> Result<profile::ProjectionStartup, NativeBackendError> {
        self.0
            .worker_initializations
            .fetch_add(1, Ordering::Relaxed);
        while self
            .0
            .initialization_gate
            .as_ref()
            .is_some_and(|gate| !gate.load(Ordering::Acquire))
        {
            std::thread::sleep(Duration::from_millis(1));
        }
        if let Some(error) = self.0.initialization_failure {
            return Err(error);
        }
        Ok(self.0.startup_projection.clone().unwrap_or_default())
    }
    fn profile(&self) -> Result<ModelProfile, NativeBackendError> {
        Ok(ModelProfile {
            placement: self.0.placement.unwrap_or(Placement::Auto),
            vision: self.0.vision,
            row_workers: self.0.row_workers.unwrap_or(1),
            prompt_reuse: self.0.prompt_reuse,
            prompt_reuse_checkpoints: self.0.prompt_reuse_checkpoints.unwrap_or(1),
            kv_cache: self
                .0
                .kv_cache
                .unwrap_or(bonsai_prism_runtime::graph::KvCachePolicy::F16),
            startup_graph_identity: self.0.startup_graph_identity.clone(),
            cpu_prefill: self.0.cpu_prefill,
            cpu_speculation: self.0.cpu_speculation,
            ..ModelProfile::default()
        })
    }
    fn prepare(&self, pending: PendingChat) -> Result<Self::Prepared, NativeBackendError> {
        let preparation = self.0.preparations.fetch_add(1, Ordering::Relaxed);
        if let Some((index, error)) = self.0.preparation_rejection
            && preparation == index
        {
            return Err(NativeBackendError::Admission(error));
        }
        let value: Value =
            serde_json::from_slice(&pending.body).map_err(|_| NativeBackendError::Schema)?;
        let thinking = value["chat_template_kwargs"]["enable_thinking"]
            .as_bool()
            .ok_or(NativeBackendError::Schema)?;
        Ok(FakePrepared {
            thinking,
            admitted: pending
                .admit(|_| Ok(100))
                .map_err(NativeBackendError::Admission)?,
        })
    }
    fn properties(value: &Self::Prepared) -> (usize, bool, bool, &[u8]) {
        (
            100,
            value.admitted.streams_response(),
            value.thinking,
            value.admitted.backend_body(),
        )
    }
    fn complete(
        &mut self,
        _prepared: &Self::Prepared,
        cancel: &Cancellation,
        deadline: Option<std::time::Instant>,
        mut emit: impl FnMut(TextEvent<'_>) -> bonsai_prism_runtime::Result<()>,
    ) -> bonsai_prism_runtime::Result<Completion> {
        self.0
            .finite_deadlines
            .fetch_add(usize::from(deadline.is_some()), Ordering::Relaxed);
        self.0.executions.fetch_add(1, Ordering::Release);
        let original = self.0.state.fetch_add(1, Ordering::Relaxed);
        let completion = Completion {
            prompt_tokens: 100,
            reused_tokens: 0,
            generated_tokens: 2,
            finish: Finish::Length,
        };
        let result = (|| {
            while self
                .0
                .generation_gate
                .as_ref()
                .is_some_and(|gate| !gate.load(Ordering::Acquire))
            {
                if cancel.is_cancelled() {
                    self.0.generation_cancelled.store(true, Ordering::Release);
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::Interrupted,
                        "fake generation cancelled",
                    )
                    .into());
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            emit(TextEvent::Delta("draft"))?;
            emit(TextEvent::Delta("</think>answer"))?;
            emit(TextEvent::Complete(completion))?;
            Ok(completion)
        })();
        if result.is_err() {
            self.0.state.store(original, Ordering::Relaxed);
        }
        result
    }
    fn reset(&mut self) -> bonsai_prism_runtime::Result<()> {
        self.0.state.store(0, Ordering::Relaxed);
        self.0.resets.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

#[test]
fn cpu_placement_skips_accelerator_initializer_and_binds_readiness() -> TestResult {
    for placement in [Placement::Auto, Placement::Cpu] {
        let observed = Observation::default();
        let worker = Worker::with_placement(FakeEngine(observed.clone()), 42, placement)
            .map_err(|error| format!("{error:?}"))?;
        let readiness = worker.profile.readiness(worker.seed);
        let model = &readiness["data"][0];
        if placement == Placement::Cpu {
            assert_eq!(model["placement"], "cpu");
            assert_eq!(model["projection_backend"], "cpu");
        } else {
            assert!(model.get("placement").is_none());
            assert!(model.get("projection_backend").is_none());
        }
        assert_eq!(
            model["startup_projection"],
            json!({
                "schema_version": 1,
                "requested": if placement == Placement::Cpu { "cpu" } else { "auto" },
                "effective": "cpu", "identity": null,
                "resident_tensors": 0, "resident_weight_bytes": 0, "host_metadata_bytes": 0,
            })
        );
        drop(worker);
        assert!(observed.terminated.load(Ordering::Acquire));
        assert_eq!(
            observed.worker_initializations.load(Ordering::Relaxed),
            usize::from(placement == Placement::Auto)
        );
    }
    Ok(())
}

#[test]
fn projection_startup_waits_for_owner_and_binds_resident_observations() -> TestResult {
    use profile::ProjectionStartup;
    let gate = Arc::new(AtomicBool::new(false));
    let observed = Observation {
        initialization_gate: Some(gate.clone()),
        startup_projection: Some(ProjectionStartup::NativeQ2 {
            resident_tensors: 168,
            resident_weight_bytes: 2_888_663_040,
            host_metadata_bytes: 524_128,
        }),
        ..Observation::default()
    };
    let engine = FakeEngine(observed.clone());
    let (completed, receive) = std::sync::mpsc::channel();
    let constructor = std::thread::spawn(move || {
        let result = Worker::with_placement(engine, 42, Placement::Auto);
        let _ = completed.send(result);
    });
    let deadline = std::time::Instant::now() + Duration::from_secs(2);
    while observed.worker_initializations.load(Ordering::Acquire) == 0
        && std::time::Instant::now() < deadline
    {
        std::thread::yield_now();
    }
    let initialized = observed.worker_initializations.load(Ordering::Acquire);
    let premature = receive.try_recv();
    gate.store(true, Ordering::Release);
    assert_eq!(initialized, 1);
    assert!(matches!(
        premature,
        Err(std::sync::mpsc::TryRecvError::Empty)
    ));
    let worker = receive
        .recv_timeout(Duration::from_secs(2))?
        .map_err(|error| format!("{error:?}"))?;
    constructor.join().map_err(|_| "constructor panicked")?;
    let readiness = worker.profile.readiness(worker.seed);
    assert_eq!(
        readiness["data"][0]["startup_projection"],
        json!({
            "schema_version": 1, "requested": "auto", "effective": "hexagon-native-q2",
            "identity": "hexagon-hvx-native-q2-resident-v1-experimental",
        "resident_tensors": 168, "resident_weight_bytes": 2_888_663_040_u64,
            "host_metadata_bytes": 524_128,
        })
    );
    drop(worker);
    assert!(observed.terminated.load(Ordering::Acquire));

    let partial = Observation {
        startup_projection: Some(ProjectionStartup::NativeQ2Partial {
            architecture: 73,
            resident_tensors: 84,
            resident_weight_bytes: 1_444_331_520,
            host_metadata_bytes: 262_064,
        }),
        ..Observation::default()
    };
    let partial_worker = Worker::with_placement(FakeEngine(partial.clone()), 42, Placement::Auto)
        .map_err(|error| format!("{error:?}"))?;
    let partial_readiness = partial_worker.profile.readiness(partial_worker.seed);
    assert_eq!(
        partial_readiness["data"][0]["startup_projection"],
        json!({
            "schema_version": 1,
            "requested": "auto",
            "effective": "hexagon-native-q2-partial",
            "identity": "hexagon-v73-hvx-native-q2-partial-v1-experimental",
            "resident_tensors": 84,
            "resident_weight_bytes": 1_444_331_520_u64,
            "host_metadata_bytes": 262_064,
        })
    );
    drop(partial_worker);
    assert!(partial.terminated.load(Ordering::Acquire));
    Ok(())
}

#[test]
fn projection_startup_rejects_failure_or_inconsistent_observations_and_joins_owner() {
    use profile::ProjectionStartup;
    for observation in [
        Observation {
            initialization_failure: Some(NativeBackendError::Engine),
            ..Observation::default()
        },
        Observation {
            startup_projection: Some(ProjectionStartup::NativeQ2 {
                resident_tensors: 167,
                resident_weight_bytes: 2_888_663_040,
                host_metadata_bytes: 1,
            }),
            ..Observation::default()
        },
        Observation {
            startup_projection: Some(ProjectionStartup::NativeQ2Partial {
                architecture: 68,
                resident_tensors: 84,
                resident_weight_bytes: 1_000_000,
                host_metadata_bytes: 1024,
            }),
            ..Observation::default()
        },
        Observation {
            startup_projection: Some(ProjectionStartup::NativeQ2Partial {
                architecture: 73,
                resident_tensors: 0,
                resident_weight_bytes: 1_000_000,
                host_metadata_bytes: 1024,
            }),
            ..Observation::default()
        },
        Observation {
            startup_projection: Some(ProjectionStartup::NativeQ2Partial {
                architecture: 73,
                resident_tensors: 168,
                resident_weight_bytes: 1_000_000,
                host_metadata_bytes: 1024,
            }),
            ..Observation::default()
        },
        Observation {
            startup_projection: Some(ProjectionStartup::External(Arc::from(""))),
            ..Observation::default()
        },
        Observation {
            startup_projection: Some(ProjectionStartup::External(Arc::from("bad identity"))),
            ..Observation::default()
        },
    ] {
        assert!(
            Worker::with_placement(FakeEngine(observation.clone()), 42, Placement::Auto).is_err()
        );
        assert!(observation.terminated.load(Ordering::Acquire));
    }
}

#[test]
fn projection_startup_preserves_external_identity_and_cpu_bypasses_failed_initializer() -> TestResult
{
    use profile::ProjectionStartup;
    let observed = Observation {
        startup_projection: Some(ProjectionStartup::External(Arc::from(
            "caller-projection-v1",
        ))),
        ..Observation::default()
    };
    let worker = Worker::new(FakeEngine(observed), 42).map_err(|error| format!("{error:?}"))?;
    let readiness = worker.profile.readiness(worker.seed);
    assert_eq!(
        readiness["data"][0]["startup_projection"]["effective"],
        "external"
    );
    assert_eq!(
        readiness["data"][0]["startup_projection"]["identity"],
        "caller-projection-v1"
    );
    assert_eq!(
        readiness["data"][0]["startup_projection"]["resident_weight_bytes"],
        0
    );
    drop(worker);
    let observed = Observation {
        initialization_failure: Some(NativeBackendError::Engine),
        ..Observation::default()
    };
    let worker = Worker::with_placement(FakeEngine(observed.clone()), 42, Placement::Cpu)
        .map_err(|error| format!("{error:?}"))?;
    assert_eq!(worker.profile.projection_startup, ProjectionStartup::Cpu);
    assert_eq!(observed.worker_initializations.load(Ordering::Acquire), 0);
    drop(worker);
    Ok(())
}

async fn perform(
    worker: &mut Worker,
    bytes: Vec<u8>,
) -> Result<(Result<(), NativeBackendError>, Vec<u8>), Box<dyn std::error::Error + Send + Sync>> {
    let (mut client, server) = duplex(128);
    let policy = RequestPolicy::new(8080, KEY).map_err(|e| format!("{e:?}"))?;
    let serving = serve_connection(
        server,
        &policy,
        worker,
        Instant::now() + Duration::from_secs(10),
    );
    let receive = async {
        client.write_all(&bytes).await?;
        let mut output = Vec::new();
        client.read_to_end(&mut output).await?;
        Ok::<_, std::io::Error>(output)
    };
    let (result, output) = together(serving, receive).await;
    Ok((result, output?))
}

#[test]
fn private_typed_context_rejection_clears_count_seal_without_faulting_owner() -> TestResult {
    run(async {
        for rejection in [
            Rejection::ContextLimit,
            Rejection::TokenCountUnavailable,
            Rejection::ChatSchema,
        ] {
            let observed = Observation {
                preparation_rejection: Some((1, rejection)),
                ..Observation::default()
            };
            let mut worker = Worker::new(FakeEngine(observed.clone()), 42)
                .map_err(|error| format!("{error:?}"))?;
            let body = pending(true, 128)
                .map_err(|error| format!("{error:?}"))?
                .body;
            let (result, _) = perform(
                &mut worker,
                request("/v1/chat/completions/input_tokens", &body, true),
            )
            .await?;
            assert_eq!(result, Ok(()));
            let (result, _) = perform(
                &mut worker,
                // Authentication rejects before reading a body. This helper
                // sends before reading through a small duplex, so retain a
                // header-only negative control rather than requiring a denied
                // peer to consume a complete canonical request body.
                request("/v1/chat/completions/input_tokens", b"", false),
            )
            .await?;
            assert_eq!(result, Err(NativeBackendError::Unauthorized));
            assert_eq!(observed.preparations.load(Ordering::Relaxed), 1);
            let (result, reply) = perform(
                &mut worker,
                request("/v1/chat/completions/input_tokens", &body, true),
            )
            .await?;
            assert_eq!(result, Err(NativeBackendError::Admission(rejection)));
            let boundary = reply
                .array_windows()
                .position(|part| part == b"\r\n\r\n")
                .ok_or("missing HTTP framing")?;
            let head = std::str::from_utf8(&reply[..boundary])?;
            let payload = &reply[boundary + 4..];
            let context = rejection == Rejection::ContextLimit;
            assert_eq!(
                head.lines().next(),
                Some(if context {
                    "HTTP/1.1 413 Content Too Large"
                } else {
                    "HTTP/1.1 400 Bad Request"
                })
            );
            for header in [
                "Content-Type: application/json",
                "Connection: close",
                "Cache-Control: no-store",
                "X-Content-Type-Options: nosniff",
            ] {
                assert!(head.lines().any(|line| line == header));
            }
            let length = head
                .lines()
                .find_map(|line| line.strip_prefix("Content-Length: "))
                .ok_or("missing content length")?
                .parse::<usize>()?;
            assert_eq!(length, payload.len());
            assert_eq!(
                serde_json::from_slice::<Value>(payload)?,
                if context {
                    json!({"error":{"code":"context_length_exceeded"}})
                } else {
                    json!({"error":"native request rejected"})
                }
            );
            assert!(!std::str::from_utf8(&reply)?.contains("A scene."));
            assert_eq!(observed.executions.load(Ordering::Relaxed), 0);
            let (result, _) =
                perform(&mut worker, request("/v1/chat/completions", &body, true)).await?;
            assert_eq!(result, Err(NativeBackendError::CountMismatch));
            assert_eq!(observed.executions.load(Ordering::Relaxed), 0);
            let (result, _) = perform(
                &mut worker,
                request("/v1/chat/completions/input_tokens", &body, true),
            )
            .await?;
            assert_eq!(result, Ok(()));
            let (result, _) =
                perform(&mut worker, request("/v1/chat/completions", &body, true)).await?;
            assert_eq!(result, Ok(()));
            assert_eq!(observed.executions.load(Ordering::Relaxed), 1);
            assert_eq!(observed.resets.load(Ordering::Relaxed), 0);
        }
        Ok(())
    })
}

#[test]
fn private_canonical_body_accepts_bounded_cognitive_and_sampling_controls() -> TestResult {
    let original = pending(true, 128).map_err(|e| format!("{e:?}"))?.body;
    for (name, value) in [
        ("temperature", json!(0.7)),
        ("top_p", json!(0.9)),
        ("top_k", json!(40)),
        ("min_p", json!(0.05)),
        ("repeat_penalty", json!(1.1)),
        ("presence_penalty", json!(0.5)),
        ("frequency_penalty", json!(0.25)),
        ("reasoning_budget", json!(256)),
        ("dry_multiplier", json!(0.8)),
        ("dry_base", json!(1.75)),
        ("dry_allowed_length", json!(2)),
        ("dry_penalty_last_n", json!(512)),
    ] {
        let mut value_body: Value = serde_json::from_slice(&original)?;
        value_body[name] = value.clone();
        let parsed = parse_canonical_chat(&serde_json::to_vec(&value_body)?)
            .map_err(|e| format!("{e:?}"))?;
        let out: Value = serde_json::from_slice(&parsed.body)?;
        assert_eq!(out[name], value, "field={name}");
    }
    for effort in ["low", "medium", "xhigh"] {
        let mut value_body: Value = serde_json::from_slice(&original)?;
        value_body["chat_template_kwargs"]["reasoning_effort"] = json!(effort);
        let parsed = parse_canonical_chat(&serde_json::to_vec(&value_body)?)
            .map_err(|e| format!("{e:?}"))?;
        let out: Value = serde_json::from_slice(&parsed.body)?;
        assert_eq!(out["chat_template_kwargs"]["reasoning_effort"], effort);
    }
    let mut lp_body: Value = serde_json::from_slice(&original)?;
    lp_body["logprobs"] = json!(true);
    lp_body["top_logprobs"] = json!(5);
    assert!(parse_canonical_chat(&serde_json::to_vec(&lp_body)?).is_ok());
    Ok(())
}

#[test]
fn private_canonical_body_rejects_overrides_duplicates_and_unknown_fields() -> TestResult {
    let original = pending(true, 128).map_err(|e| format!("{e:?}"))?.body;
    assert_eq!(
        parse_canonical_chat(&original)
            .map_err(|e| format!("{e:?}"))?
            .body,
        original
    );
    for (name, value) in [
        ("temperature", json!(0.0)),
        ("temperature", json!(2.5)),
        ("top_p", json!(0.0)),
        ("top_p", json!(1.5)),
        ("top_k", json!(248_321)),
        ("min_p", json!(-0.1)),
        ("min_p", json!(1.1)),
        ("repeat_penalty", json!(0.0)),
        ("repeat_penalty", json!(2.5)),
        ("presence_penalty", json!(2.5)),
        ("frequency_penalty", json!(-2.5)),
        ("reasoning_budget", json!(0)),
        ("reasoning_budget", json!(262_145)),
        ("dry_multiplier", json!(-0.1)),
        ("dry_multiplier", json!(4.5)),
        ("dry_base", json!(0.9)),
        ("dry_penalty_last_n", json!(8193)),
        ("top_logprobs", json!(5)),
        ("cache_prompt", json!(true)),
        ("n_cache_reuse", json!(1)),
        ("ignore_eos", json!(true)),
        ("n", json!(2)),
        ("tools", json!([])),
        ("max_completion_tokens", json!(4097)),
    ] {
        let mut value_body: Value = serde_json::from_slice(&original)?;
        value_body[name] = value;
        assert!(
            parse_canonical_chat(&serde_json::to_vec(&value_body)?).is_err(),
            "field={name}"
        );
    }
    for (name, value) in [
        ("enable_thinking", json!(null)),
        ("enable_thinking", json!("false")),
        ("enable_thinking", json!(0)),
        ("reasoning_effort", json!("extreme")),
        ("preserve_thinking", json!(false)),
        ("other", json!(true)),
    ] {
        let mut value_body: Value = serde_json::from_slice(&original)?;
        value_body["chat_template_kwargs"][name] = value;
        assert!(
            parse_canonical_chat(&serde_json::to_vec(&value_body)?).is_err(),
            "template={name}"
        );
    }
    let mut positional: Value = serde_json::from_slice(&original)?;
    positional["chat_template_kwargs"] = json!([true, "xhigh", true]);
    assert!(parse_canonical_chat(&serde_json::to_vec(&positional)?).is_err());
    let text = std::str::from_utf8(&original)?;
    for changed in [
        text.replacen(
            "\"temperature\":1.0",
            "\"temperature\":1.0,\"temperature\":1.0",
            1,
        ),
        text.replacen(
            "\"enable_thinking\":true",
            "\"enable_thinking\":true,\"enable_thinking\":true",
            1,
        ),
        text.replacen(
            "\"role\":\"user\"",
            "\"role\":\"user\",\"role\":\"user\"",
            1,
        ),
    ] {
        assert_ne!(changed, text);
        assert!(parse_canonical_chat(changed.as_bytes()).is_err());
    }
    Ok(())
}

#[test]
fn private_adapter_scale_requires_selected_profile_and_exact_count_binding() -> TestResult {
    run(async {
        let profile = ModelProfile {
            representation: bonsai_prism_runtime::model::swift::Representation::Bonsai25Ptq1,
            daisyrose_adapter: true,
            ..ModelProfile::default()
        };
        let original = pending(true, 128).map_err(|e| format!("{e:?}"))?.body;
        let mut value: Value = serde_json::from_slice(&original)?;
        assert!(parse_canonical_chat_for_profile(&original, &profile).is_ok());
        for invalid in [
            Value::Null,
            json!([]),
            json!([{"id":1,"scale":1.3}]),
            json!([{"id":0,"scale":"1.3"}]),
            json!([{"id":0,"scale":null}]),
            json!([{"id":0,"scale":-0.01}]),
            json!([{"id":0,"scale":2.000_000_01}]),
            json!([{"id":0,"scale":1.3,"path":"other.gguf"}]),
            json!([{"id":0,"scale":1.3},{"id":0,"scale":1.3}]),
        ] {
            value["lora"] = invalid;
            assert!(
                parse_canonical_chat_for_profile(&serde_json::to_vec(&value)?, &profile).is_err()
            );
        }
        for scale in [0.0_f64, -0.0, 1.3, 2.0] {
            value["lora"] = json!([{"id":0,"scale":scale}]);
            let bytes = serde_json::to_vec(&value)?;
            assert!(parse_canonical_chat(&bytes).is_err());
            let prepared =
                parse_canonical_chat_for_profile(&bytes, &profile).map_err(|e| format!("{e:?}"))?;
            let canonical: Value = serde_json::from_slice(&prepared.body)?;
            assert_eq!(
                serde_json::from_value::<f64>(canonical["lora"][0]["scale"].clone())?.to_bits(),
                scale.to_bits()
            );
        }
        value["lora"] = json!([{"id":0,"scale":1.3}]);
        value["abliteration_scale"] = json!(1.3);
        assert!(parse_canonical_chat_for_profile(&serde_json::to_vec(&value)?, &profile).is_err());
        value
            .as_object_mut()
            .ok_or("Missing request object.")?
            .remove("abliteration_scale");
        let body = parse_canonical_chat_for_profile(&serde_json::to_vec(&value)?, &profile)
            .map_err(|e| format!("{e:?}"))?
            .body;
        let duplicate =
            std::str::from_utf8(&body)?.replacen("\"scale\":", "\"scale\":1.3,\"scale\":", 1);
        assert!(parse_canonical_chat_for_profile(duplicate.as_bytes(), &profile).is_err());
        let observed = Observation::default();
        let mut worker =
            Worker::new(FakeEngine(observed.clone()), 42).map_err(|e| format!("{e:?}"))?;
        worker.profile = profile.clone();
        let (result, _) = perform(
            &mut worker,
            request("/v1/chat/completions/input_tokens", &body, true),
        )
        .await?;
        assert_eq!(result, Ok(()));
        value["lora"] = json!([{"id":0,"scale":0.0}]);
        let changed = parse_canonical_chat_for_profile(&serde_json::to_vec(&value)?, &profile)
            .map_err(|e| format!("{e:?}"))?
            .body;
        let (result, _) =
            perform(&mut worker, request("/v1/chat/completions", &changed, true)).await?;
        assert_eq!(result, Err(NativeBackendError::CountMismatch));
        assert_eq!(observed.executions.load(Ordering::Relaxed), 0);
        let (result, _) = perform(
            &mut worker,
            request("/v1/chat/completions/input_tokens", &changed, true),
        )
        .await?;
        assert_eq!(result, Ok(()));
        let (result, _) = perform(&mut worker, request("/reset", &[], true)).await?;
        assert_eq!(result, Ok(()));
        let (result, _) =
            perform(&mut worker, request("/v1/chat/completions", &changed, true)).await?;
        assert_eq!(result, Err(NativeBackendError::CountMismatch));
        for bytes in [&body, &changed] {
            let (result, _) = perform(
                &mut worker,
                request("/v1/chat/completions/input_tokens", bytes, true),
            )
            .await?;
            assert_eq!(result, Ok(()));
            let (result, _) =
                perform(&mut worker, request("/v1/chat/completions", bytes, true)).await?;
            assert_eq!(result, Ok(()));
        }
        assert_eq!(observed.executions.load(Ordering::Relaxed), 2);
        Ok(())
    })
}

#[test]
fn private_context_capacity_controls_admission_and_readiness() -> Result<(), NativeBackendError> {
    let profile = ModelProfile {
        context_tokens: 32_768,
        ..ModelProfile::default()
    };
    assert_eq!(profile.readiness(42)["data"][0]["context_tokens"], 32_768);
    let prompt = 32_768 - 128 - crate::TEMPLATE_MARGIN_TOKENS;
    assert!(
        pending(true, 128)?
            .admit_with_context(profile.context_tokens, |_| Ok(prompt))
            .is_ok()
    );
    assert!(matches!(
        pending(true, 128)?.admit_with_context(profile.context_tokens, |_| Ok(prompt + 1)),
        Err(Rejection::ContextLimit),
    ));
    assert!(matches!(
        pending(true, 128)?.admit(|_| Ok(prompt)),
        Err(Rejection::ContextLimit),
    ));
    assert!(matches!(
        pending(true, 128)?
            .admit_with_context(4_352, |_| Ok(
                4_352 - 128 - crate::TEMPLATE_MARGIN_TOKENS + 1
            )),
        Err(Rejection::ContextLimit),
    ));
    assert!(matches!(
        pending(true, 128)?.admit_with_context(profile.context_tokens, |_| Ok(usize::MAX)),
        Err(Rejection::ContextLimit),
    ));
    Ok(())
}

#[test]
fn private_profile_readiness_binds_exact_representation_adapter_and_dynamic_scale() {
    use bonsai_prism_runtime::model::swift::{self, Representation};
    let legacy = ModelProfile::default().readiness(42);
    assert_eq!(
        legacy,
        json!({"data":[{"id":"Ternary-Bonsai-2.5-27B-PQ2_0", "object":"model",
        "model_sha256":swift::BONSAI_2_5_PQ2_SHA256, "template_sha256":swift::TEMPLATE_SHA256,
        "weight_representation":"Bonsai-2.5-PQ2_0",
        "runtime":"prism-inference", "supports_cognitive_controls":true,
        "context_tokens":8192, "seed":42, "row_workers":1,
        "startup_projection":{"schema_version":1,"requested":"auto","effective":"cpu",
            "identity":null,"resident_tensors":0,"resident_weight_bytes":0,"host_metadata_bytes":0}}]})
    );
    let reused = ModelProfile {
        prompt_reuse: bonsai_prism_runtime::runtime::PromptReuse::Latest,
        ..ModelProfile::default()
    }
    .readiness(42);
    let mut expected_reused = legacy.clone();
    expected_reused["data"][0]["prompt_reuse"] = json!("latest");
    assert_eq!(reused, expected_reused);
    let vision = ModelProfile {
        vision: true,
        image_max_tokens: Some(1_024),
        ..ModelProfile::default()
    }
    .readiness(42);
    let mut expected_vision = legacy;
    expected_vision["data"][0]["vision"] = json!(true);
    expected_vision["data"][0]["mmproj_sha256"] = json!(swift::MMPROJ_SHA256);
    expected_vision["data"][0]["image_max_tokens"] = json!(1_024);
    assert_eq!(vision, expected_vision);
    let zwz2_vision = ModelProfile {
        vision: true,
        mmproj_sha256: Some(swift::ZWZ2_MMPROJ_SHA256),
        image_max_tokens: Some(1_024),
        ..ModelProfile::default()
    }
    .readiness(42);
    let mut expected_zwz2_vision = expected_vision;
    expected_zwz2_vision["data"][0]["mmproj_sha256"] = json!(swift::ZWZ2_MMPROJ_SHA256);
    assert_eq!(zwz2_vision, expected_zwz2_vision);
    let daisy_sha = "cd".repeat(32);
    for representation in [Representation::Bonsai25Pq2, Representation::Bonsai25Ptq1] {
        for daisyrose in [false, true] {
            let reply = ModelProfile {
                representation,
                daisyrose_adapter: daisyrose,
                daisyrose_adapter_sha256: daisyrose.then(|| Arc::from(daisy_sha.as_str())),
                daisyrose_adapter_max_rank: daisyrose.then_some(16),
                ..ModelProfile::default()
            }
            .readiness(17);
            let selected = &reply["data"][0];
            assert_eq!(selected["model_sha256"], representation.model_sha256());
            assert_eq!(selected["weight_representation"], representation.name());
            if daisyrose {
                assert_eq!(selected["supports_daisyrose_scale"], json!(true));
                assert_eq!(selected["daisyrose_scale_range"], json!([0, 2]));
                assert_eq!(selected["daisyrose_adapter_sha256"], json!(daisy_sha));
                assert_eq!(selected["daisyrose_adapter_max_rank"], json!(16));
            } else {
                assert!(selected.get("supports_daisyrose_scale").is_none());
            }
        }
    }
}

#[test]
fn canonical_daisyrose_lora_validates_id_and_defaults() -> TestResult {
    let base_bytes = pending(true, 128).map_err(|e| format!("{e:?}"))?.body;
    let daisy_only = ModelProfile {
        daisyrose_adapter: true,
        daisyrose_adapter_sha256: Some(Arc::from("cd".repeat(32))),
        daisyrose_adapter_max_rank: Some(16),
        ..ModelProfile::default()
    };

    assert!(parse_canonical_chat_for_profile(&base_bytes, &daisy_only).is_ok());

    let mut value: Value = serde_json::from_slice(&base_bytes)?;
    value["lora"] = json!([{"id": 0, "scale": 0.75}]);
    assert!(parse_canonical_chat_for_profile(&serde_json::to_vec(&value)?, &daisy_only).is_ok());
    for invalid in [
        json!([{"id": 1, "scale": 0.75}]),
        json!([{"id": 0, "scale": 1.3}, {"id": 0, "scale": 0.5}]),
        json!([{"id": 0, "scale": 2.1}]),
    ] {
        value["lora"] = invalid;
        assert!(
            parse_canonical_chat_for_profile(&serde_json::to_vec(&value)?, &daisy_only).is_err()
        );
    }
    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Covers residual-projection model readiness and validation cases in one test."
)]
fn canonical_residual_projection_validates_and_reads_back_in_models() -> TestResult {
    let rp_sha = "ef".repeat(32);
    let profile = ModelProfile {
        residual_projection: true,
        residual_projection_sha256: Some(Arc::from(rp_sha.as_str())),
        ..ModelProfile::default()
    };
    let reply = profile.readiness(17);
    let selected = &reply["data"][0];
    assert_eq!(selected["supports_residual_projection"], json!(true));
    assert_eq!(selected["residual_projection_scale_range"], json!([0, 2]));
    assert_eq!(selected["residual_projection_sha256"], json!(rp_sha));
    assert_eq!(selected["residual_projection_is_v2"], json!(false));

    let base_bytes = pending(true, 128).map_err(|e| format!("{e:?}"))?.body;
    assert!(parse_canonical_chat_for_profile(&base_bytes, &profile).is_ok());

    let mut value: Value = serde_json::from_slice(&base_bytes)?;
    value["residual_projection"] = json!({
        "scale": 1.0,
        "norm_preserving": true,
        "layer_min": 8,
        "layer_max": 56
    });
    let encoded = serde_json::to_vec(&value)?;
    assert!(parse_canonical_chat_for_profile(&encoded, &ModelProfile::default()).is_err());
    let pending_rp =
        parse_canonical_chat_for_profile(&encoded, &profile).map_err(|e| format!("{e:?}"))?;
    let roundtrip: Value = serde_json::from_slice(&pending_rp.body)?;
    assert_eq!(
        roundtrip["residual_projection"],
        json!({
            "scale": 1.0,
            "norm_preserving": true,
            "layer_min": 8,
            "layer_max": 56
        })
    );

    for invalid in [
        json!({"scale": -0.1}),
        json!({"scale": 2.1}),
        json!({"scale": 1.0, "layer_min": 64}),
        json!({"scale": 1.0, "layer_min": 20, "layer_max": 10}),
        json!({"scale": 1.0, "unknown": 1}),
        json!({"scale": 1.0, "threshold": -0.1}),
        json!({"scale": 1.0, "threshold": 1000.1}),
        json!({"scale": 1.0, "threshold": "bad"}),
        json!({"scale": 1.0, "threshold": -0.0_f64}),
    ] {
        value["residual_projection"] = invalid;
        assert!(parse_canonical_chat_for_profile(&serde_json::to_vec(&value)?, &profile).is_err());
    }

    value["residual_projection"] = json!({"scale": 1.0, "threshold": 0.75});
    let pending_tau = parse_canonical_chat_for_profile(&serde_json::to_vec(&value)?, &profile)
        .map_err(|e| format!("{e:?}"))?;
    let roundtrip_tau: Value = serde_json::from_slice(&pending_tau.body)?;
    assert_eq!(
        roundtrip_tau["residual_projection"],
        json!({
            "scale": 1.0,
            "norm_preserving": false,
            "threshold": 0.75
        })
    );

    value["residual_projection"] = json!({"scale": 1.0, "threshold": null});
    let pending_null_tau = parse_canonical_chat_for_profile(&serde_json::to_vec(&value)?, &profile)
        .map_err(|e| format!("{e:?}"))?;
    let roundtrip_null_tau: Value = serde_json::from_slice(&pending_null_tau.body)?;
    assert_eq!(
        roundtrip_null_tau["residual_projection"],
        json!({
            "scale": 1.0,
            "norm_preserving": false
        })
    );

    // v2 readiness emits residual_projection_is_v2: true, preserves omitted norm_preserving for
    // downstream bundle.default_norm_preserving(), and rejects global threshold with HTTP 400.
    let v2_profile = ModelProfile {
        residual_projection_is_v2: true,
        ..profile
    };
    let v2_reply = v2_profile.readiness(17);
    assert_eq!(
        v2_reply["data"][0]["residual_projection_is_v2"],
        json!(true)
    );

    value["residual_projection"] = json!({"scale": 1.0});
    let v2_omitted_np = parse_canonical_chat_for_profile(&serde_json::to_vec(&value)?, &v2_profile)
        .map_err(|e| format!("{e:?}"))?;
    let v2_roundtrip: Value = serde_json::from_slice(&v2_omitted_np.body)?;
    assert_eq!(v2_roundtrip["residual_projection"], json!({"scale": 1.0}));
    assert!(
        v2_roundtrip["residual_projection"]
            .get("norm_preserving")
            .is_none()
    );

    value["residual_projection"] = json!({"scale": 1.0, "norm_preserving": false});
    let v2_explicit_np =
        parse_canonical_chat_for_profile(&serde_json::to_vec(&value)?, &v2_profile)
            .map_err(|e| format!("{e:?}"))?;
    let v2_explicit_roundtrip: Value = serde_json::from_slice(&v2_explicit_np.body)?;
    assert_eq!(
        v2_explicit_roundtrip["residual_projection"],
        json!({"scale": 1.0, "norm_preserving": false})
    );

    let vulkan_v1_profile = ModelProfile {
        placement: Placement::Vulkan,
        residual_projection: true,
        residual_projection_is_v2: false,
        residual_projection_sha256: Some(Arc::from(rp_sha.as_str())),
        ..ModelProfile::default()
    };
    let vulkan_v2_profile = ModelProfile {
        residual_projection_is_v2: true,
        ..vulkan_v1_profile.clone()
    };
    let vk_v2_reply = vulkan_v2_profile.readiness(17);
    assert_eq!(
        vk_v2_reply["data"][0]["residual_projection_is_v2"],
        json!(true)
    );
    for tau in [0.0, 0.75] {
        value["residual_projection"] = json!({"scale": 1.0, "threshold": tau});
        let tau_bytes = serde_json::to_vec(&value)?;
        assert_eq!(
            parse_canonical_chat_for_profile(&tau_bytes, &v2_profile).err(),
            Some(NativeBackendError::Schema)
        );
        assert_eq!(
            parse_canonical_chat_for_profile(&tau_bytes, &vulkan_v2_profile).err(),
            Some(NativeBackendError::Schema)
        );
        let vk_v1_tau = parse_canonical_chat_for_profile(&tau_bytes, &vulkan_v1_profile)
            .map_err(|e| format!("{e:?}"))?;
        let vk_v1_roundtrip: Value = serde_json::from_slice(&vk_v1_tau.body)?;
        assert_eq!(
            vk_v1_roundtrip["residual_projection"],
            json!({
                "scale": 1.0,
                "norm_preserving": false,
                "threshold": tau
            })
        );
    }

    run(async {
        let observed = Observation::default();
        let mut worker =
            Worker::new(FakeEngine(observed.clone()), 42).map_err(|e| format!("{e:?}"))?;
        for rejected_profile in [v2_profile, vulkan_v2_profile] {
            worker.profile = rejected_profile;
            value["residual_projection"] = json!({"scale": 1.0, "threshold": 0.5});
            let bad_body = serde_json::to_vec(&value)?;
            let (res, reply) = perform(
                &mut worker,
                request("/v1/chat/completions", &bad_body, true),
            )
            .await?;
            assert_eq!(res, Err(NativeBackendError::Schema));
            assert!(
                reply.starts_with(b"HTTP/1.1 400 "),
                "expected HTTP 400 rejection, got: {}",
                String::from_utf8_lossy(&reply)
            );
        }
        assert_eq!(observed.executions.load(Ordering::Relaxed), 0);
        Ok(())
    })?;
    Ok(())
}

#[test]
fn private_rotated_cache_readiness_reports_startup_identity_and_rejects_request_overrides()
-> TestResult {
    use bonsai_prism_runtime::graph::KvCachePolicy;

    run(async {
        for kv_cache in [
            KvCachePolicy::Rotated4,
            KvCachePolicy::Rotated4FittedValues,
            KvCachePolicy::Rotated4FittedKv,
            KvCachePolicy::Rotated4Keys3Values,
        ] {
            let identity: Arc<str> = Arc::from(format!(
                "verified-model:graph:kv-{}-d256-rht3-v1:scale-1.3",
                kv_cache.name()
            ));
            let observed = Observation {
                kv_cache: Some(kv_cache),
                startup_graph_identity: Some(identity.clone()),
                ..Observation::default()
            };
            let mut worker =
                Worker::new(FakeEngine(observed.clone()), 42).map_err(|e| format!("{e:?}"))?;
            for route in ["/v1/models", "/props"] {
                let (result, reply) = perform(&mut worker, request(route, &[], true)).await?;
                assert_eq!(result, Ok(()));
                let end = reply
                    .array_windows()
                    .position(|part| part == b"\r\n\r\n")
                    .ok_or("missing readiness response head")?
                    + 4;
                let body: Value = serde_json::from_slice(&reply[end..])?;
                let selected = &body["data"][0];
                assert_eq!(selected["context_tokens"], 8192);
                assert_eq!(selected["kv_cache"], kv_cache.name());
                assert_eq!(selected["startup_graph_identity"], identity.as_ref());
                assert!(selected.get("graph_identity").is_none());
            }
            let original = pending(true, 128).map_err(|e| format!("{e:?}"))?.body;
            let mut value: Value = serde_json::from_slice(&original)?;
            value["kv_cache"] = json!("f16");
            assert!(
                parse_canonical_chat_for_profile(&serde_json::to_vec(&value)?, &worker.profile)
                    .is_err()
            );
            assert_eq!(observed.executions.load(Ordering::Relaxed), 0);
            assert_eq!(observed.preparations.load(Ordering::Relaxed), 0);
        }
        Ok(())
    })
}

#[test]
fn private_cache_profile_rejects_missing_unbounded_or_inconsistent_graph_identity() {
    use bonsai_prism_runtime::graph::KvCachePolicy;

    for (kv_cache, identity) in [
        (KvCachePolicy::F16, Some(Arc::<str>::from("unexpected"))),
        (KvCachePolicy::Rotated4, None),
        (KvCachePolicy::Rotated4Keys3Values, Some(Arc::from(""))),
        (KvCachePolicy::Rotated4, Some(Arc::from("x".repeat(4097)))),
    ] {
        let observed = Observation {
            kv_cache: Some(kv_cache),
            startup_graph_identity: identity,
            ..Observation::default()
        };
        assert!(matches!(
            Worker::new(FakeEngine(observed.clone()), 42),
            Err(NativeBackendError::Configuration)
        ));
        assert!(observed.terminated.load(Ordering::Acquire));
    }
}

fn cpu_base_graph_identity(cache: bonsai_prism_runtime::graph::KvCachePolicy) -> String {
    use bonsai_prism_runtime::graph::{KvCachePolicy, SWIFT_GRAPH_CONTRACT};
    let contract = if cache == KvCachePolicy::F16 {
        SWIFT_GRAPH_CONTRACT.to_owned()
    } else {
        SWIFT_GRAPH_CONTRACT.replace("kv-f16", &format!("kv-{}-d256-rht3-v1", cache.name()))
    };
    format!("verified-model:{contract}")
}

#[test]
fn private_cpu_prefill_readiness_binds_tiles_scratch_and_latest_reuse() -> TestResult {
    use bonsai_prism_runtime::{runtime::PromptReuse, swift_session::CpuPrefill};

    run(async {
        for (tokens, cache) in [8, 16, 32].into_iter().flat_map(|tokens| {
            [
                bonsai_prism_runtime::graph::KvCachePolicy::F16,
                bonsai_prism_runtime::graph::KvCachePolicy::Rotated4,
                bonsai_prism_runtime::graph::KvCachePolicy::Rotated4Keys3Values,
            ]
            .map(|cache| (tokens, cache))
        }) {
            let prefill = CpuPrefill::new(tokens, 64 * 1024 * 1024)?;
            let identity: Arc<str> = Arc::from(format!(
                "{}:cpu-tiled-ffn-v1:{tokens}",
                cpu_base_graph_identity(cache),
            ));
            let observed = Observation {
                kv_cache: Some(cache),
                cpu_prefill: Some(prefill),
                prompt_reuse: PromptReuse::Latest,
                startup_graph_identity: Some(identity.clone()),
                ..Observation::default()
            };
            let mut worker = Worker::new(FakeEngine(observed.clone()), 42)
                .map_err(|error| format!("{error:?}"))?;
            for route in ["/v1/models", "/props"] {
                let (result, reply) = perform(&mut worker, request(route, &[], true)).await?;
                assert_eq!(result, Ok(()));
                let end = reply
                    .array_windows()
                    .position(|part| part == b"\r\n\r\n")
                    .ok_or("missing readiness response head")?
                    + 4;
                let body: Value = serde_json::from_slice(&reply[end..])?;
                let profile = &body["data"][0];
                assert_eq!(profile["cpu_prefill_tokens"], tokens);
                assert_eq!(
                    profile["cpu_prefill_scratch_bytes"],
                    prefill.scratch_bytes()
                );
                assert_eq!(profile["prompt_reuse"], "latest");
                assert_eq!(profile["startup_graph_identity"], identity.as_ref());
                if cache == bonsai_prism_runtime::graph::KvCachePolicy::F16 {
                    assert!(profile.get("kv_cache").is_none());
                } else {
                    assert_eq!(profile["kv_cache"], cache.name());
                }
                assert!(profile.get("cpu_speculative_tokens").is_none());
            }
            let original = pending(true, 128)
                .map_err(|error| format!("{error:?}"))?
                .body;
            for field in ["cpu_prefill_tokens", "cpu_prefill_scratch_bytes"] {
                let mut value: Value = serde_json::from_slice(&original)?;
                value[field] = json!(8);
                assert!(
                    parse_canonical_chat_for_profile(&serde_json::to_vec(&value)?, &worker.profile)
                        .is_err()
                );
            }
            assert_eq!(observed.executions.load(Ordering::Relaxed), 0);
        }
        Ok(())
    })
}

#[test]
fn private_cpu_prefill_rejects_mismatched_precision_or_graph_selection() -> TestResult {
    use bonsai_prism_runtime::{graph::KvCachePolicy, swift_session::CpuPrefill};

    let prefill = CpuPrefill::new(8, 64 * 1024 * 1024)?;
    for (cache, identity) in [
        (KvCachePolicy::F16, None),
        (
            KvCachePolicy::F16,
            Some(Arc::from("verified-model:kv-f16:cpu-tiled-ffn-v1:16")),
        ),
        (
            KvCachePolicy::F16,
            Some(Arc::from(
                "verified-model:kv-f16:cpu-tiled-ffn-v1:8:gdn-wy-f32-v1",
            )),
        ),
        (
            KvCachePolicy::Rotated4,
            Some(Arc::from("verified-model:kv-f16:cpu-tiled-ffn-v1:8")),
        ),
    ] {
        let observed = Observation {
            kv_cache: Some(cache),
            cpu_prefill: Some(prefill),
            startup_graph_identity: identity,
            ..Observation::default()
        };
        assert!(matches!(
            Worker::new(FakeEngine(observed), 42),
            Err(NativeBackendError::Configuration)
        ));
    }
    Ok(())
}

#[test]
fn private_cpu_speculation_readiness_binds_sampler_profile_and_all_reserves() -> TestResult {
    use bonsai_prism_runtime::{
        graph::KvCachePolicy,
        runtime::PromptReuse,
        swift_session::{CpuPrefill, CpuSpeculation, STATE_MEMORY_BYTES},
    };
    run(async {
        for (tokens, cache) in [1, 4, 8].into_iter().flat_map(|tokens| {
            [
                KvCachePolicy::F16,
                KvCachePolicy::Rotated4,
                KvCachePolicy::Rotated4Keys3Values,
            ]
            .map(|cache| (tokens, cache))
        }) {
            let prefill = CpuPrefill::new(8, 64 * 1024 * 1024)?;
            let speculation = CpuSpeculation::new(tokens, 16 * 1024 * 1024, STATE_MEMORY_BYTES)?;
            let identity: Arc<str> = Arc::from(format!(
                "{}:multi-rank-lora-v1:daisyrose:3fa66666:cpu-tiled-ffn-v1:8:cpu-tiled-verify-v1",
                cpu_base_graph_identity(cache),
            ));
            let observed = Observation {
                kv_cache: Some(cache),
                cpu_prefill: Some(prefill),
                cpu_speculation: Some(speculation),
                prompt_reuse: PromptReuse::Latest,
                startup_graph_identity: Some(identity.clone()),
                ..Observation::default()
            };
            let mut worker = Worker::new(FakeEngine(observed.clone()), 42)
                .map_err(|error| format!("{error:?}"))?;
            let (result, reply) = perform(&mut worker, request("/v1/models", &[], true)).await?;
            assert_eq!(result, Ok(()));
            let end = reply
                .array_windows()
                .position(|part| part == b"\r\n\r\n")
                .ok_or("missing readiness response head")?
                + 4;
            let body: Value = serde_json::from_slice(&reply[end..])?;
            let profile = &body["data"][0];
            assert_eq!(profile["cpu_speculative_tokens"], tokens);
            assert!(profile.get("cpu_speculative_mode").is_none());
            assert_eq!(
                profile["cpu_verification_scratch_bytes"],
                speculation.verification_scratch_bytes()
            );
            assert_eq!(
                profile["cpu_speculative_checkpoint_bytes"],
                speculation.checkpoint_bytes()
            );
            assert_eq!(profile["startup_graph_identity"], identity.as_ref());
            assert_eq!(profile["prompt_reuse"], "latest");
            let original = pending(true, 128)
                .map_err(|error| format!("{error:?}"))?
                .body;
            for field in [
                "cpu_speculative_tokens",
                "cpu_verification_scratch_bytes",
                "cpu_speculative_checkpoint_bytes",
            ] {
                let mut value: Value = serde_json::from_slice(&original)?;
                value[field] = json!(4);
                assert!(
                    parse_canonical_chat_for_profile(&serde_json::to_vec(&value)?, &worker.profile)
                        .is_err()
                );
            }
            assert_eq!(observed.executions.load(Ordering::Relaxed), 0);
        }
        Ok(())
    })
}

#[test]
fn private_mtp_speculation_advertises_mode_in_readiness_and_preserves_reserves() -> TestResult {
    use bonsai_prism_runtime::{
        graph::KvCachePolicy,
        model::swift,
        runtime::PromptReuse,
        swift_session::{
            CpuPrefill, CpuSpeculation, STATE_MEMORY_BYTES, mtp_checkpoint_bytes,
        },
    };
    run(async {
        let prefill = CpuPrefill::new(8, 64 * 1024 * 1024)?;
        let mtp_cp = STATE_MEMORY_BYTES + mtp_checkpoint_bytes(swift::CONTEXT_TOKENS)?;
        let speculation = CpuSpeculation::new_mtp(4, 16 * 1024 * 1024, mtp_cp)?;
        let identity: Arc<str> = Arc::from(format!(
            "{}:multi-rank-lora-v1:daisyrose:3fa66666:cpu-tiled-ffn-v1:8:cpu-tiled-verify-v1",
            cpu_base_graph_identity(KvCachePolicy::F16),
        ));
        let observed = Observation {
            kv_cache: Some(KvCachePolicy::F16),
            cpu_prefill: Some(prefill),
            cpu_speculation: Some(speculation),
            prompt_reuse: PromptReuse::Latest,
            startup_graph_identity: Some(identity.clone()),
            ..Observation::default()
        };
        let mut worker = Worker::new(FakeEngine(observed.clone()), 42)
            .map_err(|error| format!("{error:?}"))?;
        let (result, reply) = perform(&mut worker, request("/v1/models", &[], true)).await?;
        assert_eq!(result, Ok(()));
        let end = reply
            .array_windows()
            .position(|part| part == b"\r\n\r\n")
            .ok_or("missing readiness response head")?
            + 4;
        let body: Value = serde_json::from_slice(&reply[end..])?;
        let profile = &body["data"][0];
        assert_eq!(profile["cpu_speculative_mode"], "mtp");
        assert_eq!(profile["cpu_speculative_tokens"], 4);
        assert_eq!(
            profile["cpu_verification_scratch_bytes"],
            speculation.verification_scratch_bytes()
        );
        assert_eq!(profile["cpu_speculative_checkpoint_bytes"], mtp_cp);
        assert_eq!(profile["startup_graph_identity"], identity.as_ref());
        assert_eq!(observed.executions.load(Ordering::Relaxed), 0);
        Ok(())
    })
}

#[test]
fn private_cpu_speculation_rejects_missing_or_mismatched_graph_and_recovery_profiles() -> TestResult
{
    use bonsai_prism_runtime::{
        graph::KvCachePolicy,
        swift_session::{CpuPrefill, CpuSpeculation, STATE_MEMORY_BYTES},
    };
    let prefill = CpuPrefill::new(8, 64 * 1024 * 1024)?;
    let speculation = CpuSpeculation::new(4, 16 * 1024 * 1024, STATE_MEMORY_BYTES)?;
    for (cache, tile, identity) in [
        (
            KvCachePolicy::F16,
            None,
            "verified-model:kv-f16:cpu-tiled-ffn-v1:8:cpu-tiled-verify-v1",
        ),
        (
            KvCachePolicy::F16,
            Some(prefill),
            "verified-model:kv-f16:cpu-tiled-ffn-v1:8",
        ),
        (
            KvCachePolicy::F16,
            Some(prefill),
            "verified-model:cpu-tiled-ffn-v1:8:cpu-tiled-verify-v1",
        ),
        (
            KvCachePolicy::F16,
            Some(prefill),
            "verified-model:kv-f16:kv-f16:cpu-tiled-ffn-v1:8:cpu-tiled-verify-v1",
        ),
        (
            KvCachePolicy::F16,
            Some(prefill),
            "verified-model:kv-f16-unknown:cpu-tiled-ffn-v1:8:cpu-tiled-verify-v1",
        ),
        (
            KvCachePolicy::F16,
            Some(prefill),
            "verified-model:kv-f16:cpu-tiled-ffn-v1:16:cpu-tiled-verify-v1",
        ),
        (
            KvCachePolicy::F16,
            Some(prefill),
            "verified-model:kv-f16:cpu-tiled-ffn-v1:8:gdn-wy-f32-v1:cpu-tiled-verify-v1",
        ),
        (
            KvCachePolicy::Rotated4,
            Some(prefill),
            "verified-model:kv-rsq4k3v-d256-rht3-v1:cpu-tiled-ffn-v1:8:cpu-tiled-verify-v1",
        ),
        (
            KvCachePolicy::F16,
            Some(prefill),
            "verified-model:kv-rsq4-d256-rht3-v1:cpu-tiled-ffn-v1:8:cpu-tiled-verify-v1",
        ),
        (
            KvCachePolicy::Rotated4,
            Some(prefill),
            "verified-model:kv-rsq4-d256-rht3-v1:kv-rsq4k3v-d256-rht3-v1:cpu-tiled-ffn-v1:8:cpu-tiled-verify-v1",
        ),
    ] {
        let observed = Observation {
            kv_cache: Some(cache),
            cpu_prefill: tile,
            cpu_speculation: Some(speculation),
            startup_graph_identity: Some(Arc::from(identity)),
            ..Observation::default()
        };
        assert!(matches!(
            Worker::new(FakeEngine(observed), 42),
            Err(NativeBackendError::Configuration)
        ));
    }
    let observed = Observation {
        cpu_prefill: Some(prefill),
        cpu_speculation: Some(CpuSpeculation::new(
            4,
            16 * 1024 * 1024,
            STATE_MEMORY_BYTES - 1,
        )?),
        startup_graph_identity: Some(Arc::from(
            "verified-model:kv-f16:cpu-tiled-ffn-v1:8:cpu-tiled-verify-v1",
        )),
        ..Observation::default()
    };
    assert!(matches!(
        Worker::new(FakeEngine(observed), 42),
        Err(NativeBackendError::Configuration)
    ));
    Ok(())
}

#[test]
fn private_cpu_prefill_gdn_wy_f32_and_mixed_phase_hexagon_startup_bind_readiness() -> TestResult {
    use bonsai_prism_runtime::{graph::KvCachePolicy, swift_session::CpuPrefill};
    use profile::ProjectionStartup;

    run(async {
        for (chunkwise, suffix) in [(false, ""), (true, ":gdn-wy-f32-v1")] {
            for startup in [
                ProjectionStartup::NativeQ2 {
                    resident_tensors: 168,
                    resident_weight_bytes: 2_888_663_040,
                    host_metadata_bytes: 524_128,
                },
                ProjectionStartup::NativeQ2Partial {
                    architecture: 73,
                    resident_tensors: 84,
                    resident_weight_bytes: 1_444_331_520,
                    host_metadata_bytes: 262_064,
                },
            ] {
                let mut prefill = CpuPrefill::new(16, 64 * 1024 * 1024)?;
                if chunkwise {
                    prefill = prefill.with_chunkwise_gdn();
                }
                let identity: Arc<str> = Arc::from(format!(
                    "{}:cpu-tiled-ffn-v1:16{suffix}",
                    cpu_base_graph_identity(KvCachePolicy::F16),
                ));
                let observed = Observation {
                    kv_cache: Some(KvCachePolicy::F16),
                    cpu_prefill: Some(prefill),
                    startup_graph_identity: Some(identity.clone()),
                    startup_projection: Some(startup),
                    ..Observation::default()
                };
                let mut worker = Worker::with_placement(FakeEngine(observed), 42, Placement::Auto)
                    .map_err(|error| format!("{error:?}"))?;
                let (result, reply) =
                    perform(&mut worker, request("/v1/models", &[], true)).await?;
                assert_eq!(result, Ok(()));
                let end = reply
                    .array_windows()
                    .position(|part| part == b"\r\n\r\n")
                    .ok_or("missing readiness response head")?
                    + 4;
                let body: Value = serde_json::from_slice(&reply[end..])?;
                let model = &body["data"][0];
                assert_eq!(model["cpu_prefill_tokens"], 16);
                assert_eq!(
                    model["cpu_prefill_gdn"],
                    if chunkwise {
                        json!("wy-f32")
                    } else {
                        Value::Null
                    }
                );
                assert_eq!(model["startup_graph_identity"], identity.as_ref());
                assert_ne!(model["startup_projection"]["effective"], "cpu");
            }
        }

        Ok(())
    })
}

#[test]
fn private_cpu_prefill_gdn_wy_f32_rejects_mismatched_identity_and_accepts_speculation() -> TestResult
{
    use bonsai_prism_runtime::{graph::KvCachePolicy, swift_session::CpuPrefill};

    run(async {
        let chunkwise = CpuPrefill::new(8, 64 * 1024 * 1024)?.with_chunkwise_gdn();
        let rotated_ok = Observation {
            kv_cache: Some(KvCachePolicy::Rotated4),
            cpu_prefill: Some(chunkwise),
            startup_graph_identity: Some(Arc::from(
                "verified-model:kv-rsq4-d256-rht3-v1:cpu-tiled-ffn-v1:8:gdn-wy-f32-v1",
            )),
            ..Observation::default()
        };
        assert!(Worker::new(FakeEngine(rotated_ok), 42).is_ok());
        let wy_spec_ok = Observation {
            kv_cache: Some(KvCachePolicy::Rotated4),
            cpu_prefill: Some(chunkwise),
            cpu_speculation: Some(bonsai_prism_runtime::swift_session::CpuSpeculation::new(
                4,
                16 * 1024 * 1024,
                bonsai_prism_runtime::swift_session::STATE_MEMORY_BYTES,
            )?),
            startup_graph_identity: Some(Arc::from(
                "verified-model:kv-rsq4-d256-rht3-v1:cpu-tiled-ffn-v1:8:gdn-wy-f32-v1:cpu-tiled-verify-v1",
            )),
            ..Observation::default()
        };
        assert!(Worker::new(FakeEngine(wy_spec_ok), 42).is_ok());
        for (cache, identity) in [
            (
                KvCachePolicy::F16,
                "verified-model:kv-f16:cpu-tiled-ffn-v1:8",
            ),
            (
                KvCachePolicy::F16,
                "verified-model:kv-f16:gdn-wy-f32-v1:cpu-tiled-ffn-v1:8:gdn-wy-f32-v1",
            ),
            (
                KvCachePolicy::Rotated4,
                "verified-model:kv-rsq4-d256-rht3-v1:cpu-tiled-ffn-v1:8",
            ),
        ] {
            let observed = Observation {
                kv_cache: Some(cache),
                cpu_prefill: Some(chunkwise),
                startup_graph_identity: Some(Arc::from(identity)),
                ..Observation::default()
            };
            assert!(matches!(
                Worker::new(FakeEngine(observed), 42),
                Err(NativeBackendError::Configuration)
            ));
        }
        Ok(())
    })
}

#[test]
fn private_cpu_speculation_allows_mixed_phase_hexagon_and_composite_readiness() -> TestResult {
    use bonsai_prism_runtime::{
        graph::KvCachePolicy,
        swift_session::{CpuPrefill, CpuSpeculation, STATE_MEMORY_BYTES},
    };
    use profile::ProjectionStartup;

    assert!(worker::should_release_executor_host_weights(false, false));
    assert!(!worker::should_release_executor_host_weights(true, false));
    assert!(!worker::should_release_executor_host_weights(false, true));
    assert!(!worker::should_release_executor_host_weights(true, true));

    run(async {
        let prefill = CpuPrefill::new(16, 64 * 1024 * 1024)?;
        let speculation = CpuSpeculation::new(4, 16 * 1024 * 1024, STATE_MEMORY_BYTES)?;
        let identity: Arc<str> = Arc::from(format!(
            "{}:cpu-tiled-ffn-v1:16:cpu-tiled-verify-v1",
            cpu_base_graph_identity(KvCachePolicy::F16),
        ));
        for (placement, startup, expected_effective) in [
            (
                Placement::Auto,
                ProjectionStartup::NativeQ2 {
                    resident_tensors: 168,
                    resident_weight_bytes: 2_888_663_040,
                    host_metadata_bytes: 524_128,
                },
                "hexagon-native-q2",
            ),
            (
                Placement::Auto,
                ProjectionStartup::NativeQ2Partial {
                    architecture: 81,
                    resident_tensors: 84,
                    resident_weight_bytes: 1_444_331_520,
                    host_metadata_bytes: 262_064,
                },
                "hexagon-native-q2-partial",
            ),
            (
                Placement::Composite,
                composite_startup(109, 273, 262_144),
                "composite-hexagon-vulkan",
            ),
        ] {
            let observed = Observation {
                kv_cache: Some(KvCachePolicy::F16),
                cpu_prefill: Some(prefill),
                cpu_speculation: Some(speculation),
                startup_graph_identity: Some(identity.clone()),
                startup_projection: Some(startup),
                ..Observation::default()
            };
            let mut worker = Worker::with_placement(FakeEngine(observed), 42, placement)
                .map_err(|error| format!("{error:?}"))?;
            let (result, reply) = perform(&mut worker, request("/v1/models", &[], true)).await?;
            assert_eq!(result, Ok(()));
            let end = reply
                .array_windows()
                .position(|part| part == b"\r\n\r\n")
                .ok_or("missing readiness response head")?
                + 4;
            let body: Value = serde_json::from_slice(&reply[end..])?;
            let model = &body["data"][0];
            assert_eq!(model["cpu_prefill_tokens"], 16);
            assert_eq!(model["cpu_speculative_tokens"], 4);
            assert_eq!(model["startup_graph_identity"], identity.as_ref());
            assert_eq!(model["startup_projection"]["effective"], expected_effective);
        }
        Ok(())
    })
}

#[test]
fn private_prompt_end_and_multi_branch_checkpoints_validate_and_bind_readiness() -> TestResult {
    use bonsai_prism_runtime::runtime::PromptReuse;

    run(async {
        let observed = Observation {
            prompt_reuse: PromptReuse::PromptEndAndLatest,
            prompt_reuse_checkpoints: Some(4),
            ..Observation::default()
        };
        let mut worker =
            Worker::new(FakeEngine(observed), 42).map_err(|error| format!("{error:?}"))?;
        let (result, reply) = perform(&mut worker, request("/v1/models", &[], true)).await?;
        assert_eq!(result, Ok(()));
        let end = reply
            .array_windows()
            .position(|part| part == b"\r\n\r\n")
            .ok_or("missing readiness response head")?
            + 4;
        let body: Value = serde_json::from_slice(&reply[end..])?;
        assert_eq!(body["data"][0]["prompt_reuse"], "prompt-end-and-latest");
        assert_eq!(body["data"][0]["prompt_reuse_checkpoints"], 4);

        for bad_slots in [0_usize, 9] {
            let observed = Observation {
                prompt_reuse: PromptReuse::PromptEndAndLatest,
                prompt_reuse_checkpoints: Some(bad_slots),
                ..Observation::default()
            };
            assert!(matches!(
                Worker::new(FakeEngine(observed), 42),
                Err(NativeBackendError::Configuration)
            ));
        }
        let disabled_multi = Observation {
            prompt_reuse: PromptReuse::Disabled,
            prompt_reuse_checkpoints: Some(2),
            ..Observation::default()
        };
        assert!(matches!(
            Worker::new(FakeEngine(disabled_multi), 42),
            Err(NativeBackendError::Configuration)
        ));
        let default_prompt_end = ModelProfile {
            prompt_reuse: PromptReuse::PromptEndAndLatest,
            prompt_reuse_checkpoints: 1,
            ..ModelProfile::default()
        }
        .readiness(42);
        assert_eq!(
            default_prompt_end["data"][0]["prompt_reuse"],
            "prompt-end-and-latest"
        );
        assert!(
            default_prompt_end["data"][0]
                .get("prompt_reuse_checkpoints")
                .is_none()
        );
        Ok(())
    })
}

#[test]
fn private_readiness_reports_engine_worker_budget_and_rejects_invalid_counts() -> TestResult {
    use bonsai_prism_runtime::kernels::MAX_ROW_WORKERS;
    run(async {
        for row_workers in [1, 4, MAX_ROW_WORKERS] {
            let observed = Observation {
                row_workers: Some(row_workers),
                ..Observation::default()
            };
            let mut worker =
                Worker::new(FakeEngine(observed.clone()), 42).map_err(|e| format!("{e:?}"))?;
            for route in ["/v1/models", "/props"] {
                let (result, reply) = perform(&mut worker, request(route, &[], true)).await?;
                assert_eq!(result, Ok(()));
                let end = reply
                    .array_windows()
                    .position(|part| part == b"\r\n\r\n")
                    .ok_or("missing readiness response head")?
                    + 4;
                let body: Value = serde_json::from_slice(&reply[end..])?;
                assert_eq!(body["data"][0]["row_workers"], row_workers);
                assert!(body["data"][0].get("parallel_row_operations").is_none());
            }
            assert_eq!(observed.executions.load(Ordering::Relaxed), 0);
            assert_eq!(observed.preparations.load(Ordering::Relaxed), 0);
        }
        for row_workers in [0, MAX_ROW_WORKERS + 1, usize::MAX] {
            let observed = Observation {
                row_workers: Some(row_workers),
                ..Observation::default()
            };
            assert!(matches!(
                Worker::new(FakeEngine(observed.clone()), 42),
                Err(NativeBackendError::Configuration)
            ));
            assert!(observed.terminated.load(Ordering::Acquire));
        }
        Ok(())
    })
}

#[test]
fn private_latest_prefix_policy_preserves_counting_and_transactional_reset_boundaries() -> TestResult
{
    use bonsai_prism_runtime::runtime::PromptReuse;

    run(async {
        let observed = Observation {
            prompt_reuse: PromptReuse::Latest,
            ..Observation::default()
        };
        let mut worker =
            Worker::new(FakeEngine(observed.clone()), 42).map_err(|error| format!("{error:?}"))?;
        let (result, reply) = perform(&mut worker, request("/v1/models", &[], true)).await?;
        assert_eq!(result, Ok(()));
        let end = reply
            .array_windows()
            .position(|part| part == b"\r\n\r\n")
            .ok_or("missing readiness head")?
            + 4;
        let readiness: Value = serde_json::from_slice(&reply[end..])?;
        assert_eq!(readiness["data"][0]["prompt_reuse"], "latest");

        let body = pending(true, 128)
            .map_err(|error| format!("{error:?}"))?
            .body;
        for committed in 1..=2 {
            let (result, _) = perform(
                &mut worker,
                request("/v1/chat/completions/input_tokens", &body, true),
            )
            .await?;
            assert_eq!(result, Ok(()));
            assert_eq!(observed.state.load(Ordering::Relaxed), committed - 1);
            let (result, _) =
                perform(&mut worker, request("/v1/chat/completions", &body, true)).await?;
            assert_eq!(result, Ok(()));
            assert_eq!(observed.state.load(Ordering::Relaxed), committed);
            assert_eq!(observed.resets.load(Ordering::Relaxed), 0);
        }

        let (result, _) = perform(
            &mut worker,
            request("/v1/chat/completions/input_tokens", &body, true),
        )
        .await?;
        assert_eq!(result, Ok(()));
        fail_acknowledgement(&mut worker, &body, false).await?;
        assert_eq!(observed.state.load(Ordering::Relaxed), 2);
        let (result, _) = perform(
            &mut worker,
            request("/v1/chat/completions/input_tokens", &body, true),
        )
        .await?;
        assert_eq!(result, Err(NativeBackendError::Engine));
        let (result, _) = perform(&mut worker, request("/reset", &[], true)).await?;
        assert_eq!(result, Ok(()));
        assert_eq!(observed.state.load(Ordering::Relaxed), 0);
        assert_eq!(observed.resets.load(Ordering::Relaxed), 1);
        // Reset invalidates the one-use count seal as well as all live prefix state.
        let (result, _) =
            perform(&mut worker, request("/v1/chat/completions", &body, true)).await?;
        assert_eq!(result, Err(NativeBackendError::CountMismatch));
        let (result, _) = perform(
            &mut worker,
            request("/v1/chat/completions/input_tokens", &body, true),
        )
        .await?;
        assert_eq!(result, Ok(()));
        let (result, _) =
            perform(&mut worker, request("/v1/chat/completions", &body, true)).await?;
        assert_eq!(result, Ok(()));
        assert_eq!(observed.state.load(Ordering::Relaxed), 1);
        assert_eq!(worker.profile.prompt_reuse, PromptReuse::Latest);
        Ok(())
    })
}

#[test]
fn private_adapter_signed_zero_changes_require_recounting() -> TestResult {
    run(async {
        let observed = Observation::default();
        let mut worker =
            Worker::new(FakeEngine(observed.clone()), 42).map_err(|e| format!("{e:?}"))?;
        worker.profile.daisyrose_adapter = true;
        let mut value: Value =
            serde_json::from_slice(&pending(true, 128).map_err(|e| format!("{e:?}"))?.body)?;
        let mut bodies = Vec::new();
        for scale in [0.0_f64, -0.0] {
            value["lora"] = json!([{"id":0,"scale":scale}]);
            bodies.push(
                parse_canonical_chat_for_profile(&serde_json::to_vec(&value)?, &worker.profile)
                    .map_err(|e| format!("{e:?}"))?
                    .body,
            );
        }
        let (result, _) = perform(
            &mut worker,
            request("/v1/chat/completions/input_tokens", &bodies[0], true),
        )
        .await?;
        assert_eq!(result, Ok(()));
        let (result, _) = perform(
            &mut worker,
            request("/v1/chat/completions", &bodies[1], true),
        )
        .await?;
        assert_eq!(result, Err(NativeBackendError::CountMismatch));
        assert_eq!(observed.executions.load(Ordering::Relaxed), 0);
        Ok(())
    })
}

#[test]
fn private_thinking_mode_controls_visible_output_and_is_bound_to_exact_count() -> TestResult {
    run(async {
        for streaming in [false, true] {
            let observed = Observation::default();
            let mut worker =
                Worker::new(FakeEngine(observed.clone()), 42).map_err(|e| format!("{e:?}"))?;
            let original = pending(streaming, 128).map_err(|e| format!("{e:?}"))?.body;
            let mut value: Value = serde_json::from_slice(&original)?;
            value["chat_template_kwargs"]["enable_thinking"] = json!(false);
            let body = parse_canonical_chat(&serde_json::to_vec(&value)?)
                .map_err(|e| format!("{e:?}"))?
                .body;
            assert_eq!(
                serde_json::from_slice::<Value>(&body)?["chat_template_kwargs"]["enable_thinking"],
                false
            );
            let (result, _) = perform(
                &mut worker,
                request("/v1/chat/completions/input_tokens", &body, true),
            )
            .await?;
            assert_eq!(result, Ok(()));
            let (result, _) = perform(
                &mut worker,
                request("/v1/chat/completions", &original, true),
            )
            .await?;
            assert_eq!(result, Err(NativeBackendError::CountMismatch));
            assert_eq!(observed.executions.load(Ordering::Relaxed), 0);

            let (result, _) = perform(
                &mut worker,
                request("/v1/chat/completions/input_tokens", &body, true),
            )
            .await?;
            assert_eq!(result, Ok(()));
            let (result, reply) =
                perform(&mut worker, request("/v1/chat/completions", &body, true)).await?;
            assert_eq!(result, Ok(()));
            let text = std::str::from_utf8(&reply)?;
            if streaming {
                assert!(!text.contains("reasoning_content"));
            } else {
                assert!(text.contains("\"reasoning_content\":\"\""));
            }
            assert!(text.contains("\"content\":\"draft"));
            assert!(text.contains("</think>answer"));
            assert_eq!(observed.executions.load(Ordering::Relaxed), 1);
        }
        Ok(())
    })
}

#[test]
fn private_health_auth_count_and_completion_use_one_prepared_input() -> TestResult {
    run(async {
        let observed = Observation::default();
        let mut worker =
            Worker::new(FakeEngine(observed.clone()), 42).map_err(|e| format!("{e:?}"))?;
        let (result, denied) = perform(&mut worker, request("/v1/models", &[], false)).await?;
        assert_eq!(result, Err(NativeBackendError::Unauthorized));
        assert!(denied.starts_with(b"HTTP/1.1 401 "));
        for route in ["/health", "/v1/models"] {
            let (result, reply) = perform(&mut worker, request(route, &[], true)).await?;
            assert_eq!(result, Ok(()));
            assert!(reply.starts_with(b"HTTP/1.1 200 "));
        }
        assert_eq!(observed.preparations.load(Ordering::Relaxed), 0);
        for streaming in [true, false] {
            let body = pending(streaming, 128).map_err(|e| format!("{e:?}"))?.body;
            let (result, count) = perform(
                &mut worker,
                request("/v1/chat/completions/input_tokens", &body, true),
            )
            .await?;
            assert_eq!(result, Ok(()));
            assert!(std::str::from_utf8(&count)?.contains("\"input_tokens\":100"));
            let (result, reply) =
                perform(&mut worker, request("/v1/chat/completions", &body, true)).await?;
            assert_eq!(result, Ok(()));
            let text = std::str::from_utf8(&reply)?;
            assert!(text.contains("draft"));
            assert!(text.contains("answer"));
            assert!(text.contains("reasoning_content"));
            assert!(text.contains("\"finish_reason\":\"length\""));
        }
        assert_eq!(observed.preparations.load(Ordering::Relaxed), 2);
        assert_eq!(observed.executions.load(Ordering::Relaxed), 2);
        let body = pending(true, 128).map_err(|e| format!("{e:?}"))?.body;
        let (result, _) = perform(
            &mut worker,
            request("/v1/chat/completions/input_tokens", &body, true),
        )
        .await?;
        assert_eq!(result, Ok(()));
        let changed = pending(true, 127).map_err(|e| format!("{e:?}"))?.body;
        let (result, _) =
            perform(&mut worker, request("/v1/chat/completions", &changed, true)).await?;
        assert_eq!(result, Err(NativeBackendError::CountMismatch));
        assert_eq!(observed.executions.load(Ordering::Relaxed), 2);
        Ok(())
    })
}

#[test]
fn private_disconnect_rolls_back_and_requires_reset_before_subsequent_success() -> TestResult {
    run(async {
        let observed = Observation::default();
        let mut worker =
            Worker::new(FakeEngine(observed.clone()), 42).map_err(|e| format!("{e:?}"))?;
        let body = pending(true, 128).map_err(|e| format!("{e:?}"))?.body;
        let (result, _) = perform(
            &mut worker,
            request("/v1/chat/completions/input_tokens", &body, true),
        )
        .await?;
        assert_eq!(result, Ok(()));
        let (mut client, server) = duplex(64);
        let policy = RequestPolicy::new(8080, KEY).map_err(|e| format!("{e:?}"))?;
        let serving = serve_connection(
            server,
            &policy,
            &mut worker,
            Instant::now() + Duration::from_secs(10),
        );
        let client = async {
            client
                .write_all(&request("/v1/chat/completions", &body, true))
                .await?;
            let mut bytes = Vec::new();
            let mut buffer = [0; 17];
            while !bytes.array_windows().any(|part| part == b"draft") {
                let count = client.read(&mut buffer).await?;
                if count == 0 {
                    return Err(std::io::Error::other("generation ended before abandonment"));
                }
                bytes.extend_from_slice(&buffer[..count]);
            }
            client.shutdown().await?;
            client.read_to_end(&mut bytes).await?;
            Ok::<_, std::io::Error>(())
        };
        let (result, client) = together(serving, client).await;
        client?;
        assert_eq!(result, Err(NativeBackendError::ClientAbandoned));
        assert_eq!(observed.state.load(Ordering::Relaxed), 0);
        let (result, _) = perform(
            &mut worker,
            request("/v1/chat/completions/input_tokens", &body, true),
        )
        .await?;
        assert_eq!(result, Err(NativeBackendError::Engine));
        let (result, _) = perform(&mut worker, request("/reset", &[], true)).await?;
        assert_eq!(result, Ok(()));
        assert_eq!(observed.resets.load(Ordering::Relaxed), 1);
        let (result, _) = perform(
            &mut worker,
            request("/v1/chat/completions/input_tokens", &body, true),
        )
        .await?;
        assert_eq!(result, Ok(()));
        let completed_cancellation = Cancellation::default();
        let (mut client, server) = duplex(128);
        let mut response = Vec::new();
        let (result, read) = together(
            exchange(
                server,
                &mut worker,
                Input::Generate(parse_canonical_chat(&body).map_err(|e| format!("{e:?}"))?),
                &completed_cancellation,
                Some(Instant::now() + Duration::from_secs(10)),
            ),
            client.read_to_end(&mut response),
        )
        .await;
        read?;
        assert_eq!(result, Ok(()));
        assert!(!completed_cancellation.is_cancelled());
        assert_eq!(observed.state.load(Ordering::Relaxed), 1);
        Ok(())
    })
}

#[test]
fn private_dropped_exchange_cancels_and_recovers_only_after_reset() -> TestResult {
    run(async {
        let observed = Observation::default();
        let mut worker =
            Worker::new(FakeEngine(observed.clone()), 42).map_err(|e| format!("{e:?}"))?;
        let body = pending(true, 128).map_err(|e| format!("{e:?}"))?.body;
        let (result, _) = perform(
            &mut worker,
            request("/v1/chat/completions/input_tokens", &body, true),
        )
        .await?;
        assert_eq!(result, Ok(()));
        let cancellation = Cancellation::default();
        let (mut client, server) = duplex(1);
        {
            let serving = exchange(
                server,
                &mut worker,
                Input::Generate(parse_canonical_chat(&body).map_err(|e| format!("{e:?}"))?),
                &cancellation,
                Some(Instant::now() + Duration::from_secs(10)),
            );
            let receive = async {
                let mut bytes = Vec::new();
                let mut buffer = [0; 17];
                while !bytes.array_windows().any(|part| part == b"draft") {
                    let count = client.read(&mut buffer).await?;
                    if count == 0 {
                        return Err(std::io::Error::other("missing provisional output"));
                    }
                    bytes.extend_from_slice(&buffer[..count]);
                }
                Ok::<_, std::io::Error>(())
            };
            let mut serving = pin!(serving);
            let mut receive = pin!(receive);
            poll_fn(|cx| {
                if serving.as_mut().poll(cx).is_ready() {
                    return Poll::Ready(Err(std::io::Error::other(
                        "exchange completed before abandonment",
                    )));
                }
                receive.as_mut().poll(cx)
            })
            .await?;
            assert!(!cancellation.is_cancelled());
            // Drop the pending future without returning an error through its
            // ordinary path, while retaining its model owner and token.
        }
        assert!(cancellation.is_cancelled());
        worker.settled().await;
        assert_eq!(observed.state.load(Ordering::Relaxed), 0);
        let (result, _) = perform(
            &mut worker,
            request("/v1/chat/completions/input_tokens", &body, true),
        )
        .await?;
        assert_eq!(result, Err(NativeBackendError::Engine));
        let (result, _) = perform(&mut worker, request("/reset", &[], true)).await?;
        assert_eq!(result, Ok(()));
        let (result, _) = perform(
            &mut worker,
            request("/v1/chat/completions/input_tokens", &body, true),
        )
        .await?;
        assert_eq!(result, Ok(()));
        let (result, _) =
            perform(&mut worker, request("/v1/chat/completions", &body, true)).await?;
        assert_eq!(result, Ok(()));
        assert_eq!(observed.state.load(Ordering::Relaxed), 1);
        Ok(())
    })
}

#[test]
fn private_worker_drop_cancels_queued_unacknowledged_output_and_joins() -> TestResult {
    run(async {
        let observed = Observation::default();
        let mut worker =
            Worker::new(FakeEngine(observed.clone()), 42).map_err(|e| format!("{e:?}"))?;
        let mut events = worker
            .start(
                Input::Count(pending(true, 128).map_err(|e| format!("{e:?}"))?),
                Cancellation::default(),
                std::time::Instant::now() + Duration::from_secs(10),
            )
            .map_err(|e| format!("{e:?}"))?;
        while events.is_empty() {
            tokio::task::yield_now().await;
        }
        // Keep the receiver and its unacknowledged queued event live while
        // dropping the owner. Joining must cancel the wait, not detach it or
        // block behind a second send into the already occupied one-event slot.
        drop(worker);
        assert!(observed.terminated.load(Ordering::Acquire));
        let event = events.recv().await.ok_or("missing provisional count")?;
        assert!(matches!(event.output, Output::Count(100)));
        assert!(
            event
                .ack
                .ok_or("missing count acknowledgement")?
                .send(())
                .is_err()
        );
        Ok(())
    })
}

#[test]
fn private_head_reuses_strict_host_auth_origin_and_framing_policy() -> TestResult {
    let policy = RequestPolicy::new(8080, KEY).map_err(|e| format!("{e:?}"))?;
    let bytes = request("/v1/chat/completions/input_tokens", b"{}", true);
    let end = bytes
        .array_windows()
        .position(|part| part == b"\r\n\r\n")
        .ok_or("missing fixture head")?
        + 4;
    let head = std::str::from_utf8(&bytes[..end])?;
    assert!(matches!(
        parse_request_head(head.as_bytes(), &policy),
        Ok((Route::Count, 2))
    ));
    for changed in [
        head.replace("\r\n", "\n"),
        head.replace("Host: 127.0.0.1:8080", "Host: 127.0.0.1:8081"),
        head.replace(
            "Host: 127.0.0.1:8080",
            "Host: 127.0.0.1:8080\r\nHost: 127.0.0.1:8080",
        ),
        head.replace(
            "Content-Length: 2",
            "Content-Length: 2\r\nContent-Length: 2",
        ),
        head.replace(
            "Content-Length: 2",
            "Content-Length: 2\r\nTransfer-Encoding: chunked",
        ),
        head.replace(
            "Connection: close",
            "Connection: close\r\nOrigin: http://elsewhere.invalid",
        ),
        head.replace(
            "Connection: close",
            "Connection: close\r\nForwarded: for=127.0.0.1",
        ),
        head.replace(
            "/v1/chat/completions/input_tokens",
            "/v1/chat/completions/../input_tokens",
        ),
    ] {
        assert!(parse_request_head(changed.as_bytes(), &policy).is_err());
    }
    Ok(())
}

async fn fail_acknowledgement(worker: &mut Worker, body: &[u8], terminal: bool) -> TestResult {
    let allowance = if terminal {
        Duration::from_secs(10)
    } else {
        Duration::from_secs(1)
    };
    let mut events = worker
        .start(
            Input::Generate(
                parse_canonical_chat_for_profile(body, &worker.profile)
                    .map_err(|e| format!("{e:?}"))?,
            ),
            Cancellation::default(),
            std::time::Instant::now() + allowance,
        )
        .map_err(|e| format!("{e:?}"))?;
    let held = loop {
        let Event { output, ack } = events.recv().await.ok_or("missing worker event")?;
        let target = if terminal {
            matches!(output, Output::Complete(_))
        } else {
            matches!(output, Output::Delta { .. })
        };
        if target {
            break ack;
        }
        assert!(!matches!(output, Output::Done(_)));
        ack.ok_or("missing write acknowledgement")?
            .send(())
            .map_err(|_| "worker rejected acknowledgement")?;
    };
    let held = if terminal {
        drop(held);
        None
    } else {
        held
    };
    let event = events.recv().await.ok_or("missing failed completion")?;
    assert!(matches!(
        event.output,
        Output::Done(Err(NativeBackendError::Engine))
    ));
    drop(held);
    drop(events);
    worker.settled().await;
    Ok(())
}

#[test]
fn private_unacknowledged_deadline_and_terminal_failure_restore_then_close_admission() -> TestResult
{
    run(async {
        for (terminal, adapter) in [(false, false), (true, false), (false, true), (true, true)] {
            let observed = Observation::default();
            let mut worker =
                Worker::new(FakeEngine(observed.clone()), 42).map_err(|e| format!("{e:?}"))?;
            let mut value: Value =
                serde_json::from_slice(&pending(true, 128).map_err(|e| format!("{e:?}"))?.body)?;
            if adapter {
                worker.profile = ModelProfile {
                    representation:
                        bonsai_prism_runtime::model::swift::Representation::Bonsai25Ptq1,
                    daisyrose_adapter: true,
                    ..ModelProfile::default()
                };
                value["lora"] = json!([{"id":0,"scale":1.3}]);
            }
            let body =
                parse_canonical_chat_for_profile(&serde_json::to_vec(&value)?, &worker.profile)
                    .map_err(|e| format!("{e:?}"))?
                    .body;
            let (counted, _) = perform(
                &mut worker,
                request("/v1/chat/completions/input_tokens", &body, true),
            )
            .await?;
            assert_eq!(counted, Ok(()));
            fail_acknowledgement(&mut worker, &body, terminal).await?;
            assert_eq!(observed.state.load(Ordering::Relaxed), 0);
            let (result, _) = perform(
                &mut worker,
                request("/v1/chat/completions/input_tokens", &body, true),
            )
            .await?;
            assert_eq!(result, Err(NativeBackendError::Engine));
            let (result, _) = perform(&mut worker, request("/reset", &[], true)).await?;
            assert_eq!(result, Ok(()));
            if adapter {
                value["lora"] = json!([{"id":0,"scale":0.0}]);
            }
            let next =
                parse_canonical_chat_for_profile(&serde_json::to_vec(&value)?, &worker.profile)
                    .map_err(|e| format!("{e:?}"))?
                    .body;
            let (result, _) = perform(
                &mut worker,
                request("/v1/chat/completions/input_tokens", &next, true),
            )
            .await?;
            assert_eq!(result, Ok(()));
            let (result, _) =
                perform(&mut worker, request("/v1/chat/completions", &next, true)).await?;
            assert_eq!(result, Ok(()));
        }
        Ok(())
    })
}

#[test]
fn private_uncapped_generation_survives_ten_minutes_and_finite_deadlines_cancel() -> TestResult {
    run(async {
        for finite in [false, true] {
            let gate = Arc::new(AtomicBool::new(false));
            let observed = Observation {
                generation_gate: Some(gate.clone()),
                ..Observation::default()
            };
            let mut worker = Worker::new(FakeEngine(observed.clone()), 42)
                .map_err(|error| format!("{error:?}"))?;
            let body = pending(true, 128)
                .map_err(|error| format!("{error:?}"))?
                .body;
            let (result, _) = perform(
                &mut worker,
                request("/v1/chat/completions/input_tokens", &body, true),
            )
            .await?;
            assert_eq!(result, Ok(()));
            let policy = RequestPolicy::new(8080, KEY).map_err(|error| format!("{error:?}"))?;
            let (mut client, server) = duplex(4096);
            client
                .write_all(&request("/v1/chat/completions", &body, true))
                .await?;
            let deadline = finite.then(|| Instant::now() + Duration::from_mins(10));
            let mut serving = pin!(serve_connection(server, &policy, &mut worker, deadline));
            poll_fn(|cx| {
                assert!(serving.as_mut().poll(cx).is_pending());
                if observed.executions.load(Ordering::Acquire) != 0 {
                    Poll::Ready(())
                } else {
                    cx.waker().wake_by_ref();
                    Poll::Pending
                }
            })
            .await;
            assert_eq!(
                observed.finite_deadlines.load(Ordering::Relaxed),
                usize::from(finite)
            );
            tokio::time::pause();
            tokio::time::advance(Duration::from_mins(11)).await;
            tokio::time::resume();
            if !finite {
                poll_fn(|cx| {
                    assert!(serving.as_mut().poll(cx).is_pending());
                    Poll::Ready(())
                })
                .await;
                gate.store(true, Ordering::Release);
            }
            let receiving = async {
                let mut bytes = Vec::new();
                client.read_to_end(&mut bytes).await?;
                Ok::<_, std::io::Error>(bytes)
            };
            let (result, bytes) = together(serving, receiving).await;
            let bytes = bytes?;
            if finite {
                assert_eq!(result, Err(NativeBackendError::Deadline));
                assert_eq!(bytes.len(), 0);
                assert!(observed.generation_cancelled.load(Ordering::Acquire));
                assert_eq!(observed.state.load(Ordering::Relaxed), 0);
            } else {
                assert_eq!(result, Ok(()));
                assert!(std::str::from_utf8(&bytes)?.contains("answer"));
                assert!(std::str::from_utf8(&bytes)?.contains("[DONE]"));
            }
        }
        Ok(())
    })
}

#[test]
fn private_request_failure_diagnostic_contains_only_fixed_error_category() -> TestResult {
    for (error, category) in [
        (NativeBackendError::Deadline, "Deadline"),
        (NativeBackendError::Engine, "Engine"),
        (NativeBackendError::CountMismatch, "CountMismatch"),
    ] {
        let mut bytes = Vec::new();
        write_request_failure(&mut bytes, error)?;
        assert_eq!(
            std::str::from_utf8(&bytes)?,
            format!("private-inference-request-failed error={category}\n")
        );
    }
    Ok(())
}

#[test]
fn private_large_body_intake_stops_at_declared_length_and_rejects_truncation() -> TestResult {
    run(async {
        let policy = RequestPolicy::new(8080, KEY).map_err(|error| format!("{error:?}"))?;
        let profile = ModelProfile::default();
        let sample = pending(true, 128).map_err(|error| format!("{error:?}"))?;
        let mut body: Value = serde_json::from_slice(&sample.body)?;
        body["messages"][0]["content"] = json!("雪🌱\n".repeat(MAX_HEADER_BYTES / 2));
        let body_bytes = serde_json::to_vec(&body)?;
        assert!(body_bytes.len() > MAX_HEADER_BYTES);
        let mut wire = request("/v1/chat/completions/input_tokens", &body_bytes, true);
        let mut truncated = &wire[..wire.len() - 1];
        assert!(matches!(
            receive_request(&mut truncated, &policy, &profile, None).await,
            Err(NativeBackendError::Io)
        ));

        let tail = b"following bytes";
        wire.extend_from_slice(tail);
        let (mut client, mut server) = duplex(4096);
        let (received, written) = together(
            async move {
                let received = receive_request(&mut server, &policy, &profile, None)
                    .await
                    .map_err(|error| format!("{error:?}"))?;
                let mut remaining = [0; b"following bytes".len()];
                server.read_exact(&mut remaining).await?;
                assert_eq!(&remaining, tail);
                Ok::<_, Box<dyn std::error::Error + Send + Sync>>(received)
            },
            async move { client.write_all(&wire).await },
        )
        .await;
        let received = received?;
        written?;
        assert!(received.route == Route::Count);
        let accepted: Value =
            serde_json::from_slice(&received.pending.ok_or("accepted count has no body")?.body)?;
        assert_eq!(accepted["messages"], body["messages"]);
        Ok(())
    })
}

#[test]
fn private_uncapped_requests_preserve_header_intake_and_write_limits() -> TestResult {
    run(async {
        let policy = RequestPolicy::new(8080, KEY).map_err(|error| format!("{error:?}"))?;
        for body_intake in [false, true] {
            let (mut client, mut server) = duplex(4096);
            if body_intake {
                let body = pending(true, 128)
                    .map_err(|error| format!("{error:?}"))?
                    .body;
                let bytes = request("/v1/chat/completions/input_tokens", &body, true);
                client.write_all(&bytes[..bytes.len() - 1]).await?;
            }
            let profile = ModelProfile::default();
            let mut receiving = pin!(receive_request(&mut server, &policy, &profile, None));
            poll_fn(|cx| {
                assert!(receiving.as_mut().poll(cx).is_pending());
                Poll::Ready(())
            })
            .await;
            tokio::time::pause();
            tokio::time::advance(if body_intake {
                INTAKE_TIMEOUT
            } else {
                HEADER_TIMEOUT
            })
            .await;
            tokio::time::resume();
            assert!(matches!(receiving.await, Err(NativeBackendError::Deadline)));
        }
        let (_client, mut server) = duplex(1);
        let body = json!({"status":"ok"});
        let mut writing = pin!(write_json(&mut server, 200, &body, None));
        poll_fn(|cx| {
            assert!(writing.as_mut().poll(cx).is_pending());
            Poll::Ready(())
        })
        .await;
        tokio::time::pause();
        tokio::time::advance(CLIENT_WRITE_TIMEOUT).await;
        tokio::time::resume();
        assert_eq!(writing.await, Err(NativeBackendError::Deadline));
        Ok(())
    })
}

#[test]
fn private_expected_probe_and_context_rejections_are_not_failure_diagnostics() -> TestResult {
    for error in [
        NativeBackendError::Unauthorized,
        NativeBackendError::Admission(Rejection::ContextLimit),
    ] {
        let mut bytes = Vec::new();
        write_request_failure(&mut bytes, error)?;
        assert_eq!(bytes.len(), 0);
    }
    Ok(())
}

#[test]
fn private_canonical_body_gates_and_limits_multimodal_user_parts() -> TestResult {
    let fixed = |messages: Value| {
        serde_json::to_vec(&json!({
            "messages": messages,
            "max_completion_tokens": 16,
            "stream": false,
            "n": 1,
            "cache_prompt": false,
            "n_cache_reuse": 0,
            "ignore_eos": false,
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "repeat_penalty": 1.0,
            "chat_template_kwargs": {
                "enable_thinking": true,
                "reasoning_effort": "xhigh",
                "preserve_thinking": true
            }
        }))
    };
    let png_url = "data:image/png;base64,AQID";
    let user_parts_body = fixed(json!([{
        "role": "user",
        "content": [
            {"type": "text", "text": "Describe this frame."},
            {"type": "image_url", "image_url": {"url": png_url}}
        ]
    }]))?;
    let text_only = ModelProfile::default();
    assert!(matches!(
        parse_canonical_chat_for_profile(&user_parts_body, &text_only),
        Err(NativeBackendError::Schema)
    ));
    let large_valid_text_body = fixed(json!([{
        "role": "user",
        "content": "x".repeat(MAX_BODY_BYTES)
    }]))?;
    assert!(large_valid_text_body.len() > MAX_BODY_BYTES);
    assert!(matches!(
        parse_canonical_chat_for_profile(&large_valid_text_body, &text_only),
        Err(NativeBackendError::Schema)
    ));

    let vision = ModelProfile {
        vision: true,
        image_max_tokens: Some(1_024),
        ..ModelProfile::default()
    };
    assert!(parse_canonical_chat_for_profile(&large_valid_text_body, &vision).is_ok());
    let Ok(admitted) = parse_canonical_chat_for_profile(&user_parts_body, &vision) else {
        return Err("expected valid multimodal user parts to be admitted".into());
    };
    let parsed: Value = serde_json::from_slice(&admitted.body)?;
    assert_eq!(
        parsed["messages"][0]["content"][1]["image_url"]["url"],
        png_url
    );

    for role in ["assistant", "system"] {
        let non_user_image = fixed(json!([{
            "role": role,
            "content": [
                {"type": "text", "text": "Not allowed."},
                {"type": "image_url", "image_url": {"url": png_url}}
            ]
        }]))?;
        assert!(matches!(
            parse_canonical_chat_for_profile(&non_user_image, &vision),
            Err(NativeBackendError::Schema)
        ));
    }

    let twenty_five_images: Vec<Value> = std::iter::repeat_n(
        json!({"type": "image_url", "image_url": {"url": png_url}}),
        25,
    )
    .collect();
    let over_image_cap = fixed(json!([{
        "role": "user",
        "content": twenty_five_images
    }]))?;
    assert!(matches!(
        parse_canonical_chat_for_profile(&over_image_cap, &vision),
        Err(NativeBackendError::Schema)
    ));

    let over_multimodal_cap = vec![b' '; MAX_MULTIMODAL_BODY_BYTES + 1];
    assert!(matches!(
        parse_canonical_chat_for_profile(&over_multimodal_cap, &vision),
        Err(NativeBackendError::Schema)
    ));
    Ok(())
}

struct TestPipeState {
    bytes: std::collections::VecDeque<u8>,
    closed: bool,
}

#[derive(Clone)]
struct TestPipeShared {
    lock: Arc<(std::sync::Mutex<TestPipeState>, std::sync::Condvar)>,
}

struct TestPipeSide {
    shared: TestPipeShared,
}

fn test_pipe_pair() -> (TestPipeSide, TestPipeSide) {
    let shared = TestPipeShared {
        lock: Arc::new((
            std::sync::Mutex::new(TestPipeState {
                bytes: std::collections::VecDeque::new(),
                closed: false,
            }),
            std::sync::Condvar::new(),
        )),
    };
    (
        TestPipeSide {
            shared: shared.clone(),
        },
        TestPipeSide { shared },
    )
}

fn pipe_lock<T>(mutex: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    match mutex.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

impl Drop for TestPipeSide {
    fn drop(&mut self) {
        let mut state = pipe_lock(&self.shared.lock.0);
        state.closed = true;
        drop(state);
        self.shared.lock.1.notify_all();
    }
}

impl std::io::Read for TestPipeSide {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let mut state = pipe_lock(&self.shared.lock.0);
        while state.bytes.is_empty() && !state.closed {
            state = match self.shared.lock.1.wait(state) {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
        }
        let count = state.bytes.len().min(buf.len());
        for slot in &mut buf[..count] {
            *slot = state.bytes.pop_front().unwrap_or(0);
        }
        drop(state);
        Ok(count)
    }
}

impl std::io::Write for TestPipeSide {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let mut state = pipe_lock(&self.shared.lock.0);
        if state.closed {
            return Err(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "test pipe closed",
            ));
        }
        state.bytes.extend(buf.iter().copied());
        drop(state);
        self.shared.lock.1.notify_all();
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn pipe_write_frame(
    writer: &mut (impl std::io::Write + ?Sized),
    stream_id: u32,
    kind: u8,
    payload: &[u8],
) -> std::io::Result<()> {
    let len = u32::try_from(payload.len()).map_err(std::io::Error::other)?;
    let mut header = [0_u8; 9];
    header[..4].copy_from_slice(&stream_id.to_be_bytes());
    header[4] = kind;
    header[5..9].copy_from_slice(&len.to_be_bytes());
    writer.write_all(&header)?;
    writer.write_all(payload)?;
    writer.flush()
}

fn pipe_read_frame(
    reader: &mut (impl std::io::Read + ?Sized),
) -> std::io::Result<(u32, u8, Vec<u8>)> {
    let mut header = [0_u8; 9];
    reader.read_exact(&mut header)?;
    let stream_id = u32::from_be_bytes([header[0], header[1], header[2], header[3]]);
    let kind = header[4];
    let len = usize::try_from(u32::from_be_bytes([
        header[5], header[6], header[7], header[8],
    ]))
    .map_err(std::io::Error::other)?;
    let mut payload = vec![0_u8; len];
    reader.read_exact(&mut payload)?;
    Ok((stream_id, kind, payload))
}

fn pipe_read_stream(
    reader: &mut (impl std::io::Read + ?Sized),
    expected_stream: u32,
) -> std::io::Result<Vec<u8>> {
    const KIND_DATA: u8 = 2;
    const KIND_EOF: u8 = 3;
    const KIND_RESET: u8 = 4;

    let mut out = Vec::new();
    loop {
        let (stream_id, kind, payload) = pipe_read_frame(reader)?;
        if stream_id != expected_stream && kind == KIND_RESET {
            continue;
        }
        if stream_id != expected_stream {
            return Err(std::io::Error::other(format!(
                "unexpected stream {stream_id} while reading stream {expected_stream}"
            )));
        }
        match kind {
            KIND_DATA => out.extend_from_slice(&payload),
            KIND_EOF => return Ok(out),
            KIND_RESET => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::BrokenPipe,
                    "unexpected reset on completed stream",
                ));
            }
            _ => return Err(std::io::Error::other("unexpected frame kind")),
        }
    }
}

fn pipe_request(route: &str, body: &[u8], authenticated: bool) -> Vec<u8> {
    let method = if route.starts_with("/v1/chat/") || route == "/reset" {
        "POST"
    } else {
        "GET"
    };
    let mut head = format!(
        "{method} {route} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n",
        crate::broker_pipe::BROKER_PIPE_HOST_PORT
    );
    if authenticated {
        head.push_str("Authorization: Bearer ");
        head.push_str(KEY);
        head.push_str("\r\n");
    }
    if !body.is_empty() {
        head.push_str("Content-Type: application/json\r\nContent-Length: ");
        head.push_str(&body.len().to_string());
        head.push_str("\r\n");
    }
    head.push_str("\r\n");
    let mut bytes = head.into_bytes();
    bytes.extend_from_slice(body);
    bytes
}

fn run_broker_pipe_client_script(
    mut p_to_c_w: TestPipeSide,
    mut c_to_p_r: TestPipeSide,
    body: &[u8],
    observed_client: &Observation,
    gate: &AtomicBool,
) -> std::io::Result<()> {
    use std::io::Read as _;

    const KIND_OPEN: u8 = 1;
    const KIND_DATA: u8 = 2;
    const KIND_EOF: u8 = 3;
    const KIND_RESET: u8 = 4;
    const KIND_SERVER_READY: u8 = 5;

    let mut ack = [0_u8; 8];
    c_to_p_r.read_exact(&mut ack)?;
    if &ack != b"SB2OKAY1" {
        return Err(std::io::Error::other("missing SB2OKAY1 acknowledgement"));
    }
    if pipe_read_frame(&mut c_to_p_r)? != (0, KIND_SERVER_READY, Vec::new()) {
        return Err(std::io::Error::other("missing KIND_SERVER_READY"));
    }

    let send_open_req = |writer: &mut TestPipeSide, id: u32, req: &[u8]| -> std::io::Result<()> {
        pipe_write_frame(writer, id, KIND_OPEN, &[])?;
        pipe_write_frame(writer, id, KIND_DATA, req)
    };

    send_open_req(&mut p_to_c_w, 1, &pipe_request("/health", &[], true))?;
    let health =
        String::from_utf8(pipe_read_stream(&mut c_to_p_r, 1)?).map_err(std::io::Error::other)?;
    pipe_write_frame(&mut p_to_c_w, 1, KIND_EOF, &[])?;
    assert!(health.starts_with("HTTP/1.1 200 OK"));

    send_open_req(&mut p_to_c_w, 2, &pipe_request("/v1/models", &[], false))?;
    let unauth =
        String::from_utf8(pipe_read_stream(&mut c_to_p_r, 2)?).map_err(std::io::Error::other)?;
    pipe_write_frame(&mut p_to_c_w, 2, KIND_EOF, &[])?;
    assert!(unauth.starts_with("HTTP/1.1 401 Unauthorized"));

    send_open_req(&mut p_to_c_w, 3, &pipe_request("/v1/models", &[], true))?;
    let models =
        String::from_utf8(pipe_read_stream(&mut c_to_p_r, 3)?).map_err(std::io::Error::other)?;
    pipe_write_frame(&mut p_to_c_w, 3, KIND_EOF, &[])?;
    assert!(models.starts_with("HTTP/1.1 200 OK"));
    assert!(models.contains("Ternary-Bonsai-2.5-27B-PQ2_0"));

    send_open_req(
        &mut p_to_c_w,
        4,
        &pipe_request("/v1/chat/completions/input_tokens", body, true),
    )?;
    let counted =
        String::from_utf8(pipe_read_stream(&mut c_to_p_r, 4)?).map_err(std::io::Error::other)?;
    // Real broker drops BackendBody upon framed Content-Length completion, emitting KIND_RESET.
    pipe_write_frame(&mut p_to_c_w, 4, KIND_RESET, &[])?;
    assert!(counted.starts_with("HTTP/1.1 200 OK"));
    assert!(counted.contains("\"input_tokens\":100"));

    // Stream 5 stays half-open (no KIND_EOF), matching broker generation requests.
    send_open_req(
        &mut p_to_c_w,
        5,
        &pipe_request("/v1/chat/completions", body, true),
    )?;
    let deadline = std::time::Instant::now() + Duration::from_secs(2);
    while observed_client.executions.load(Ordering::Acquire) == 0 {
        if std::time::Instant::now() >= deadline {
            return Err(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                "worker did not start generation",
            ));
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    pipe_write_frame(&mut p_to_c_w, 5, KIND_RESET, &[])?;
    let cancel_deadline = std::time::Instant::now() + Duration::from_secs(2);
    while !observed_client.generation_cancelled.load(Ordering::Acquire) {
        if std::time::Instant::now() >= cancel_deadline {
            return Err(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                "KIND_RESET did not cancel active generation",
            ));
        }
        std::thread::sleep(Duration::from_millis(1));
    }

    send_open_req(&mut p_to_c_w, 6, &pipe_request("/reset", &[], true))?;
    let reset_reply =
        String::from_utf8(pipe_read_stream(&mut c_to_p_r, 6)?).map_err(std::io::Error::other)?;
    pipe_write_frame(&mut p_to_c_w, 6, KIND_EOF, &[])?;
    assert!(reset_reply.starts_with("HTTP/1.1 200 OK"));
    assert!(reset_reply.contains("\"status\":\"ok\""));
    assert_eq!(observed_client.resets.load(Ordering::Acquire), 1);

    gate.store(true, Ordering::Release);
    send_open_req(
        &mut p_to_c_w,
        7,
        &pipe_request("/v1/chat/completions/input_tokens", body, true),
    )?;
    let recounted =
        String::from_utf8(pipe_read_stream(&mut c_to_p_r, 7)?).map_err(std::io::Error::other)?;
    pipe_write_frame(&mut p_to_c_w, 7, KIND_EOF, &[])?;
    assert!(recounted.starts_with("HTTP/1.1 200 OK"));

    // Stream 8 sends a second half-open completion after /reset and receives full SSE.
    send_open_req(
        &mut p_to_c_w,
        8,
        &pipe_request("/v1/chat/completions", body, true),
    )?;
    let completion =
        String::from_utf8(pipe_read_stream(&mut c_to_p_r, 8)?).map_err(std::io::Error::other)?;
    pipe_write_frame(&mut p_to_c_w, 8, KIND_RESET, &[])?;
    assert!(completion.starts_with("HTTP/1.1 200 OK"));
    assert!(completion.contains("draft"));
    assert!(completion.contains("answer"));
    Ok(())
}

#[test]
fn broker_pipe_serves_authenticated_requests_cancels_in_place_and_recovers() -> TestResult {
    use std::io::Write as _;

    run(async {
        let gate = Arc::new(AtomicBool::new(false));
        let observed = Observation {
            generation_gate: Some(Arc::clone(&gate)),
            ..Observation::default()
        };
        let body = pending(true, 128).map_err(|e| format!("{e:?}"))?.body;
        let (mut p_to_c_w, p_to_c_r) = test_pipe_pair();
        let (c_to_p_w, c_to_p_r) = test_pipe_pair();
        p_to_c_w.write_all(b"SB2PIPE1")?;
        p_to_c_w.write_all(KEY.as_bytes())?;
        p_to_c_w.flush()?;

        let (endpoint, pipe_key) = crate::broker_pipe::ServerEndpoint::from_io(p_to_c_r, c_to_p_w)?;
        assert_eq!(pipe_key.as_str(), KEY);

        let policy =
            RequestPolicy::new(crate::broker_pipe::BROKER_PIPE_HOST_PORT, pipe_key.as_str())
                .map_err(|e| format!("{e:?}"))?;
        let worker = Worker::with_placement(FakeEngine(observed.clone()), 42, Placement::Cpu)
            .map_err(|e| format!("{e:?}"))?;

        let observed_client = observed.clone();
        let client_gate = Arc::clone(&gate);
        let client_thread = std::thread::spawn(move || {
            run_broker_pipe_client_script(p_to_c_w, c_to_p_r, &body, &observed_client, &client_gate)
        });

        serve_broker_pipe_with_worker(endpoint, &policy, worker)
            .await
            .map_err(|e| format!("serve_broker_pipe_with_worker failed: {e:?}"))?;
        client_thread
            .join()
            .map_err(|_| "broker pipe test client thread panicked")??;
        assert!(observed.terminated.load(Ordering::Acquire));
        Ok(())
    })
}

#[test]
fn explicit_vulkan_and_composite_placements_bind_readiness() -> TestResult {
    use profile::ProjectionStartup;

    let vulkan_observed = Observation {
        startup_projection: Some(ProjectionStartup::AdrenoVulkan {
            identity: Arc::from("adreno-vulkan-v2:x2_90:0123456789abcdef:dot4x8"),
            resident_tensors: 400,
            resident_weight_bytes: 5_400_000_000,
            compact_sampled_top_k: false,
        }),
        ..Observation::default()
    };
    let vulkan_worker =
        Worker::with_placement(FakeEngine(vulkan_observed.clone()), 42, Placement::Vulkan)
            .map_err(|error| format!("{error:?}"))?;
    let vulkan_readiness = vulkan_worker.profile.readiness(vulkan_worker.seed);
    let vulkan_model = &vulkan_readiness["data"][0];
    assert_eq!(vulkan_model["placement"], "vulkan");
    assert_eq!(vulkan_model["projection_backend"], "adreno-vulkan");
    assert!(vulkan_model.get("vulkan_compact_sampled_top_k").is_none());
    assert!(vulkan_model.get("serial_hybrid_prefill").is_none());
    assert_eq!(
        vulkan_model["startup_projection"],
        json!({
            "schema_version": 1,
            "requested": "vulkan",
            "effective": "adreno-vulkan",
            "identity": "adreno-vulkan-v2:x2_90:0123456789abcdef:dot4x8",
            "resident_tensors": 400,
            "resident_weight_bytes": 5_400_000_000_u64,
            "host_metadata_bytes": 0,
        })
    );
    drop(vulkan_worker);
    assert!(vulkan_observed.terminated.load(Ordering::Acquire));

    let composite_observed = Observation {
        startup_projection: Some(composite_startup(109, 273, 262_144)),
        ..Observation::default()
    };
    let composite_worker = Worker::with_placement(
        FakeEngine(composite_observed.clone()),
        42,
        Placement::Composite,
    )
    .map_err(|error| format!("{error:?}"))?;
    let composite_readiness = composite_worker.profile.readiness(composite_worker.seed);
    let composite_model = &composite_readiness["data"][0];
    assert_eq!(composite_model["placement"], "composite");
    assert!(composite_model.get("serial_hybrid_prefill").is_none());
    assert!(
        composite_model
            .get("vulkan_compact_sampled_top_k")
            .is_none()
    );
    assert_eq!(
        composite_model["projection_backend"],
        "composite-hexagon-vulkan"
    );
    assert_eq!(
        composite_model["startup_projection"],
        json!({
            "schema_version": 1,
            "requested": "composite",
            "effective": "composite-hexagon-vulkan",
            "identity": COMPOSITE_IDENTITY,
            "resident_tensors": 382,
            "resident_weight_bytes": 5_600_000_000_u64,
            "host_metadata_bytes": 262_144,
        })
    );
    drop(composite_worker);
    assert!(composite_observed.terminated.load(Ordering::Acquire));
    Ok(())
}

#[test]
fn accelerator_trials_require_effective_model_thread_readiness() -> TestResult {
    use profile::ProjectionStartup;

    let mut composite = composite_startup(109, 273, 262_144);
    if let ProjectionStartup::Composite {
        serial_hybrid_prefill,
        ..
    } = &mut composite
    {
        *serial_hybrid_prefill = true;
    }
    for (placement, startup, options, expected_key, other_key) in [
        (
            Placement::Composite,
            composite,
            WorkerOptions {
                serial_hybrid_prefill: true,
                ..WorkerOptions::default()
            },
            "serial_hybrid_prefill",
            "vulkan_compact_sampled_top_k",
        ),
        (
            Placement::Vulkan,
            ProjectionStartup::AdrenoVulkan {
                identity: Arc::from("adreno-vulkan-batched-v1:trial"),
                resident_tensors: 400,
                resident_weight_bytes: 5_400_000_000,
                compact_sampled_top_k: true,
            },
            WorkerOptions {
                vulkan_compact_sampled_top_k: true,
                ..WorkerOptions::default()
            },
            "vulkan_compact_sampled_top_k",
            "serial_hybrid_prefill",
        ),
    ] {
        let observed = Observation {
            startup_projection: Some(startup),
            ..Observation::default()
        };
        let worker = Worker::with_options(FakeEngine(observed.clone()), 42, placement, &options)
            .map_err(|error| format!("{error:?}"))?;
        let readiness = worker.profile.readiness(worker.seed);
        let model = &readiness["data"][0];
        assert_eq!(model[expected_key], true);
        assert!(model.get(other_key).is_none());
        drop(worker);
        assert!(observed.terminated.load(Ordering::Acquire));

        // A feature unexpectedly active without explicit owner selection
        // fails the same model-thread handshake as an ignored feature.
        assert!(Worker::with_placement(FakeEngine(observed), 42, placement).is_err());
        let inactive = match placement {
            Placement::Composite => composite_startup(109, 273, 262_144),
            Placement::Vulkan => ProjectionStartup::AdrenoVulkan {
                identity: Arc::from("adreno-vulkan-batched-v1:trial"),
                resident_tensors: 400,
                resident_weight_bytes: 5_400_000_000,
                compact_sampled_top_k: false,
            },
            _ => unreachable!("only explicit accelerator trial placements"),
        };
        let ignored = Observation {
            startup_projection: Some(inactive),
            ..Observation::default()
        };
        assert!(
            Worker::with_options(FakeEngine(ignored.clone()), 42, placement, &options).is_err()
        );
        assert!(ignored.terminated.load(Ordering::Acquire));
    }
    Ok(())
}

#[test]
fn private_composite_placement_reports_initialized_components_only_after_authentication()
-> TestResult {
    run(async {
        let route = "/diagnostics/composite-placement";
        let observed = Observation {
            startup_projection: Some(composite_startup(109, 273, 262_144)),
            ..Observation::default()
        };
        let mut worker = Worker::with_placement(FakeEngine(observed), 42, Placement::Composite)
            .map_err(|error| format!("{error:?}"))?;
        let (denied, reply) = perform(&mut worker, request(route, &[], false)).await?;
        assert_eq!(denied, Err(NativeBackendError::Unauthorized));
        assert!(reply.starts_with(b"HTTP/1.1 401 Unauthorized\r\n"));
        assert!(!reply.windows(64).any(|window| window == KEY.as_bytes()));

        let (invalid, _) = perform(&mut worker, request(route, b"{}", true)).await?;
        assert_eq!(invalid, Err(NativeBackendError::Configuration));

        let (result, reply) = perform(&mut worker, request(route, &[], true)).await?;
        assert_eq!(result, Ok(()));
        let end = reply
            .array_windows()
            .position(|part| part == b"\r\n\r\n")
            .ok_or("missing diagnostic response head")?
            + 4;
        let body: Value = serde_json::from_slice(&reply[end..])?;
        assert_eq!(
            body,
            json!({
                "schema_version": 1,
                "composite_placement": {
                    "identity": COMPOSITE_IDENTITY,
                    "plan_identity": COMPOSITE_PLAN_IDENTITY,
                    "model_sha256": worker.profile.representation.model_sha256(),
                    "hexagon": {
                        "htp_architecture": 73,
                        "executor_identity": "hexagon-hvx-native-q2-resident-v1-experimental",
                        "first_layer": 0,
                        "layers": 19,
                        "resident_tensors": 109,
                        "resident_weight_bytes": 1_800_000_000_u64,
                        "host_metadata_bytes": 262_144,
                    },
                    "adreno_vulkan": {
                        "device_identity_sha256": COMPOSITE_GPU_DEVICE_SHA256,
                        "executor_identity": COMPOSITE_GPU_EXECUTOR_IDENTITY,
                        "first_layer": 19,
                        "layers": 45,
                        "resident_tensors": 273,
                        "resident_weight_bytes": 3_800_000_000_u64,
                    },
                },
            })
        );
        assert_eq!(
            ModelProfile::default().composite_placement(),
            json!({"schema_version": 1, "composite_placement": null})
        );
        Ok(())
    })
}

#[test]
fn explicit_vulkan_and_composite_placements_reject_cpu_fallback_and_bad_profiles() {
    use profile::ProjectionStartup;

    for (placement, startup) in [
        (Placement::Vulkan, None),
        (Placement::Composite, None),
        (
            Placement::Vulkan,
            Some(ProjectionStartup::AdrenoVulkan {
                identity: Arc::from(""),
                resident_tensors: 1,
                resident_weight_bytes: 1,
                compact_sampled_top_k: false,
            }),
        ),
        (
            Placement::Vulkan,
            Some(ProjectionStartup::AdrenoVulkan {
                identity: Arc::from("adreno-vulkan-v2"),
                resident_tensors: 0,
                resident_weight_bytes: 1,
                compact_sampled_top_k: false,
            }),
        ),
        (Placement::Composite, Some(composite_startup(0, 273, 1))),
        (Placement::Composite, Some(composite_startup(109, 0, 1))),
        (Placement::Composite, Some(composite_startup(109, 273, 0))),
        (
            Placement::Auto,
            Some(ProjectionStartup::AdrenoVulkan {
                identity: Arc::from("adreno-vulkan-v2"),
                resident_tensors: 400,
                resident_weight_bytes: 5_400_000_000,
                compact_sampled_top_k: false,
            }),
        ),
        (Placement::Auto, Some(composite_startup(109, 273, 1))),
    ] {
        let rejected = Observation {
            startup_projection: startup,
            ..Observation::default()
        };
        assert!(Worker::with_placement(FakeEngine(rejected.clone()), 42, placement).is_err());
        assert!(rejected.terminated.load(Ordering::Acquire));
    }
}

#[test]
fn hexagon_representation_and_arena_cache_path_key_distinguish_identities() {
    use bonsai_prism_runtime::model::swift::Representation;
    use std::path::Path;

    assert!(worker::supports_hexagon_native_q2_representation(
        Representation::Bonsai25Pq2
    ));
    assert!(worker::supports_hexagon_native_q2_representation(
        Representation::Bonsai25Ptq1
    ));
    for nariq in [
        Representation::NariQ2_5Bpw,
        Representation::NariQ3_0Bpw,
        Representation::NariQ2_0Bpw,
    ] {
        assert!(!worker::supports_hexagon_native_q2_representation(nariq));
    }

    let b25_pq2_hex = Representation::Bonsai25Pq2.model_sha256();
    let b25_ptq1_hex = Representation::Bonsai25Ptq1.model_sha256();
    let b25_pq2_digest = worker::decode_model_identity_sha256(b25_pq2_hex);
    let b25_ptq1_digest = worker::decode_model_identity_sha256(b25_ptq1_hex);
    assert!(b25_pq2_digest.is_some());
    assert!(b25_ptq1_digest.is_some());
    assert_ne!(b25_pq2_digest, b25_ptq1_digest);
    assert_eq!(worker::decode_model_identity_sha256("short"), None);
    assert_eq!(worker::decode_model_identity_sha256(&"zz".repeat(32)), None);

    let root = Path::new("cache-root");
    let b25_pq2_v81 = worker::hexagon_arena_cache_file_path(
        root,
        81,
        Representation::Bonsai25Pq2,
        b25_pq2_hex,
        168,
    );
    let b25_ptq1_v81 = worker::hexagon_arena_cache_file_path(
        root,
        81,
        Representation::Bonsai25Ptq1,
        b25_ptq1_hex,
        168,
    );
    let b25_pq2_v73 = worker::hexagon_arena_cache_file_path(
        root,
        73,
        Representation::Bonsai25Pq2,
        b25_pq2_hex,
        168,
    );
    let b25_pq2_partial = worker::hexagon_arena_cache_file_path(
        root,
        81,
        Representation::Bonsai25Pq2,
        b25_pq2_hex,
        84,
    );
    assert_ne!(b25_pq2_v81, b25_ptq1_v81);
    assert_ne!(b25_pq2_v81, b25_pq2_v73);
    assert_ne!(b25_pq2_v81, b25_pq2_partial);
}

#[test]
fn worker_with_options_propagates_hexagon_arena_cache_path() -> TestResult {
    struct OptionCapturingEngine {
        observed: Observation,
        captured_cache: Arc<std::sync::Mutex<Option<PathBuf>>>,
    }

    impl worker::Engine for OptionCapturingEngine {
        type Prepared = <FakeEngine as worker::Engine>::Prepared;
        fn profile(&self) -> Result<ModelProfile, NativeBackendError> {
            FakeEngine(self.observed.clone()).profile()
        }
        fn prepare(&self, pending: PendingChat) -> Result<Self::Prepared, NativeBackendError> {
            FakeEngine(self.observed.clone()).prepare(pending)
        }
        fn properties(prepared: &Self::Prepared) -> (usize, bool, bool, &[u8]) {
            FakeEngine::properties(prepared)
        }
        fn complete(
            &mut self,
            prepared: &Self::Prepared,
            cancel: &Cancellation,
            deadline: Option<std::time::Instant>,
            emit: impl FnMut(TextEvent<'_>) -> bonsai_prism_runtime::Result<()>,
        ) -> bonsai_prism_runtime::Result<Completion> {
            FakeEngine(self.observed.clone()).complete(prepared, cancel, deadline, emit)
        }
        fn reset(&mut self) -> bonsai_prism_runtime::Result<()> {
            FakeEngine(self.observed.clone()).reset()
        }
        fn initialize_worker_thread_with_options(
            &mut self,
            placement: Placement,
            options: &WorkerOptions,
        ) -> Result<profile::ProjectionStartup, NativeBackendError> {
            *self
                .captured_cache
                .lock()
                .map_err(|_| NativeBackendError::Engine)? = options.hexagon_arena_cache.clone();
            FakeEngine(self.observed.clone()).initialize_worker_thread_for_placement(placement)
        }
    }

    let expected_dir = std::env::temp_dir().join("prism-hexagon-worker-options-test");
    let captured_cache = Arc::new(std::sync::Mutex::new(None));
    let observed = Observation {
        startup_projection: Some(profile::ProjectionStartup::NativeQ2 {
            resident_tensors: 168,
            resident_weight_bytes: 2_888_663_040,
            host_metadata_bytes: 8064,
        }),
        ..Observation::default()
    };
    let options = WorkerOptions {
        hexagon_arena_cache: Some(expected_dir.clone()),
        ..WorkerOptions::default()
    };
    let worker = Worker::with_options(
        OptionCapturingEngine {
            observed: observed.clone(),
            captured_cache: Arc::clone(&captured_cache),
        },
        42,
        Placement::Auto,
        &options,
    )
    .map_err(|err| format!("{err:?}"))?;
    assert_eq!(
        *captured_cache.lock().map_err(|_| "mutex poisoned")?,
        Some(expected_dir)
    );
    drop(worker);
    assert!(observed.terminated.load(Ordering::Acquire));
    Ok(())
}

#[test]
fn models_readiness_preserves_hexagon_and_ptq1_schema_keys() {
    use bonsai_prism_runtime::model::swift::{self, Representation};
    use profile::ProjectionStartup;

    let pq2_full = ModelProfile {
        placement: Placement::Auto,
        projection_startup: ProjectionStartup::NativeQ2 {
            resident_tensors: 168,
            resident_weight_bytes: 2_888_663_040,
            host_metadata_bytes: 8064,
        },
        representation: Representation::Bonsai25Pq2,
        ..ModelProfile::default()
    };
    let pq2_json = pq2_full.readiness(42);
    let pq2_entry = &pq2_json["data"][0];
    assert_eq!(pq2_entry["id"], "Ternary-Bonsai-2.5-27B-PQ2_0");
    assert_eq!(pq2_entry["model_sha256"], swift::BONSAI_2_5_PQ2_SHA256);
    assert_eq!(
        pq2_entry["startup_projection"]["effective"],
        "hexagon-native-q2"
    );
    assert_eq!(pq2_entry["startup_projection"]["requested"], "auto");
    assert_eq!(pq2_entry["startup_projection"]["resident_tensors"], 168);
    assert_eq!(
        pq2_entry["startup_projection"]["resident_weight_bytes"],
        2_888_663_040_u64
    );
    assert_eq!(pq2_entry["startup_projection"]["schema_version"], 1);

    let ptq1_partial = ModelProfile {
        placement: Placement::Auto,
        projection_startup: ProjectionStartup::NativeQ2Partial {
            architecture: 73,
            resident_tensors: 84,
            resident_weight_bytes: 1_444_331_520,
            host_metadata_bytes: 4032,
        },
        representation: Representation::Bonsai25Ptq1,
        ..ModelProfile::default()
    };
    let ptq1_json = ptq1_partial.readiness(42);
    let ptq1_entry = &ptq1_json["data"][0];
    assert_eq!(ptq1_entry["id"], "Ternary-Bonsai-2.5-27B-PTQ1_0");
    assert_eq!(ptq1_entry["model_sha256"], swift::BONSAI_2_5_PTQ1_SHA256);
    assert_eq!(
        ptq1_entry["weight_representation"],
        Representation::Bonsai25Ptq1.name()
    );
    assert_eq!(
        ptq1_entry["startup_projection"]["effective"],
        "hexagon-native-q2-partial"
    );
    assert_eq!(ptq1_entry["startup_projection"]["resident_tensors"], 84);

    let nariq_daisy = ModelProfile {
        representation: Representation::NariQ2_5Bpw,
        daisyrose_adapter: true,
        daisyrose_adapter_sha256: Some("cd".repeat(32).into()),
        daisyrose_adapter_max_rank: Some(4),
        ..ModelProfile::default()
    };
    let nariq_json = nariq_daisy.readiness(42);
    let nariq_entry = &nariq_json["data"][0];
    assert_eq!(nariq_entry["id"], "Qwen3.8-27B-NariQ-2.5bpw");
    assert_eq!(nariq_entry["model_sha256"], swift::NARIQ_2_5BPW_SHA256);
    assert_eq!(nariq_entry["weight_representation"], "NariQ-2.5bpw");
    assert_eq!(nariq_entry["supports_daisyrose_scale"], true);
}

#[test]
fn models_readiness_supports_bonsai25_pq2_and_ptq1_hexagon_daisyrose_and_vision() {
    use bonsai_prism_runtime::model::swift::{self, Representation};
    use profile::ProjectionStartup;

    for (repr, expected_id, expected_sha, expected_name) in [
        (
            Representation::Bonsai25Pq2,
            "Ternary-Bonsai-2.5-27B-PQ2_0",
            swift::BONSAI_2_5_PQ2_SHA256,
            "Bonsai-2.5-PQ2_0",
        ),
        (
            Representation::Bonsai25Ptq1,
            "Ternary-Bonsai-2.5-27B-PTQ1_0",
            swift::BONSAI_2_5_PTQ1_SHA256,
            "Bonsai-2.5-PTQ1_0",
        ),
    ] {
        let profile = ModelProfile {
            placement: Placement::Auto,
            projection_startup: ProjectionStartup::NativeQ2 {
                resident_tensors: 168,
                resident_weight_bytes: 2_888_663_040,
                host_metadata_bytes: 8064,
            },
            representation: repr,
            daisyrose_adapter: true,
            daisyrose_adapter_sha256: Some("ef".repeat(32).into()),
            daisyrose_adapter_max_rank: Some(16),
            vision: true,
            image_max_tokens: Some(1_024),
            ..ModelProfile::default()
        };
        let payload = profile.readiness(42);
        let entry = &payload["data"][0];
        assert_eq!(entry["id"], expected_id);
        assert_eq!(entry["model_sha256"], expected_sha);
        assert_eq!(entry["weight_representation"], expected_name);
        assert_eq!(entry["supports_daisyrose_scale"], true);
        assert_eq!(entry["vision"], true);
        assert_eq!(entry["mmproj_sha256"], swift::MMPROJ_SHA256);
        assert_eq!(
            entry["startup_projection"]["effective"],
            "hexagon-native-q2"
        );
    }
}

#[cfg(all(target_arch = "aarch64", target_os = "windows", target_env = "msvc"))]
fn synthetic_swift_placement_model(
    layer_count: usize,
    kind: u32,
) -> bonsai_prism_runtime::model::Model {
    use bonsai_prism_runtime::model::{Model, Tensor, TensorBytes};
    use std::collections::BTreeMap;

    let block_bytes = if kind == 142 { 34_usize } else { 28_usize };
    let mut shape_cache: BTreeMap<(usize, usize), Arc<[u8]>> = BTreeMap::new();
    let mut tensors = BTreeMap::new();
    for layer_idx in 0..layer_count {
        let specs: &[(&str, usize, usize)] = if (layer_idx + 1).is_multiple_of(4) {
            &[
                ("ffn_up.weight", 5120, 17_408),
                ("ffn_gate.weight", 5120, 17_408),
                ("ffn_down.weight", 17_408, 5120),
                ("attn_q.weight", 5120, 12_288),
                ("attn_k.weight", 5120, 1024),
                ("attn_v.weight", 5120, 1024),
                ("attn_output.weight", 6144, 5120),
            ]
        } else {
            &[
                ("ffn_up.weight", 5120, 17_408),
                ("ffn_gate.weight", 5120, 17_408),
                ("ffn_down.weight", 17_408, 5120),
                ("attn_qkv.weight", 5120, 10_240),
                ("attn_gate.weight", 5120, 6144),
                ("ssm_out.weight", 6144, 5120),
            ]
        };
        for &(suffix, columns, rows) in specs {
            let shared = shape_cache
                .entry((columns, rows))
                .or_insert_with(|| {
                    Arc::<[u8]>::from(vec![0_u8; rows * (columns / 128) * block_bytes])
                })
                .clone();
            let name = format!("blk.{layer_idx}.{suffix}");
            tensors.insert(
                name.clone(),
                Tensor {
                    name,
                    dimensions: vec![columns, rows],
                    kind,
                    data: TensorBytes::Shared(shared),
                },
            );
        }
    }
    Model {
        metadata: BTreeMap::new(),
        tensors,
        identity: "synthetic-swift-placement".to_owned(),
    }
}

#[cfg(all(target_arch = "aarch64", target_os = "windows", target_env = "msvc"))]
#[test]
fn vtcm_placement_preserves_v81_fast_path_and_handles_ptq1_and_v73_partial_arenas() -> TestResult {
    const PQ2_KIND: u32 = 142;
    const PTQ1_KIND: u32 = 143;

    let pq2_model = synthetic_swift_placement_model(64, PQ2_KIND);
    let ptq1_model = synthetic_swift_placement_model(64, PTQ1_KIND);

    assert_eq!(
        worker::default_or_reported_vtcm_bytes(81, None),
        8 * 1024 * 1024
    );
    assert_eq!(
        worker::default_or_reported_vtcm_bytes(73, Some(4096)),
        4 * 1024 * 1024
    );
    assert_eq!(
        worker::default_or_reported_vtcm_bytes(73, Some(8 * 1024 * 1024)),
        8 * 1024 * 1024
    );

    let pq2_v81 = worker::plan_hexagon_vtcm_placement(&pq2_model, 81, 8 * 1024 * 1024, None)
        .ok_or("v81 PQ2 VTCM placement plan failed")?;
    let ptq1_v81 = worker::plan_hexagon_vtcm_placement(&ptq1_model, 81, 8 * 1024 * 1024, None)
        .ok_or("v81 PTQ1 VTCM placement plan failed")?;
    assert_eq!(pq2_v81, ptq1_v81);
    assert_eq!(pq2_v81.total_layers, 64);
    assert_eq!(pq2_v81.admitted_layers, 64);
    assert!(
        pq2_v81.resident_bytes > bonsai_hexagon_runtime::DEFAULT_NATIVE_Q2_RESIDENT_WEIGHT_BYTES
    );
    assert!(pq2_v81.resident_bytes <= hexagon_native_rpc::NATIVE_Q2_MAX_RESIDENT_WEIGHT_BYTES);
    // Verify the exact 6-arena 27-layer baseline via the budget planner directly.
    let six_arena_plan = bonsai_hexagon_runtime::plan_native_q2_layers_for_budget(
        &pq2_model,
        81,
        hexagon_native_rpc::NATIVE_Q2_MAX_ARENA_WEIGHT_BYTES,
        6,
        8 * 1024 * 1024,
    )
    .map_err(|_| "v81 6-arena budget plan failed")?;
    assert_eq!(six_arena_plan.admitted_layers, 27);
    assert_eq!(
        six_arena_plan.resident_bytes,
        bonsai_hexagon_runtime::DEFAULT_NATIVE_Q2_RESIDENT_WEIGHT_BYTES
    );
    assert_eq!(
        six_arena_plan.npu_projections,
        bonsai_hexagon_runtime::DEFAULT_NATIVE_Q2_PROJECTIONS
            .iter()
            .map(|&name| name.to_owned())
            .collect::<Vec<_>>()
    );
    // Capacity-bounded placement falls back to the mapped arena budget (25 layers).
    let pq2_v81_6arena = worker::plan_hexagon_vtcm_placement(
        &pq2_model,
        81,
        8 * 1024 * 1024,
        Some(bonsai_hexagon_runtime::DEFAULT_NATIVE_Q2_RESIDENT_WEIGHT_BYTES),
    )
    .ok_or("v81 capacity-bounded PQ2 VTCM placement plan failed")?;
    assert_eq!(pq2_v81_6arena.admitted_layers, 25);
    assert!(
        pq2_v81_6arena.resident_bytes
            <= bonsai_hexagon_runtime::DEFAULT_NATIVE_Q2_RESIDENT_WEIGHT_BYTES
    );

    assert_eq!(worker::mapped_arena_budget_for_capacity(0), None);
    let two_arenas = hexagon_native_rpc::NATIVE_Q2_ARENA_WEIGHT_STEP_BYTES
        + hexagon_native_rpc::NATIVE_Q2_ARENA_ODD_WEIGHT_STEP_BYTES;
    assert_eq!(
        worker::mapped_arena_budget_for_capacity(two_arenas),
        Some((hexagon_native_rpc::NATIVE_Q2_ARENA_ODD_WEIGHT_STEP_BYTES, 2))
    );
    assert_eq!(
        worker::mapped_arena_budget_for_capacity(
            hexagon_native_rpc::NATIVE_Q2_ARENA_WEIGHT_STEP_BYTES + 64 * 1024 * 1024
        ),
        Some((hexagon_native_rpc::NATIVE_Q2_ARENA_WEIGHT_STEP_BYTES, 1))
    );

    let v73_partial = worker::plan_hexagon_vtcm_placement(
        &ptq1_model,
        73,
        worker::default_or_reported_vtcm_bytes(73, None),
        Some(two_arenas),
    )
    .ok_or("v73 partial arena VTCM plan failed")?;
    assert!(v73_partial.admitted_layers > 0 && v73_partial.admitted_layers < 27);
    assert!(v73_partial.resident_bytes <= two_arenas);
    Ok(())
}

#[cfg(all(target_arch = "aarch64", target_os = "windows", target_env = "msvc"))]
#[test]
fn hexagon_arena_cache_save_writes_verified_header_for_pq2_and_ptq1() -> TestResult {
    use bonsai_prism_runtime::model::{Tensor, TensorBytes, swift::Representation};

    struct TempDirGuard(PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    let dir = TempDirGuard(
        std::env::temp_dir().join(format!("prism-hexagon-cache-dir-{}", std::process::id())),
    );
    std::fs::create_dir_all(&dir.0)?;
    let mut pq2_block = vec![0_u8; 32 * 34];
    let mut ptq1_block = vec![0_u8; 32 * 28];
    for row in 0..32 {
        pq2_block[row * 34..row * 34 + 2].copy_from_slice(&0x3c00_u16.to_le_bytes());
        ptq1_block[row * 28 + 26..row * 28 + 28].copy_from_slice(&0x3c00_u16.to_le_bytes());
    }

    let pq2_tensor = Tensor {
        name: "blk.0.ffn_up.weight".to_owned(),
        dimensions: vec![128, 32],
        kind: 142,
        data: TensorBytes::Shared(Arc::from(pq2_block)),
    };
    let ptq1_tensor = Tensor {
        name: "blk.0.ffn_up.weight".to_owned(),
        dimensions: vec![128, 32],
        kind: 143,
        data: TensorBytes::Shared(Arc::from(ptq1_block)),
    };

    for (arch, repr, tensor) in [
        (81_u32, Representation::Bonsai25Pq2, pq2_tensor),
        (73_u32, Representation::Bonsai25Ptq1, ptq1_tensor),
    ] {
        let sha_hex = repr.model_sha256();
        let sha_bytes = worker::decode_model_identity_sha256(sha_hex)
            .ok_or("valid 64-char representation SHA-256")?;
        let cache_path = worker::hexagon_arena_cache_file_path(&dir.0, arch, repr, sha_hex, 1);
        let entries = bonsai_hexagon_runtime::NativeQ2ArenaCache::save_verified_cache(
            &cache_path,
            arch,
            sha_bytes,
            std::slice::from_ref(&tensor),
            None,
        )?;
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].kind, tensor.kind);
        let raw = std::fs::read(&cache_path)?;
        assert_eq!(&raw[..8], b"SB2HQ2C1");
        assert_eq!(&raw[8..12], &arch.to_le_bytes());
    }
    Ok(())
}

#[test]
fn adreno_vulkan_batched_startup_validates_and_renders_readiness() {
    use bonsai_prism_runtime::graph::KvCachePolicy;

    let identity: Arc<str> = Arc::from(format!("adreno-vulkan-batched-v1:{}", "a1".repeat(32)));
    assert_eq!(identity.len(), "adreno-vulkan-batched-v1:".len() + 64);
    assert!(identity.len() <= 256);

    let startup = profile::ProjectionStartup::AdrenoVulkan {
        identity: Arc::clone(&identity),
        resident_tensors: 256,
        resident_weight_bytes: 2_147_483_648,
        compact_sampled_top_k: false,
    };
    assert!(startup.valid(Placement::Vulkan));
    assert!(!startup.valid(Placement::Auto));
    assert!(!startup.valid(Placement::Cpu));
    assert!(!startup.valid(Placement::Composite));

    let model_profile = ModelProfile {
        placement: Placement::Vulkan,
        projection_startup: startup,
        kv_cache: KvCachePolicy::F16,
        startup_graph_identity: Some(Arc::clone(&identity)),
        ..ModelProfile::default()
    };
    let ready = model_profile.readiness(7);
    let entry = &ready["data"][0];
    assert_eq!(entry["placement"], json!("vulkan"));
    assert_eq!(entry["projection_backend"], json!("adreno-vulkan"));
    assert_eq!(entry["startup_projection"]["requested"], json!("vulkan"));
    assert_eq!(
        entry["startup_projection"]["effective"],
        json!("adreno-vulkan")
    );
    assert_eq!(
        entry["startup_projection"]["identity"],
        json!(identity.as_ref())
    );
    assert_eq!(entry["startup_projection"]["resident_tensors"], json!(256));
    assert_eq!(
        entry["startup_projection"]["resident_weight_bytes"],
        json!(2_147_483_648_u64)
    );
    assert_eq!(entry["startup_projection"]["host_metadata_bytes"], json!(0));

    for invalid in [
        profile::ProjectionStartup::AdrenoVulkan {
            identity: Arc::clone(&identity),
            resident_tensors: 0,
            resident_weight_bytes: 1,
            compact_sampled_top_k: false,
        },
        profile::ProjectionStartup::AdrenoVulkan {
            identity: Arc::clone(&identity),
            resident_tensors: 1,
            resident_weight_bytes: 0,
            compact_sampled_top_k: false,
        },
        profile::ProjectionStartup::AdrenoVulkan {
            identity: Arc::from(""),
            resident_tensors: 1,
            resident_weight_bytes: 1,
            compact_sampled_top_k: false,
        },
        profile::ProjectionStartup::AdrenoVulkan {
            identity: Arc::from("adreno vulkan whitespace"),
            resident_tensors: 1,
            resident_weight_bytes: 1,
            compact_sampled_top_k: false,
        },
        profile::ProjectionStartup::AdrenoVulkan {
            identity: Arc::from("x".repeat(257)),
            resident_tensors: 1,
            resident_weight_bytes: 1,
            compact_sampled_top_k: false,
        },
    ] {
        assert!(!invalid.valid(Placement::Vulkan));
    }
}

#[test]
fn vulkan_placement_valid_graph_profile_enforces_f16_no_cpu_prefill_speculation_or_vision()
-> TestResult {
    use bonsai_prism_runtime::{
        graph::KvCachePolicy,
        swift_session::{CpuPrefill, CpuSpeculation},
    };

    let identity: Arc<str> = Arc::from(format!("adreno-vulkan-batched-v1:{}", "b2".repeat(32)));
    let valid_startup = profile::ProjectionStartup::AdrenoVulkan {
        identity: Arc::clone(&identity),
        resident_tensors: 55,
        resident_weight_bytes: 1_048_576,
        compact_sampled_top_k: false,
    };
    let base = Observation {
        placement: Some(Placement::Vulkan),
        kv_cache: Some(KvCachePolicy::F16),
        startup_projection: Some(valid_startup),
        ..Observation::default()
    };
    assert!(Worker::with_placement(FakeEngine(base.clone()), 7, Placement::Vulkan).is_ok());

    let with_identity = Observation {
        startup_graph_identity: Some(identity),
        ..base.clone()
    };
    assert!(Worker::with_placement(FakeEngine(with_identity), 7, Placement::Vulkan).is_ok());

    let invalid_profiles = [
        Observation {
            kv_cache: Some(KvCachePolicy::Rotated4),
            ..base.clone()
        },
        Observation {
            kv_cache: Some(KvCachePolicy::Rotated4FittedValues),
            ..base.clone()
        },
        Observation {
            kv_cache: Some(KvCachePolicy::Rotated4Keys3Values),
            ..base.clone()
        },
        Observation {
            cpu_prefill: Some(CpuPrefill::new(16, 64)?),
            ..base.clone()
        },
        Observation {
            cpu_speculation: Some(CpuSpeculation::new(4, 8, 1_048_576)?),
            ..base.clone()
        },
        Observation {
            vision: true,
            ..base.clone()
        },
        Observation {
            startup_graph_identity: Some(Arc::from("")),
            ..base.clone()
        },
        Observation {
            startup_graph_identity: Some(Arc::from("bad identity")),
            ..base.clone()
        },
        Observation {
            startup_graph_identity: Some(Arc::from("z".repeat(4097))),
            ..base.clone()
        },
        Observation {
            startup_projection: Some(profile::ProjectionStartup::Cpu),
            ..base.clone()
        },
        Observation {
            startup_projection: Some(profile::ProjectionStartup::AdrenoVulkan {
                identity: Arc::from("bad identity"),
                resident_tensors: 1,
                resident_weight_bytes: 1,
                compact_sampled_top_k: false,
            }),
            ..base.clone()
        },
        Observation {
            startup_projection: Some(profile::ProjectionStartup::AdrenoVulkan {
                identity: Arc::from("adreno-vulkan-batched-v1:ok"),
                resident_tensors: 0,
                resident_weight_bytes: 1,
                compact_sampled_top_k: false,
            }),
            ..base
        },
    ];
    for obs in invalid_profiles {
        assert!(matches!(
            Worker::with_placement(FakeEngine(obs), 7, Placement::Vulkan),
            Err(NativeBackendError::Configuration)
        ));
    }
    Ok(())
}

#[cfg(windows)]
#[test]
fn vulkan_session_adapter_scale_actions() -> TestResult {
    use bonsai_prism_runtime::runtime::PromptReuse;

    assert_eq!(
        vulkan_session::decide_adapter_scale_action(Some(1.3), Some(1.3), PromptReuse::Latest)?,
        vulkan_session::AdapterScaleAction::Reuse
    );
    assert_eq!(
        vulkan_session::decide_adapter_scale_action(Some(1.3), Some(0.5), PromptReuse::Latest)?,
        vulkan_session::AdapterScaleAction::Reset {
            update_scale: Some(0.5),
        }
    );
    let neg_zero =
        vulkan_session::decide_adapter_scale_action(Some(0.0), Some(-0.0), PromptReuse::Latest)?;
    assert_eq!(neg_zero, vulkan_session::AdapterScaleAction::Reuse);
    assert_eq!(
        vulkan_session::decide_adapter_scale_action(Some(1.3), Some(1.3), PromptReuse::Disabled,)?,
        vulkan_session::AdapterScaleAction::Reset {
            update_scale: Some(1.3),
        }
    );
    for bad in [
        vulkan_session::decide_adapter_scale_action(Some(1.3), None, PromptReuse::Latest),
        vulkan_session::decide_adapter_scale_action(Some(1.3), Some(f32::NAN), PromptReuse::Latest),
        vulkan_session::decide_adapter_scale_action(Some(0.0), Some(3.0), PromptReuse::Latest),
        vulkan_session::decide_adapter_scale_action(Some(1.3), Some(-0.1), PromptReuse::Latest),
    ] {
        assert!(bad.is_err());
    }
    Ok(())
}

#[cfg(windows)]
#[test]
fn vulkan_session_canonical_request_and_error_classification() -> TestResult {
    let valid_value = json!({
        "messages": [{"role": "user", "content": "hi"}],
        "chat_template_kwargs": {"enable_thinking": false},
        "max_completion_tokens": 16,
        "lora": [{"id": 0, "scale": 0.25}],
    });
    let parsed = crate::native_swift::parse_canonical_request(&valid_value, true, false)
        .map_err(|err| format!("parse_canonical_request failed: {err:?}"))?;
    assert_eq!(parsed.output_tokens, 16);
    assert!(!parsed.enable_thinking);
    assert_eq!(parsed.multi_rank_scale, Some(0.25));
    assert_eq!(
        crate::native_swift::parse_canonical_request(&json!({"messages": []}), false, false).err(),
        Some(Rejection::ChatSchema)
    );
    let generic_err = std::io::Error::other("broken");
    assert_eq!(
        crate::native_swift::classify_preparation_error(&generic_err),
        Rejection::TokenCountUnavailable
    );
    Ok(())
}

#[cfg(windows)]
fn synthetic_batched_model_with_mtp_layer() -> bonsai_prism_runtime::model::Model {
    use bonsai_prism_runtime::model::{Model, Tensor, TensorBytes};
    use std::collections::BTreeMap;

    let mut tensors = BTreeMap::new();
    let insert_tensor = |map: &mut BTreeMap<String, Tensor>, name: String, bytes: usize| {
        let shared = Arc::<[u8]>::from(vec![0_u8; bytes]);
        map.insert(
            name.clone(),
            Tensor {
                name,
                dimensions: vec![1, bytes],
                kind: 0,
                data: TensorBytes::Shared(shared),
            },
        );
    };
    for layer_idx in 0_usize..4 {
        for suffix in [
            "attn_norm.weight",
            "post_attention_norm.weight",
            "ffn_gate.weight",
            "ffn_up.weight",
            "ffn_down.weight",
        ] {
            insert_tensor(&mut tensors, format!("blk.{layer_idx}.{suffix}"), 64);
        }
        let extra: &[&str] = if (layer_idx + 1).is_multiple_of(4) {
            &[
                "attn_q.weight",
                "attn_k.weight",
                "attn_v.weight",
                "attn_output.weight",
                "attn_q_norm.weight",
                "attn_k_norm.weight",
            ]
        } else {
            &[
                "attn_qkv.weight",
                "attn_gate.weight",
                "ssm_beta.weight",
                "ssm_alpha.weight",
                "ssm_conv1d.weight",
                "ssm_dt.bias",
                "ssm_a",
                "ssm_norm.weight",
                "ssm_out.weight",
            ]
        };
        for suffix in extra {
            insert_tensor(&mut tensors, format!("blk.{layer_idx}.{suffix}"), 64);
        }
    }
    insert_tensor(&mut tensors, "blk.4.attn_norm.weight".to_owned(), 4096);
    insert_tensor(&mut tensors, "output_norm.weight".to_owned(), 64);
    insert_tensor(&mut tensors, "token_embd.weight".to_owned(), 128);
    insert_tensor(&mut tensors, "output.weight".to_owned(), 64);

    Model {
        metadata: BTreeMap::new(),
        tensors,
        identity: "synthetic-batched-vulkan".to_owned(),
    }
}

#[cfg(windows)]
#[test]
fn vulkan_session_active_resident_weights_ignores_inactive_mtp_layers() {
    let mut model = synthetic_batched_model_with_mtp_layer();
    assert_eq!(
        vulkan_session::compute_active_resident_weights(&model, 4),
        Some((55, 55 * 64))
    );
    model.tensors.remove("output.weight");
    assert_eq!(
        vulkan_session::compute_active_resident_weights(&model, 4),
        Some((55, 54 * 64 + 128))
    );
    model.tensors.remove("output_norm.weight");
    assert_eq!(
        vulkan_session::compute_active_resident_weights(&model, 4),
        None
    );
}

#[cfg(windows)]
#[test]
fn vulkan_session_load_rejects_invalid_profiles_without_gpu() {
    use bonsai_prism_runtime::{
        model::swift::Representation, runtime::PromptReuse, swift_session::BranchCheckpoints,
    };

    let missing_path = std::env::temp_dir().join("nonexistent-batched-vulkan-model.gguf");
    assert!(
        VulkanSwiftSession::load_profile_with_all_adapters(
            &missing_path,
            Representation::Bonsai25Pq2,
            None,
            None,
            7,
            0,
            4352,
            PromptReuse::Latest,
            BranchCheckpoints::default(),
        )
        .is_err()
    );
    assert!(
        VulkanSwiftSession::load_profile_with_all_adapters(
            &missing_path,
            Representation::Bonsai25Pq2,
            None,
            None,
            7,
            1,
            128,
            PromptReuse::Latest,
            BranchCheckpoints::default(),
        )
        .is_err()
    );
    assert!(
        VulkanSwiftSession::load_profile_with_all_adapters(
            &missing_path,
            Representation::Bonsai25Pq2,
            None,
            None,
            7,
            1,
            4352,
            PromptReuse::Latest,
            BranchCheckpoints::default(),
        )
        .is_err()
    );
}

#[test]
fn models_readiness_includes_extra_lora_adapters_and_compacted_ffn_and_validates_multi_slot_lora()
-> TestResult {
    let profile = ModelProfile {
        daisyrose_adapter: true,
        daisyrose_adapter_sha256: Some(Arc::from("aa".repeat(32))),
        daisyrose_adapter_max_rank: Some(16),
        extra_lora_adapters: vec![
            profile::ExtraLoraProfile {
                id: 1,
                sha256_prefix: Arc::from("1122334455667788"),
                max_rank: 8,
                sparse_a_active: true,
            },
            profile::ExtraLoraProfile {
                id: 2,
                sha256_prefix: Arc::from("99aabbccddeeff00"),
                max_rank: 32,
                sparse_a_active: false,
            },
        ],
        compacted_ffn_active: true,
        ..ModelProfile::default()
    };

    let readiness = profile.readiness(42);
    let model = &readiness["data"][0];
    assert_eq!(model["compacted_ffn_active"], json!(true));
    assert_eq!(
        model["extra_lora_adapters"],
        json!([
            {
                "id": 1,
                "sha256_prefix": "1122334455667788",
                "max_rank": 8,
                "sparse_a_active": true,
            },
            {
                "id": 2,
                "sha256_prefix": "99aabbccddeeff00",
                "max_rank": 32,
                "sparse_a_active": false,
            }
        ])
    );

    let base_bytes = pending(true, 128).map_err(|e| format!("{e:?}"))?.body;
    let mut value: Value = serde_json::from_slice(&base_bytes)?;
    value["lora"] =
        json!([{"id": 0, "scale": 0.5}, {"id": 1, "scale": 1.25}, {"id": 2, "scale": 0.0}]);
    assert!(parse_canonical_chat_for_profile(&serde_json::to_vec(&value)?, &profile).is_ok());

    for invalid in [
        json!([{"id": 1, "scale": 0.5}, {"id": 1, "scale": 1.0}]),
        json!([{"id": 3, "scale": 0.5}]),
        json!([{"id": 4, "scale": 0.5}]),
    ] {
        value["lora"] = invalid;
        assert!(parse_canonical_chat_for_profile(&serde_json::to_vec(&value)?, &profile).is_err());
    }
    Ok(())
}
