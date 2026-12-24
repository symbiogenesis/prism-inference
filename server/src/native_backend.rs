//! Private native HTTP child for an already verified, externally owned model.
//!
//! The launcher must keep this process inside its existing memory-limited Job,
//! watchdog and listener-PID ownership boundary. Load the Swift session before
//! binding the supplied exclusive numeric-loopback listener. This module starts
//! one joined model thread, never another process, and admits one request at a
//! time. Output has one event slot and requires a write acknowledgement before
//! the next decoder step. Failed generation closes model admission until reset.

mod diagnostics;
mod profile;
#[cfg(windows)]
mod vulkan_session;
mod worker;

use crate::{
    BackendChat, ClientSpeculative, CognitiveControlInput, MAX_BODY_BYTES, MAX_COMPLETION_TOKENS,
    MAX_HEADER_BYTES, MAX_HEADERS, Message, Object, PendingChat, Rejection, RequestPolicy,
    native_response::NativeResponse,
    request_deadlines::{HEADER_TIMEOUT, INTAKE_TIMEOUT},
    response::{CLIENT_WRITE_TIMEOUT, ResponseError},
    singleton, validate_cognitive_controls, wire,
};
use bonsai_prism_runtime::{runtime::Cancellation, swift_session::SwiftSession};

use profile::ModelProfile;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Value, json};
use std::{
    borrow::Cow,
    future::poll_fn,
    path::PathBuf,
    pin::pin,
    sync::atomic::{AtomicBool, Ordering},
};
use tokio::{
    io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, split},
    net::TcpListener,
    time::{Instant, timeout_at},
};
#[cfg(windows)]
pub(crate) use vulkan_session::VulkanSwiftSession;
#[cfg(windows)]
pub(super) use worker::register_hexagon_model_path;
use worker::{Event, Input, Output, Worker};
use zeroize::Zeroizing;

/// Optional worker initialization controls supplied by the trusted private child CLI.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct WorkerOptions {
    /// Private Vulkan-only experiment with the existing sampler policy.
    pub(crate) vulkan_compact_sampled_top_k: bool,
    /// Opt-in directory holding verified `"SB2HQ2C1"` Hexagon native Q2 arena caches.
    pub(crate) hexagon_arena_cache: Option<PathBuf>,
    /// Optional Hexagon `FastRPC` completion poll budget in milliseconds (`0..=500`, default `50`).
    pub(crate) hexagon_poll_ms: Option<u32>,
    /// Select serial NPU-to-Adreno prompt tiles on explicit composite placement.
    pub(crate) serial_hybrid_prefill: bool,
}

/// Immutable projection placement requested by the trusted private child owner.
///
/// This selects execution only; it does not reduce memory admission or qualify
/// a larger context. Requests cannot change placement after model startup.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Placement {
    /// Preserve the existing optional resident Hexagon installation and CPU fallback.
    #[default]
    Auto,
    /// Execute projections on the CPU without discovering or opening accelerators.
    Cpu,
    /// Require the Adreno Vulkan GPU projection executor with resident prewarmed weights.
    Vulkan,
    /// Require the strict Hexagon NPU prefix + Adreno Vulkan GPU overflow composite executor.
    Composite,
}

/// Value-free private child errors; keys, prompts and model diagnostics are absent.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NativeBackendError {
    /// Listener, key, framing or request syntax is outside the fixed contract.
    Configuration,
    /// The private credential was absent or invalid.
    Unauthorized,
    /// The supplied absolute deadline expired.
    Deadline,
    /// A bounded socket operation failed or ended prematurely.
    Io,
    /// The canonical body contains unknown, duplicate or overridden fields.
    Schema,
    /// Exact rendered count/context admission rejected the request.
    Admission(Rejection),
    /// Generation did not repeat the successfully counted canonical bytes.
    CountMismatch,
    /// Execution, acknowledgement or reset failed; admission may require reset.
    Engine,
    /// Client input ended, failed or supplied bytes after the complete request.
    ClientAbandoned,
    /// Bounded response delivery failed.
    Response(ResponseError),
}

/// Serve one already verified model on an existing private loopback listener.
///
/// Readiness is reachable only after the caller has loaded the pinned graph.
/// All routes require the private key, including `/health`. `/v1/models` rejects
/// missing credentials with 401 for the existing launcher authentication probe.
/// Ordinary requests have no aggregate elapsed-time cutoff. Intake and each
/// response write retain their independent deadlines; cancellation stays active.
/// Counting retains its exact prepared input for one matching completion. The
/// authenticated private `/reset` route clears failed admission and the sampler.
/// There is no frontend administrative route or automatic reset/retry here.
///
/// Dropping this future cancels and joins its worker. Cooperative native work
/// can delay joining; the external owning Job remains the termination boundary.
///
/// # Errors
/// Rejects invalid listener/key configuration, worker startup or accept failure.
pub async fn serve(
    listener: TcpListener,
    session: SwiftSession,
    key: String,
) -> Result<(), NativeBackendError> {
    Box::pin(serve_with_placement(
        listener,
        session,
        key,
        Placement::Auto,
    ))
    .await
}

/// Serve a verified session with one immutable trusted projection placement.
///
/// CPU placement clears any supplied projection executor before worker creation
/// and bypasses accelerator initialization on the model thread. Its readiness
/// declares both the requested placement and CPU projection backend. Automatic
/// placement retains the optional resident initialization policy. Both report
/// startup projection facts only after model-thread initialization completes.
/// Process, context and state memory allowances remain unchanged.
///
/// # Errors
/// Rejects invalid listener/key configuration, worker startup or accept failure.
pub async fn serve_with_placement(
    listener: TcpListener,
    session: SwiftSession,
    key: String,
    placement: Placement,
) -> Result<(), NativeBackendError> {
    let key = Zeroizing::new(key);
    Box::pin(serve_with_options(
        listener,
        session,
        &key,
        placement,
        WorkerOptions::default(),
    ))
    .await
}

pub(crate) async fn serve_with_options(
    listener: TcpListener,
    session: SwiftSession,
    key: &str,
    placement: Placement,
    options: WorkerOptions,
) -> Result<(), NativeBackendError> {
    Box::pin(serve_with_prefill_workers(
        listener, session, key, placement, options, None,
    ))
    .await
}

pub(crate) async fn serve_with_prefill_workers(
    listener: TcpListener,
    mut session: SwiftSession,
    key: &str,
    placement: Placement,
    options: WorkerOptions,
    prefill_row_workers: Option<usize>,
) -> Result<(), NativeBackendError> {
    if placement == Placement::Cpu {
        session.set_projection_executor(None);
    }
    let seed = session.seed();
    Box::pin(serve_engine_with_options(
        listener,
        session,
        seed,
        key,
        placement,
        options,
        prefill_row_workers,
    ))
    .await
}

#[cfg(windows)]
pub(crate) async fn serve_vulkan_with_prefill_workers(
    listener: TcpListener,
    session: VulkanSwiftSession,
    key: &str,
    options: WorkerOptions,
    prefill_row_workers: Option<usize>,
) -> Result<(), NativeBackendError> {
    let seed = session.seed();
    serve_engine_with_options(
        listener,
        session,
        seed,
        key,
        Placement::Vulkan,
        options,
        prefill_row_workers,
    )
    .await
}

async fn serve_engine_with_options<E: worker::Engine>(
    listener: TcpListener,
    engine: E,
    seed: u32,
    key: &str,
    placement: Placement,
    options: WorkerOptions,
    prefill_row_workers: Option<usize>,
) -> Result<(), NativeBackendError> {
    const INITIAL_ACCEPT_BACKOFF: std::time::Duration = std::time::Duration::from_millis(10);
    const MAX_ACCEPT_BACKOFF: std::time::Duration = std::time::Duration::from_millis(100);
    let address = listener
        .local_addr()
        .map_err(|_| NativeBackendError::Configuration)?;
    if !address.is_ipv4() || address.ip() != std::net::Ipv4Addr::LOCALHOST || address.port() < 1024
    {
        return Err(NativeBackendError::Configuration);
    }
    let base_policy =
        RequestPolicy::new(address.port(), key).map_err(|_| NativeBackendError::Configuration)?;
    let mut worker =
        Worker::with_prefill_options(engine, seed, placement, &options, prefill_row_workers)?;
    let policy = base_policy.with_vision(worker.profile.vision);
    let mut accept_backoff = INITIAL_ACCEPT_BACKOFF;
    let mut listener = listener;
    loop {
        let client = accept_next_loopback(
            &mut listener,
            &mut accept_backoff,
            INITIAL_ACCEPT_BACKOFF,
            MAX_ACCEPT_BACKOFF,
        )
        .await?;
        if let Err(error) = serve_connection(client, &policy, &mut worker, None).await {
            let _ = write_request_failure(&mut std::io::stderr().lock(), error);
        }
    }
}

trait AcceptSource {
    type Stream: ConnectionStream;

    fn accept(
        &mut self,
    ) -> impl Future<Output = std::io::Result<(Self::Stream, std::net::SocketAddr)>>;

    fn set_nodelay(&self, stream: &Self::Stream) -> std::io::Result<()>;
}

impl AcceptSource for TcpListener {
    type Stream = tokio::net::TcpStream;

    fn accept(
        &mut self,
    ) -> impl Future<Output = std::io::Result<(Self::Stream, std::net::SocketAddr)>> {
        Self::accept(self)
    }

    fn set_nodelay(&self, stream: &Self::Stream) -> std::io::Result<()> {
        stream.set_nodelay(true)
    }
}

async fn accept_next_loopback<A: AcceptSource>(
    source: &mut A,
    accept_backoff: &mut std::time::Duration,
    initial_backoff: std::time::Duration,
    max_backoff: std::time::Duration,
) -> Result<A::Stream, NativeBackendError> {
    loop {
        let (client, peer) = match source.accept().await {
            Ok(accepted) => {
                *accept_backoff = initial_backoff;
                accepted
            }
            Err(error) => match classify_accept_error(&error) {
                AcceptAction::RetryImmediate => continue,
                AcceptAction::RetryBackoff => {
                    let _ = write_accept_failure(&mut std::io::stderr().lock(), &error);
                    tokio::time::sleep(*accept_backoff).await;
                    *accept_backoff = accept_backoff.saturating_mul(2).min(max_backoff);
                    continue;
                }
                AcceptAction::Fatal => return Err(NativeBackendError::Io),
            },
        };
        if !peer.is_ipv4() || !peer.ip().is_loopback() {
            continue;
        }
        if let Err(error) = source.set_nodelay(&client) {
            let _ = write_nodelay_failure(&mut std::io::stderr().lock(), &error);
            continue;
        }
        return Ok(client);
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum AcceptAction {
    RetryImmediate,
    RetryBackoff,
    Fatal,
}

fn is_transient_resource_exhaustion(error: &std::io::Error) -> bool {
    let Some(code) = error.raw_os_error() else {
        return false;
    };
    #[cfg(windows)]
    {
        // ERROR_TOO_MANY_OPEN_FILES (4), ERROR_NOT_ENOUGH_MEMORY (8),
        // ERROR_OUTOFMEMORY (14), WSAEMFILE (10024), WSAENOBUFS (10055).
        matches!(code, 4 | 8 | 14 | 10_024 | 10_055)
    }
    #[cfg(unix)]
    {
        // ENOMEM (12), ENFILE (23), EMFILE (24); ENOBUFS differs across Unix targets (105 Linux, 55 BSD/macOS).
        matches!(code, 12 | 23 | 24 | 55 | 105)
    }
    #[cfg(not(any(windows, unix)))]
    {
        let _ = code;
        false
    }
}

fn classify_accept_error(error: &std::io::Error) -> AcceptAction {
    match error.kind() {
        std::io::ErrorKind::Interrupted
        | std::io::ErrorKind::ConnectionReset
        | std::io::ErrorKind::ConnectionAborted
        | std::io::ErrorKind::WouldBlock => AcceptAction::RetryImmediate,
        std::io::ErrorKind::OutOfMemory => AcceptAction::RetryBackoff,
        _ if is_transient_resource_exhaustion(error) => AcceptAction::RetryBackoff,
        _ => AcceptAction::Fatal,
    }
}

fn write_accept_failure(
    writer: &mut (impl std::io::Write + ?Sized),
    error: &std::io::Error,
) -> std::io::Result<()> {
    writeln!(
        writer,
        "private-inference-accept-failed stage=accept errorKind={:?}",
        error.kind()
    )
}

fn write_nodelay_failure(
    writer: &mut (impl std::io::Write + ?Sized),
    error: &std::io::Error,
) -> std::io::Result<()> {
    writeln!(
        writer,
        "private-inference-accept-failed stage=nodelay errorKind={:?}",
        error.kind()
    )
}

#[cfg(windows)]
pub(crate) async fn serve_broker_pipe_with_prefill_workers(
    endpoint: crate::broker_pipe::ServerEndpoint,
    mut session: SwiftSession,
    key: &str,
    placement: Placement,
    options: WorkerOptions,
    prefill_row_workers: Option<usize>,
) -> Result<(), NativeBackendError> {
    if placement == Placement::Cpu {
        session.set_projection_executor(None);
    }
    let seed = session.seed();
    Box::pin(serve_broker_pipe_engine_with_options(
        endpoint,
        session,
        seed,
        key,
        placement,
        options,
        prefill_row_workers,
    ))
    .await
}

#[cfg(windows)]
pub(crate) async fn serve_broker_pipe_vulkan_with_prefill_workers(
    endpoint: crate::broker_pipe::ServerEndpoint,
    session: VulkanSwiftSession,
    key: &str,
    options: WorkerOptions,
    prefill_row_workers: Option<usize>,
) -> Result<(), NativeBackendError> {
    let seed = session.seed();
    serve_broker_pipe_engine_with_options(
        endpoint,
        session,
        seed,
        key,
        Placement::Vulkan,
        options,
        prefill_row_workers,
    )
    .await
}

#[cfg(windows)]
async fn serve_broker_pipe_engine_with_options<E: worker::Engine>(
    endpoint: crate::broker_pipe::ServerEndpoint,
    engine: E,
    seed: u32,
    key: &str,
    placement: Placement,
    options: WorkerOptions,
    prefill_row_workers: Option<usize>,
) -> Result<(), NativeBackendError> {
    let base_policy = RequestPolicy::new(crate::broker_pipe::BROKER_PIPE_HOST_PORT, key)
        .map_err(|_| NativeBackendError::Configuration)?;
    let worker =
        Worker::with_prefill_options(engine, seed, placement, &options, prefill_row_workers)?;
    let policy = base_policy.with_vision(worker.profile.vision);
    serve_broker_pipe_with_worker(endpoint, &policy, worker).await
}

#[cfg(any(windows, test))]
async fn serve_broker_pipe_with_worker(
    mut endpoint: crate::broker_pipe::ServerEndpoint,
    policy: &RequestPolicy,
    mut worker: Worker,
) -> Result<(), NativeBackendError> {
    endpoint.mark_ready().map_err(|_| NativeBackendError::Io)?;
    loop {
        match endpoint.accept().await {
            Ok(Some(client)) => {
                if let Err(error) = serve_connection(client, policy, &mut worker, None).await {
                    let _ = write_request_failure(&mut std::io::stderr().lock(), error);
                }
            }
            Ok(None) => return Ok(()),
            Err(_) => return Err(NativeBackendError::Io),
        }
    }
}

fn write_request_failure(
    writer: &mut (impl std::io::Write + ?Sized),
    error: NativeBackendError,
) -> std::io::Result<()> {
    if matches!(
        error,
        NativeBackendError::Unauthorized | NativeBackendError::Admission(Rejection::ContextLimit)
    ) {
        return Ok(());
    }
    writeln!(writer, "private-inference-request-failed error={error:?}")
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum Route {
    Health,
    Models,
    CompositePlacement,
    Count,
    Generate,
    Warm,
    Reset,
}
struct ReceivedRequest {
    route: Route,
    pending: Option<PendingChat>,
}

struct CancelOnDrop<'a> {
    cancellation: &'a Cancellation,
    armed: bool,
}

impl Drop for CancelOnDrop<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.cancellation.cancel();
        }
    }
}

trait ConnectionStream: AsyncRead + AsyncWrite + Unpin + 'static {
    fn close_read(&mut self) {}
}

impl ConnectionStream for tokio::net::TcpStream {}

#[cfg(any(windows, test))]
impl ConnectionStream for crate::broker_pipe::PipeConnection {
    fn close_read(&mut self) {
        self.close_read();
    }
}

#[cfg(test)]
impl ConnectionStream for tokio::io::DuplexStream {}

async fn serve_connection<C: ConnectionStream>(
    mut client: C,
    policy: &RequestPolicy,
    worker: &mut Worker,
    deadline: impl Into<Option<Instant>>,
) -> Result<(), NativeBackendError> {
    let deadline = deadline.into();
    let request = match receive_request(&mut client, policy, &worker.profile, deadline).await {
        Ok(value) => value,
        Err(error) => {
            client.close_read();
            let status = if error == NativeBackendError::Unauthorized {
                401
            } else {
                400
            };
            write_json(
                &mut client,
                status,
                &json!({"error":"private request rejected"}),
                deadline,
            )
            .await?;
            return Err(error);
        }
    };
    match request.route {
        Route::Health => {
            return write_json(&mut client, 200, &json!({"status":"ok"}), deadline).await;
        }
        Route::Models => {
            return write_json(&mut client, 200, &worker.readiness(), deadline).await;
        }
        Route::CompositePlacement => {
            return write_json(
                &mut client,
                200,
                &worker.profile.composite_placement(),
                deadline,
            )
            .await;
        }
        Route::Warm if !worker.is_idle() => {
            client.close_read();
            write_json(&mut client, 409, &json!({"error":"worker busy"}), deadline).await?;
            return Err(NativeBackendError::Engine);
        }
        _ => {}
    }
    let input = match request.route {
        Route::Count => Input::Count(request.pending.ok_or(NativeBackendError::Schema)?),
        Route::Generate => Input::Generate(request.pending.ok_or(NativeBackendError::Schema)?),
        Route::Warm => Input::Warm(request.pending.ok_or(NativeBackendError::Schema)?),
        Route::Reset => Input::Reset,
        Route::Health | Route::Models | Route::CompositePlacement => {
            return Err(NativeBackendError::Configuration);
        }
    };
    let cancellation = Cancellation::default();
    let result = exchange(client, worker, input, &cancellation, deadline).await;
    if result.is_err() {
        cancellation.cancel();
    }
    // A following request cannot run until recovery has left the model thread.
    let settle_timeout = std::time::Duration::from_secs(10);
    if !worker.settled_within(settle_timeout).await {
        cancellation.cancel();
        return Err(NativeBackendError::Deadline);
    }
    result
}

async fn exchange<C: AsyncRead + AsyncWrite + Unpin + 'static>(
    client: C,
    worker: &mut Worker,
    input: Input,
    cancellation: &Cancellation,
    deadline: Option<Instant>,
) -> Result<(), NativeBackendError> {
    let events = worker.start(input, cancellation.clone(), deadline.map(Instant::into_std))?;
    // Dropping a connection future must stop its model work even when the
    // worker remains owned by the server and no error result is observed.
    let mut cancel_on_drop = CancelOnDrop {
        cancellation,
        armed: true,
    };
    let (mut input, output) = split(client);
    let mut byte = [0; 1];
    let mut abandoned = pin!(input.read(&mut byte));
    let delivered = AtomicBool::new(false);
    let terminal_written = AtomicBool::new(false);
    let mut pipeline = pin!(deliver(
        output,
        events,
        &delivered,
        &terminal_written,
        deadline
    ));
    let mut timer = pin!(async {
        if let Some(deadline) = deadline {
            tokio::time::sleep_until(deadline).await;
        } else {
            std::future::pending::<()>().await;
        }
    });
    let result = poll_fn(|cx| {
        if deadline.is_some_and(|deadline| Instant::now() >= deadline)
            || timer.as_mut().poll(cx).is_ready()
        {
            return std::task::Poll::Ready(Err(NativeBackendError::Deadline));
        }
        if !delivered.load(Ordering::Acquire)
            && !terminal_written.load(Ordering::Acquire)
            && abandoned.as_mut().poll(cx).is_ready()
        {
            return std::task::Poll::Ready(Err(NativeBackendError::ClientAbandoned));
        }
        pipeline.as_mut().poll(cx)
    })
    .await;
    // Success includes the worker's terminal write acknowledgement and final
    // execution check; provisional output alone must not disarm cancellation.
    if result.is_ok() {
        cancel_on_drop.armed = false;
    }
    result
}

async fn deliver<W: AsyncWrite + Unpin>(
    output: W,
    mut events: tokio::sync::mpsc::Receiver<Event>,
    delivered: &AtomicBool,
    terminal_written: &AtomicBool,
    deadline: Option<Instant>,
) -> Result<(), NativeBackendError> {
    let mut writer = Some(output);
    let mut response = None;
    while let Some(Event { output, ack }) = events.recv().await {
        match output {
            Output::Count(count) => {
                write_terminal_json(
                    writer.as_mut().ok_or(NativeBackendError::Engine)?,
                    200,
                    &json!({"input_tokens":count,"object":"response.input_tokens"}),
                    deadline,
                    Some(terminal_written),
                )
                .await?;
                delivered.store(true, Ordering::Release);
            }
            Output::Reset => {
                write_terminal_json(
                    writer.as_mut().ok_or(NativeBackendError::Engine)?,
                    200,
                    &json!({"status":"ok"}),
                    deadline,
                    Some(terminal_written),
                )
                .await?;
                delivered.store(true, Ordering::Release);
            }
            Output::Started {
                prompt,
                streaming,
                thinking,
            } => {
                response = Some(NativeResponse::with_thinking(
                    writer.take().ok_or(NativeBackendError::Engine)?,
                    streaming,
                    prompt,
                    deadline,
                    thinking,
                ));
            }
            Output::Delta { text, confidence } => response
                .as_mut()
                .ok_or(NativeBackendError::Engine)?
                .delta_with_confidence(&text, confidence)
                .await
                .map_err(NativeBackendError::Response)?,
            Output::Complete(value) => {
                response
                    .take()
                    .ok_or(NativeBackendError::Engine)?
                    .complete_marking_terminal(value, terminal_written)
                    .await
                    .map_err(NativeBackendError::Response)?;
                delivered.store(true, Ordering::Release);
            }
            Output::Warmed { prompt } => {
                write_terminal_json(
                    writer.as_mut().ok_or(NativeBackendError::Engine)?,
                    200,
                    &json!({"status":"ok","warmed_tokens":prompt,"object":"chat.warm"}),
                    deadline,
                    Some(terminal_written),
                )
                .await?;
                delivered.store(true, Ordering::Release);
            }
            Output::Done(result) => {
                if result.is_err()
                    && !delivered.load(Ordering::Acquire)
                    && let Some(writer) = &mut writer
                {
                    let context =
                        result == Err(NativeBackendError::Admission(Rejection::ContextLimit));
                    let status = if context { 413 } else { 400 };
                    let body = if context {
                        json!({"error":{"code":"context_length_exceeded"}})
                    } else {
                        json!({"error":"native request rejected"})
                    };
                    write_json(writer, status, &body, deadline).await?;
                }
                return result.and_then(|()| {
                    if delivered.load(Ordering::Acquire) {
                        Ok(())
                    } else {
                        Err(NativeBackendError::Engine)
                    }
                });
            }
        }
        ack.ok_or(NativeBackendError::Engine)?
            .send(())
            .map_err(|_| NativeBackendError::Engine)?;
    }
    Err(NativeBackendError::Engine)
}

async fn receive_request<C: AsyncRead + Unpin>(
    client: &mut C,
    policy: &RequestPolicy,
    profile: &ModelProfile,
    deadline: Option<Instant>,
) -> Result<ReceivedRequest, NativeBackendError> {
    let start = Instant::now();
    let header_deadline = deadline.map_or(start + HEADER_TIMEOUT, |limit| {
        limit.min(start + HEADER_TIMEOUT)
    });
    let intake_deadline = deadline.map_or(start + INTAKE_TIMEOUT, |limit| {
        limit.min(start + INTAKE_TIMEOUT)
    });
    let mut bytes = vec![0; MAX_HEADER_BYTES];
    let mut used = 0;
    let head = loop {
        if used == bytes.len() {
            return Err(NativeBackendError::Configuration);
        }
        let previous = used.saturating_sub(3);
        used += read_before(client, &mut bytes[used..], header_deadline).await?;
        if let Some(end) = bytes[previous..used]
            .array_windows()
            .position(|part| part == b"\r\n\r\n")
        {
            break previous + end + 4;
        }
    };
    let (route, length) = parse_request_head(&bytes[..head], policy)?;
    if used - head > length {
        return Err(NativeBackendError::Configuration);
    }
    let body = if length <= bytes.len() - head {
        let body_end = head + length;
        while used < body_end {
            used += read_before(client, &mut bytes[used..body_end], intake_deadline).await?;
        }
        &bytes[head..body_end]
    } else {
        let prefix = used - head;
        bytes.copy_within(head..used, 0);
        bytes.truncate(prefix);
        bytes
            .try_reserve_exact(length - prefix)
            .map_err(|_| NativeBackendError::Configuration)?;
        // Read into spare capacity without zero-filling the unread body.
        // The allocator can supply excess capacity, so limit the stream as
        // well as the reservation to the declared request length.
        let remaining =
            u64::try_from(length - prefix).map_err(|_| NativeBackendError::Configuration)?;
        let mut body = client.take(remaining);
        while bytes.len() < length {
            ensure_time(intake_deadline)?;
            let count = timeout_at(intake_deadline, body.read_buf(&mut bytes))
                .await
                .map_err(|_| NativeBackendError::Deadline)?
                .map_err(|_| NativeBackendError::Io)?;
            ensure_time(intake_deadline)?;
            if count == 0 {
                return Err(NativeBackendError::Io);
            }
        }
        &bytes[..]
    };
    let pending = if matches!(route, Route::Count | Route::Generate | Route::Warm) {
        Some(parse_canonical_chat_for_profile(body, profile)?)
    } else {
        None
    };
    Ok(ReceivedRequest { route, pending })
}

fn parse_request_head(
    bytes: &[u8],
    policy: &RequestPolicy,
) -> Result<(Route, usize), NativeBackendError> {
    if bytes.starts_with(b"\r\n") || !wire::valid_line_endings(bytes) {
        return Err(NativeBackendError::Configuration);
    }
    let mut headers = [httparse::EMPTY_HEADER; MAX_HEADERS];
    let mut parsed = httparse::Request::new(&mut headers);
    if !matches!(parsed.parse(bytes),Ok(httparse::Status::Complete(end)) if end == bytes.len())
        || parsed.version != Some(1)
    {
        return Err(NativeBackendError::Configuration);
    }
    let route = match (parsed.method, parsed.path) {
        (Some("GET"), Some("/health")) => Route::Health,
        (Some("GET"), Some("/v1/models" | "/props")) => Route::Models,
        (Some("GET"), Some("/diagnostics/composite-placement")) => Route::CompositePlacement,
        (Some("POST"), Some("/v1/chat/completions/input_tokens")) => Route::Count,
        (Some("POST"), Some("/v1/chat/completions")) => Route::Generate,
        (Some("POST"), Some("/v1/chat/warm")) => Route::Warm,
        (Some("POST"), Some("/reset")) => Route::Reset,
        _ => return Err(NativeBackendError::Configuration),
    };
    if !wire::valid_headers(parsed.headers) {
        return Err(NativeBackendError::Configuration);
    }
    let map_rejection = |error| {
        if error == Rejection::Unauthorized {
            NativeBackendError::Unauthorized
        } else {
            NativeBackendError::Configuration
        }
    };
    if matches!(
        route,
        Route::Health | Route::Models | Route::CompositePlacement | Route::Reset
    ) {
        if !matches!(
            singleton(parsed.headers, "content-length"),
            Ok(None | Some(b"0"))
        ) || crate::contains_header(parsed.headers, "content-type")
        {
            return Err(NativeBackendError::Configuration);
        }
        policy
            .check_common_head("POST", "/v1/chat/completions", 1, parsed.headers)
            .map_err(map_rejection)?;
        Ok((route, 0))
    } else {
        let authorized = policy
            .check_head("POST", "/v1/chat/completions", 1, parsed.headers)
            .map_err(map_rejection)?;
        Ok((route, authorized.length))
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FixedBody<'a> {
    #[serde(borrow, deserialize_with = "crate::deserialize_messages")]
    messages: Vec<Message<'a>>,
    max_completion_tokens: u32,
    stream: bool,
    n: u8,
    cache_prompt: bool,
    n_cache_reuse: u8,
    ignore_eos: bool,
    temperature: f32,
    top_p: f32,
    top_k: u32,
    min_p: f32,
    presence_penalty: f32,
    frequency_penalty: f32,
    repeat_penalty: f32,
    #[serde(default)]
    reasoning_budget: Option<u32>,
    #[serde(default)]
    dry_multiplier: Option<f32>,
    #[serde(default)]
    dry_base: Option<f32>,
    #[serde(default)]
    dry_allowed_length: Option<u32>,
    #[serde(default)]
    dry_penalty_last_n: Option<u32>,
    #[serde(default)]
    logprobs: Option<bool>,
    #[serde(default)]
    top_logprobs: Option<u8>,
    #[serde(default, deserialize_with = "crate::present_object")]
    speculative: Option<Object<ClientSpeculative>>,
    #[serde(borrow)]
    chat_template_kwargs: Object<FixedTemplate<'a>>,
    #[serde(default, deserialize_with = "optional_lora")]
    lora: Option<Vec<Object<PinnedLora>>>,
    #[serde(default, deserialize_with = "crate::present_object")]
    residual_projection: Option<Object<PinnedResidualProjection>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FixedTemplate<'a> {
    enable_thinking: bool,
    #[serde(borrow)]
    reasoning_effort: Cow<'a, str>,
    preserve_thinking: bool,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct PinnedLora {
    id: u8,
    scale: f64,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct PinnedResidualProjection {
    scale: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    norm_preserving: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    layer_min: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    layer_max: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    threshold: Option<f64>,
}

fn optional_lora<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<Vec<Object<PinnedLora>>>, D::Error> {
    Vec::<Object<PinnedLora>>::deserialize(deserializer).map(Some)
}

#[derive(Serialize)]
struct PrivateBody<'a, 'b> {
    #[serde(flatten)]
    body: BackendChat<'a, 'b>,
    #[serde(skip_serializing_if = "Option::is_none")]
    lora: Option<Vec<PinnedLora>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    residual_projection: Option<PinnedResidualProjection>,
}

fn validate_canonical_lora(
    raw: Option<Vec<Object<PinnedLora>>>,
    profile: &ModelProfile,
) -> Result<Option<Vec<PinnedLora>>, NativeBackendError> {
    let entries: Option<Vec<PinnedLora>> =
        raw.map(|items| items.into_iter().map(|Object(item)| item).collect());
    let Some(items) = entries else {
        return Ok(None);
    };
    let max_slots = 1_usize + bonsai_prism_runtime::graph::MAX_EXTRA_MULTI_RANK_ADAPTERS;
    if items.is_empty() || items.len() > max_slots {
        return Err(NativeBackendError::Schema);
    }
    let mut seen = [false; 4];
    for item in &items {
        if !item.scale.is_finite() || !(0.0..=2.0).contains(&item.scale) {
            return Err(NativeBackendError::Schema);
        }
        let slot = usize::from(item.id);
        let loaded = if slot == 0 {
            profile.daisyrose_adapter
        } else {
            profile
                .extra_lora_adapters
                .iter()
                .any(|extra| extra.id == slot)
        };
        if !loaded || slot >= seen.len() || seen[slot] {
            return Err(NativeBackendError::Schema);
        }
        seen[slot] = true;
    }
    Ok(Some(items))
}

fn validate_canonical_residual_projection(
    raw: Option<Object<PinnedResidualProjection>>,
    profile: &ModelProfile,
) -> Result<Option<PinnedResidualProjection>, NativeBackendError> {
    let Some(Object(entry)) = raw else {
        return Ok(None);
    };
    if !profile.residual_projection
        || !entry.scale.is_finite()
        || !(0.0..=2.0).contains(&entry.scale)
    {
        return Err(NativeBackendError::Schema);
    }
    if let Some(lo) = entry.layer_min
        && lo >= 64
    {
        return Err(NativeBackendError::Schema);
    }
    if let Some(hi) = entry.layer_max
        && hi >= 64
    {
        return Err(NativeBackendError::Schema);
    }
    if let (Some(lo), Some(hi)) = (entry.layer_min, entry.layer_max)
        && lo > hi
    {
        return Err(NativeBackendError::Schema);
    }
    if entry.threshold.is_some() && profile.residual_projection_is_v2 {
        return Err(NativeBackendError::Schema);
    }
    if let Some(tau) = entry.threshold
        && (!tau.is_finite() || tau.is_sign_negative() || !(0.0..=1000.0).contains(&tau))
    {
        return Err(NativeBackendError::Schema);
    }
    Ok(Some(PinnedResidualProjection {
        scale: if entry.scale == 0.0 { 0.0 } else { entry.scale },
        norm_preserving: if profile.residual_projection_is_v2 {
            entry.norm_preserving
        } else {
            Some(entry.norm_preserving.unwrap_or(false))
        },
        layer_min: entry.layer_min,
        layer_max: entry.layer_max,
        threshold: entry.threshold,
    }))
}

#[cfg(test)]
fn parse_canonical_chat(bytes: &[u8]) -> Result<PendingChat, NativeBackendError> {
    parse_canonical_chat_for_profile(bytes, &ModelProfile::default())
}

fn parse_canonical_chat_for_profile(
    bytes: &[u8],
    profile: &ModelProfile,
) -> Result<PendingChat, NativeBackendError> {
    let max_body_bytes = if profile.vision {
        crate::MAX_MULTIMODAL_BODY_BYTES
    } else {
        MAX_BODY_BYTES
    };
    if bytes.len() > max_body_bytes {
        return Err(NativeBackendError::Schema);
    }
    let Object(body): Object<FixedBody<'_>> =
        serde_json::from_slice(bytes).map_err(|_| NativeBackendError::Schema)?;
    let lora = validate_canonical_lora(body.lora, profile)?;
    let residual_projection =
        validate_canonical_residual_projection(body.residual_projection, profile)?;
    if !crate::valid_history_for_vision(&body.messages, profile.vision)
        || !(1..=MAX_COMPLETION_TOKENS).contains(&body.max_completion_tokens)
        || body.n != 1
        || body.cache_prompt
        || body.n_cache_reuse != 0
        || body.ignore_eos
    {
        return Err(NativeBackendError::Schema);
    }
    let controls = validate_cognitive_controls(CognitiveControlInput {
        temperature: body.temperature,
        top_p: body.top_p,
        top_k: body.top_k,
        min_p: body.min_p,
        presence_penalty: body.presence_penalty,
        frequency_penalty: body.frequency_penalty,
        repeat_penalty: body.repeat_penalty,
        enable_thinking: body.chat_template_kwargs.0.enable_thinking,
        reasoning_effort: body.chat_template_kwargs.0.reasoning_effort.as_ref(),
        preserve_thinking: body.chat_template_kwargs.0.preserve_thinking,
        reasoning_budget: body.reasoning_budget,
        speculative_n_max: body.speculative.as_ref().map(|Object(spec)| spec.n_max),
        dry_multiplier: body.dry_multiplier,
        dry_base: body.dry_base,
        dry_allowed_length: body.dry_allowed_length,
        dry_penalty_last_n: body.dry_penalty_last_n,
        logprobs: body.logprobs,
        top_logprobs: body.top_logprobs,
    })
    .ok_or(NativeBackendError::Schema)?;
    let canonical = serde_json::to_vec(&PrivateBody {
        body: controls.to_backend_chat(&body.messages, body.max_completion_tokens, body.stream),
        lora,
        residual_projection,
    })
    .map_err(|_| NativeBackendError::Schema)?;
    Ok(PendingChat {
        body: canonical,
        max_completion_tokens: body.max_completion_tokens,
        stream: body.stream,
    })
}

async fn read_before<C: AsyncRead + Unpin>(
    client: &mut C,
    bytes: &mut [u8],
    deadline: Instant,
) -> Result<usize, NativeBackendError> {
    ensure_time(deadline)?;
    let count = timeout_at(deadline, client.read(bytes))
        .await
        .map_err(|_| NativeBackendError::Deadline)?
        .map_err(|_| NativeBackendError::Io)?;
    ensure_time(deadline)?;
    if count == 0 {
        return Err(NativeBackendError::Io);
    }
    Ok(count)
}

async fn write_json<W: AsyncWrite + Unpin>(
    client: &mut W,
    status: u16,
    body: &Value,
    deadline: Option<Instant>,
) -> Result<(), NativeBackendError> {
    write_terminal_json(client, status, body, deadline, None).await
}

async fn write_terminal_json<W: AsyncWrite + Unpin>(
    client: &mut W,
    status: u16,
    body: &Value,
    deadline: Option<Instant>,
    terminal_written: Option<&AtomicBool>,
) -> Result<(), NativeBackendError> {
    let bytes = serde_json::to_vec(body).map_err(|_| NativeBackendError::Schema)?;
    let reason = if status == 200 {
        "OK"
    } else if status == 401 {
        "Unauthorized"
    } else if status == 409 {
        "Conflict"
    } else if status == 413 {
        "Content Too Large"
    } else {
        "Bad Request"
    };
    let head = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\n\r\n",
        bytes.len()
    );
    let write_deadline = Instant::now() + CLIENT_WRITE_TIMEOUT;
    let deadline = deadline.map_or(write_deadline, |limit| limit.min(write_deadline));
    ensure_time(deadline)?;
    timeout_at(deadline, async {
        client.write_all(head.as_bytes()).await?;
        client.write_all(&bytes).await?;
        if let Some(flag) = terminal_written {
            flag.store(true, Ordering::Release);
        }
        client.flush().await?;
        client.shutdown().await
    })
    .await
    .map_err(|_| NativeBackendError::Deadline)?
    .map_err(|_| NativeBackendError::Io)?;
    ensure_time(deadline)
}

fn ensure_time(deadline: impl Into<Option<Instant>>) -> Result<(), NativeBackendError> {
    if deadline
        .into()
        .is_some_and(|deadline| Instant::now() >= deadline)
    {
        Err(NativeBackendError::Deadline)
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod warm_tests {
    use super::*;
    use crate::{MAX_MULTIMODAL_BODY_BYTES, native_backend::worker::Engine};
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

    struct WarmableEngine {
        warmable: bool,
        hold_until_cancel: bool,
        warm_calls: Arc<AtomicUsize>,
        complete_calls: Arc<AtomicUsize>,
        row_workers: usize,
    }

    impl Engine for WarmableEngine {
        type Prepared = PendingChat;

        fn profile(&self) -> Result<ModelProfile, NativeBackendError> {
            Ok(ModelProfile {
                row_workers: self.row_workers,
                ..ModelProfile::default()
            })
        }

        fn prepare(&self, pending: PendingChat) -> Result<Self::Prepared, NativeBackendError> {
            Ok(pending)
        }

        fn properties(prepared: &Self::Prepared) -> (usize, bool, bool, &[u8]) {
            (42, false, false, &prepared.body)
        }

        fn supports_warm(&self) -> bool {
            self.warmable
        }

        fn warm_prefix(
            &mut self,
            _prepared: &Self::Prepared,
            cancel: &Cancellation,
            _deadline: Option<std::time::Instant>,
        ) -> Result<usize, NativeBackendError> {
            self.warm_calls.fetch_add(1, Ordering::Relaxed);
            if self.hold_until_cancel {
                while !cancel.is_cancelled() {
                    std::thread::sleep(Duration::from_millis(1));
                }
                return Err(NativeBackendError::ClientAbandoned);
            }
            Ok(42)
        }

        fn complete(
            &mut self,
            _prepared: &Self::Prepared,
            _cancel: &Cancellation,
            _deadline: Option<std::time::Instant>,
            _emit: impl FnMut(TextEvent<'_>) -> bonsai_prism_runtime::Result<()>,
        ) -> bonsai_prism_runtime::Result<Completion> {
            self.complete_calls.fetch_add(1, Ordering::Relaxed);
            Ok(Completion {
                prompt_tokens: 42,
                reused_tokens: 42,
                generated_tokens: 0,
                finish: Finish::Length,
            })
        }

        fn reset(&mut self) -> bonsai_prism_runtime::Result<()> {
            Ok(())
        }
    }

    fn http_post(
        path: &str,
        body: &[u8],
        authenticated: bool,
        length_override: Option<usize>,
    ) -> Vec<u8> {
        let mut head =
            format!("POST {path} HTTP/1.1\r\nHost: 127.0.0.1:8080\r\nConnection: close\r\n");
        if authenticated {
            head.push_str("Authorization: Bearer ");
            head.push_str(KEY);
            head.push_str("\r\n");
        }
        head.push_str("Content-Type: application/json\r\nContent-Length: ");
        head.push_str(&length_override.unwrap_or(body.len()).to_string());
        head.push_str("\r\n\r\n");
        let mut raw = head.into_bytes();
        raw.extend_from_slice(body);
        raw
    }

    async fn exchange_once(
        worker: &mut Worker,
        raw_request: Vec<u8>,
    ) -> Result<(Result<(), NativeBackendError>, Vec<u8>), std::io::Error> {
        let policy = RequestPolicy::new(8080, KEY).map_err(|_| std::io::Error::other("policy"))?;
        let (server, mut client) = duplex(16 * 1024);
        let mut serve_fut = pin!(serve_connection(server, &policy, worker, None));
        let mut client_fut = pin!(async {
            client.write_all(&raw_request).await?;
            client.flush().await?;
            let mut reply = Vec::new();
            client.read_to_end(&mut reply).await?;
            Ok::<_, std::io::Error>(reply)
        });
        let mut a = None;
        let mut b = None;
        poll_fn(|cx| {
            if a.is_none()
                && let Poll::Ready(res) = serve_fut.as_mut().poll(cx)
            {
                a = Some(res);
            }
            if b.is_none()
                && let Poll::Ready(res) = client_fut.as_mut().poll(cx)
            {
                b = Some(res);
            }
            match (a.take(), b.take()) {
                (Some(res), Some(reply)) => Poll::Ready(Ok((res, reply?))),
                (left, right) => {
                    a = left;
                    b = right;
                    Poll::Pending
                }
            }
        })
        .await
    }

    #[test]
    fn post_warm_enforces_auth_bounds_idle_warm_success_and_cancellation() -> TestResult {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()?;
        runtime.block_on(async {
            let warm_calls = Arc::new(AtomicUsize::new(0));
            let complete_calls = Arc::new(AtomicUsize::new(0));
            let raw_req = serde_json::to_vec(&json!({
                "messages": [{"role": "user", "content": "Hello warm cache"}],
                "max_completion_tokens": 16,
                "stream": false
            }))?;
            let valid_body = crate::AuthorizedHead {
                length: raw_req.len(),
                vision: false,
            }
            .prepare(&raw_req)
            .map_err(|e| format!("{e:?}"))?
            .body;

            let mut worker = Worker::with_prefill_options(
                WarmableEngine {
                    warmable: true,
                    hold_until_cancel: false,
                    warm_calls: warm_calls.clone(),
                    complete_calls: complete_calls.clone(),
                    row_workers: 4,
                },
                42,
                Placement::Cpu,
                &WorkerOptions::default(),
                Some(12),
            )
            .map_err(|e| format!("{e:?}"))?;

            let (res, reply) = exchange_once(
                &mut worker,
                http_post("/v1/chat/warm", &valid_body, false, None),
            )
            .await?;
            assert_eq!(res, Err(NativeBackendError::Unauthorized));
            assert!(reply.starts_with(b"HTTP/1.1 401 "));
            assert_eq!(warm_calls.load(Ordering::Relaxed), 0);

            let (res, reply) = exchange_once(
                &mut worker,
                http_post(
                    "/v1/chat/warm",
                    &valid_body,
                    true,
                    Some(MAX_MULTIMODAL_BODY_BYTES + 1),
                ),
            )
            .await?;
            assert_eq!(res, Err(NativeBackendError::Configuration));
            assert!(reply.starts_with(b"HTTP/1.1 400 "));
            assert_eq!(warm_calls.load(Ordering::Relaxed), 0);

            let (res, reply) = exchange_once(
                &mut worker,
                http_post("/v1/chat/warm", &valid_body, true, None),
            )
            .await?;
            assert_eq!(res, Ok(()));
            assert!(reply.starts_with(b"HTTP/1.1 200 "));
            let end = reply
                .array_windows()
                .position(|w| w == b"\r\n\r\n")
                .ok_or("missing response headers")?
                + 4;
            let body: Value = serde_json::from_slice(&reply[end..])?;
            assert_eq!(
                body,
                json!({"status": "ok", "warmed_tokens": 42, "object": "chat.warm"})
            );
            assert_eq!(warm_calls.load(Ordering::Relaxed), 1);
            assert_eq!(complete_calls.load(Ordering::Relaxed), 0);

            let mut worker_cancel = Worker::with_options(
                WarmableEngine {
                    warmable: true,
                    hold_until_cancel: true,
                    warm_calls,
                    complete_calls,
                    row_workers: 1,
                },
                42,
                Placement::Cpu,
                &WorkerOptions::default(),
            )
            .map_err(|e| format!("{e:?}"))?;
            let policy =
                RequestPolicy::new(8080, KEY).map_err(|_| std::io::Error::other("policy"))?;
            let (server, mut client) = duplex(16 * 1024);
            client
                .write_all(&http_post("/v1/chat/warm", &valid_body, true, None))
                .await?;
            client.flush().await?;
            drop(client);
            let res = serve_connection(server, &policy, &mut worker_cancel, None).await;
            assert!(res.is_err());
            assert!(worker_cancel.settled_within(Duration::from_secs(2)).await);
            Ok(())
        })
    }

    #[test]
    fn accept_error_classification_and_failure_diagnostics() {
        for kind in [
            std::io::ErrorKind::Interrupted,
            std::io::ErrorKind::ConnectionReset,
            std::io::ErrorKind::ConnectionAborted,
            std::io::ErrorKind::WouldBlock,
        ] {
            assert_eq!(
                classify_accept_error(&std::io::Error::from(kind)),
                AcceptAction::RetryImmediate
            );
        }
        assert_eq!(
            classify_accept_error(&std::io::Error::from(std::io::ErrorKind::OutOfMemory)),
            AcceptAction::RetryBackoff
        );
        #[cfg(windows)]
        for code in [4, 8, 14, 10_024, 10_055] {
            assert_eq!(
                classify_accept_error(&std::io::Error::from_raw_os_error(code)),
                AcceptAction::RetryBackoff
            );
        }
        #[cfg(unix)]
        for code in [12, 23, 24, 55, 105] {
            assert_eq!(
                classify_accept_error(&std::io::Error::from_raw_os_error(code)),
                AcceptAction::RetryBackoff
            );
        }
        assert_eq!(
            classify_accept_error(&std::io::Error::from(std::io::ErrorKind::InvalidInput)),
            AcceptAction::Fatal
        );
        assert_eq!(
            classify_accept_error(&std::io::Error::other("no os code")),
            AcceptAction::Fatal
        );

        let mut accept_buf = Vec::new();
        assert!(
            write_accept_failure(
                &mut accept_buf,
                &std::io::Error::from(std::io::ErrorKind::OutOfMemory)
            )
            .is_ok()
        );
        assert_eq!(
            accept_buf,
            b"private-inference-accept-failed stage=accept errorKind=OutOfMemory\n"
        );

        let mut nodelay_buf = Vec::new();
        assert!(
            write_nodelay_failure(
                &mut nodelay_buf,
                &std::io::Error::from(std::io::ErrorKind::ConnectionReset)
            )
            .is_ok()
        );
        assert_eq!(
            nodelay_buf,
            b"private-inference-accept-failed stage=nodelay errorKind=ConnectionReset\n"
        );
    }

    fn send_pipe_frame(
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

    fn recv_pipe_frame(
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

    fn read_stream_reply(
        reader: &mut (impl std::io::Read + ?Sized),
        expected_stream: u32,
    ) -> std::io::Result<Vec<u8>> {
        let mut reply = Vec::new();
        loop {
            let (stream_id, kind, data) = recv_pipe_frame(reader)?;
            if stream_id != expected_stream {
                return Err(std::io::Error::other("unexpected stream id for reply"));
            }
            if kind == 2 {
                reply.extend_from_slice(&data);
            } else if kind == 3 {
                return Ok(reply);
            }
        }
    }

    fn drive_oversized_broker_pipe_client(
        mut p_to_c_w: std::io::PipeWriter,
        mut c_to_p_r: std::io::PipeReader,
    ) -> std::io::Result<()> {
        use std::io::{Read as _, Write as _};

        p_to_c_w.write_all(b"SB2PIPE1")?;
        p_to_c_w.write_all(KEY.as_bytes())?;
        p_to_c_w.flush()?;

        let mut ack = [0_u8; 8];
        c_to_p_r.read_exact(&mut ack)?;
        if &ack != b"SB2OKAY1" {
            return Err(std::io::Error::other("unexpected handshake ack"));
        }
        if recv_pipe_frame(&mut c_to_p_r)? != (0, 5, Vec::new()) {
            return Err(std::io::Error::other("missing server ready"));
        }

        // Stream 1: oversized Content-Length followed by >64 frames (>1.5 MiB)
        // written synchronously before reading the 400 response.
        let head = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {KEY}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            crate::broker_pipe::BROKER_PIPE_HOST_PORT,
            MAX_MULTIMODAL_BODY_BYTES + 1
        );
        let chunk = vec![b'a'; 16_384];
        send_pipe_frame(&mut p_to_c_w, 1, 1, &[])?;
        send_pipe_frame(&mut p_to_c_w, 1, 2, head.as_bytes())?;
        for _ in 0..96 {
            send_pipe_frame(&mut p_to_c_w, 1, 2, &chunk)?;
        }
        send_pipe_frame(&mut p_to_c_w, 1, 3, &[])?;
        if !read_stream_reply(&mut c_to_p_r, 1)?.starts_with(b"HTTP/1.1 400 ") {
            return Err(std::io::Error::other("expected 400 early rejection"));
        }

        // Stream 2: subsequent /health request succeeds cleanly.
        let health = format!(
            "GET /health HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {KEY}\r\nConnection: close\r\n\r\n",
            crate::broker_pipe::BROKER_PIPE_HOST_PORT
        );
        send_pipe_frame(&mut p_to_c_w, 2, 1, &[])?;
        send_pipe_frame(&mut p_to_c_w, 2, 2, health.as_bytes())?;
        send_pipe_frame(&mut p_to_c_w, 2, 3, &[])?;
        if !read_stream_reply(&mut c_to_p_r, 2)?.starts_with(b"HTTP/1.1 200 ") {
            return Err(std::io::Error::other("expected 200 health response"));
        }
        drop(p_to_c_w);
        Ok(())
    }

    #[test]
    fn serve_connection_over_broker_pipe_closes_read_before_early_rejection() -> TestResult {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        runtime.block_on(async {
            let (p_to_c_r, p_to_c_w) = std::io::pipe()?;
            let (c_to_p_r, c_to_p_w) = std::io::pipe()?;
            let parent =
                std::thread::spawn(move || drive_oversized_broker_pipe_client(p_to_c_w, c_to_p_r));

            let (mut endpoint, _) =
                crate::broker_pipe::ServerEndpoint::from_io(p_to_c_r, c_to_p_w)?;
            endpoint.mark_ready()?;
            let policy = RequestPolicy::new(crate::broker_pipe::BROKER_PIPE_HOST_PORT, KEY)
                .map_err(|e| format!("{e:?}"))?;
            let mut worker = Worker::with_options(
                WarmableEngine {
                    warmable: true,
                    hold_until_cancel: false,
                    warm_calls: Arc::new(AtomicUsize::new(0)),
                    complete_calls: Arc::new(AtomicUsize::new(0)),
                    row_workers: 1,
                },
                42,
                Placement::Cpu,
                &WorkerOptions::default(),
            )
            .map_err(|e| format!("{e:?}"))?;

            let conn1 = tokio::time::timeout(Duration::from_secs(5), endpoint.accept())
                .await??
                .ok_or("missing stream 1")?;
            let err1 = serve_connection(conn1, &policy, &mut worker, None).await;
            assert_eq!(err1, Err(NativeBackendError::Configuration));

            let conn2 = tokio::time::timeout(Duration::from_secs(5), endpoint.accept())
                .await??
                .ok_or("missing stream 2")?;
            serve_connection(conn2, &policy, &mut worker, None)
                .await
                .map_err(|e| format!("{e:?}"))?;

            assert!(endpoint.accept().await?.is_none());
            parent
                .join()
                .map_err(|_| std::io::Error::other("parent thread panicked"))??;
            Ok(())
        })
    }

    #[test]
    fn accept_loop_backs_off_resets_and_survives_nodelay_or_non_loopback() -> TestResult {
        use std::{
            collections::VecDeque,
            net::{IpAddr, Ipv4Addr, SocketAddr},
        };
        type AcceptOutcome = (
            std::io::Result<(tokio::io::DuplexStream, SocketAddr)>,
            Result<(), std::io::ErrorKind>,
        );
        struct FakeAcceptSource {
            outcomes: VecDeque<AcceptOutcome>,
            next_nodelay: Option<Result<(), std::io::ErrorKind>>,
        }
        impl AcceptSource for FakeAcceptSource {
            type Stream = tokio::io::DuplexStream;

            fn accept(
                &mut self,
            ) -> impl Future<Output = std::io::Result<(Self::Stream, SocketAddr)>> {
                let (res, nodelay) = self.outcomes.pop_front().unwrap_or_else(|| {
                    (
                        Err(std::io::Error::from(std::io::ErrorKind::InvalidInput)),
                        Ok(()),
                    )
                });
                self.next_nodelay = Some(nodelay);
                std::future::ready(res)
            }

            fn set_nodelay(&self, _stream: &Self::Stream) -> std::io::Result<()> {
                match self.next_nodelay {
                    Some(Ok(())) | None => Ok(()),
                    Some(Err(kind)) => Err(std::io::Error::from(kind)),
                }
            }
        }

        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()?;
        runtime.block_on(async {
            tokio::time::pause();
            let initial = Duration::from_millis(10);
            let max = Duration::from_millis(100);
            let mut backoff = initial;
            let loopback = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 4000);
            let remote = SocketAddr::new(IpAddr::V4(Ipv4Addr::new(192, 0, 2, 1)), 4001);

            let mut outcomes = VecDeque::new();
            // 6 RetryBackoff errors -> 10 + 20 + 40 + 80 + 100 + 100 = 350ms total elapsed,
            // then WouldBlock + Interrupted (0ms), then non-loopback skipped, then nodelay error
            // skipped, then healthy loopback resets backoff to 10ms, then Fatal returns Io.
            for _ in 0..6 {
                outcomes.push_back((
                    Err(std::io::Error::from(std::io::ErrorKind::OutOfMemory)),
                    Ok(()),
                ));
            }
            outcomes.push_back((
                Err(std::io::Error::from(std::io::ErrorKind::WouldBlock)),
                Ok(()),
            ));
            outcomes.push_back((
                Err(std::io::Error::from(std::io::ErrorKind::Interrupted)),
                Ok(()),
            ));
            let (s_remote, _c_remote) = duplex(64);
            outcomes.push_back((Ok((s_remote, remote)), Ok(())));
            let (s_nodelay, _c_nodelay) = duplex(64);
            outcomes.push_back((
                Ok((s_nodelay, loopback)),
                Err(std::io::ErrorKind::ConnectionReset),
            ));
            let (s_ok, _c_ok) = duplex(64);
            outcomes.push_back((Ok((s_ok, loopback)), Ok(())));

            let mut source = FakeAcceptSource {
                outcomes,
                next_nodelay: None,
            };
            let start = Instant::now();
            let accepted = accept_next_loopback(&mut source, &mut backoff, initial, max).await;
            assert!(accepted.is_ok());
            assert_eq!(backoff, initial);
            let elapsed = start.elapsed();
            assert!(
                (Duration::from_millis(350)..Duration::from_millis(400)).contains(&elapsed),
                "unexpected virtual backoff elapsed: {elapsed:?}"
            );

            let fatal = accept_next_loopback(&mut source, &mut backoff, initial, max).await;
            assert!(matches!(fatal, Err(NativeBackendError::Io)));
            Ok(())
        })
    }

    fn drive_early_rejection_parent(
        mut p_to_c_w: std::io::PipeWriter,
        mut c_to_p_r: std::io::PipeReader,
        valid_body: &[u8],
    ) -> std::io::Result<()> {
        use std::io::{Read as _, Write as _};
        p_to_c_w.write_all(b"SB2PIPE1")?;
        p_to_c_w.write_all(KEY.as_bytes())?;
        p_to_c_w.flush()?;
        let mut ack = [0_u8; 8];
        c_to_p_r.read_exact(&mut ack)?;
        if &ack != b"SB2OKAY1" || recv_pipe_frame(&mut c_to_p_r)? != (0, 5, Vec::new()) {
            return Err(std::io::Error::other("handshake failed"));
        }

        let large = vec![b'z'; 16_384];
        // Stream 1: unauthorized POST /v1/chat/completions with >64 trailing frames -> 401.
        let unauth_head = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            crate::broker_pipe::BROKER_PIPE_HOST_PORT,
            valid_body.len() + 96 * large.len()
        );
        send_pipe_frame(&mut p_to_c_w, 1, 1, &[])?;
        send_pipe_frame(&mut p_to_c_w, 1, 2, unauth_head.as_bytes())?;
        send_pipe_frame(&mut p_to_c_w, 1, 2, valid_body)?;
        for _ in 0..96 {
            send_pipe_frame(&mut p_to_c_w, 1, 2, &large)?;
        }
        send_pipe_frame(&mut p_to_c_w, 1, 3, &[])?;
        if !read_stream_reply(&mut c_to_p_r, 1)?.starts_with(b"HTTP/1.1 401 ") {
            return Err(std::io::Error::other("expected 401 early rejection"));
        }

        // Stream 2: authorized POST /v1/chat/warm while worker busy + trailing frames -> 409.
        let warm_head = format!(
            "POST /v1/chat/warm HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {KEY}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            crate::broker_pipe::BROKER_PIPE_HOST_PORT,
            valid_body.len()
        );
        send_pipe_frame(&mut p_to_c_w, 2, 1, &[])?;
        send_pipe_frame(&mut p_to_c_w, 2, 2, warm_head.as_bytes())?;
        send_pipe_frame(&mut p_to_c_w, 2, 2, valid_body)?;
        for _ in 0..80 {
            send_pipe_frame(&mut p_to_c_w, 2, 2, &large)?;
        }
        send_pipe_frame(&mut p_to_c_w, 2, 3, &[])?;
        if !read_stream_reply(&mut c_to_p_r, 2)?.starts_with(b"HTTP/1.1 409 ") {
            return Err(std::io::Error::other("expected 409 busy rejection"));
        }

        // Stream 3: subsequent /health request succeeds cleanly.
        let health = format!(
            "GET /health HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {KEY}\r\nConnection: close\r\n\r\n",
            crate::broker_pipe::BROKER_PIPE_HOST_PORT
        );
        send_pipe_frame(&mut p_to_c_w, 3, 1, &[])?;
        send_pipe_frame(&mut p_to_c_w, 3, 2, health.as_bytes())?;
        send_pipe_frame(&mut p_to_c_w, 3, 3, &[])?;
        if !read_stream_reply(&mut c_to_p_r, 3)?.starts_with(b"HTTP/1.1 200 ") {
            return Err(std::io::Error::other("expected 200 health response"));
        }
        drop(p_to_c_w);
        Ok(())
    }

    #[test]
    fn serve_connection_over_broker_pipe_closes_read_on_401_and_warm_409() -> TestResult {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()?;
        runtime.block_on(async {
            let (p_to_c_r, p_to_c_w) = std::io::pipe()?;
            let (c_to_p_r, c_to_p_w) = std::io::pipe()?;
            let raw_req = serde_json::to_vec(&json!({
                "messages": [{"role": "user", "content": "Hello"}],
                "max_completion_tokens": 8,
                "stream": false
            }))?;
            let valid_body = crate::AuthorizedHead {
                length: raw_req.len(),
                vision: false,
            }
            .prepare(&raw_req)
            .map_err(|e| format!("{e:?}"))?
            .body;

            let parent = std::thread::spawn(move || {
                drive_early_rejection_parent(p_to_c_w, c_to_p_r, &valid_body)
            });

            let (mut endpoint, _) =
                crate::broker_pipe::ServerEndpoint::from_io(p_to_c_r, c_to_p_w)?;
            endpoint.mark_ready()?;
            let policy = RequestPolicy::new(crate::broker_pipe::BROKER_PIPE_HOST_PORT, KEY)
                .map_err(|e| format!("{e:?}"))?;
            let mut worker = Worker::with_options(
                WarmableEngine {
                    warmable: true,
                    hold_until_cancel: false,
                    warm_calls: Arc::new(AtomicUsize::new(0)),
                    complete_calls: Arc::new(AtomicUsize::new(0)),
                    row_workers: 1,
                },
                42,
                Placement::Cpu,
                &WorkerOptions::default(),
            )
            .map_err(|e| format!("{e:?}"))?;

            let conn1 = tokio::time::timeout(Duration::from_secs(5), endpoint.accept())
                .await??
                .ok_or("missing stream 1")?;
            let err1 = serve_connection(conn1, &policy, &mut worker, None).await;
            assert_eq!(err1, Err(NativeBackendError::Unauthorized));

            worker.set_busy_for_test(true);
            let conn2 = tokio::time::timeout(Duration::from_secs(5), endpoint.accept())
                .await??
                .ok_or("missing stream 2")?;
            let err2 = serve_connection(conn2, &policy, &mut worker, None).await;
            assert_eq!(err2, Err(NativeBackendError::Engine));
            worker.set_busy_for_test(false);

            let conn3 = tokio::time::timeout(Duration::from_secs(5), endpoint.accept())
                .await??
                .ok_or("missing stream 3")?;
            serve_connection(conn3, &policy, &mut worker, None)
                .await
                .map_err(|e| format!("{e:?}"))?;

            assert!(endpoint.accept().await?.is_none());
            parent
                .join()
                .map_err(|_| std::io::Error::other("parent thread panicked"))??;
            Ok(())
        })
    }
}
