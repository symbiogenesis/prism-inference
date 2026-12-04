//! Framed sequential stream multiplexer over parent-owned anonymous pipes.
//!
//! Used by `--broker-pipe` inference children inside an offline `AppContainer`.
//! Performs an initial in-memory bearer-key handshake before model loading,
//! emits a server-ready control frame once model initialization completes, and
//! multiplexes sequential HTTP/1.1 exchanges with isolated stream reset for
//! in-place generation cancellation.
#![forbid(unsafe_code)]
#![expect(
    clippy::redundant_pub_crate,
    reason = "Explicit crate visibility documents internal module boundary."
)]

use std::{
    collections::VecDeque,
    io::{self, Read, Write},
    pin::Pin,
    sync::{
        Arc, Condvar, Mutex, MutexGuard, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
    task::{Context, Poll, Waker},
    time::{Duration, Instant},
};
use tokio::{
    io::{AsyncRead, AsyncWrite, ReadBuf},
    sync::mpsc,
};
use zeroize::Zeroize as _;

/// Fixed host-header authority port used when serving requests over broker pipes.
pub(crate) const BROKER_PIPE_HOST_PORT: u16 = 1024;

const HANDSHAKE_REQUEST_MAGIC: &[u8; 8] = b"SB2PIPE1";
const HANDSHAKE_RESPONSE_MAGIC: &[u8; 8] = b"SB2OKAY1";
const KEY_HEX_BYTES: usize = 64;
const HANDSHAKE_BYTES: usize = 8 + KEY_HEX_BYTES;
const FRAME_HEADER_BYTES: usize = 9;
const MAX_FRAME_PAYLOAD: usize = 16_384;
const FREE_LIST_CAPACITY: usize = 32;
const CHANNEL_CAPACITY: usize = 64;
const MAX_TRACKED_RESETS: usize = 16;

const KIND_OPEN: u8 = 1;
const KIND_DATA: u8 = 2;
const KIND_EOF: u8 = 3;
const KIND_RESET: u8 = 4;
const KIND_SERVER_READY: u8 = 5;
const KIND_VERIFIED_SECTION: u8 = 6;
const VERIFIED_SECTION_PAYLOAD_BYTES: usize = 52;
const MAX_VERIFIED_SECTIONS: usize = 8;

#[cfg(windows)]
static STDIO_CLAIMED: AtomicBool = AtomicBool::new(false);

struct BufferPool(Mutex<Vec<Vec<u8>>>);

impl BufferPool {
    fn new() -> Arc<Self> {
        Arc::new(Self(Mutex::new(Vec::with_capacity(FREE_LIST_CAPACITY))))
    }

    fn take_zeroed(&self, len: usize) -> Vec<u8> {
        let mut buf = {
            let mut list = lock_unpoisoned(&self.0);
            list.pop()
                .unwrap_or_else(|| Vec::with_capacity(MAX_FRAME_PAYLOAD))
        };
        buf.resize(len, 0);
        buf
    }

    fn take_from_slice(&self, bytes: &[u8]) -> Vec<u8> {
        let mut buf = {
            let mut list = lock_unpoisoned(&self.0);
            list.pop()
                .unwrap_or_else(|| Vec::with_capacity(MAX_FRAME_PAYLOAD))
        };
        buf.clear();
        buf.extend_from_slice(bytes);
        buf
    }

    fn recycle(&self, mut buf: Vec<u8>) {
        if !buf.is_empty() {
            buf.as_mut_slice().zeroize();
            buf.clear();
        }
        if !(MAX_FRAME_PAYLOAD..=MAX_FRAME_PAYLOAD * 2).contains(&buf.capacity()) {
            return;
        }
        let mut list = lock_unpoisoned(&self.0);
        if list.len() < FREE_LIST_CAPACITY {
            list.push(buf);
        }
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        lock_unpoisoned(&self.0).len()
    }
}

fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    match mutex.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

fn wait_unpoisoned<'a, T>(condvar: &Condvar, guard: MutexGuard<'a, T>) -> MutexGuard<'a, T> {
    match condvar.wait(guard) {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

struct ScrubSlice<'a>(&'a mut [u8]);

impl Drop for ScrubSlice<'_> {
    fn drop(&mut self) {
        self.0.zeroize();
    }
}

/// Heap-owned 64-byte lowercase hexadecimal credential scrubbed on drop.
pub(crate) struct ScrubbedKey(Box<[u8; KEY_HEX_BYTES]>);

impl ScrubbedKey {
    /// Borrows the validated lowercase ASCII hex key text.
    #[must_use]
    pub(crate) fn as_str(&self) -> &str {
        // Every byte was validated as ASCII hex during handshake intake.
        std::str::from_utf8(&*self.0).unwrap_or_default()
    }
}

impl Drop for ScrubbedKey {
    fn drop(&mut self) {
        self.0.as_mut_slice().zeroize();
    }
}

struct OutgoingFrame {
    stream_id: u32,
    kind: u8,
    payload: Vec<u8>,
}

struct OutgoingQueueState {
    queue: VecDeque<OutgoingFrame>,
    queued_data_frames: usize,
    enqueued_sequence: u64,
    flushed_sequence: u64,
    closed: bool,
    failed: bool,
    reset_streams: VecDeque<u32>,
    dropped_reset_data: VecDeque<u32>,
    write_waker: Option<Waker>,
    flush_waker: Option<Waker>,
}

impl OutgoingQueueState {
    const fn new() -> Self {
        Self {
            queue: VecDeque::new(),
            queued_data_frames: 0,
            enqueued_sequence: 0,
            flushed_sequence: 0,
            closed: false,
            failed: false,
            reset_streams: VecDeque::new(),
            dropped_reset_data: VecDeque::new(),
            write_waker: None,
            flush_waker: None,
        }
    }

    fn is_reset(&self, stream_id: u32) -> bool {
        self.reset_streams.contains(&stream_id)
    }

    fn has_dropped_data(&self, stream_id: u32) -> bool {
        self.dropped_reset_data.contains(&stream_id)
    }

    fn record_dropped_data(&mut self, stream_id: u32) {
        if !self.has_dropped_data(stream_id) {
            if self.dropped_reset_data.len() >= MAX_TRACKED_RESETS {
                let _ = self.dropped_reset_data.pop_front();
            }
            self.dropped_reset_data.push_back(stream_id);
        }
    }

    fn record_reset(&mut self, stream_id: u32, pool: &BufferPool) {
        if !self.is_reset(stream_id) {
            if self.reset_streams.len() >= MAX_TRACKED_RESETS {
                let _ = self.reset_streams.pop_front();
            }
            self.reset_streams.push_back(stream_id);
        }
        let mut retained = VecDeque::with_capacity(self.queue.len());
        let mut removed_data = 0_usize;
        for frame in self.queue.drain(..) {
            if frame.stream_id == stream_id && matches!(frame.kind, KIND_DATA | KIND_EOF) {
                if frame.kind == KIND_DATA {
                    removed_data = removed_data.saturating_add(1);
                }
                pool.recycle(frame.payload);
            } else {
                retained.push_back(frame);
            }
        }
        self.queue = retained;
        self.queued_data_frames = self.queued_data_frames.saturating_sub(removed_data);
        if removed_data > 0 {
            self.record_dropped_data(stream_id);
        }
    }

    fn wake_io(&mut self) {
        if let Some(waker) = self.write_waker.take() {
            waker.wake();
        }
        if let Some(waker) = self.flush_waker.take() {
            waker.wake();
        }
    }
}

struct OutgoingQueue {
    state: Mutex<OutgoingQueueState>,
    writer_ready: Condvar,
}

impl OutgoingQueue {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(OutgoingQueueState::new()),
            writer_ready: Condvar::new(),
        })
    }
}

struct OutgoingQueueCloser(Arc<OutgoingQueue>);

impl Drop for OutgoingQueueCloser {
    fn drop(&mut self) {
        let mut state = lock_unpoisoned(&self.0.state);
        state.closed = true;
        state.wake_io();
        drop(state);
        self.0.writer_ready.notify_one();
    }
}

/// Broker-attested inherited section descriptor received before server readiness.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[expect(
    unreachable_pub,
    reason = "broker_pipe is crate-private until attested section intake is exposed externally."
)]
pub struct VerifiedSectionDescriptor {
    /// Unique section slot or artifact kind identifier.
    pub slot: u32,
    /// Inherited raw handle value supplied by the parent broker.
    pub handle: u64,
    /// Byte length of the verified section payload.
    pub byte_len: u64,
    /// Expected SHA-256 digest of the verified section bytes.
    pub sha256: [u8; 32],
}

struct SectionState {
    sections: Vec<VerifiedSectionDescriptor>,
    // Keep the identities after sealing or transferring their ownership.
    accepted_handles: [u64; MAX_VERIFIED_SECTIONS],
    sealed: bool,
    ready: bool,
    reader_closed: bool,
}

struct SectionShared {
    state: Mutex<SectionState>,
    updated: Condvar,
}

impl SectionShared {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(SectionState {
                sections: Vec::new(),
                accepted_handles: [0; MAX_VERIFIED_SECTIONS],
                sealed: false,
                ready: false,
                reader_closed: false,
            }),
            updated: Condvar::new(),
        })
    }
}

/// Child-side acceptor for sequential broker-pipe streams.
pub(crate) struct ServerEndpoint {
    accept_receiver: mpsc::Receiver<PipeConnection>,
    outgoing: Arc<OutgoingQueue>,
    sections: Arc<SectionShared>,
    verified_sections: OnceLock<Vec<VerifiedSectionDescriptor>>,
    sections_taken: AtomicBool,
    #[cfg(test)]
    pool: Arc<BufferPool>,
    _closer: Arc<OutgoingQueueCloser>,
}

fn close_unconsumed_section(handle: u64) {
    if let Ok(raw_handle) = usize::try_from(handle) {
        bonsai_prism_runtime::model::swift::close_inherited_section_handle(raw_handle);
    }
}

impl Drop for ServerEndpoint {
    fn drop(&mut self) {
        let mut unconsumed = {
            let mut section_state = lock_unpoisoned(&self.sections.state);
            section_state.sealed = true;
            std::mem::take(&mut section_state.sections)
        };
        if !self.sections_taken.swap(true, Ordering::AcqRel)
            && let Some(sealed) = self.verified_sections.get()
        {
            unconsumed.extend_from_slice(sealed);
        }
        for descriptor in unconsumed {
            close_unconsumed_section(descriptor.handle);
        }
    }
}

impl ServerEndpoint {
    /// Claims process `stdin`/`stdout` once and completes the broker-pipe handshake.
    ///
    /// # Errors
    /// Rejects duplicate claiming, truncated/invalid handshake magic or key, or
    /// I/O failures before model loading begins.
    #[cfg(windows)]
    pub(crate) fn accept_stdio() -> io::Result<(Self, ScrubbedKey)> {
        if STDIO_CLAIMED.swap(true, Ordering::AcqRel) {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                "broker-pipe stdio already claimed",
            ));
        }
        Self::from_io(io::stdin(), io::stdout())
    }

    /// Completes the broker-pipe handshake and spawns framed I/O threads over the supplied streams.
    ///
    /// # Errors
    /// Rejects malformed handshakes, invalid 64-byte lowercase hex credentials,
    /// thread creation failures, or underlying I/O errors.
    pub(crate) fn from_io<R, W>(mut reader: R, mut writer: W) -> io::Result<(Self, ScrubbedKey)>
    where
        R: Read + Send + 'static,
        W: Write + Send + 'static,
    {
        let mut raw = Box::new([0_u8; HANDSHAKE_BYTES]);
        let key = {
            let guard = ScrubSlice(raw.as_mut_slice());
            reader.read_exact(guard.0)?;
            if &guard.0[..8] != HANDSHAKE_REQUEST_MAGIC {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid broker-pipe handshake magic",
                ));
            }
            let raw_key = &guard.0[8..];
            if !crate::configuration::valid_key(raw_key) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid broker-pipe bearer credential",
                ));
            }
            let mut key = Box::new([0_u8; KEY_HEX_BYTES]);
            key.copy_from_slice(raw_key);
            ScrubbedKey(key)
        };
        writer.write_all(HANDSHAKE_RESPONSE_MAGIC)?;
        writer.flush()?;

        let outgoing = OutgoingQueue::new();
        let sections = SectionShared::new();
        let pool = BufferPool::new();
        let closer = Arc::new(OutgoingQueueCloser(Arc::clone(&outgoing)));
        let (accept_sender, accept_receiver) = mpsc::channel(1);

        let reader_outgoing = Arc::clone(&outgoing);
        let reader_sections = Arc::clone(&sections);
        let reader_pool = Arc::clone(&pool);
        let reader_closer = Arc::clone(&closer);
        std::thread::Builder::new()
            .name("broker-pipe-rx".to_owned())
            .spawn(move || {
                run_reader(
                    reader,
                    &accept_sender,
                    &reader_outgoing,
                    &reader_sections,
                    &reader_pool,
                    &reader_closer,
                );
            })
            .map_err(|_| io::Error::other("failed to start broker-pipe reader thread"))?;

        let writer_outgoing = Arc::clone(&outgoing);
        let writer_pool = Arc::clone(&pool);
        std::thread::Builder::new()
            .name("broker-pipe-tx".to_owned())
            .spawn(move || run_writer(writer, &writer_outgoing, &writer_pool))
            .map_err(|_| io::Error::other("failed to start broker-pipe writer thread"))?;

        Ok((
            Self {
                accept_receiver,
                outgoing,
                sections,
                verified_sections: OnceLock::new(),
                sections_taken: AtomicBool::new(false),
                #[cfg(test)]
                pool,
                _closer: closer,
            },
            key,
        ))
    }

    /// Returns broker-attested section descriptors sealed before readiness.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn verified_sections(&self) -> &[VerifiedSectionDescriptor] {
        if self.sections_taken.load(Ordering::Acquire) {
            return &[];
        }
        self.verified_sections.get().map_or(&[], Vec::as_slice)
    }

    /// Transfers ownership of sealed attested section descriptors out of this endpoint.
    ///
    /// Once taken, subsequent calls and [`Drop`] observe an empty set so the caller
    /// owns closing or mapping every returned inherited handle without double-close.
    #[must_use]
    pub(crate) fn take_verified_sections(&self) -> Vec<VerifiedSectionDescriptor> {
        if self.sections_taken.swap(true, Ordering::AcqRel) {
            return Vec::new();
        }
        self.verified_sections.get().cloned().unwrap_or_default()
    }

    /// Waits up to `timeout` for exactly `expected` attested section frames and
    /// seals the list against later frames.
    ///
    /// # Errors
    /// Returns `TimedOut` if fewer than `expected` frames arrive in time, or
    /// `InvalidData` / `AlreadyExists` if more than `expected` arrived or the
    /// section list was already sealed or marked ready.
    pub(crate) fn wait_for_verified_sections(
        &self,
        expected: usize,
        timeout: Duration,
    ) -> io::Result<()> {
        let deadline = Instant::now() + timeout;
        let snapshot = {
            let mut guard = lock_unpoisoned(&self.sections.state);
            if guard.sealed || guard.ready {
                return Err(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    "verified sections already sealed",
                ));
            }
            while guard.sections.len() < expected {
                if guard.reader_closed {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "broker pipe closed before verified section intake completed",
                    ));
                }
                let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                    return Err(io::Error::new(
                        io::ErrorKind::TimedOut,
                        "timed out waiting for verified section intake",
                    ));
                };
                guard = match self.sections.updated.wait_timeout(guard, remaining) {
                    Ok((guard, _)) => guard,
                    Err(poisoned) => poisoned.into_inner().0,
                };
            }
            if guard.sections.len() != expected {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "unexpected verified section frame count",
                ));
            }
            guard.sealed = true;
            std::mem::take(&mut guard.sections)
        };
        let _ = self.verified_sections.set(snapshot);
        Ok(())
    }

    /// Emits `KIND_SERVER_READY` once model loading and worker startup finish.
    ///
    /// # Errors
    /// Returns `BrokenPipe` if the broker pipe has already failed or closed, or
    /// `AlreadyExists` if readiness was already emitted.
    pub(crate) fn mark_ready(&self) -> io::Result<()> {
        {
            let state = lock_unpoisoned(&self.outgoing.state);
            if state.closed || state.failed {
                return Err(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "broker pipe closed before readiness",
                ));
            }
        }
        let snapshot = {
            let mut section_state = lock_unpoisoned(&self.sections.state);
            if section_state.ready {
                return Err(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    "broker pipe already marked ready",
                ));
            }
            section_state.ready = true;
            (!section_state.sealed).then(|| {
                section_state.sealed = true;
                std::mem::take(&mut section_state.sections)
            })
        };
        if let Some(snapshot) = snapshot {
            let _ = self.verified_sections.set(snapshot);
        }
        let mut state = lock_unpoisoned(&self.outgoing.state);
        if state.closed || state.failed {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "broker pipe closed before readiness",
            ));
        }
        state.enqueued_sequence = state.enqueued_sequence.saturating_add(1);
        state.queue.push_back(OutgoingFrame {
            stream_id: 0,
            kind: KIND_SERVER_READY,
            payload: Vec::new(),
        });
        drop(state);
        self.outgoing.writer_ready.notify_one();
        Ok(())
    }

    /// Waits for the next logical broker stream, returning `None` on clean parent EOF.
    ///
    /// # Errors
    /// Returns `InvalidData` / `BrokenPipe` if the parent protocol stream failed.
    pub(crate) async fn accept(&mut self) -> io::Result<Option<PipeConnection>> {
        if let Some(connection) = self.accept_receiver.recv().await {
            return Ok(Some(connection));
        }
        let failed = lock_unpoisoned(&self.outgoing.state).failed;
        if failed {
            Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "broker pipe protocol terminated with an error",
            ))
        } else {
            Ok(None)
        }
    }
}

/// One sequential logical stream transported over the child's anonymous pipes.
pub(crate) struct PipeConnection {
    stream_id: u32,
    incoming_payloads: mpsc::Receiver<io::Result<Vec<u8>>>,
    buffered: Vec<u8>,
    offset: usize,
    outgoing: Arc<OutgoingQueue>,
    pool: Arc<BufferPool>,
    closer: Arc<OutgoingQueueCloser>,
    eof_enqueued: bool,
    pending_data_sequence: u64,
    pending_eof_sequence: u64,
}

impl PipeConnection {
    /// Closes the inbound read channel and recycles any buffered or queued frames.
    pub(crate) fn close_read(&mut self) {
        let leftover = std::mem::take(&mut self.buffered);
        self.pool.recycle(leftover);
        self.offset = 0;
        self.incoming_payloads.close();
        while let Ok(item) = self.incoming_payloads.try_recv() {
            if let Ok(chunk) = item {
                self.pool.recycle(chunk);
            }
        }
    }
}

impl Drop for PipeConnection {
    fn drop(&mut self) {
        self.close_read();
        if !self.eof_enqueued {
            let mut state = lock_unpoisoned(&self.outgoing.state);
            if !state.closed && !state.failed && !state.is_reset(self.stream_id) {
                state.record_reset(self.stream_id, &self.pool);
                state.enqueued_sequence = state.enqueued_sequence.saturating_add(1);
                state.queue.push_back(OutgoingFrame {
                    stream_id: self.stream_id,
                    kind: KIND_RESET,
                    payload: Vec::new(),
                });
                drop(state);
                self.outgoing.writer_ready.notify_one();
            }
        }
        let _ = &self.closer;
    }
}

impl AsyncRead for PipeConnection {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        if buf.remaining() == 0 {
            return Poll::Ready(Ok(()));
        }
        while self.offset >= self.buffered.len() {
            if self.buffered.capacity() >= MAX_FRAME_PAYLOAD {
                let finished = std::mem::take(&mut self.buffered);
                self.pool.recycle(finished);
            } else {
                self.buffered.clear();
            }
            self.offset = 0;
            match self.incoming_payloads.poll_recv(cx) {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(None) => return Poll::Ready(Ok(())),
                Poll::Ready(Some(Err(error))) => return Poll::Ready(Err(error)),
                Poll::Ready(Some(Ok(chunk))) => {
                    if chunk.is_empty() {
                        self.pool.recycle(chunk);
                    } else {
                        self.buffered = chunk;
                    }
                }
            }
        }
        let available = &self.buffered[self.offset..];
        let count = available.len().min(buf.remaining());
        buf.put_slice(&available[..count]);
        self.offset += count;
        if self.offset >= self.buffered.len() {
            let finished = std::mem::take(&mut self.buffered);
            self.pool.recycle(finished);
            self.offset = 0;
        }
        Poll::Ready(Ok(()))
    }
}

impl AsyncWrite for PipeConnection {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        if buf.is_empty() {
            return Poll::Ready(Ok(0));
        }
        if self.eof_enqueued {
            return Poll::Ready(Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "write after broker-pipe shutdown",
            )));
        }
        let (count, sequence) = {
            let mut state = lock_unpoisoned(&self.outgoing.state);
            if state.closed || state.failed || state.is_reset(self.stream_id) {
                return Poll::Ready(Err(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "broker-pipe stream closed",
                )));
            }
            if state.queued_data_frames >= CHANNEL_CAPACITY {
                state.write_waker = Some(cx.waker().clone());
                return Poll::Pending;
            }
            let count = buf.len().min(MAX_FRAME_PAYLOAD);
            let payload = self.pool.take_from_slice(&buf[..count]);
            state.enqueued_sequence = state.enqueued_sequence.saturating_add(1);
            let sequence = state.enqueued_sequence;
            state.queued_data_frames = state.queued_data_frames.saturating_add(1);
            state.queue.push_back(OutgoingFrame {
                stream_id: self.stream_id,
                kind: KIND_DATA,
                payload,
            });
            drop(state);
            self.outgoing.writer_ready.notify_one();
            (count, sequence)
        };
        self.pending_data_sequence = sequence;
        Poll::Ready(Ok(count))
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        let mut state = lock_unpoisoned(&self.outgoing.state);
        if state.failed || state.has_dropped_data(self.stream_id) {
            return Poll::Ready(Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "broker-pipe flush failed",
            )));
        }
        let target_sequence = if state.is_reset(self.stream_id) {
            self.pending_data_sequence
        } else {
            self.pending_data_sequence.max(self.pending_eof_sequence)
        };
        if state.flushed_sequence >= target_sequence {
            return Poll::Ready(Ok(()));
        }
        if state.closed {
            return Poll::Ready(Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "broker-pipe closed before flush",
            )));
        }
        state.flush_waker = Some(cx.waker().clone());
        Poll::Pending
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        if !self.eof_enqueued {
            let mut state = lock_unpoisoned(&self.outgoing.state);
            if state.failed || state.closed || state.has_dropped_data(self.stream_id) {
                drop(state);
                self.eof_enqueued = true;
                return Poll::Ready(Err(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "broker-pipe shutdown failed",
                )));
            }
            if state.is_reset(self.stream_id) {
                drop(state);
                self.eof_enqueued = true;
                return self.poll_flush(cx);
            }
            state.enqueued_sequence = state.enqueued_sequence.saturating_add(1);
            let sequence = state.enqueued_sequence;
            state.queue.push_back(OutgoingFrame {
                stream_id: self.stream_id,
                kind: KIND_EOF,
                payload: Vec::new(),
            });
            drop(state);
            self.pending_eof_sequence = sequence;
            self.eof_enqueued = true;
            self.outgoing.writer_ready.notify_one();
        }
        self.poll_flush(cx)
    }
}

fn encode_header(stream_id: u32, kind: u8, payload_len: u32) -> [u8; FRAME_HEADER_BYTES] {
    let mut header = [0_u8; FRAME_HEADER_BYTES];
    header[..4].copy_from_slice(&stream_id.to_be_bytes());
    header[4] = kind;
    header[5..9].copy_from_slice(&payload_len.to_be_bytes());
    header
}

fn decode_header(header: [u8; FRAME_HEADER_BYTES]) -> (u32, u8, usize) {
    let stream_id = u32::from_be_bytes([header[0], header[1], header[2], header[3]]);
    let kind = header[4];
    let len = u32::from_be_bytes([header[5], header[6], header[7], header[8]]);
    let len_usize = usize::try_from(len).unwrap_or(usize::MAX);
    (stream_id, kind, len_usize)
}

enum HeaderRead {
    Frame([u8; FRAME_HEADER_BYTES]),
    CleanEof,
}

fn read_header<R: Read + ?Sized>(reader: &mut R) -> io::Result<HeaderRead> {
    let mut header = [0_u8; FRAME_HEADER_BYTES];
    let mut read = 0_usize;
    while read < FRAME_HEADER_BYTES {
        match reader.read(&mut header[read..]) {
            Ok(0) if read == 0 => return Ok(HeaderRead::CleanEof),
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "truncated broker-pipe frame header",
                ));
            }
            Ok(count) => read += count,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
    Ok(HeaderRead::Frame(header))
}

type ActiveStreamTx = Option<(u32, mpsc::Sender<io::Result<Vec<u8>>>)>;

fn fail_reader_protocol(
    active: &mut ActiveStreamTx,
    outgoing: &Arc<OutgoingQueue>,
    pool: &BufferPool,
    error: &io::Error,
) {
    if let Some((_, sender)) = active.take() {
        let _ = sender.blocking_send(Err(io::Error::new(error.kind(), "broker-pipe failed")));
    }
    let mut state = lock_unpoisoned(&outgoing.state);
    state.failed = true;
    for frame in state.queue.drain(..) {
        pool.recycle(frame.payload);
    }
    state.queued_data_frames = 0;
    state.wake_io();
    drop(state);
    outgoing.writer_ready.notify_one();
}

fn decode_verified_section(
    payload: &[u8; VERIFIED_SECTION_PAYLOAD_BYTES],
) -> io::Result<VerifiedSectionDescriptor> {
    let slot = u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]);
    let handle = u64::from_le_bytes([
        payload[4],
        payload[5],
        payload[6],
        payload[7],
        payload[8],
        payload[9],
        payload[10],
        payload[11],
    ]);
    let byte_len = u64::from_le_bytes([
        payload[12],
        payload[13],
        payload[14],
        payload[15],
        payload[16],
        payload[17],
        payload[18],
        payload[19],
    ]);
    if handle == 0 || handle == u64::MAX || handle == u64::from(u32::MAX) || byte_len == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid verified section handle or byte length",
        ));
    }
    let mut sha256 = [0_u8; 32];
    sha256.copy_from_slice(&payload[20..52]);
    Ok(VerifiedSectionDescriptor {
        slot,
        handle,
        byte_len,
        sha256,
    })
}

fn handle_verified_section_frame<R: Read>(
    reader: &mut R,
    sections: &Arc<SectionShared>,
    stream_id: u32,
    len: usize,
    last_stream_id: u32,
) -> io::Result<()> {
    if stream_id != 0 || len != VERIFIED_SECTION_PAYLOAD_BYTES || last_stream_id != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid verified section control frame",
        ));
    }
    let mut payload = [0_u8; VERIFIED_SECTION_PAYLOAD_BYTES];
    reader.read_exact(&mut payload)?;
    let descriptor = decode_verified_section(&payload)?;
    let mut section_state = lock_unpoisoned(&sections.state);
    if section_state.accepted_handles.contains(&descriptor.handle) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "verified section handle already transferred",
        ));
    }
    if section_state.ready
        || section_state.sealed
        || section_state.sections.len() >= MAX_VERIFIED_SECTIONS
        || section_state
            .sections
            .iter()
            .any(|existing| existing.slot == descriptor.slot)
    {
        drop(section_state);
        close_unconsumed_section(descriptor.handle);
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "rejected verified section descriptor",
        ));
    }
    let index = section_state.sections.len();
    section_state.accepted_handles[index] = descriptor.handle;
    section_state.sections.push(descriptor);
    drop(section_state);
    sections.updated.notify_all();
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "Passes reader state, pool, and framing header explicitly without allocating a context struct."
)]
fn dispatch_reader_frame<R: Read>(
    reader: &mut R,
    accept_sender: &mpsc::Sender<PipeConnection>,
    outgoing: &Arc<OutgoingQueue>,
    sections: &Arc<SectionShared>,
    pool: &Arc<BufferPool>,
    closer: &Arc<OutgoingQueueCloser>,
    last_stream_id: &mut u32,
    active: &mut ActiveStreamTx,
    header: [u8; FRAME_HEADER_BYTES],
) -> io::Result<bool> {
    let (stream_id, kind, len) = decode_header(header);
    match kind {
        KIND_OPEN => {
            if len != 0 || stream_id <= *last_stream_id {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid stream open",
                ));
            }
            *last_stream_id = stream_id;
            drop(active.take());
            let (payload_sender, payload_receiver) = mpsc::channel(CHANNEL_CAPACITY);
            let connection = PipeConnection {
                stream_id,
                incoming_payloads: payload_receiver,
                buffered: Vec::new(),
                offset: 0,
                outgoing: Arc::clone(outgoing),
                pool: Arc::clone(pool),
                closer: Arc::clone(closer),
                eof_enqueued: false,
                pending_data_sequence: 0,
                pending_eof_sequence: 0,
            };
            if accept_sender.blocking_send(connection).is_err() {
                return Ok(false);
            }
            *active = Some((stream_id, payload_sender));
        }
        KIND_DATA => {
            if stream_id == 0 || !(1..=MAX_FRAME_PAYLOAD).contains(&len) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid data frame",
                ));
            }
            let mut payload = pool.take_zeroed(len);
            if let Err(error) = reader.read_exact(&mut payload) {
                pool.recycle(payload);
                return Err(error);
            }
            if let Some((active_id, sender)) = active
                && *active_id == stream_id
            {
                if let Err(mpsc::error::SendError(item)) = sender.blocking_send(Ok(payload)) {
                    if let Ok(returned) = item {
                        pool.recycle(returned);
                    }
                    *active = None;
                }
            } else {
                pool.recycle(payload);
            }
        }
        KIND_EOF => {
            if stream_id == 0 || len != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid eof frame",
                ));
            }
            if active
                .as_ref()
                .is_some_and(|(active_id, _)| *active_id == stream_id)
            {
                *active = None;
            }
        }
        KIND_RESET => {
            if stream_id == 0 || len != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid reset frame",
                ));
            }
            let mut state = lock_unpoisoned(&outgoing.state);
            state.record_reset(stream_id, pool);
            state.wake_io();
            drop(state);
            if active
                .as_ref()
                .is_some_and(|(active_id, _)| *active_id == stream_id)
            {
                *active = None;
            }
        }
        KIND_VERIFIED_SECTION => {
            handle_verified_section_frame(reader, sections, stream_id, len, *last_stream_id)?;
        }
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unknown frame kind",
            ));
        }
    }
    Ok(true)
}

fn run_reader<R: Read>(
    mut reader: R,
    accept_sender: &mpsc::Sender<PipeConnection>,
    outgoing: &Arc<OutgoingQueue>,
    sections: &Arc<SectionShared>,
    pool: &Arc<BufferPool>,
    closer: &Arc<OutgoingQueueCloser>,
) {
    let mut last_stream_id = 0_u32;
    let mut active: ActiveStreamTx = None;
    loop {
        let header = match read_header(&mut reader) {
            Ok(HeaderRead::CleanEof) => break,
            Ok(HeaderRead::Frame(header)) => header,
            Err(error) => {
                fail_reader_protocol(&mut active, outgoing, pool, &error);
                break;
            }
        };
        match dispatch_reader_frame(
            &mut reader,
            accept_sender,
            outgoing,
            sections,
            pool,
            closer,
            &mut last_stream_id,
            &mut active,
            header,
        ) {
            Ok(true) => {}
            Ok(false) => break,
            Err(error) => {
                fail_reader_protocol(&mut active, outgoing, pool, &error);
                break;
            }
        }
    }
    let mut section_state = lock_unpoisoned(&sections.state);
    section_state.reader_closed = true;
    drop(section_state);
    sections.updated.notify_all();
}

fn run_writer<W: Write>(mut writer: W, outgoing: &Arc<OutgoingQueue>, pool: &BufferPool) {
    let mut batch = Vec::new();
    loop {
        let batch_sequence = {
            let mut state = lock_unpoisoned(&outgoing.state);
            while state.queue.is_empty() && !state.closed && !state.failed {
                state = wait_unpoisoned(&outgoing.writer_ready, state);
            }
            if state.failed || (state.queue.is_empty() && state.closed) {
                break;
            }
            batch.clear();
            let mut flushed_data = 0_usize;
            while let Some(frame) = state.queue.pop_front() {
                if frame.kind == KIND_DATA {
                    flushed_data = flushed_data.saturating_add(1);
                }
                if matches!(frame.kind, KIND_DATA | KIND_EOF) && state.is_reset(frame.stream_id) {
                    if frame.kind == KIND_DATA {
                        state.record_dropped_data(frame.stream_id);
                    }
                    pool.recycle(frame.payload);
                    continue;
                }
                batch.push(frame);
            }
            state.queued_data_frames = state.queued_data_frames.saturating_sub(flushed_data);
            let waker = if state.queued_data_frames < CHANNEL_CAPACITY {
                state.write_waker.take()
            } else {
                None
            };
            let sequence = state.enqueued_sequence;
            drop(state);
            if let Some(waker) = waker {
                waker.wake();
            }
            sequence
        };

        let mut io_result = Ok(());
        for frame in &mut batch {
            let payload = std::mem::take(&mut frame.payload);
            if io_result.is_ok() {
                let write_result = match u32::try_from(payload.len()) {
                    Ok(payload_len) => {
                        let header = encode_header(frame.stream_id, frame.kind, payload_len);
                        writer
                            .write_all(&header)
                            .and_then(|()| writer.write_all(&payload))
                    }
                    Err(_) => Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "broker-pipe frame exceeds u32 bound",
                    )),
                };
                if let Err(error) = write_result {
                    io_result = Err(error);
                }
            }
            pool.recycle(payload);
        }
        batch.clear();
        if io_result.is_ok() {
            io_result = writer.flush();
        }

        let mut state = lock_unpoisoned(&outgoing.state);
        if io_result.is_err() {
            state.failed = true;
            for frame in state.queue.drain(..) {
                pool.recycle(frame.payload);
            }
            state.queued_data_frames = 0;
            state.wake_io();
            break;
        }
        state.flushed_sequence = state.flushed_sequence.max(batch_sequence);
        if let Some(waker) = state.flush_waker.take() {
            waker.wake();
        }
    }
}

// Framing tests may transfer a pipe handle. Mapping and access checks are
// covered separately by the inherited-section tests in bonsai-native-hash.
#[cfg(test)]
pub(super) fn write_test_section(
    writer: &mut (impl Write + ?Sized),
    slot: u32,
    byte_len: u64,
    sha256: [u8; 32],
) -> io::Result<u64> {
    #[cfg(windows)]
    let handle = {
        use std::os::windows::io::IntoRawHandle;
        let (reader, _writer) = io::pipe()?;
        u64::try_from(reader.into_raw_handle().addr()).map_err(io::Error::other)?
    };
    #[cfg(not(windows))]
    let handle = {
        use std::sync::atomic::AtomicU64;
        static NEXT_HANDLE: AtomicU64 = AtomicU64::new(1);
        NEXT_HANDLE.fetch_add(1, Ordering::Relaxed)
    };
    let mut frame = [0; FRAME_HEADER_BYTES + VERIFIED_SECTION_PAYLOAD_BYTES];
    frame[..FRAME_HEADER_BYTES].copy_from_slice(&encode_header(
        0,
        KIND_VERIFIED_SECTION,
        u32::try_from(VERIFIED_SECTION_PAYLOAD_BYTES).map_err(io::Error::other)?,
    ));
    frame[FRAME_HEADER_BYTES..]
        .copy_from_slice(&encode_section_payload(slot, handle, byte_len, sha256));
    let result = writer.write_all(&frame);
    if result.is_err() {
        close_unconsumed_section(handle);
    }
    result.map(|()| handle)
}

#[cfg(test)]
fn encode_section_payload(slot: u32, handle: u64, byte_len: u64, sha256: [u8; 32]) -> [u8; 52] {
    let mut out = [0_u8; 52];
    out[..4].copy_from_slice(&slot.to_le_bytes());
    out[4..12].copy_from_slice(&handle.to_le_bytes());
    out[12..20].copy_from_slice(&byte_len.to_le_bytes());
    out[20..52].copy_from_slice(&sha256);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque as SyncQueue;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    const VALID_KEY: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

    struct PipeQueue {
        bytes: SyncQueue<u8>,
        closed: bool,
    }

    struct MemoryStream {
        shared: Arc<(Mutex<PipeQueue>, Condvar)>,
    }

    fn memory_channel() -> (MemoryStream, MemoryStream) {
        let shared = Arc::new((
            Mutex::new(PipeQueue {
                bytes: SyncQueue::new(),
                closed: false,
            }),
            Condvar::new(),
        ));
        (
            MemoryStream {
                shared: Arc::clone(&shared),
            },
            MemoryStream { shared },
        )
    }

    impl Drop for MemoryStream {
        fn drop(&mut self) {
            let mut guard = lock_unpoisoned(&self.shared.0);
            guard.closed = true;
            drop(guard);
            self.shared.1.notify_all();
        }
    }

    impl Read for MemoryStream {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            let mut guard = lock_unpoisoned(&self.shared.0);
            while guard.bytes.is_empty() && !guard.closed {
                guard = wait_unpoisoned(&self.shared.1, guard);
            }
            let count = guard.bytes.len().min(buf.len());
            for slot in &mut buf[..count] {
                *slot = guard.bytes.pop_front().unwrap_or(0);
            }
            drop(guard);
            Ok(count)
        }
    }

    impl Write for MemoryStream {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            let mut guard = lock_unpoisoned(&self.shared.0);
            guard.bytes.extend(buf.iter().copied());
            drop(guard);
            self.shared.1.notify_all();
            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    fn write_frame(
        writer: &mut (impl Write + ?Sized),
        stream_id: u32,
        kind: u8,
        payload: &[u8],
    ) -> io::Result<()> {
        let len = u32::try_from(payload.len()).map_err(io::Error::other)?;
        writer.write_all(&encode_header(stream_id, kind, len))?;
        writer.write_all(payload)?;
        writer.flush()
    }

    fn read_frame(reader: &mut (impl Read + ?Sized)) -> io::Result<(u32, u8, Vec<u8>)> {
        let HeaderRead::Frame(header) = read_header(reader)? else {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "eof"));
        };
        let (stream_id, kind, len) = decode_header(header);
        let mut payload = vec![0_u8; len];
        reader.read_exact(&mut payload)?;
        Ok((stream_id, kind, payload))
    }

    #[test]
    fn handshake_validates_magic_and_hex_key() -> io::Result<()> {
        for bad in [
            [b"WRONGMAG".as_slice(), VALID_KEY.as_bytes()].concat(),
            [
                HANDSHAKE_REQUEST_MAGIC.as_slice(),
                VALID_KEY.to_ascii_uppercase().as_bytes(),
            ]
            .concat(),
            [HANDSHAKE_REQUEST_MAGIC.as_slice(), b"short"].concat(),
        ] {
            let (mut p_to_c_w, p_to_c_r) = memory_channel();
            let (c_to_p_w, _c_to_p_r) = memory_channel();
            p_to_c_w.write_all(&bad)?;
            drop(p_to_c_w);
            assert!(ServerEndpoint::from_io(p_to_c_r, c_to_p_w).is_err());
        }

        let (mut p_to_c_w, p_to_c_r) = memory_channel();
        let (c_to_p_w, mut c_to_p_r) = memory_channel();
        p_to_c_w.write_all(HANDSHAKE_REQUEST_MAGIC)?;
        p_to_c_w.write_all(VALID_KEY.as_bytes())?;
        let (endpoint, key) = ServerEndpoint::from_io(p_to_c_r, c_to_p_w)?;
        assert_eq!(key.as_str(), VALID_KEY);
        let mut ack = [0_u8; 8];
        c_to_p_r.read_exact(&mut ack)?;
        assert_eq!(&ack, HANDSHAKE_RESPONSE_MAGIC);
        endpoint.mark_ready()?;
        assert_eq!(
            read_frame(&mut c_to_p_r)?,
            (0, KIND_SERVER_READY, Vec::new())
        );
        drop(p_to_c_w);
        Ok(())
    }

    #[test]
    fn multiplexer_delivers_large_sequential_exchanges_and_reset_cancellation() -> io::Result<()> {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        runtime.block_on(async {
            let (mut p_to_c_w, p_to_c_r) = memory_channel();
            let (c_to_p_w, mut c_to_p_r) = memory_channel();
            p_to_c_w.write_all(HANDSHAKE_REQUEST_MAGIC)?;
            p_to_c_w.write_all(VALID_KEY.as_bytes())?;

            let (mut endpoint, _) = ServerEndpoint::from_io(p_to_c_r, c_to_p_w)?;
            let mut ack = [0_u8; 8];
            c_to_p_r.read_exact(&mut ack)?;
            assert_eq!(&ack, HANDSHAKE_RESPONSE_MAGIC);
            endpoint.mark_ready()?;
            assert_eq!(
                read_frame(&mut c_to_p_r)?,
                (0, KIND_SERVER_READY, Vec::new())
            );

            // Exchange 1: chunked >16 KiB payload + half-close + response.
            let payload: Vec<u8> = (0..=255_u8).cycle().take(MAX_FRAME_PAYLOAD + 777).collect();
            write_frame(&mut p_to_c_w, 1, KIND_OPEN, &[])?;
            write_frame(&mut p_to_c_w, 1, KIND_DATA, &payload[..MAX_FRAME_PAYLOAD])?;
            write_frame(&mut p_to_c_w, 1, KIND_DATA, &payload[MAX_FRAME_PAYLOAD..])?;
            write_frame(&mut p_to_c_w, 1, KIND_EOF, &[])?;

            let mut conn1 = endpoint
                .accept()
                .await?
                .ok_or_else(|| io::Error::other("missing first connection"))?;
            let mut received = Vec::new();
            conn1.read_to_end(&mut received).await?;
            assert_eq!(received, payload);
            conn1.write_all(&payload).await?;
            conn1.shutdown().await?;
            drop(conn1);

            let (s1_a, k1_a, d1_a) = read_frame(&mut c_to_p_r)?;
            let (s1_b, k1_b, d1_b) = read_frame(&mut c_to_p_r)?;
            let (s1_eof, k1_eof, d1_eof) = read_frame(&mut c_to_p_r)?;
            assert_eq!((s1_a, k1_a, d1_a.len()), (1, KIND_DATA, MAX_FRAME_PAYLOAD));
            assert_eq!((s1_b, k1_b, d1_b.len()), (1, KIND_DATA, 777));
            assert_eq!([d1_a, d1_b].concat(), payload);
            assert_eq!((s1_eof, k1_eof, d1_eof), (1, KIND_EOF, Vec::new()));

            // Exchange 2: mid-stream KIND_RESET immediately wakes abandoned read with EOF
            // and suppresses outgoing stale response frames for stream 2.
            write_frame(&mut p_to_c_w, 2, KIND_OPEN, &[])?;
            write_frame(&mut p_to_c_w, 2, KIND_DATA, b"GET /slow")?;
            let mut conn2 = endpoint
                .accept()
                .await?
                .ok_or_else(|| io::Error::other("missing second connection"))?;
            let mut head = [0_u8; 9];
            conn2.read_exact(&mut head).await?;
            assert_eq!(&head, b"GET /slow");

            write_frame(&mut p_to_c_w, 2, KIND_RESET, &[])?;
            let mut abandon = [0_u8; 1];
            assert_eq!(conn2.read(&mut abandon).await?, 0);
            // Writing after reset must fail with BrokenPipe instead of emitting stale frames.
            assert!(conn2.write_all(b"stale").await.is_err());
            drop(conn2);

            // Exchange 3: subsequent stream still works after stream 2 reset.
            write_frame(&mut p_to_c_w, 3, KIND_OPEN, &[])?;
            write_frame(&mut p_to_c_w, 3, KIND_DATA, b"POST /reset")?;
            let mut conn3 = endpoint
                .accept()
                .await?
                .ok_or_else(|| io::Error::other("missing third connection"))?;
            let mut reset_req = [0_u8; 11];
            conn3.read_exact(&mut reset_req).await?;
            assert_eq!(&reset_req, b"POST /reset");
            conn3.write_all(b"ok").await?;
            conn3.shutdown().await?;
            drop(conn3);

            assert_eq!(read_frame(&mut c_to_p_r)?, (3, KIND_DATA, b"ok".to_vec()));
            assert_eq!(read_frame(&mut c_to_p_r)?, (3, KIND_EOF, Vec::new()));

            drop(p_to_c_w);
            assert!(endpoint.accept().await?.is_none());
            assert!(endpoint.pool.len() >= 1);
            assert!(endpoint.pool.len() <= FREE_LIST_CAPACITY);
            Ok(())
        })
    }

    #[test]
    fn buffer_pool_recycles_16kib_buffers_respects_bound_and_scrubs_bytes() {
        let pool = BufferPool::new();
        assert_eq!(pool.len(), 0);

        let first = pool.take_from_slice(b"secret-payload");
        assert!(first.capacity() >= MAX_FRAME_PAYLOAD);
        let first_ptr = first.as_ptr();
        pool.recycle(first);
        assert_eq!(pool.len(), 1);

        let second = pool.take_zeroed(16);
        assert_eq!(pool.len(), 0);
        assert_eq!(second.as_ptr(), first_ptr);
        assert!(second.iter().all(|byte| *byte == 0));
        pool.recycle(second);

        pool.recycle(Vec::with_capacity(64));
        pool.recycle(Vec::with_capacity(MAX_FRAME_PAYLOAD * 3));
        assert_eq!(pool.len(), 1);

        let mut held = Vec::with_capacity(FREE_LIST_CAPACITY + 4);
        for _ in 0..(FREE_LIST_CAPACITY + 4) {
            held.push(pool.take_zeroed(MAX_FRAME_PAYLOAD));
        }
        for buf in held {
            pool.recycle(buf);
        }
        assert_eq!(pool.len(), FREE_LIST_CAPACITY);
    }

    #[test]
    fn protocol_errors_close_endpoint_without_panicking() -> io::Result<()> {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        runtime.block_on(async {
            let (mut p_to_c_w, p_to_c_r) = memory_channel();
            let (c_to_p_w, mut c_to_p_r) = memory_channel();
            p_to_c_w.write_all(HANDSHAKE_REQUEST_MAGIC)?;
            p_to_c_w.write_all(VALID_KEY.as_bytes())?;
            let (mut endpoint, _) = ServerEndpoint::from_io(p_to_c_r, c_to_p_w)?;
            let mut ack = [0_u8; 8];
            c_to_p_r.read_exact(&mut ack)?;
            // Oversized DATA frame must fail protocol and reject accept().
            p_to_c_w.write_all(&encode_header(1, KIND_DATA, 16_385))?;
            p_to_c_w.flush()?;
            assert!(endpoint.accept().await.is_err());
            drop(p_to_c_w);
            Ok(())
        })
    }

    #[test]
    fn verified_section_frames_store_up_to_eight_before_ready_and_preserve_streams()
    -> io::Result<()> {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        runtime.block_on(async {
            let (mut p_to_c_w, p_to_c_r) = memory_channel();
            let (c_to_p_w, mut c_to_p_r) = memory_channel();
            p_to_c_w.write_all(HANDSHAKE_REQUEST_MAGIC)?;
            p_to_c_w.write_all(VALID_KEY.as_bytes())?;
            let (mut endpoint, _) = ServerEndpoint::from_io(p_to_c_r, c_to_p_w)?;
            let mut ack = [0_u8; 8];
            c_to_p_r.read_exact(&mut ack)?;
            assert_eq!(&ack, HANDSHAKE_RESPONSE_MAGIC);
            assert_eq!(endpoint.verified_sections(), []);

            let mut expected = Vec::new();
            for idx in 0..MAX_VERIFIED_SECTIONS {
                let slot = u32::try_from(idx + 1).map_err(io::Error::other)?;
                let byte_len = 4096_u64 * u64::from(slot);
                let digest = [u8::try_from(idx + 0x10).map_err(io::Error::other)?; 32];
                let handle = write_test_section(&mut p_to_c_w, slot, byte_len, digest)?;
                expected.push(VerifiedSectionDescriptor {
                    slot,
                    handle,
                    byte_len,
                    sha256: digest,
                });
            }
            endpoint.wait_for_verified_sections(MAX_VERIFIED_SECTIONS, Duration::from_secs(2))?;
            assert_eq!(endpoint.verified_sections(), expected.as_slice());
            endpoint.mark_ready()?;
            assert_eq!(
                read_frame(&mut c_to_p_r)?,
                (0, KIND_SERVER_READY, Vec::new())
            );
            assert_eq!(endpoint.verified_sections(), expected.as_slice());
            let taken = endpoint.take_verified_sections();
            for section in &taken {
                close_unconsumed_section(section.handle);
            }
            assert_eq!(taken, expected);
            assert_eq!(endpoint.verified_sections(), []);
            assert_eq!(endpoint.take_verified_sections(), []);

            write_frame(&mut p_to_c_w, 1, KIND_OPEN, &[])?;
            write_frame(&mut p_to_c_w, 1, KIND_DATA, b"ping")?;
            write_frame(&mut p_to_c_w, 1, KIND_EOF, &[])?;
            let mut connection = endpoint
                .accept()
                .await?
                .ok_or_else(|| io::Error::other("missing stream after verified sections"))?;
            let mut req = Vec::new();
            connection.read_to_end(&mut req).await?;
            assert_eq!(req, b"ping");
            connection.write_all(b"pong").await?;
            connection.shutdown().await?;
            drop(connection);
            assert_eq!(read_frame(&mut c_to_p_r)?, (1, KIND_DATA, b"pong".to_vec()));
            assert_eq!(read_frame(&mut c_to_p_r)?, (1, KIND_EOF, Vec::new()));
            drop(p_to_c_w);
            assert!(endpoint.accept().await?.is_none());
            Ok(())
        })
    }

    #[test]
    fn verified_section_frames_reject_malformed_duplicate_invalid_handle_stream_overflow_and_post_ready()
    -> io::Result<()> {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        runtime.block_on(async {
            let valid = encode_section_payload(1, 0x104, 8192, [0xAA; 32]);

            // 1. Non-zero stream ID, wrong payload lengths, zero byte_len, zero/invalid handles.
            for (stream_id, payload) in [
                (1_u32, valid.to_vec()),
                (0, Vec::new()),
                (0, vec![0_u8; 51]),
                (0, vec![0_u8; 53]),
                (0, encode_section_payload(1, 0x104, 0, [0xAA; 32]).to_vec()),
                (0, encode_section_payload(1, 0, 8192, [0xAA; 32]).to_vec()),
                (
                    0,
                    encode_section_payload(1, u64::MAX, 8192, [0xAA; 32]).to_vec(),
                ),
                (
                    0,
                    encode_section_payload(1, u64::from(u32::MAX), 8192, [0xAA; 32]).to_vec(),
                ),
            ] {
                let (mut p_to_c_w, p_to_c_r) = memory_channel();
                let (c_to_p_w, mut c_to_p_r) = memory_channel();
                p_to_c_w.write_all(HANDSHAKE_REQUEST_MAGIC)?;
                p_to_c_w.write_all(VALID_KEY.as_bytes())?;
                let (mut endpoint, _) = ServerEndpoint::from_io(p_to_c_r, c_to_p_w)?;
                let mut ack = [0_u8; 8];
                c_to_p_r.read_exact(&mut ack)?;
                write_frame(&mut p_to_c_w, stream_id, KIND_VERIFIED_SECTION, &payload)?;
                assert!(endpoint.accept().await.is_err());
                drop(p_to_c_w);
            }

            // 2. Duplicate slot rejected.
            {
                let (mut p_to_c_w, p_to_c_r) = memory_channel();
                let (c_to_p_w, mut c_to_p_r) = memory_channel();
                p_to_c_w.write_all(HANDSHAKE_REQUEST_MAGIC)?;
                p_to_c_w.write_all(VALID_KEY.as_bytes())?;
                let (mut endpoint, _) = ServerEndpoint::from_io(p_to_c_r, c_to_p_w)?;
                let mut ack = [0_u8; 8];
                c_to_p_r.read_exact(&mut ack)?;
                write_test_section(&mut p_to_c_w, 1, 8192, [0xAA; 32])?;
                write_test_section(&mut p_to_c_w, 1, 4096, [0xBB; 32])?;
                assert!(endpoint.accept().await.is_err());
                drop(p_to_c_w);
            }

            // 3. More than 8 attested sections rejected.
            {
                let (mut p_to_c_w, p_to_c_r) = memory_channel();
                let (c_to_p_w, mut c_to_p_r) = memory_channel();
                p_to_c_w.write_all(HANDSHAKE_REQUEST_MAGIC)?;
                p_to_c_w.write_all(VALID_KEY.as_bytes())?;
                let (mut endpoint, _) = ServerEndpoint::from_io(p_to_c_r, c_to_p_w)?;
                let mut ack = [0_u8; 8];
                c_to_p_r.read_exact(&mut ack)?;
                for idx in 0..=MAX_VERIFIED_SECTIONS {
                    let slot = u32::try_from(idx + 1).map_err(io::Error::other)?;
                    write_test_section(&mut p_to_c_w, slot, 4096, [0xCC; 32])?;
                }
                assert!(endpoint.accept().await.is_err());
                drop(p_to_c_w);
            }

            // 4. Post-ready KIND_VERIFIED_SECTION frame rejected.
            {
                let (mut p_to_c_w, p_to_c_r) = memory_channel();
                let (c_to_p_w, mut c_to_p_r) = memory_channel();
                p_to_c_w.write_all(HANDSHAKE_REQUEST_MAGIC)?;
                p_to_c_w.write_all(VALID_KEY.as_bytes())?;
                let (mut endpoint, _) = ServerEndpoint::from_io(p_to_c_r, c_to_p_w)?;
                let mut ack = [0_u8; 8];
                c_to_p_r.read_exact(&mut ack)?;
                endpoint.mark_ready()?;
                assert_eq!(
                    read_frame(&mut c_to_p_r)?,
                    (0, KIND_SERVER_READY, Vec::new())
                );
                write_test_section(&mut p_to_c_w, 1, 8192, [0xAA; 32])?;
                assert!(endpoint.accept().await.is_err());
                drop(p_to_c_w);
            }
            Ok(())
        })
    }

    #[test]
    fn close_read_unblocks_full_reader_channel_before_early_response() -> io::Result<()> {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        runtime.block_on(async {
            let (p_to_c_r, mut p_to_c_w) = io::pipe()?;
            let (mut c_to_p_r, c_to_p_w) = io::pipe()?;
            let writer = std::thread::spawn(move || -> io::Result<()> {
                p_to_c_w.write_all(HANDSHAKE_REQUEST_MAGIC)?;
                p_to_c_w.write_all(VALID_KEY.as_bytes())?;
                p_to_c_w.flush()?;

                let mut ack = [0_u8; 8];
                c_to_p_r.read_exact(&mut ack)?;
                if &ack != HANDSHAKE_RESPONSE_MAGIC {
                    return Err(io::Error::other("unexpected handshake ack"));
                }
                if read_frame(&mut c_to_p_r)? != (0, KIND_SERVER_READY, Vec::new()) {
                    return Err(io::Error::other("missing server ready"));
                }

                // Stream 1 sends more frames than CHANNEL_CAPACITY (64) and >OS pipe buffer
                // before reading the early rejection response.
                let chunk = vec![b'x'; MAX_FRAME_PAYLOAD];
                write_frame(&mut p_to_c_w, 1, KIND_OPEN, &[])?;
                write_frame(
                    &mut p_to_c_w,
                    1,
                    KIND_DATA,
                    b"POST /v1/chat/completions HTTP/1.1\r\n\r\n",
                )?;
                for _ in 0..(CHANNEL_CAPACITY + 32) {
                    write_frame(&mut p_to_c_w, 1, KIND_DATA, &chunk)?;
                }
                write_frame(&mut p_to_c_w, 1, KIND_EOF, &[])?;

                let (s1, k1, d1) = read_frame(&mut c_to_p_r)?;
                let (s1_eof, k1_eof, d1_eof) = read_frame(&mut c_to_p_r)?;
                if (s1, k1, d1.as_slice()) != (1, KIND_DATA, b"HTTP/1.1 400 Bad Request\r\n\r\n")
                    || (s1_eof, k1_eof, d1_eof.as_slice()) != (1, KIND_EOF, b"")
                {
                    return Err(io::Error::other("unexpected early rejection response"));
                }

                write_frame(&mut p_to_c_w, 2, KIND_OPEN, &[])?;
                write_frame(&mut p_to_c_w, 2, KIND_DATA, b"ok")?;
                write_frame(&mut p_to_c_w, 2, KIND_EOF, &[])?;
                if read_frame(&mut c_to_p_r)? != (2, KIND_EOF, Vec::new()) {
                    return Err(io::Error::other("missing stream 2 eof"));
                }
                drop(p_to_c_w);
                Ok(())
            });

            let (mut endpoint, _) = ServerEndpoint::from_io(p_to_c_r, c_to_p_w)?;
            endpoint.mark_ready()?;

            let mut conn1 = tokio::time::timeout(Duration::from_secs(5), endpoint.accept())
                .await
                .map_err(|_| io::Error::new(io::ErrorKind::TimedOut, "accept stream 1 timed out"))??
                .ok_or_else(|| io::Error::other("missing stream 1"))?;
            let mut head = [0_u8; 38];
            conn1.read_exact(&mut head).await?;
            // Close inbound read channel while conn1 is still held for writing the rejection.
            conn1.close_read();
            conn1.write_all(b"HTTP/1.1 400 Bad Request\r\n\r\n").await?;
            conn1.shutdown().await?;
            drop(conn1);

            let mut conn2 = tokio::time::timeout(Duration::from_secs(5), endpoint.accept())
                .await
                .map_err(|_| io::Error::new(io::ErrorKind::TimedOut, "accept stream 2 timed out"))??
                .ok_or_else(|| io::Error::other("missing stream 2"))?;
            let mut body2 = Vec::new();
            conn2.read_to_end(&mut body2).await?;
            assert_eq!(body2, b"ok");
            conn2.shutdown().await?;
            drop(conn2);

            assert!(endpoint.accept().await?.is_none());
            writer
                .join()
                .map_err(|_| io::Error::other("writer thread panicked"))??;
            Ok(())
        })
    }

    #[test]
    fn close_read_with_partial_buffer_is_idempotent_and_discards_extra_data() -> io::Result<()> {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        runtime.block_on(async {
            let (p_to_c_r, mut p_to_c_w) = io::pipe()?;
            let (mut c_to_p_r, c_to_p_w) = io::pipe()?;
            let (discarded_tx, discarded_rx) = std::sync::mpsc::sync_channel::<()>(1);
            let writer = std::thread::spawn(move || -> io::Result<()> {
                p_to_c_w.write_all(HANDSHAKE_REQUEST_MAGIC)?;
                p_to_c_w.write_all(VALID_KEY.as_bytes())?;
                p_to_c_w.flush()?;

                let mut ack = [0_u8; 8];
                c_to_p_r.read_exact(&mut ack)?;
                if &ack != HANDSHAKE_RESPONSE_MAGIC
                    || read_frame(&mut c_to_p_r)? != (0, KIND_SERVER_READY, Vec::new())
                {
                    return Err(io::Error::other("handshake failed"));
                }

                // Multi-byte initial frame so reading 1 byte leaves unread buffered data (`offset == 1`),
                // followed by excess frames before reading reply.
                let extra = vec![b'y'; MAX_FRAME_PAYLOAD];
                write_frame(&mut p_to_c_w, 1, KIND_OPEN, &[])?;
                write_frame(&mut p_to_c_w, 1, KIND_DATA, b"ABCDEF")?;
                for _ in 0..(CHANNEL_CAPACITY + 8) {
                    write_frame(&mut p_to_c_w, 1, KIND_DATA, &extra)?;
                }
                let _ = discarded_tx.send(());
                write_frame(&mut p_to_c_w, 1, KIND_EOF, &[])?;

                let (s1, k1, d1) = read_frame(&mut c_to_p_r)?;
                let (s1_eof, k1_eof, d1_eof) = read_frame(&mut c_to_p_r)?;
                if (s1, k1, d1.as_slice()) != (1, KIND_DATA, b"OK")
                    || (s1_eof, k1_eof, d1_eof.as_slice()) != (1, KIND_EOF, b"")
                {
                    return Err(io::Error::other("unexpected stream 1 reply"));
                }

                write_frame(&mut p_to_c_w, 2, KIND_OPEN, &[])?;
                write_frame(&mut p_to_c_w, 2, KIND_DATA, b"next")?;
                write_frame(&mut p_to_c_w, 2, KIND_EOF, &[])?;
                if read_frame(&mut c_to_p_r)? != (2, KIND_EOF, Vec::new()) {
                    return Err(io::Error::other("missing stream 2 eof"));
                }
                drop(p_to_c_w);
                Ok(())
            });

            let (mut endpoint, _) = ServerEndpoint::from_io(p_to_c_r, c_to_p_w)?;
            endpoint.mark_ready()?;

            let mut conn1 = tokio::time::timeout(Duration::from_secs(5), endpoint.accept())
                .await
                .map_err(|_| io::Error::new(io::ErrorKind::TimedOut, "accept 1 timed out"))??
                .ok_or_else(|| io::Error::other("missing stream 1"))?;
            let mut one = [0_u8; 1];
            conn1.read_exact(&mut one).await?;
            assert_eq!(&one, b"A");
            // close_read clears partial buffered slice and is idempotent; subsequent reads return EOF.
            conn1.close_read();
            conn1.close_read();
            let mut eof_buf = [0_u8; 16];
            assert_eq!(conn1.read(&mut eof_buf).await?, 0);
            discarded_rx
                .recv_timeout(Duration::from_secs(5))
                .map_err(io::Error::other)?;
            conn1.write_all(b"OK").await?;
            conn1.shutdown().await?;
            drop(conn1);

            let mut conn2 = tokio::time::timeout(Duration::from_secs(5), endpoint.accept())
                .await
                .map_err(|_| io::Error::new(io::ErrorKind::TimedOut, "accept 2 timed out"))??
                .ok_or_else(|| io::Error::other("missing stream 2"))?;
            let mut body2 = Vec::new();
            conn2.read_to_end(&mut body2).await?;
            assert_eq!(body2, b"next");
            conn2.shutdown().await?;
            drop(conn2);

            writer
                .join()
                .map_err(|_| io::Error::other("writer panicked"))??;
            Ok(())
        })
    }
}
