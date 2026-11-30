//! Continuous reader for the agent's stdout.
//!
//! Agents keep writing after they answer a prompt. If nobody reads the pipe,
//! it fills, and an agent whose stdout write blocks can stop reading stdin
//! too (Node on Windows blocks its whole event loop). So a background task
//! reads stdout for the whole life of the client and queues every line in an
//! [`Inbox`]; the consumer (`AcpClient`'s read loops) pops from it.
//!
//! # Memory bound
//!
//! The queue holds at most `INBOX_BYTE_CAP` (32 MiB) of line bytes. When a
//! push would exceed it, the oldest queued *notifications* (messages with no
//! `id`, plus blank or unparseable lines) are dropped first, down to half the
//! cap so the pass is amortised. If the queue is still over the cap, the
//! incoming line is dropped if it is a notification. Responses and requests
//! are never dropped, and the reader never blocks on the consumer. Drops are
//! counted in `dropped_lines` and logged once per overflow episode.
//!
//! # Requests between turns
//!
//! A request from the agent (`id` and `method`) that arrives while no
//! consumer loop is active is answered by the inbox itself (`cancelled` for
//! `session/request_permission`, -32601 for anything else) instead of being
//! queued. The decision is taken under the queue lock, so a request is either
//! answered here or queued for the consumer, never both and never neither.
//! The reply goes through a channel to a writer task so the reader never
//! waits on a stdin write.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, MutexGuard};

use futures_util::StreamExt;
use tokio::process::ChildStdout;
use tokio::sync::{mpsc, Notify};
use tokio_util::codec::{FramedRead, LinesCodec, LinesCodecError};

use super::{frame_writer, permission_response_cancelled, SharedStdin, STDIN_WRITE_TIMEOUT};

/// Upper bound on queued, unconsumed stdout bytes. See the module docs.
pub(super) const INBOX_BYTE_CAP: usize = 32 * 1024 * 1024;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// Notification, blank or unparseable line. May be dropped on overflow.
    Droppable,
    /// Response to one of our requests. Never dropped.
    Response,
    /// Agent-initiated request. Never dropped.
    Request,
    /// A line over the codec's length limit. Never dropped.
    TooLong,
}

struct Queued {
    /// `None` for [`Kind::TooLong`].
    text: Option<String>,
    kind: Kind,
    bytes: usize,
}

#[derive(Clone)]
enum Terminal {
    Eof,
    Io(String),
}

/// What the consumer gets from [`Inbox::recv`].
#[derive(Debug)]
pub(super) enum Recv {
    Line(String),
    /// A line exceeded the codec's maximum length and was discarded.
    LineTooLong,
    /// The agent closed stdout. Sticky: every later `recv` returns it again.
    Eof,
    /// Reading stdout failed. Sticky.
    Io(String),
}

struct State {
    queue: VecDeque<Queued>,
    queued_bytes: usize,
    byte_cap: usize,
    /// True while a consumer read loop (or a prompt turn) is active.
    turn_active: bool,
    terminal: Option<Terminal>,
    dropped_lines: u64,
    overflowing: bool,
}

impl State {
    fn reset_overflow_if_drained(&mut self) {
        if self.overflowing && self.queued_bytes < self.byte_cap / 2 {
            self.overflowing = false;
        }
    }

    fn enqueue(&mut self, item: Queued) {
        if self.queued_bytes + item.bytes > self.byte_cap {
            if !self.overflowing {
                self.overflowing = true;
                tracing::warn!(
                    cap = self.byte_cap,
                    "agent stdout queue over its byte cap: dropping oldest notifications"
                );
            }
            let target = self.byte_cap / 2;
            let old = std::mem::take(&mut self.queue);
            for queued in old {
                if queued.kind == Kind::Droppable && self.queued_bytes + item.bytes > target {
                    self.queued_bytes -= queued.bytes;
                    self.dropped_lines += 1;
                } else {
                    self.queue.push_back(queued);
                }
            }
            if self.queued_bytes + item.bytes > self.byte_cap && item.kind == Kind::Droppable {
                self.dropped_lines += 1;
                return;
            }
        }
        self.queued_bytes += item.bytes;
        self.queue.push_back(item);
    }
}

pub(super) struct Inbox {
    state: Mutex<State>,
    notify: Notify,
    reply_tx: mpsc::UnboundedSender<serde_json::Value>,
}

fn auto_reply(id: &serde_json::Value, method: &str) -> serde_json::Value {
    if method == "session/request_permission" {
        permission_response_cancelled(id)
    } else {
        serde_json::json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": {"code": -32601, "message": format!("Method not found: {method}")}
        })
    }
}

fn classify(parsed: Option<&serde_json::Value>) -> Kind {
    match parsed {
        None => Kind::Droppable,
        Some(msg) => match (msg.get("id").is_some(), msg.get("method").is_some()) {
            (false, _) => Kind::Droppable,
            (true, false) => Kind::Response,
            (true, true) => Kind::Request,
        },
    }
}

impl Inbox {
    pub(super) fn new(reply_tx: mpsc::UnboundedSender<serde_json::Value>) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(State {
                queue: VecDeque::new(),
                queued_bytes: 0,
                byte_cap: INBOX_BYTE_CAP,
                turn_active: false,
                terminal: None,
                dropped_lines: 0,
                overflowing: false,
            }),
            notify: Notify::new(),
            reply_tx,
        })
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Queue one stdout line, or answer it right away (see module docs).
    pub(super) fn push_line(&self, line: String) {
        let trimmed = line.trim();
        let parsed: Option<serde_json::Value> = if trimmed.is_empty() {
            None
        } else {
            serde_json::from_str(trimmed).ok()
        };
        let kind = classify(parsed.as_ref());
        let reply = {
            let mut st = self.lock();
            let reply = match (&parsed, kind) {
                (Some(msg), Kind::Request) if !st.turn_active => {
                    let method = msg.get("method").and_then(|m| m.as_str()).unwrap_or("");
                    Some(auto_reply(&msg["id"], method))
                }
                _ => None,
            };
            if reply.is_none() {
                let bytes = line.len();
                st.enqueue(Queued {
                    text: Some(line),
                    kind,
                    bytes,
                });
            }
            reply
        };
        match reply {
            Some(reply) => {
                tracing::debug!(target: "acp::wire", "answering agent request between turns");
                let _ = self.reply_tx.send(reply);
            }
            None => self.notify.notify_one(),
        }
    }

    fn push_too_long(&self) {
        self.lock().enqueue(Queued {
            text: None,
            kind: Kind::TooLong,
            bytes: 0,
        });
        self.notify.notify_one();
    }

    /// Record the end of stdout. The first terminal state wins.
    pub(super) fn finish_eof(&self) {
        self.finish(Terminal::Eof);
    }

    fn finish(&self, terminal: Terminal) {
        {
            let mut st = self.lock();
            if st.terminal.is_none() {
                st.terminal = Some(terminal);
            }
        }
        self.notify.notify_one();
    }

    fn try_recv(&self) -> Option<Recv> {
        let mut st = self.lock();
        if let Some(q) = st.queue.pop_front() {
            st.queued_bytes -= q.bytes;
            st.reset_overflow_if_drained();
            return Some(match q.text {
                Some(text) => Recv::Line(text),
                None => Recv::LineTooLong,
            });
        }
        match &st.terminal {
            Some(Terminal::Eof) => Some(Recv::Eof),
            Some(Terminal::Io(msg)) => Some(Recv::Io(msg.clone())),
            None => None,
        }
    }

    /// Next item, waiting if the queue is empty.
    ///
    /// Cancel-safe: the wakeup is registered before the queue is checked, the
    /// pop is synchronous, and nothing is awaited between the pop and the
    /// return, so dropping this future never loses an item. `notify_one`
    /// stores a permit when nobody waits, so a push between the check and the
    /// await is not lost either.
    pub(super) async fn recv(&self) -> Recv {
        loop {
            let notified = self.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if let Some(item) = self.try_recv() {
                return item;
            }
            notified.await;
        }
    }

    /// Start a prompt turn. Takes every item already queued (leftovers from
    /// before this turn) and marks the turn active under the same lock, so
    /// only items pushed afterwards belong to the turn. Returns the leftover
    /// lines (for observation only) and the replies owed to leftover agent
    /// requests. The caller writes those replies itself, before the prompt:
    /// handing them to the reply writer task would race the prompt write, and
    /// an agent that waits on its reply would read the prompt in its place.
    pub(super) fn begin_turn(&self) -> (Vec<String>, Vec<serde_json::Value>) {
        let leftovers = {
            let mut st = self.lock();
            st.turn_active = true;
            st.queued_bytes = 0;
            st.overflowing = false;
            std::mem::take(&mut st.queue)
        };
        let mut lines = Vec::with_capacity(leftovers.len());
        let mut replies = Vec::new();
        for q in leftovers {
            let Some(text) = q.text else { continue };
            if q.kind == Kind::Request {
                if let Ok(msg) = serde_json::from_str::<serde_json::Value>(text.trim()) {
                    let method = msg.get("method").and_then(|m| m.as_str()).unwrap_or("");
                    replies.push(auto_reply(&msg["id"], method));
                }
            }
            lines.push(text);
        }
        (lines, replies)
    }

    /// Set `turn_active`, returning the previous value.
    pub(super) fn set_turn_active(&self, active: bool) -> bool {
        std::mem::replace(&mut self.lock().turn_active, active)
    }

    /// End a turn: clear `turn_active` and answer every agent request still
    /// queued. A request that arrives right after the prompt response is
    /// queued (the turn was still active) but the read loop has already
    /// returned, so without this it would wait for the next prompt, which in
    /// an idle session may be hours away. No prompt is in flight here, so the
    /// reply writer cannot race one. Other queued lines stay for the next
    /// `begin_turn`.
    pub(super) fn end_turn(&self) {
        let replies = {
            let mut st = self.lock();
            st.turn_active = false;
            let mut replies = Vec::new();
            let old = std::mem::take(&mut st.queue);
            for q in old {
                if q.kind == Kind::Request {
                    if let Some(msg) = q
                        .text
                        .as_deref()
                        .and_then(|t| serde_json::from_str::<serde_json::Value>(t.trim()).ok())
                    {
                        let method = msg.get("method").and_then(|m| m.as_str()).unwrap_or("");
                        replies.push(auto_reply(&msg["id"], method));
                        st.queued_bytes -= q.bytes;
                        continue;
                    }
                }
                st.queue.push_back(q);
            }
            st.reset_overflow_if_drained();
            replies
        };
        for reply in replies {
            tracing::debug!(target: "acp::wire", "answering agent request left at turn end");
            let _ = self.reply_tx.send(reply);
        }
    }

    #[cfg(test)]
    pub(super) fn set_byte_cap(&self, cap: usize) {
        self.lock().byte_cap = cap;
    }

    /// `(queued_bytes, dropped_lines)`.
    #[cfg(test)]
    pub(super) fn stats(&self) -> (usize, u64) {
        let st = self.lock();
        (st.queued_bytes, st.dropped_lines)
    }
}

/// Keeps `turn_active` set while a consumer loop runs. Dropping it (including
/// when the owning future is dropped) sets the flag to `end`, unless
/// [`keep_active`](Self::keep_active) was called.
pub(super) struct TurnGuard {
    inbox: Arc<Inbox>,
    end: bool,
    armed: bool,
}

impl TurnGuard {
    /// Set the flag now; restore the previous value on drop.
    pub(super) fn enter(inbox: &Arc<Inbox>) -> Self {
        let prev = inbox.set_turn_active(true);
        Self {
            inbox: Arc::clone(inbox),
            end: prev,
            armed: true,
        }
    }

    /// For a flag already set by [`Inbox::begin_turn`]; clears it on drop.
    pub(super) fn adopt(inbox: &Arc<Inbox>) -> Self {
        Self {
            inbox: Arc::clone(inbox),
            end: false,
            armed: true,
        }
    }

    pub(super) fn end_with(&mut self, end: bool) {
        self.end = end;
    }

    /// Leave the flag set on drop (the turn timed out and cancel follows).
    pub(super) fn keep_active(&mut self) {
        self.armed = false;
    }
}

impl Drop for TurnGuard {
    fn drop(&mut self) {
        if self.armed {
            if self.end {
                self.inbox.set_turn_active(true);
            } else {
                self.inbox.end_turn();
            }
        }
    }
}

/// Read agent stdout until it ends, queueing every line.
pub(super) async fn run_stdout_reader(
    mut reader: FramedRead<ChildStdout, LinesCodec>,
    inbox: Arc<Inbox>,
) {
    while let Some(item) = reader.next().await {
        match item {
            Ok(line) => inbox.push_line(line),
            Err(LinesCodecError::MaxLineLengthExceeded) => inbox.push_too_long(),
            Err(e) => {
                inbox.finish(Terminal::Io(e.to_string()));
                return;
            }
        }
    }
    inbox.finish_eof();
}

/// Write the replies the inbox produced between turns to the agent's stdin.
pub(super) async fn run_reply_writer(
    mut rx: mpsc::UnboundedReceiver<serde_json::Value>,
    stdin: SharedStdin,
) {
    while let Some(reply) = rx.recv().await {
        let Ok(line) = serde_json::to_string(&reply) else {
            continue;
        };
        let result = tokio::time::timeout(STDIN_WRITE_TIMEOUT, async {
            let mut slot = stdin.lock().await;
            frame_writer::write_frame(&mut *slot, line.as_bytes()).await
        })
        .await;
        match result {
            Ok(Ok(())) => {}
            Ok(Err(e)) => tracing::warn!("reply to agent request failed: {e}"),
            Err(_) => tracing::warn!("reply to agent request timed out"),
        }
    }
}
