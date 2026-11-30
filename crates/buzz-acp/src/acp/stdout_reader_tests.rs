//! Agent stdout must be read while no turn is active.
//!
//! The Claude ACP adapter keeps writing to stdout after it answers a prompt.
//! A writer whose pipe is full blocks; Node on Windows blocks its whole event
//! loop, so it also stops reading stdin. The next prompt write then waits on
//! an agent that waits on us. These tests use only `bash` builtins, `head`
//! and `sleep`, so they run unchanged under Git for Windows bash, and CI runs
//! this module in the Windows Rust job.

use super::{AcpClient, StopReason};
use std::time::Duration;

/// Spawn `script` under bash. Every script reads its first stdin line
/// before writing, so no ready handshake is needed.
async fn spawn_bash(script: &str) -> AcpClient {
    AcpClient::spawn(&bash_path(), &["-c".into(), script.into()], &[], false)
        .await
        .expect("spawn bash test agent")
}

/// Git Bash on Windows. A bare `bash` can resolve to the WSL launcher in
/// System32, which Windows searches before PATH.
fn bash_path() -> String {
    if cfg!(windows) {
        for dir in [r"C:\Program Files\Git\bin", r"C:\Program Files\Git\usr\bin"] {
            let candidate = std::path::Path::new(dir).join("bash.exe");
            if candidate.exists() {
                return candidate.to_string_lossy().into_owned();
            }
        }
    }
    "bash".to_string()
}

fn end_turn(id: u64) -> String {
    format!(r#"{{"jsonrpc":"2.0","id":{id},"result":{{"stopReason":"end_turn"}}}}"#)
}

/// One `session/update` text chunk of roughly `text_len` bytes.
fn chunk_line(session_id: &str, text_len: usize) -> String {
    let text = "x".repeat(text_len);
    format!(
        r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{session_id}","update":{{"sessionUpdate":"agent_message_chunk","content":{{"type":"text","text":"{text}"}}}}}}}}"#
    )
}

/// Bash that prints `line` `count` times with the `printf` builtin.
fn flood(line: &str, count: usize) -> String {
    format!("l='{line}'\nfor ((i=0;i<{count};i++)); do printf '%s\\n' \"$l\"; done")
}

const IDLE: Duration = Duration::from_secs(30);
const MAX: Duration = Duration::from_secs(60);

/// Gate: the agent writes ~5 MB after its prompt response, with no turn
/// active, and reads stdin only once that write completes. The next prompt
/// is 1 MiB, larger than any stdin pipe buffer, so its write completes only
/// if the agent got unblocked. Without a reader between turns this deadlocks
/// until the 30 s write timeout.
#[tokio::test]
async fn late_output_between_turns_does_not_block_the_next_prompt() {
    let script = format!(
        "read -r _a\nprintf '%s\\n' '{a}'\n{flood}\nhead -n 1 >/dev/null\nprintf '%s\\n' '{b}'\nsleep 5",
        a = end_turn(0),
        flood = flood(&chunk_line("sess-a", 1000), 5000),
        b = end_turn(1),
    );
    let mut client = spawn_bash(&script).await;

    let first = client
        .session_prompt_with_idle_timeout("sess-a", "first", IDLE, MAX)
        .await;
    assert!(matches!(first, Ok(StopReason::EndTurn)), "{first:?}");

    // No turn is active while the agent writes its late output.
    tokio::time::sleep(Duration::from_secs(2)).await;

    let big_prompt = "y".repeat(1 << 20);
    let second = tokio::time::timeout(
        Duration::from_secs(20),
        client.session_prompt_with_idle_timeout("sess-a", &big_prompt, IDLE, MAX),
    )
    .await;
    assert!(
        matches!(second, Ok(Ok(StopReason::EndTurn))),
        "next prompt after 5 MB of between-turn output: {second:?}"
    );
    client.shutdown().await;
}

/// Gate: session B's prompt goes out while session A's late output is still
/// being written. The agent reads B's prompt only after its 5 MB write
/// completes, so B gets an answer only if the pipe is drained meanwhile.
#[tokio::test]
async fn prompt_for_another_session_while_late_output_is_still_coming() {
    let script = format!(
        "read -r _a\nprintf '%s\\n' '{a}'\n{flood}\nhead -n 1 >/dev/null\nprintf '%s\\n' '{b}'\nsleep 5",
        a = end_turn(0),
        flood = flood(&chunk_line("sess-a", 1000), 5000),
        b = end_turn(1),
    );
    let mut client = spawn_bash(&script).await;
    let first = client
        .session_prompt_with_idle_timeout("sess-a", "first", IDLE, MAX)
        .await;
    assert!(matches!(first, Ok(StopReason::EndTurn)), "{first:?}");

    let big_prompt = "y".repeat(1 << 20);
    let second = tokio::time::timeout(
        Duration::from_secs(20),
        client.session_prompt_with_idle_timeout("sess-b", &big_prompt, IDLE, MAX),
    )
    .await;
    assert!(
        matches!(second, Ok(Ok(StopReason::EndTurn))),
        "session B prompt during session A late output: {second:?}"
    );
    client.shutdown().await;
}

/// Gate: a request from the agent between turns gets an answer. The agent
/// answers the next prompt only if it first read a -32601 reply.
#[tokio::test]
async fn agent_request_between_turns_is_answered() {
    let script = format!(
        "read -r _a\nprintf '%s\\n' '{a}'\nprintf '%s\\n' '{req}'\nread -r reply\ncase \"$reply\" in *-32601*) ;; *) exit 3;; esac\nread -r _b\nprintf '%s\\n' '{b}'\nsleep 5",
        a = end_turn(0),
        req = r#"{"jsonrpc":"2.0","id":"agent-1","method":"x/unknown","params":{}}"#,
        b = end_turn(1),
    );
    let mut client = spawn_bash(&script).await;
    let first = client
        .session_prompt_with_idle_timeout("sess-a", "first", IDLE, MAX)
        .await;
    assert!(matches!(first, Ok(StopReason::EndTurn)), "{first:?}");
    tokio::time::sleep(Duration::from_secs(2)).await;
    let second = tokio::time::timeout(
        Duration::from_secs(20),
        client.session_prompt_with_idle_timeout("sess-a", "second", IDLE, MAX),
    )
    .await;
    assert!(
        matches!(second, Ok(Ok(StopReason::EndTurn))),
        "between-turn request must be answered: {second:?}"
    );
    client.shutdown().await;
}

/// A request sent together with the prompt response is queued (the turn is
/// still active), but must be answered when the turn ends, not when the next
/// prompt arrives. The agent gives up after 3 s; the next prompt comes after 5.
#[tokio::test]
async fn request_right_after_the_response_is_answered_at_turn_end() {
    let script = format!(
        "read -r _a\nprintf '%s\\n%s\\n' '{a}' '{req}'\nread -r -t 3 reply || exit 4\ncase \"$reply\" in *-32601*) ;; *) exit 3;; esac\nread -r _b\nprintf '%s\\n' '{b}'\nsleep 5",
        a = end_turn(0),
        req = r#"{"jsonrpc":"2.0","id":"agent-2","method":"x/unknown","params":{}}"#,
        b = end_turn(1),
    );
    let mut client = spawn_bash(&script).await;
    let first = client
        .session_prompt_with_idle_timeout("sess-a", "first", IDLE, MAX)
        .await;
    assert!(matches!(first, Ok(StopReason::EndTurn)), "{first:?}");
    tokio::time::sleep(Duration::from_secs(5)).await;
    let second = tokio::time::timeout(
        Duration::from_secs(20),
        client.session_prompt_with_idle_timeout("sess-a", "second", IDLE, MAX),
    )
    .await;
    assert!(
        matches!(second, Ok(Ok(StopReason::EndTurn))),
        "request queued at turn end was not answered before the next prompt: {second:?}"
    );
    client.shutdown().await;
}

/// Gate: a leftover line written before turn B starts is not taken for
/// turn B's response, even when it carries B's request id.
#[tokio::test]
async fn late_line_before_the_next_turn_is_not_its_response() {
    let script = format!(
        "read -r _a\nprintf '%s\\n' '{a}'\nprintf '%s\\n' '{stale}'\nread -r _b\nsleep 1\nprintf '%s\\n' '{b}'\nsleep 5",
        a = end_turn(0),
        stale = r#"{"jsonrpc":"2.0","id":1,"result":{"stopReason":"cancelled"}}"#,
        b = end_turn(1),
    );
    let mut client = spawn_bash(&script).await;
    let first = client
        .session_prompt_with_idle_timeout("sess-a", "first", IDLE, MAX)
        .await;
    assert!(matches!(first, Ok(StopReason::EndTurn)), "{first:?}");
    tokio::time::sleep(Duration::from_secs(2)).await;
    let second = client
        .session_prompt_with_idle_timeout("sess-a", "second", IDLE, MAX)
        .await;
    assert!(
        matches!(second, Ok(StopReason::EndTurn)),
        "stale line from before the turn was taken as its response: {second:?}"
    );
    client.shutdown().await;
}

/// Gate: an agent that exits between turns is reported on the next send,
/// not waited on.
#[tokio::test]
async fn agent_exit_between_turns_reaches_the_next_prompt() {
    let script = format!("read -r _a\nprintf '%s\\n' '{a}'\nexit 0", a = end_turn(0));
    let mut client = spawn_bash(&script).await;
    let first = client
        .session_prompt_with_idle_timeout("sess-a", "first", IDLE, MAX)
        .await;
    assert!(matches!(first, Ok(StopReason::EndTurn)), "{first:?}");
    tokio::time::sleep(Duration::from_secs(2)).await;
    let second = tokio::time::timeout(
        Duration::from_secs(20),
        client.session_prompt_with_idle_timeout("sess-a", "second", IDLE, MAX),
    )
    .await
    .expect("dead agent must not hang the next prompt");
    assert!(
        second.is_err(),
        "expected an error from a dead agent, got {second:?}"
    );
    client.shutdown().await;
}

mod inbox_unit {
    use super::super::inbox::{Inbox, Recv};

    fn note(n: usize) -> String {
        format!(
            r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"n":{n},"pad":"{}"}}}}"#,
            "p".repeat(80)
        )
    }

    /// Gate: the queue has a byte limit; on overflow notifications are
    /// dropped and responses are kept, and the reader never waits.
    #[tokio::test]
    async fn over_the_cap_drops_notifications_and_keeps_responses() {
        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
        let inbox = Inbox::new(tx);
        inbox.set_byte_cap(2_000);
        inbox.push_line(r#"{"jsonrpc":"2.0","id":7,"result":{}}"#.into());
        for n in 0..200 {
            inbox.push_line(note(n));
        }
        let (bytes, dropped) = inbox.stats();
        assert!(bytes <= 2_000, "queue holds {bytes} bytes over a 2000 cap");
        assert!(dropped > 0, "nothing was dropped");
        match inbox.recv().await {
            Recv::Line(l) => assert!(l.contains(r#""id":7"#), "response lost, first is {l}"),
            other => panic!("expected the response first, got {other:?}"),
        }
    }

    /// Gate: between turns a request is answered (-32601, or cancelled for a
    /// permission request) and not queued; inside a turn it is queued.
    #[tokio::test]
    async fn requests_answered_between_turns_and_queued_inside() {
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let inbox = Inbox::new(tx);
        inbox.push_line(r#"{"jsonrpc":"2.0","id":"r1","method":"x/unknown"}"#.into());
        let reply = rx
            .try_recv()
            .expect("between-turn request was not answered");
        assert_eq!(reply["error"]["code"], -32601);
        inbox.push_line(
            r#"{"jsonrpc":"2.0","id":"r2","method":"session/request_permission","params":{}}"#
                .into(),
        );
        let reply = rx.try_recv().expect("permission request was not answered");
        assert_eq!(reply["id"], "r2");
        assert!(
            reply.get("error").is_none(),
            "permission must be answered cancelled: {reply}"
        );
        assert_eq!(inbox.stats().0, 0, "answered requests must not be queued");

        let prev = inbox.set_turn_active(true);
        assert!(!prev);
        inbox.push_line(r#"{"jsonrpc":"2.0","id":"r3","method":"x/unknown"}"#.into());
        assert!(
            rx.try_recv().is_err(),
            "in-turn request must go to the consumer"
        );
        assert!(matches!(inbox.recv().await, Recv::Line(l) if l.contains("r3")));
    }

    /// Gate: lines queued before a turn begins are handed back as leftovers
    /// and never reach that turn's reads.
    #[tokio::test]
    async fn begin_turn_takes_leftovers_out_of_the_turn() {
        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
        let inbox = Inbox::new(tx);
        inbox.push_line(note(1));
        inbox.push_line(r#"{"jsonrpc":"2.0","id":1,"result":{"stopReason":"cancelled"}}"#.into());
        let (leftovers, replies) = inbox.begin_turn();
        assert_eq!(leftovers.len(), 2);
        assert!(replies.is_empty(), "no leftover request, no reply owed");
        inbox.push_line(r#"{"jsonrpc":"2.0","id":1,"result":{"stopReason":"end_turn"}}"#.into());
        assert!(matches!(inbox.recv().await, Recv::Line(l) if l.contains("end_turn")));
    }

    /// Gate: a request left over from the previous turn is answered by the
    /// caller before the prompt, never through the reply writer task, which
    /// would race the prompt write.
    #[tokio::test]
    async fn leftover_request_reply_is_returned_not_sent() {
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let inbox = Inbox::new(tx);
        inbox.set_turn_active(true);
        inbox.push_line(
            r#"{"jsonrpc":"2.0","id":"agent-1","method":"x/unknown","params":{}}"#.into(),
        );
        inbox.set_turn_active(false);
        let (leftovers, replies) = inbox.begin_turn();
        assert_eq!(leftovers.len(), 1);
        assert_eq!(replies.len(), 1);
        assert_eq!(replies[0]["id"], "agent-1");
        assert_eq!(replies[0]["error"]["code"], -32601);
        assert!(
            rx.try_recv().is_err(),
            "leftover reply must not go to the writer task"
        );
    }

    /// Gate: end of stream is sticky, so every later read sees it.
    #[tokio::test]
    async fn eof_is_sticky() {
        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
        let inbox = Inbox::new(tx);
        inbox.finish_eof();
        assert!(matches!(inbox.recv().await, Recv::Eof));
        assert!(matches!(inbox.recv().await, Recv::Eof));
    }
}
