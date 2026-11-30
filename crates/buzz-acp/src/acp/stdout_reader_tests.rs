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
