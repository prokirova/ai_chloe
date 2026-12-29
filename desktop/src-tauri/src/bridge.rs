//! The WebView can only name a Chloe operation. It cannot supply an HTTP
//! endpoint, credentials, executable, arguments for a process or an OS path.
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Duration;
use tauri::{AppHandle, Emitter, Manager, State};
use tokio::sync::oneshot;

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub enum Operation {
    Connect,
    StopServer,
    Overview,
    Profile,
    Create,
    Update,
    Jobs,
    Job,
    Activity,
    History,
    Submit,
    Pause,
    Resume,
    Cancel,
    Approval,
    Files,
    Watch,
    Unwatch,
}

type Reply = Result<Value, Value>;
type Waiting = Arc<Mutex<HashMap<u64, oneshot::Sender<Reply>>>>;

struct Pipe {
    writer: mpsc::SyncSender<Vec<u8>>,
    waiting: Waiting,
}

#[derive(Default)]
struct StateData {
    pipe: Option<Pipe>,
    next: u64,
}

#[derive(Default)]
pub struct Supervisor(Mutex<StateData>);

fn failure(code: &str) -> Value {
    json!({ "code": code })
}

fn runtime(app: &AppHandle) -> Result<Command, Value> {
    let executable = if cfg!(windows) {
        "chloe-runtime.exe"
    } else {
        "chloe-runtime"
    };
    let packaged = app
        .path()
        .resource_dir()
        .map_err(|_| failure("runtime"))?
        .join("runtime")
        .join(executable);
    #[cfg(debug_assertions)]
    {
        if !packaged.is_file() {
            let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
            let python = root.join(if cfg!(windows) {
                ".venv/Scripts/python.exe"
            } else {
                ".venv/bin/python"
            });
            let mut command = Command::new(python);
            command
                .current_dir(root)
                .args(["-u", "-m", "chloe.platform.desktop"]);
            return Ok(command);
        }
    }
    let mut command = Command::new(&packaged);
    command.current_dir(packaged.parent().ok_or_else(|| failure("runtime"))?);
    Ok(command)
}

fn spawn(app: AppHandle) -> Result<Pipe, Value> {
    let mut command = runtime(&app)?;
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x08000000); // CREATE_NO_WINDOW
    }
    let mut child = command
        .env("PYTHONUTF8", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|_| failure("runtime"))?;
    let mut input = child.stdin.take().ok_or_else(|| failure("runtime"))?;
    let output = child.stdout.take().ok_or_else(|| failure("runtime"))?;
    let (writer, lines) = mpsc::sync_channel::<Vec<u8>>(32);
    let waiting = Waiting::default();
    let pending = Arc::clone(&waiting);
    // Keep a slow or disconnected sidecar off Tauri's event loop. Closing
    // this pipe detaches the window. It never signals or kills the server.
    std::thread::spawn(move || {
        for line in lines {
            if input.write_all(&line).and_then(|_| input.flush()).is_err() {
                break;
            }
        }
    });
    std::thread::spawn(move || {
        for line in BufReader::new(output).lines().map_while(Result::ok) {
            let Ok(mut response) = serde_json::from_str::<Value>(&line) else {
                continue;
            };
            if let Some(id) = response["id"].as_u64() {
                if let Some(reply) = pending.lock().unwrap().remove(&id) {
                    let result = if response["error"].is_object() {
                        Err(response["error"].take())
                    } else {
                        Ok(response["result"].take())
                    };
                    let _ = reply.send(result);
                }
            } else if response["stream"].is_object() {
                let _ = app.emit_to("main", "chloe:event", response["stream"].take());
            }
        }
        // The writer can still be waiting on its channel when the child exits.
        // Invalidate this generation before asking the UI to reconnect. Otherwise
        // its first connect can land on the dead pipe and wait for a timeout.
        let closed = {
            let supervisor = app.state::<Supervisor>();
            let mut state = supervisor.0.lock().unwrap();
            let current = state
                .pipe
                .as_ref()
                .is_some_and(|pipe| Arc::ptr_eq(&pipe.waiting, &pending));
            if current {
                state.pipe = None;
            }
            current
        };
        for (_, reply) in pending.lock().unwrap().drain() {
            let _ = reply.send(Err(failure("disconnected")));
        }
        if closed {
            let _ = app.emit_to("main", "chloe:event", json!({"closed": true}));
        }
        let _ = child.wait();
    });
    Ok(Pipe { writer, waiting })
}

#[tauri::command]
pub async fn request(
    app: AppHandle,
    state: State<'_, Supervisor>,
    op: Operation,
    data: Value,
) -> Reply {
    if !data.is_object() {
        return Err(failure("invalid"));
    }
    let (tx, rx) = oneshot::channel();
    let (id, waiting) = {
        let mut state = state.0.lock().unwrap();
        if state.pipe.is_none() {
            if op != Operation::Connect {
                return Err(failure("disconnected"));
            }
            state.pipe = Some(spawn(app)?);
        }
        state.next += 1;
        let id = state.next;
        let pipe = state.pipe.as_ref().unwrap();
        let mut line = serde_json::to_vec(&json!({"id": id, "op": op, "data": data})).unwrap();
        if line.len() > 140000 {
            return Err(failure("large"));
        }
        line.push(b'\n');
        pipe.waiting.lock().unwrap().insert(id, tx);
        match pipe.writer.try_send(line) {
            Ok(()) => (id, Arc::clone(&pipe.waiting)),
            Err(mpsc::TrySendError::Full(_)) => {
                pipe.waiting.lock().unwrap().remove(&id);
                return Err(failure("busy"));
            }
            Err(_) => {
                state.pipe = None;
                return Err(failure("disconnected"));
            }
        }
    };
    match tokio::time::timeout(Duration::from_secs(60), rx).await {
        Ok(Ok(response)) => response,
        _ => {
            waiting.lock().unwrap().remove(&id);
            Err(failure("timeout"))
        }
    }
}

fn web_url(url: &str) -> Option<String> {
    let url = tauri::Url::parse(url).ok()?;
    (matches!(url.scheme(), "https" | "http")
        && url.host().is_some()
        && url.username().is_empty()
        && url.password().is_none())
    .then(|| url.to_string())
}

#[tauri::command]
pub fn open_link(url: String) -> Result<(), Value> {
    let link = web_url(&url).ok_or_else(|| failure("invalid"))?;
    tauri_plugin_opener::open_url(link, None::<&str>).map_err(|_| failure("openLink"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_listed_operations() {
        for invalid in [
            "exec",
            "get",
            "https://example.test",
            "file",
            "../jobs",
            "startServer",
        ] {
            assert!(serde_json::from_value::<Operation>(json!(invalid)).is_err());
        }
        assert_eq!(
            serde_json::from_value::<Operation>(json!("stopServer")).unwrap(),
            Operation::StopServer
        );
    }

    #[test]
    fn external_links_are_web_only() {
        for invalid in [
            "javascript:alert(1)",
            "file:///a",
            "data:,hi",
            "https://a@b",
            "cmd.exe",
            "mailto:a",
        ] {
            assert!(web_url(invalid).is_none());
        }
        assert!(web_url("https://example.org/проверка").is_some());
    }
}
