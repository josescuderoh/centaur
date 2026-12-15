use std::collections::HashSet;
use std::env;
use std::io::{self, BufRead, Write};
use std::process::{Child, ChildStdin, Command as ProcessCommand, Stdio};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
    mpsc::{self, Receiver, RecvTimeoutError},
};
use std::thread;
use std::time::Duration;

use serde_json::{Value, json};

use self::citations::CodexCitationFilter;
use crate::otel::{TurnStatus as TelemetryTurnStatus, TurnTelemetry};
use crate::protocol::UserInput;
use crate::server::{
    BlocksCommand, BlocksState, parse_blocks_line_with_state, usage_span_input_value,
    write_blocks_error,
};
use crate::{AppServerRuntime, HarnessServerError, Result};

mod citations;

#[derive(Debug, Clone, Copy)]
pub struct CodexHarnessServer {
    fallback_model_provider: &'static str,
}

impl CodexHarnessServer {
    pub fn codex() -> Self {
        Self {
            fallback_model_provider: "openai",
        }
    }

    fn default_model(&self) -> Option<String> {
        env::var("CODEX_MODEL")
            .ok()
            .or_else(|| env::var("OPENROUTER_MODEL").ok())
            .map(|model| model.trim().to_owned())
            .filter(|model| !model.is_empty())
    }

    fn model_provider_for(&self, provider_override: Option<&str>, model: Option<&str>) -> String {
        provider_override
            .map(str::trim)
            .filter(|provider| !provider.is_empty())
            .map(str::to_owned)
            .or_else(|| {
                env::var("CODEX_MODEL_PROVIDER")
                    .ok()
                    .map(|provider| provider.trim().to_owned())
                    .filter(|provider| !provider.is_empty())
            })
            .or_else(|| {
                model
                    .map(str::trim)
                    .filter(|model| !model.is_empty())
                    .filter(|model| model.contains('/'))
                    .map(|_| "openrouter".to_string())
            })
            .or_else(|| {
                env::var("OPENROUTER_MODEL")
                    .ok()
                    .map(|model| model.trim().to_owned())
                    .filter(|model| !model.is_empty())
                    .map(|_| "openrouter".to_string())
            })
            .unwrap_or_else(|| self.fallback_model_provider.to_string())
    }
}

impl AppServerRuntime for CodexHarnessServer {
    fn run_stdio(&self) -> Result<()> {
        let bin = codex_bin();
        let mut child = ProcessCommand::new(&bin)
            .args(["app-server", "--listen", "stdio://"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|source| HarnessServerError::SpawnCodex {
                bin: bin.clone(),
                source,
            })?;

        let mut child_stdin = child
            .stdin
            .take()
            .ok_or(HarnessServerError::CodexStdinUnavailable)?;
        let _stdin_thread = thread::spawn(move || {
            let mut stdin = io::stdin().lock();
            io::copy(&mut stdin, &mut child_stdin)
        });

        let mut child_stderr = child
            .stderr
            .take()
            .ok_or(HarnessServerError::CodexStderrUnavailable)?;
        let stderr_thread = thread::spawn(move || {
            let mut stderr = io::stderr().lock();
            io::copy(&mut child_stderr, &mut stderr)
        });

        let child_stdout = child
            .stdout
            .take()
            .ok_or(HarnessServerError::CodexStdoutUnavailable)?;
        {
            let mut stdout = io::stdout().lock();
            let mut citations = CodexCitationFilter::default();
            for line in io::BufReader::new(child_stdout).lines() {
                let line = line?;
                if !line.trim().is_empty() {
                    citations.write_value(&mut stdout, &serde_json::from_str(&line)?)?;
                }
            }
            citations.finish(&mut stdout)?;
            stdout.flush()?;
        }

        let status = child.wait()?;
        let _ = stderr_thread.join();
        if !status.success() {
            return Err(HarnessServerError::CodexExited { status });
        }
        Ok(())
    }
}

pub(crate) fn run_codex_blocks_server(config: CodexHarnessServer) -> Result<()> {
    let mut codex: Option<CodexJsonRpcChild> = None;
    let mut stdout = io::stdout().lock();
    let mut request_id = 1_i64;
    let mut thread_id: Option<String> = None;
    let mut thread_model: Option<String> = None;
    // A provider change requires a fresh app-server to resume the persisted thread.
    let mut thread_provider: Option<String> = None;
    let (command_tx, command_rx) = mpsc::channel();
    let (active_turn_tx, active_turn_rx) = mpsc::channel();
    let turn_active = Arc::new(AtomicBool::new(false));

    {
        let turn_active = Arc::clone(&turn_active);
        thread::spawn(move || {
            let stdin = io::stdin();
            let mut blocks_state = BlocksState::default();
            for raw in stdin.lock().lines() {
                let Ok(line) = raw else {
                    break;
                };
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }

                match parse_blocks_line_with_state(trimmed, &mut blocks_state) {
                    Ok(BlocksCommand::Interrupt) if turn_active.load(Ordering::SeqCst) => {
                        if active_turn_tx
                            .send(CodexActiveTurnRequest::Interrupt)
                            .is_err()
                        {
                            break;
                        }
                    }
                    Ok(BlocksCommand::User {
                        input,
                        client_user_message_id,
                        trace_context,
                        ..
                    }) if turn_active.load(Ordering::SeqCst)
                        && trace_context.metadata.get("action").and_then(Value::as_str)
                            == Some("steer_active_execution") =>
                    {
                        if active_turn_tx
                            .send(CodexActiveTurnRequest::Steer {
                                input,
                                client_user_message_id,
                                traceparent: trace_context.effective_traceparent(),
                            })
                            .is_err()
                        {
                            break;
                        }
                    }
                    Ok(command @ BlocksCommand::User { .. }) => {
                        turn_active.store(true, Ordering::SeqCst);
                        if command_tx
                            .send(CodexBlocksReaderInput::Command(command))
                            .is_err()
                        {
                            break;
                        }
                    }
                    Ok(command) => {
                        if command_tx
                            .send(CodexBlocksReaderInput::Command(command))
                            .is_err()
                        {
                            break;
                        }
                    }
                    Err(error) => {
                        if command_tx
                            .send(CodexBlocksReaderInput::Error(error.to_string()))
                            .is_err()
                        {
                            break;
                        }
                    }
                }
            }
        });
    }

    while let Ok(input) = command_rx.recv() {
        match input {
            CodexBlocksReaderInput::Command(BlocksCommand::User {
                input,
                client_user_message_id,
                model,
                provider,
                reasoning,
                trace_context,
            }) => {
                crate::session_prompt::run_session_prompt_hooks(Some(&trace_context), "codex");
                let traceparent = trace_context.effective_traceparent();
                let requested_provider = provider
                    .as_deref()
                    .map(str::trim)
                    .filter(|provider| !provider.is_empty());
                // A new model without a provider takes that model's default
                // route; this is the only place the default is resolved.
                let model_changed = model
                    .as_deref()
                    .is_some_and(|model| thread_model.as_deref() != Some(model));
                let model = model
                    .or_else(|| thread_model.clone())
                    .or_else(|| config.default_model());
                let model_provider = match (requested_provider, thread_provider.as_deref()) {
                    (None, Some(pinned)) if !model_changed => pinned.to_owned(),
                    _ => config.model_provider_for(requested_provider, model.as_deref()),
                };
                let mut telemetry = TurnTelemetry::new(
                    Some(&trace_context),
                    crate::HarnessKind::Codex,
                    model.clone().unwrap_or_default(),
                    model_provider.clone(),
                    "",
                    usage_span_input_value(&input),
                );
                turn_active.store(true, Ordering::SeqCst);
                let result = (|| -> Result<()> {
                    let switching_provider = thread_provider
                        .as_deref()
                        .is_some_and(|pinned| pinned != model_provider);
                    if codex
                        .as_ref()
                        .is_some_and(|child| child.model_provider != model_provider)
                    {
                        // Codex admits resume and input only on the provider the
                        // app-server was launched with, and ignores resume overrides
                        // for a loaded thread. A fresh app-server launched on the new
                        // provider resumes its persisted history there.
                        codex = None;
                    }
                    if let Some(child) = codex.as_mut()
                        && child.child.try_wait()?.is_some()
                    {
                        codex = None;
                    }
                    if codex.is_none() {
                        let mut child = CodexJsonRpcChild::spawn(&model_provider)?;
                        initialize_codex(
                            &mut child,
                            &mut stdout,
                            &mut request_id,
                            traceparent.as_deref(),
                        )?;
                        // A relay/app-server may exit between turns while the
                        // surrounding sandbox remains healthy. Restore the
                        // current conversation before sending any new input.
                        if let Some(resume_id) = thread_id.clone() {
                            // Codex 0.166+ rejects resuming a thread on a provider
                            // other than its saved one, so a provider switch forks
                            // the conversation, history included, onto the new one.
                            let open = if switching_provider {
                                OpenThread::Fork(&resume_id)
                            } else {
                                OpenThread::Resume(&resume_id)
                            };
                            let resumed = start_or_resume_thread(
                                &mut child,
                                &mut stdout,
                                &mut request_id,
                                model.as_deref().or(thread_model.as_deref()),
                                &model_provider,
                                open,
                                traceparent.as_deref(),
                            )?;
                            if switching_provider {
                                if resumed.provider.as_deref() != Some(&model_provider) {
                                    return Err(HarnessServerError::Protocol(format!(
                                        "Codex did not switch to provider `{model_provider}`; message was not sent"
                                    )));
                                }
                                thread_id = Some(resumed.id);
                                thread_provider = Some(model_provider.clone());
                                thread_model = resumed.model;
                            } else if resumed.id != resume_id {
                                return Err(HarnessServerError::Protocol(
                                    "Codex app-server resumed a different thread".to_owned(),
                                ));
                            }
                        }
                        codex = Some(child);
                    }
                    run_codex_user_turn(
                        codex.as_mut().expect("codex initialized"),
                        &mut stdout,
                        &mut request_id,
                        &mut thread_id,
                        &mut thread_model,
                        &mut thread_provider,
                        input,
                        client_user_message_id,
                        (model, model_provider),
                        reasoning,
                        &active_turn_rx,
                        traceparent.as_deref(),
                        &mut telemetry,
                    )
                })();
                telemetry.finish(if result.is_ok() {
                    TelemetryTurnStatus::Completed
                } else {
                    TelemetryTurnStatus::Failed
                });
                turn_active.store(false, Ordering::SeqCst);
                drain_codex_active_turn_requests(&active_turn_rx);
                if let Err(error) = result {
                    if matches!(
                        error,
                        HarnessServerError::CodexTransport(_)
                            | HarnessServerError::CodexExited { .. }
                    ) {
                        // Do not replay this turn: a disconnect can happen
                        // after the server accepted it or ran tools. The next
                        // explicit user turn will start a fresh child and resume.
                        codex = None;
                    }
                    let fallback_thread_id = thread_id.as_deref().unwrap_or("codex");
                    eprintln!("Codex blocks turn failed: {error:#}");
                    write_blocks_error(&mut stdout, fallback_thread_id, "turn", error.to_string())?;
                }
            }
            CodexBlocksReaderInput::Command(BlocksCommand::Interrupt) => {
                eprintln!("Codex blocks interrupt ignored: no active turn runs");
            }
            CodexBlocksReaderInput::Command(BlocksCommand::AttachmentChunk) => {}
            CodexBlocksReaderInput::Error(error) => {
                eprintln!("invalid Codex blocks input: {error}");
                write_blocks_error(
                    &mut stdout,
                    thread_id.as_deref().unwrap_or("codex"),
                    "input",
                    error,
                )?;
            }
        }
    }

    Ok(())
}

enum CodexBlocksReaderInput {
    Command(BlocksCommand),
    Error(String),
}

enum CodexActiveTurnRequest {
    Interrupt,
    Steer {
        input: Vec<UserInput>,
        client_user_message_id: Option<String>,
        traceparent: Option<String>,
    },
}

fn drain_codex_active_turn_requests(rx: &Receiver<CodexActiveTurnRequest>) {
    while rx.try_recv().is_ok() {}
}

fn initialize_codex<W: Write>(
    codex: &mut CodexJsonRpcChild,
    stdout: &mut W,
    request_id: &mut i64,
    traceparent: Option<&str>,
) -> Result<()> {
    let initialize_id = next_request_id(request_id);
    codex.send_request(
        initialize_id,
        "initialize",
        json!({
            "clientInfo": {
                "name": "centaur-harness-server",
                "title": null,
                "version": env!("CARGO_PKG_VERSION"),
            },
            "capabilities": null,
        }),
        traceparent,
    )?;
    codex
        .read_response_or_forward(initialize_id, stdout, None, None)
        .map(|_| ())
}

#[allow(clippy::too_many_arguments)]
fn run_codex_user_turn<W: Write>(
    codex: &mut CodexJsonRpcChild,
    stdout: &mut W,
    request_id: &mut i64,
    thread_id: &mut Option<String>,
    thread_model: &mut Option<String>,
    thread_provider: &mut Option<String>,
    input: Vec<UserInput>,
    client_user_message_id: Option<String>,
    model_and_provider: (Option<String>, String),
    reasoning: Option<String>,
    active_turn_rx: &Receiver<CodexActiveTurnRequest>,
    traceparent: Option<&str>,
    telemetry: &mut TurnTelemetry,
) -> Result<()> {
    let (model, model_provider) = model_and_provider;
    if thread_id.is_none() {
        let thread = start_or_resume_thread(
            codex,
            stdout,
            request_id,
            model.as_deref(),
            &model_provider,
            OpenThread::New,
            traceparent,
        )?;
        *thread_id = Some(thread.id);
        *thread_model = thread.model;
        *thread_provider = Some(model_provider.clone());
    }
    if let Some(model) = model.as_deref() {
        *thread_model = Some(model.to_owned());
    }
    if let Some(model) = thread_model.as_deref() {
        telemetry.set_model(model);
    }
    let current_thread_id = thread_id
        .as_ref()
        .expect("thread id was initialized")
        .clone();

    let mut params = json!({
        "threadId": current_thread_id,
        "input": input,
    });
    if let Some(client_user_message_id) = client_user_message_id {
        params["clientUserMessageId"] = Value::String(client_user_message_id);
    }
    if let Some(model) = model {
        params["model"] = Value::String(model);
    }
    // Per-turn reasoning effort (codex `turn/start.effort`), parsed from the
    // `-rsn` message flag. Values match codex's ReasoningEffort enum
    // (none|minimal|low|medium|high|xhigh|max|ultra); validation happens upstream.
    if let Some(reasoning) = reasoning {
        params["effort"] = Value::String(reasoning);
    }

    // codex occasionally fails a turn at job-registration time with a transient
    // "Engine not found" 404 (its backend engine is still warming up), reported
    // as a -32602 error notification with willRetry:false. When that happens
    // before the turn has streamed any output, re-submit the same turn rather
    // than surfacing the failure: the engine registers within a second or two
    // and the resubmitted turn succeeds. Bounded by CODEX_ENGINE_RETRY_MAX
    // (default 2; set 0 to restore the old fail-fast behavior). Turns that have
    // already streamed output (or run a tool) are never retried, since
    // re-running them would duplicate output and repeat side effects.
    let max_retries = engine_retry_max();
    let mut retries = 0u32;
    let transient_policy = TransientRetryPolicy::from_env();
    let mut transient_retries = 0u32;
    let original_input = input;
    let mut client_turn_id: Option<String> = None;
    loop {
        let turn_request_id = next_request_id(request_id);
        codex.send_request(turn_request_id, "turn/start", params.clone(), traceparent)?;
        let result = codex.read_response_or_forward(
            turn_request_id,
            stdout,
            Some(&current_thread_id),
            client_turn_id.as_deref(),
        )?;
        let turn_id = result
            .pointer("/turn/id")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                HarnessServerError::Protocol("turn/start response missing turn.id".to_string())
            })?
            .to_string();
        client_turn_id.get_or_insert_with(|| turn_id.clone());
        match codex.read_until_turn_terminal(
            stdout,
            thread_id.as_deref().unwrap_or_default(),
            &turn_id,
            active_turn_rx,
            request_id,
            traceparent,
            telemetry,
        )? {
            TurnTermination::Done => return Ok(()),
            TurnTermination::RetriableEngineError { withheld } => {
                if retries >= max_retries {
                    // Out of retry budget: release the withheld `systemError`
                    // status and error so the client sees the real failure.
                    // This is also the `CODEX_ENGINE_RETRY_MAX=0` fail-fast path.
                    for value in codex.client_views(withheld) {
                        telemetry.observe_wire_value(&value);
                        codex.citations.write_value(stdout, &value)?;
                    }
                    return Ok(());
                }
                retries += 1;
                eprintln!(
                    "codex turn hit a transient engine-registration error; \
                     retrying ({retries}/{max_retries})"
                );
                thread::sleep(retry_backoff(retries));
            }
            TurnTermination::TransientProviderError {
                withheld,
                streamed,
                progressed,
            } => {
                if progressed {
                    transient_retries = 0;
                }
                if transient_retries >= transient_policy.max_retries {
                    for value in codex.client_views(withheld) {
                        telemetry.observe_wire_value(&value);
                        codex.citations.write_value(stdout, &value)?;
                    }
                    return Ok(());
                }
                transient_retries += 1;
                let delay = transient_policy.delay(transient_retries, jitter_unit());
                eprintln!(
                    "codex turn hit a transient model provider error; retrying in {}s ({}/{})",
                    delay.as_secs(),
                    transient_retries,
                    transient_policy.max_retries
                );
                let notice = provider_retry_notice(
                    withheld.last().unwrap_or(&Value::Null),
                    transient_retries,
                    transient_policy.max_retries,
                    delay,
                );
                if let Some(notice) = codex.client_view(notice) {
                    telemetry.observe_wire_value(&notice);
                    codex.citations.write_value(stdout, &notice)?;
                }
                match wait_for_provider_retry(delay, active_turn_rx) {
                    ProviderRetryWait::Interrupted => {
                        for value in codex.client_views(withheld) {
                            telemetry.observe_wire_value(&value);
                            codex.citations.write_value(stdout, &value)?;
                        }
                        return Ok(());
                    }
                    ProviderRetryWait::Elapsed { steered } => {
                        let mut next_input = if streamed {
                            vec![continuation_input()]
                        } else {
                            original_input.clone()
                        };
                        next_input.extend(steered);
                        params["input"] = json!(next_input);
                        if let Some(object) = params.as_object_mut() {
                            object.remove("clientUserMessageId");
                        }
                    }
                }
            }
        }
    }
}

struct StartedCodexThread {
    id: String,
    model: Option<String>,
    provider: Option<String>,
}

/// How to open the Codex thread a turn runs on.
#[derive(Clone, Copy)]
enum OpenThread<'a> {
    /// Start a thread, or resume `CODEX_CONTINUE_THREAD_ID` when set.
    New,
    /// Resume a thread on its saved provider.
    Resume(&'a str),
    /// Fork a thread's history onto a different provider.
    Fork(&'a str),
}

fn start_or_resume_thread<W: Write>(
    codex: &mut CodexJsonRpcChild,
    stdout: &mut W,
    request_id: &mut i64,
    model: Option<&str>,
    model_provider: &str,
    open: OpenThread<'_>,
    traceparent: Option<&str>,
) -> Result<StartedCodexThread> {
    let cwd = env::current_dir()?.display().to_string();
    let initial_resume = env::var("CODEX_CONTINUE_THREAD_ID").unwrap_or_default();
    let open = match open {
        OpenThread::New if !initial_resume.trim().is_empty() => {
            OpenThread::Resume(initial_resume.trim())
        }
        open => open,
    };
    let (method, mut params) = match open {
        OpenThread::New => (
            "thread/start",
            json!({
                "cwd": cwd,
                "approvalPolicy": "never",
                "approvalsReviewer": "user",
                "sandbox": "danger-full-access",
                "modelProvider": model_provider,
            }),
        ),
        OpenThread::Resume(thread_id) => (
            "thread/resume",
            json!({
                "threadId": thread_id.trim(),
                "cwd": cwd,
                "approvalPolicy": "never",
                "approvalsReviewer": "user",
                "sandbox": "danger-full-access",
                "modelProvider": model_provider,
                "excludeTurns": false,
            }),
        ),
        OpenThread::Fork(thread_id) => (
            "thread/fork",
            json!({
                "threadId": thread_id.trim(),
                "cwd": cwd,
                "approvalPolicy": "never",
                "approvalsReviewer": "user",
                "sandbox": "danger-full-access",
                "modelProvider": model_provider,
            }),
        ),
    };
    // Start the thread on the model its first turn runs. Without this, the
    // thread starts on config.toml's `model` and switches on its first turn,
    // and the Responses backend intermittently refuses that first request
    // with "model '…' is not enabled in …" (400).
    if let Some(model) = model {
        params["model"] = Value::String(model.to_owned());
    }
    // A custom provider can opt out of Codex's hosted `web_search` tool (e.g. a
    // self-hosted model whose endpoint rejects hosted tools). A provider switch
    // always opens the thread in a fresh app-server, so the override tracks the provider.
    if custom_provider_disables_web_search(
        env::var("CODEX_CUSTOM_PROVIDERS").ok().as_deref(),
        model_provider,
    ) {
        params["config"] = json!({ "web_search": "disabled" });
    }

    let id = next_request_id(request_id);
    codex.send_request(id, method, params, traceparent)?;
    let result = codex.read_response_or_forward(id, stdout, None, None)?;
    started_codex_thread_from_response(&result, method)
}

/// Whether a custom provider in `CODEX_CUSTOM_PROVIDERS` sets
/// `webSearch: false`. Absent, `true`, or malformed config keeps Codex's default.
fn custom_provider_disables_web_search(raw: Option<&str>, provider: &str) -> bool {
    raw.and_then(|raw| serde_json::from_str::<Value>(raw.trim()).ok())
        .and_then(|providers| providers.get(provider)?.get("webSearch")?.as_bool())
        == Some(false)
}

fn started_codex_thread_from_response(result: &Value, method: &str) -> Result<StartedCodexThread> {
    let id = result
        .pointer("/thread/id")
        .and_then(Value::as_str)
        .map(str::to_string)
        .ok_or_else(|| {
            HarnessServerError::Protocol(format!("{method} response missing thread.id"))
        })?;
    let model = result
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|model| !model.is_empty())
        .map(str::to_owned);
    let provider = result
        .get("modelProvider")
        .and_then(Value::as_str)
        .map(str::to_owned);
    Ok(StartedCodexThread {
        id,
        model,
        provider,
    })
}

struct CodexJsonRpcChild {
    child: Child,
    stdin: ChildStdin,
    stdout: Receiver<io::Result<String>>,
    citations: CodexCitationFilter,
    /// The provider this app-server was launched on. Codex 0.166+ rejects
    /// resume and input for a thread whose provider differs from it.
    model_provider: String,
    /// While a retried attempt runs under a new codex turn id, clients keep
    /// seeing the first attempt's id so they track one root turn per request.
    turn_alias: Option<TurnAlias>,
}

struct TurnAlias {
    attempt_turn_id: String,
    client_turn_id: String,
}

fn rewrite_for_client(alias: Option<&TurnAlias>, mut value: Value) -> Option<Value> {
    let Some(alias) = alias else {
        return Some(value);
    };
    let is_attempt_turn = |pointer: &str, value: &Value| {
        value.pointer(pointer).and_then(Value::as_str) == Some(alias.attempt_turn_id.as_str())
    };
    if notification_method(&value) == Some("turn/started")
        && is_attempt_turn("/params/turn/id", &value)
    {
        return None;
    }
    for pointer in ["/params/turnId", "/params/turn/id"] {
        if is_attempt_turn(pointer, &value)
            && let Some(slot) = value.pointer_mut(pointer)
        {
            *slot = Value::String(alias.client_turn_id.clone());
        }
    }
    Some(value)
}

impl CodexJsonRpcChild {
    fn spawn(model_provider: &str) -> Result<Self> {
        let bin = codex_bin();
        let mut child = ProcessCommand::new(&bin)
            .args(["app-server", "--listen", "stdio://", "-c"])
            .arg(model_provider_override(model_provider))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|source| HarnessServerError::SpawnCodex {
                bin: bin.clone(),
                source,
            })?;

        let stdin = child
            .stdin
            .take()
            .ok_or(HarnessServerError::CodexStdinUnavailable)?;
        let stdout = child
            .stdout
            .take()
            .ok_or(HarnessServerError::CodexStdoutUnavailable)?;
        let mut stderr = child
            .stderr
            .take()
            .ok_or(HarnessServerError::CodexStderrUnavailable)?;
        thread::spawn(move || {
            // Unlocked handle on purpose: this child lives across turns, so
            // holding the StderrLock for the copy's lifetime would block every
            // eprintln! in the server until the child exits.
            let mut parent_stderr = io::stderr();
            let _ = io::copy(&mut stderr, &mut parent_stderr);
        });

        let (stdout_tx, stdout_rx) = mpsc::channel();
        thread::spawn(move || {
            let reader = io::BufReader::new(stdout);
            for raw in reader.lines() {
                let should_stop = raw.is_err();
                if stdout_tx.send(raw).is_err() || should_stop {
                    break;
                }
            }
        });

        Ok(Self {
            child,
            stdin,
            stdout: stdout_rx,
            citations: CodexCitationFilter::default(),
            model_provider: model_provider.to_owned(),
            turn_alias: None,
        })
    }

    fn alias_attempt_turn(&mut self, attempt_turn_id: String, client_turn_id: String) {
        self.turn_alias = Some(TurnAlias {
            attempt_turn_id,
            client_turn_id,
        });
    }

    fn client_views(&self, values: Vec<Value>) -> Vec<Value> {
        values
            .into_iter()
            .filter_map(|value| self.client_view(value))
            .collect()
    }

    /// Rewrites a notification of a retried attempt to carry the turn id the
    /// client already knows, and drops that attempt's `turn/started`.
    fn client_view(&self, value: Value) -> Option<Value> {
        rewrite_for_client(self.turn_alias.as_ref(), value)
    }

    fn send_request(
        &mut self,
        id: i64,
        method: &str,
        params: Value,
        traceparent: Option<&str>,
    ) -> Result<()> {
        let mut payload = json!({
            "id": id,
            "method": method,
            "params": params,
        });
        if let Some(traceparent) = traceparent {
            payload["trace"] = json!({ "traceparent": traceparent });
        }
        self.write_value(&payload)
    }

    fn send_error_response(&mut self, request: &Value) -> Result<()> {
        let id = request.get("id").cloned().unwrap_or(Value::Null);
        self.write_value(&json!({
            "id": id,
            "error": {
                "code": -32000,
                "message": "Centaur blocks mode cannot service app-server client requests",
                "data": null,
            },
        }))
    }

    fn write_value(&mut self, value: &Value) -> Result<()> {
        let mut line = serde_json::to_vec(value)?;
        line.push(b'\n');
        self.stdin
            .write_all(&line)
            .and_then(|()| self.stdin.flush())
            .map_err(HarnessServerError::CodexTransport)?;
        Ok(())
    }

    fn read_response_or_forward<W: Write>(
        &mut self,
        expected_id: i64,
        stdout: &mut W,
        thread_id: Option<&str>,
        client_turn_id: Option<&str>,
    ) -> Result<Value> {
        // Notifications can precede the response that identifies the new thread
        // or turn. Buffer them until ownership is known, including on resume.
        let mut notifications = Vec::new();
        loop {
            let value = self.read_value()?;
            if is_server_request(&value) {
                self.send_error_response(&value)?;
                continue;
            }
            if response_id(&value) == Some(expected_id) {
                if let Some(error) = value.get("error") {
                    return Err(HarnessServerError::Protocol(format!(
                        "Codex app-server request {expected_id} failed: {error}"
                    )));
                }
                let result = value.get("result").cloned().unwrap_or(Value::Null);
                let thread_id = result
                    .pointer("/thread/id")
                    .and_then(Value::as_str)
                    .or(thread_id);
                let turn_id = result.pointer("/turn/id").and_then(Value::as_str);
                if let (Some(attempt), Some(client)) = (turn_id, client_turn_id)
                    && attempt != client
                {
                    self.alias_attempt_turn(attempt.to_owned(), client.to_owned());
                }
                for notification in notifications {
                    if notification_matches_scope(&notification, thread_id, turn_id)
                        && let Some(notification) = self.client_view(notification)
                    {
                        self.citations.write_value(stdout, &notification)?;
                    }
                }
                return Ok(result);
            }
            if notification_method(&value).is_some() && !is_dropped_notification(&value) {
                notifications.push(value);
            }
        }
    }

    /// Drives a codex turn to its terminal notification, forwarding events to
    /// `stdout`. If the turn fails with a transient engine-registration error
    /// before streaming any output, the error (and the `systemError` status that
    /// precedes it) are withheld and handed back via `RetriableEngineError` so
    /// the caller can either drop them and re-submit the turn, or forward them
    /// once its retry budget is spent.
    #[allow(clippy::too_many_arguments)]
    fn read_until_turn_terminal<W: Write>(
        &mut self,
        stdout: &mut W,
        thread_id: &str,
        turn_id: &str,
        active_turn_rx: &Receiver<CodexActiveTurnRequest>,
        request_id: &mut i64,
        traceparent: Option<&str>,
        telemetry: &mut TurnTelemetry,
    ) -> Result<TurnTermination> {
        let mut guard = TurnGuard::default();
        let mut interrupt_request_id = None;
        let mut steer_request_ids = HashSet::new();
        loop {
            self.forward_pending_active_turn_requests(
                active_turn_rx,
                &mut interrupt_request_id,
                &mut steer_request_ids,
                request_id,
                thread_id,
                turn_id,
                traceparent,
            )?;
            let value = match self.read_value_timeout(Duration::from_millis(50))? {
                Some(value) => value,
                None => continue,
            };
            if is_server_request(&value) {
                self.send_error_response(&value)?;
                continue;
            }
            if let Some(id) = response_id(&value) {
                if Some(id) == interrupt_request_id {
                    if let Some(error) = value.get("error") {
                        return Err(HarnessServerError::Protocol(format!(
                            "Codex app-server turn/interrupt request {id} failed: {error}"
                        )));
                    }
                    continue;
                }
                if steer_request_ids.remove(&id) {
                    if let Some(error) = value.get("error") {
                        return Err(HarnessServerError::Protocol(format!(
                            "Codex app-server turn/steer request {id} failed: {error}"
                        )));
                    }
                    continue;
                }
                continue;
            }
            if notification_method(&value).is_none()
                || !notification_matches_scope(&value, Some(thread_id), Some(turn_id))
            {
                continue;
            }
            let terminal = is_terminal_notification(&value, thread_id, turn_id);
            match guard.observe(value, terminal) {
                GuardStep::Retry(withheld) => {
                    return Ok(TurnTermination::RetriableEngineError { withheld });
                }
                GuardStep::RetryProvider {
                    withheld,
                    streamed,
                    progressed,
                } => {
                    return Ok(TurnTermination::TransientProviderError {
                        withheld,
                        streamed,
                        progressed,
                    });
                }
                GuardStep::Forward(values) => {
                    for value in self.client_views(values) {
                        telemetry.observe_wire_value(&value);
                        self.citations.write_value(stdout, &value)?;
                    }
                }
                GuardStep::ForwardThenDone(values) => {
                    for value in self.client_views(values) {
                        telemetry.observe_wire_value(&value);
                        self.citations.write_value(stdout, &value)?;
                    }
                    return Ok(TurnTermination::Done);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_pending_active_turn_requests(
        &mut self,
        active_turn_rx: &Receiver<CodexActiveTurnRequest>,
        interrupt_request_id: &mut Option<i64>,
        steer_request_ids: &mut HashSet<i64>,
        request_id: &mut i64,
        thread_id: &str,
        turn_id: &str,
        traceparent: Option<&str>,
    ) -> Result<()> {
        while let Ok(request) = active_turn_rx.try_recv() {
            match request {
                CodexActiveTurnRequest::Interrupt => {
                    if interrupt_request_id.is_some() {
                        eprintln!("Codex blocks interrupt ignored: interrupt already requested");
                        continue;
                    }
                    let id = next_request_id(request_id);
                    self.send_request(
                        id,
                        "turn/interrupt",
                        json!({
                            "threadId": thread_id,
                            "turnId": turn_id,
                        }),
                        traceparent,
                    )?;
                    *interrupt_request_id = Some(id);
                }
                CodexActiveTurnRequest::Steer {
                    input,
                    client_user_message_id,
                    traceparent: steer_traceparent,
                } => {
                    let id = next_request_id(request_id);
                    let mut params = json!({
                        "threadId": thread_id,
                        "expectedTurnId": turn_id,
                        "input": input,
                    });
                    if let Some(client_user_message_id) = client_user_message_id {
                        params["clientUserMessageId"] = Value::String(client_user_message_id);
                    }
                    self.send_request(
                        id,
                        "turn/steer",
                        params,
                        steer_traceparent.as_deref().or(traceparent),
                    )?;
                    steer_request_ids.insert(id);
                }
            }
        }
        Ok(())
    }

    fn read_value(&mut self) -> Result<Value> {
        loop {
            let line = match self.stdout.recv() {
                Ok(line) => line.map_err(HarnessServerError::CodexTransport)?,
                Err(_) => return Err(self.disconnected_stdout_error()),
            };
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            return Ok(serde_json::from_str(trimmed)?);
        }
    }

    fn read_value_timeout(&mut self, timeout: Duration) -> Result<Option<Value>> {
        loop {
            let line = match self.stdout.recv_timeout(timeout) {
                Ok(line) => line.map_err(HarnessServerError::CodexTransport)?,
                Err(RecvTimeoutError::Timeout) => return Ok(None),
                Err(RecvTimeoutError::Disconnected) => {
                    return Err(self.disconnected_stdout_error());
                }
            };
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            return Ok(Some(serde_json::from_str(trimmed)?));
        }
    }

    fn disconnected_stdout_error(&mut self) -> HarnessServerError {
        // EOF does not guarantee process exit. A relay can close its transport
        // while still running cleanup; waiting here would hang the user turn.
        match self.child.try_wait() {
            Ok(Some(status)) => HarnessServerError::CodexExited { status },
            Ok(None) => HarnessServerError::CodexTransport(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "app-server stdout closed",
            )),
            Err(error) => HarnessServerError::CodexTransport(error),
        }
    }
}

impl Drop for CodexJsonRpcChild {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Outcome of driving a single codex turn attempt.
enum TurnTermination {
    /// The turn reached a terminal state (completed, failed, or a non-retriable
    /// error); everything that needed forwarding has been forwarded.
    Done,
    /// The turn failed with a transient engine-registration error before
    /// streaming any output. The `systemError` status and error notification
    /// were withheld so the caller can drop them and re-submit the turn, or
    /// forward them once its retry budget is spent.
    RetriableEngineError { withheld: Vec<Value> },
    /// The model provider failed the turn with an error that clears on its own
    /// (rate limit, dropped stream, 5xx) after codex spent its own reconnect
    /// budget. The terminal `error` (and any deferred `systemError` status) were
    /// withheld so the caller can back off and continue the turn.
    TransientProviderError {
        withheld: Vec<Value>,
        /// The attempt produced turn output before failing.
        streamed: bool,
        /// The attempt completed a model round-trip or item before failing.
        progressed: bool,
    },
}

/// Per-turn notification filter. Sits between codex's stdout and the client so
/// a transient, output-free engine failure can be swallowed and retried without
/// the client ever seeing a `systemError`. Pulled out of the blocking read loop
/// so the decision logic is unit-testable.
#[derive(Default)]
struct TurnGuard {
    /// A `systemError` status change held back because it may be immediately
    /// followed by a retriable engine error we are going to swallow.
    pending_system_error: Option<Value>,
    /// Set once the turn streams real work (an item or a model round-trip), at
    /// which point replaying the original input is no longer safe.
    streamed: bool,
    /// Set once the turn completes an item or a model round-trip.
    progressed: bool,
}

/// What `read_until_turn_terminal` should do with the events `observe` returns.
enum GuardStep {
    /// Forward these notifications (in order) and keep reading.
    Forward(Vec<Value>),
    /// Forward these notifications (in order); the turn is then terminal.
    ForwardThenDone(Vec<Value>),
    /// Withhold these (retriable) notifications; the caller drops them and
    /// re-submits the turn, or forwards them if it is out of retry budget.
    Retry(Vec<Value>),
    /// Withhold these (transient provider failure) notifications; the caller
    /// backs off and continues the turn, or forwards them once out of budget.
    RetryProvider {
        withheld: Vec<Value>,
        streamed: bool,
        progressed: bool,
    },
}

impl TurnGuard {
    fn observe(&mut self, value: Value, terminal: bool) -> GuardStep {
        // Owned so `value` can be moved into `pending_system_error`/`out` below.
        let method = notification_method(&value).unwrap_or_default().to_owned();

        // A retriable engine error before any output: withhold it (and the
        // `systemError` status we were holding) and hand both back so the caller
        // can drop them on retry or forward them once out of budget.
        if terminal && method == "error" && !self.streamed && is_retriable_engine_error(&value) {
            let mut withheld = Vec::new();
            if let Some(status) = self.pending_system_error.take() {
                withheld.push(status);
            }
            withheld.push(value);
            return GuardStep::Retry(withheld);
        }

        if terminal && method == "error" && is_transient_provider_error(&value) {
            let mut withheld = Vec::new();
            if let Some(status) = self.pending_system_error.take() {
                withheld.push(status);
            }
            withheld.push(value);
            return GuardStep::RetryProvider {
                withheld,
                streamed: self.streamed,
                progressed: self.progressed,
            };
        }

        // We are forwarding `value`; release any held status first to preserve
        // ordering.
        let mut out = Vec::new();
        if let Some(status) = self.pending_system_error.take() {
            out.push(status);
        }

        // Defer a `systemError` status: it usually precedes the terminal error,
        // and if we end up retrying we want to drop it rather than flicker a
        // failed status at the client.
        if is_system_error_status(&value) {
            self.pending_system_error = Some(value);
            return GuardStep::Forward(out);
        }

        if streams_turn_output(&method) {
            self.streamed = true;
        }
        if records_turn_progress(&method) {
            self.progressed = true;
        }
        out.push(value);
        if terminal {
            GuardStep::ForwardThenDone(out)
        } else {
            GuardStep::Forward(out)
        }
    }
}

/// Maximum number of times a turn that hit a transient engine-registration
/// error is re-submitted. `CODEX_ENGINE_RETRY_MAX` overrides the default; `0`
/// disables retries (the historical fail-fast behavior).
fn engine_retry_max() -> u32 {
    parse_engine_retry_max(env::var("CODEX_ENGINE_RETRY_MAX").ok().as_deref())
}

fn parse_engine_retry_max(raw: Option<&str>) -> u32 {
    const DEFAULT: u32 = 2;
    raw.and_then(|raw| raw.trim().parse::<u32>().ok())
        .unwrap_or(DEFAULT)
}

/// Backoff before the `retry`-th re-submission: 500ms, 1s, 2s, ... capped at
/// 5s — long enough for a warming engine to finish registering.
fn retry_backoff(retry: u32) -> Duration {
    let shift = retry.saturating_sub(1).min(4);
    Duration::from_millis((500u64 << shift).min(5_000))
}

const TRANSIENT_RETRY_MAX_DEFAULT: u32 = 6;
const TRANSIENT_RETRY_BASE_SECS_DEFAULT: u64 = 10;
const TRANSIENT_RETRY_CAP_SECS: u64 = 120;
const TRANSIENT_RETRY_JITTER: f64 = 0.25;
const CONTINUE_PROMPT: &str = "The previous model request failed with a transient provider error \
    (rate limit or dropped stream). Your conversation history is intact. Continue the task from \
    where you left off. Do not repeat work that already completed.";

/// Backoff policy for turns that codex failed with a transient model provider
/// error after exhausting its own reconnect attempts.
/// `CENTAUR_CODEX_TRANSIENT_RETRY_MAX=0` restores the fail-fast behavior.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TransientRetryPolicy {
    max_retries: u32,
    base: Duration,
}

impl TransientRetryPolicy {
    fn from_env() -> Self {
        Self::parse(
            env::var("CENTAUR_CODEX_TRANSIENT_RETRY_MAX")
                .ok()
                .as_deref(),
            env::var("CENTAUR_CODEX_TRANSIENT_RETRY_BASE_SECS")
                .ok()
                .as_deref(),
        )
    }

    fn parse(max: Option<&str>, base_secs: Option<&str>) -> Self {
        Self {
            max_retries: max
                .and_then(|raw| raw.trim().parse::<u32>().ok())
                .unwrap_or(TRANSIENT_RETRY_MAX_DEFAULT),
            base: Duration::from_secs(
                base_secs
                    .and_then(|raw| raw.trim().parse::<u64>().ok())
                    .unwrap_or(TRANSIENT_RETRY_BASE_SECS_DEFAULT),
            ),
        }
    }

    /// Exponential delay before the `retry`-th attempt, capped, with `jitter`
    /// in `[-1, 1]` spreading sandboxes that were throttled together.
    fn delay(&self, retry: u32, jitter: f64) -> Duration {
        let exponent = retry.saturating_sub(1).min(16);
        let cap = Duration::from_secs(TRANSIENT_RETRY_CAP_SECS);
        let unjittered = self
            .base
            .saturating_mul(1u32 << exponent)
            .min(cap)
            .as_secs_f64();
        let factor = 1.0 + TRANSIENT_RETRY_JITTER * jitter.clamp(-1.0, 1.0);
        Duration::from_secs_f64(unjittered * factor)
    }
}

fn jitter_unit() -> f64 {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|elapsed| elapsed.subsec_nanos())
        .unwrap_or(0);
    f64::from(nanos % 2_001) / 1_000.0 - 1.0
}

fn continuation_input() -> UserInput {
    UserInput::Text {
        text: CONTINUE_PROMPT.to_owned(),
        text_elements: Vec::new(),
    }
}

/// Re-states a withheld terminal provider error as the non-terminal
/// `willRetry` error codex uses for its own reconnects.
fn provider_retry_notice(original: &Value, attempt: u32, max: u32, delay: Duration) -> Value {
    let error = original.pointer("/params/error");
    let message = error
        .and_then(|error| error.get("message"))
        .and_then(Value::as_str)
        .unwrap_or("model provider error");
    json!({
        "method": "error",
        "params": {
            "error": {
                "message": format!(
                    "Model provider error, retrying in {}s ({attempt}/{max})",
                    delay.as_secs()
                ),
                "codexErrorInfo": "other",
                "additionalDetails": message,
            },
            "threadId": original.pointer("/params/threadId").cloned().unwrap_or(Value::Null),
            "turnId": original.pointer("/params/turnId").cloned().unwrap_or(Value::Null),
            "willRetry": true,
        }
    })
}

enum ProviderRetryWait {
    Elapsed { steered: Vec<UserInput> },
    Interrupted,
}

/// Sleeps out a provider retry backoff without ignoring the user: an interrupt
/// abandons the retry, and steering input is folded into the continuation turn.
fn wait_for_provider_retry(
    delay: Duration,
    active_turn_rx: &Receiver<CodexActiveTurnRequest>,
) -> ProviderRetryWait {
    const POLL: Duration = Duration::from_millis(100);
    let mut steered = Vec::new();
    let mut remaining = delay;
    loop {
        while let Ok(request) = active_turn_rx.try_recv() {
            match request {
                CodexActiveTurnRequest::Interrupt => return ProviderRetryWait::Interrupted,
                CodexActiveTurnRequest::Steer { input, .. } => steered.extend(input),
            }
        }
        if remaining.is_zero() {
            return ProviderRetryWait::Elapsed { steered };
        }
        let step = remaining.min(POLL);
        thread::sleep(step);
        remaining -= step;
    }
}

const NON_TRANSIENT_ERROR_MARKERS: [&str; 6] = [
    "access denied",
    "not authorized",
    "unauthorized",
    "forbidden",
    "context window",
    "invalid",
];

const TRANSIENT_ERROR_MARKERS: [&str; 5] = [
    "stream disconnected before completion",
    "rate limit exceeded",
    "temporarily unavailable",
    "connection failed",
    "idle timeout",
];

/// True for a terminal `error` caused by the model provider throttling or
/// dropping the request, which clears without any change to the turn. Codex
/// reports these as `willRetry:false` once its own reconnect attempts run out.
fn is_transient_provider_error(value: &Value) -> bool {
    let Some(error) = value.pointer("/params/error") else {
        return false;
    };
    let text = ["message", "additionalDetails"]
        .iter()
        .filter_map(|key| error.get(*key).and_then(Value::as_str))
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase();
    if NON_TRANSIENT_ERROR_MARKERS
        .iter()
        .any(|marker| text.contains(marker))
    {
        return false;
    }
    let message_is_transient = || {
        TRANSIENT_ERROR_MARKERS
            .iter()
            .any(|marker| text.contains(marker))
    };
    match error.get("codexErrorInfo") {
        Some(Value::String(kind)) => match kind.as_str() {
            "rateLimitExceeded"
            | "serverOverloaded"
            | "internalServerError"
            | "httpConnectionFailed"
            | "responseStreamConnectionFailed"
            | "responseStreamDisconnected" => true,
            "other" => message_is_transient(),
            _ => false,
        },
        Some(Value::Object(info)) => info.keys().any(|kind| {
            matches!(
                kind.as_str(),
                "httpConnectionFailed"
                    | "responseStreamConnectionFailed"
                    | "responseStreamDisconnected"
            )
        }),
        _ => message_is_transient(),
    }
}

/// Notifications that show the model completed a round-trip or an item.
fn records_turn_progress(method: &str) -> bool {
    method == "item/completed" || method == "thread/tokenUsage/updated"
}

/// True for codex's transient "engine warming up" failure, which surfaces as a
/// -32602 error notification (`willRetry:false`) whose message ends in
/// "...status 404 Not Found: Engine not found". These resolve on resubmission;
/// other -32602s (genuine invalid params) are left untouched.
fn is_retriable_engine_error(value: &Value) -> bool {
    let Some(message) = value
        .pointer("/params/error/message")
        .and_then(Value::as_str)
    else {
        return false;
    };
    message.contains("Engine not found")
        || (message.contains("Job registration failed") && message.contains("404"))
}

/// True for a `thread/status/changed` notification reporting a `systemError`.
fn is_system_error_status(value: &Value) -> bool {
    notification_method(value) == Some("thread/status/changed")
        && value.pointer("/params/status/type").and_then(Value::as_str) == Some("systemError")
}

/// True for notifications that represent real turn progress (an item event or a
/// completed model round-trip). Once one is seen the turn can no longer be
/// transparently retried.
fn streams_turn_output(method: &str) -> bool {
    method.starts_with("item/") || method == "thread/tokenUsage/updated"
}

/// Notifications known to be unused by harness consumers.
fn is_dropped_notification(value: &Value) -> bool {
    notification_method(value) == Some("account/rateLimits/updated")
}

fn is_server_request(value: &Value) -> bool {
    value.get("id").is_some() && value.get("method").is_some()
}

fn response_id(value: &Value) -> Option<i64> {
    value.get("id").and_then(Value::as_i64)
}

fn notification_method(value: &Value) -> Option<&str> {
    if value.get("id").is_some() {
        return None;
    }
    value.get("method").and_then(Value::as_str)
}

fn error_notification_will_retry(value: &Value) -> bool {
    matches!(
        value
            .pointer("/params/willRetry")
            .or_else(|| value.get("willRetry"))
            .and_then(Value::as_bool),
        Some(true)
    )
}

fn is_terminal_notification(value: &Value, thread_id: &str, turn_id: &str) -> bool {
    match notification_method(value) {
        Some("turn/completed") | Some("turn/failed") => {
            let notification_thread = value
                .pointer("/params/threadId")
                .and_then(Value::as_str)
                .unwrap_or(thread_id);
            let notification_turn = value
                .pointer("/params/turn/id")
                .or_else(|| value.pointer("/params/turnId"))
                .and_then(Value::as_str)
                .unwrap_or(turn_id);
            notification_thread == thread_id && notification_turn == turn_id
        }
        Some("error") => !error_notification_will_retry(value),
        _ => false,
    }
}

fn next_request_id(request_id: &mut i64) -> i64 {
    let id = *request_id;
    *request_id += 1;
    id
}

/// A `-c` override selecting `provider` as the app-server's configured provider.
/// A JSON string is a valid TOML basic string, so any provider id round-trips.
fn model_provider_override(provider: &str) -> String {
    format!("model_provider={}", Value::String(provider.to_owned()))
}

fn codex_bin() -> String {
    if let Ok(bin) = env::var("CODEX_BIN") {
        return bin;
    }

    let candidates = ["codex", "/Applications/Codex.app/Contents/Resources/codex"];
    candidates
        .iter()
        .find(|bin| codex_supports_stdio_listen(bin))
        .copied()
        .unwrap_or("codex")
        .to_string()
}

fn codex_supports_stdio_listen(bin: &str) -> bool {
    let Ok(output) = ProcessCommand::new(bin)
        .args(["app-server", "--help"])
        .output()
    else {
        return false;
    };
    if !output.status.success() {
        return false;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    stdout.contains("--listen") || stderr.contains("--listen")
}

/// Only the requested thread and turn may reach the session stream. Codex
/// 0.160.1 also emits child-agent notifications on the same app-server pipe;
/// forwarding their answers or completion would close the parent execution.
fn notification_matches_scope(
    value: &Value,
    thread_id: Option<&str>,
    turn_id: Option<&str>,
) -> bool {
    let notification_thread = value
        .pointer("/params/threadId")
        .or_else(|| value.pointer("/params/thread/id"))
        .and_then(Value::as_str);
    let notification_turn = value
        .pointer("/params/turnId")
        .or_else(|| value.pointer("/params/turn/id"))
        .and_then(Value::as_str);
    notification_thread.is_none_or(|id| Some(id) == thread_id)
        && notification_turn.is_none_or(|id| Some(id) == turn_id)
}

#[cfg(test)]
mod tests {
    use super::*;

    // A non-empty explicit provider override (the `--bedrock` blocks `provider`
    // field) short-circuits before any env/model heuristic, so these assertions
    // are deterministic regardless of CODEX_MODEL_PROVIDER / OPENROUTER_MODEL.
    #[test]
    fn explicit_provider_override_wins_over_model_heuristic() {
        let codex = CodexHarnessServer::codex();
        assert_eq!(
            codex.model_provider_for(Some("amazon-bedrock"), None),
            "amazon-bedrock"
        );
        assert_eq!(
            codex.model_provider_for(Some("amazon-bedrock"), Some("anthropic/claude-fable-5")),
            "amazon-bedrock"
        );
    }

    #[test]
    fn custom_provider_web_search_reads_provider_catalog() {
        let raw = r#"{"off":{"webSearch":false},"on":{"webSearch":true},"unset":{"name":"U"},"bad":{"webSearch":"false"}}"#;
        assert!(custom_provider_disables_web_search(Some(raw), "off"));
        for provider in ["on", "unset", "bad", "openai"] {
            assert!(
                !custom_provider_disables_web_search(Some(raw), provider),
                "{provider}"
            );
        }
        assert!(!custom_provider_disables_web_search(Some("{"), "off"));
        assert!(!custom_provider_disables_web_search(None, "off"));
    }

    #[test]
    fn blank_provider_override_is_ignored() {
        // A blank override falls through to the model `/`-slug heuristic, which
        // selects openrouter — i.e. the override does not pin an empty provider.
        let codex = CodexHarnessServer::codex();
        assert_eq!(
            codex.model_provider_for(Some("   "), Some("vendor/model")),
            "openrouter"
        );
    }

    #[test]
    fn thread_start_response_retains_resolved_model() {
        let thread = started_codex_thread_from_response(
            &json!({
                "thread": {"id": "thread-1"},
                "model": "gpt-5.4"
            }),
            "thread/start",
        )
        .expect("thread metadata");

        assert_eq!(thread.id, "thread-1");
        assert_eq!(thread.model.as_deref(), Some("gpt-5.4"));
    }

    #[test]
    fn thread_start_response_without_model_remains_compatible() {
        let thread = started_codex_thread_from_response(
            &json!({"thread": {"id": "thread-1"}}),
            "thread/start",
        )
        .expect("thread metadata");

        assert_eq!(thread.id, "thread-1");
        assert_eq!(thread.model, None);
    }

    fn turn_started() -> Value {
        json!({ "method": "turn/started", "params": {} })
    }

    fn system_error_status() -> Value {
        json!({
            "method": "thread/status/changed",
            "params": { "status": { "type": "systemError" } }
        })
    }

    fn engine_error() -> Value {
        json!({
            "method": "error",
            "params": {
                "error": {
                    "codexErrorInfo": "other",
                    "message": "JSON-RPC error -32602: Job registration failed: \
                                Engine bad request: Task submission failed with status \
                                404 Not Found: Engine not found"
                },
                "willRetry": false
            }
        })
    }

    fn agent_delta() -> Value {
        json!({ "method": "item/agentMessage/delta", "params": { "delta": "hi" } })
    }

    fn rate_limits_updated() -> Value {
        json!({
            "method": "account/rateLimits/updated",
            "params": { "rateLimits": { "primary": null, "secondary": null } }
        })
    }

    /// Runs a `(notification, is_terminal)` sequence through a `TurnGuard` and
    /// returns the methods forwarded plus, when a retry is signalled, the methods
    /// withheld for the caller to drop (on retry) or forward (out of budget).
    fn drive(events: Vec<(Value, bool)>) -> (Vec<String>, Option<Vec<String>>) {
        let mut guard = TurnGuard::default();
        let mut forwarded = Vec::new();
        for (value, terminal) in events {
            match guard.observe(value, terminal) {
                GuardStep::Retry(withheld) | GuardStep::RetryProvider { withheld, .. } => {
                    return (methods(&forwarded), Some(methods(&withheld)));
                }
                GuardStep::Forward(values) => forwarded.extend(values),
                GuardStep::ForwardThenDone(values) => {
                    forwarded.extend(values);
                    return (methods(&forwarded), None);
                }
            }
        }
        (methods(&forwarded), None)
    }

    fn methods(values: &[Value]) -> Vec<String> {
        values
            .iter()
            .map(|value| value["method"].as_str().unwrap_or_default().to_string())
            .collect()
    }

    #[test]
    fn parse_engine_retry_max_defaults_and_overrides() {
        assert_eq!(parse_engine_retry_max(None), 2);
        assert_eq!(parse_engine_retry_max(Some("0")), 0);
        assert_eq!(parse_engine_retry_max(Some("5")), 5);
        assert_eq!(parse_engine_retry_max(Some("  3  ")), 3);
        // Garbage falls back to the default rather than disabling retries.
        assert_eq!(parse_engine_retry_max(Some("nope")), 2);
    }

    #[test]
    fn retry_backoff_grows_and_caps() {
        assert_eq!(retry_backoff(1).as_millis(), 500);
        assert_eq!(retry_backoff(2).as_millis(), 1_000);
        assert_eq!(retry_backoff(3).as_millis(), 2_000);
        assert_eq!(retry_backoff(99).as_millis(), 5_000);
    }

    #[test]
    fn classifies_only_the_transient_engine_error() {
        assert!(is_retriable_engine_error(&engine_error()));
        assert!(is_retriable_engine_error(&json!({
            "method": "error",
            "params": { "error": { "message": "Job registration failed: ... 404 Not Found" } }
        })));
        // A genuine invalid-params -32602 is not the warmup case.
        assert!(!is_retriable_engine_error(&json!({
            "method": "error",
            "params": { "error": { "message": "JSON-RPC error -32602: bad arguments" } }
        })));
        assert!(!is_retriable_engine_error(
            &json!({ "method": "error", "params": {} })
        ));
    }

    #[test]
    fn detects_system_error_status() {
        assert!(is_system_error_status(&system_error_status()));
        assert!(!is_system_error_status(&json!({
            "method": "thread/status/changed",
            "params": { "status": { "type": "running" } }
        })));
        assert!(!is_system_error_status(&turn_started()));
    }

    #[test]
    fn drops_only_the_rate_limits_notification() {
        assert!(is_dropped_notification(&rate_limits_updated()));
        assert!(!is_dropped_notification(&turn_started()));
        assert!(!is_dropped_notification(&json!({
            "method": "some/future/codexMethod",
            "params": {}
        })));
    }

    #[test]
    fn withholds_output_free_engine_error_for_retry() {
        // Cold engine: status + error arrive before any output, so both are
        // withheld (handed back to the caller) and a retry is signalled. The
        // withheld pair is exactly what the caller forwards once out of budget.
        let (forwarded, withheld) = drive(vec![
            (turn_started(), false),
            (system_error_status(), false),
            (engine_error(), true),
        ]);
        assert_eq!(forwarded, vec!["turn/started"]);
        assert_eq!(
            withheld,
            Some(vec![
                "thread/status/changed".to_string(),
                "error".to_string(),
            ])
        );
    }

    #[test]
    fn never_retries_after_output_streamed() {
        // The engine dropped mid-turn after streaming: retrying would duplicate
        // output, so the error is forwarded rather than withheld.
        let (forwarded, withheld) = drive(vec![
            (agent_delta(), false),
            (system_error_status(), false),
            (engine_error(), true),
        ]);
        assert_eq!(withheld, None);
        assert_eq!(
            forwarded,
            vec!["item/agentMessage/delta", "thread/status/changed", "error"]
        );
    }

    #[test]
    fn flushes_held_status_for_non_retriable_error() {
        // A non-warmup error must not lose the systemError status we deferred.
        let other_error = json!({
            "method": "error",
            "params": { "error": { "message": "boom" } }
        });
        let (forwarded, withheld) = drive(vec![
            (turn_started(), false),
            (system_error_status(), false),
            (other_error, true),
        ]);
        assert_eq!(withheld, None);
        assert_eq!(
            forwarded,
            vec!["turn/started", "thread/status/changed", "error"]
        );
    }

    #[test]
    fn retryable_error_notification_is_not_turn_terminal() {
        let retryable = json!({
            "method": "error",
            "params": {
                "error": { "message": "Reconnecting... 1/5" },
                "threadId": "thread-1",
                "turnId": "turn-1",
                "willRetry": true
            }
        });
        let exhausted = json!({
            "method": "error",
            "params": {
                "error": { "message": "Reconnecting... 5/5" },
                "threadId": "thread-1",
                "turnId": "turn-1",
                "willRetry": false
            }
        });
        assert!(!is_terminal_notification(&retryable, "thread-1", "turn-1"));
        assert!(is_terminal_notification(&exhausted, "thread-1", "turn-1"));
    }

    fn retried_attempt_alias() -> TurnAlias {
        TurnAlias {
            attempt_turn_id: "turn-2".to_owned(),
            client_turn_id: "turn-1".to_owned(),
        }
    }

    #[test]
    fn retried_attempt_notifications_carry_the_first_turn_id() {
        let alias = retried_attempt_alias();
        let delta = json!({
            "method": "item/agentMessage/delta",
            "params": { "threadId": "thread-1", "turnId": "turn-2", "delta": "x" }
        });
        let completed = json!({
            "method": "turn/completed",
            "params": { "threadId": "thread-1", "turn": { "id": "turn-2", "status": "completed" } }
        });
        let other_thread_turn = json!({
            "method": "turn/completed",
            "params": { "threadId": "child", "turn": { "id": "turn-child", "status": "completed" } }
        });

        let delta = rewrite_for_client(Some(&alias), delta).expect("delta forwarded");
        assert_eq!(delta.pointer("/params/turnId"), Some(&json!("turn-1")));
        let completed = rewrite_for_client(Some(&alias), completed).expect("completion forwarded");
        assert_eq!(completed.pointer("/params/turn/id"), Some(&json!("turn-1")));
        let untouched = rewrite_for_client(Some(&alias), other_thread_turn.clone());
        assert_eq!(untouched, Some(other_thread_turn));
    }

    #[test]
    fn retried_attempt_turn_started_is_not_forwarded() {
        let started = json!({
            "method": "turn/started",
            "params": { "threadId": "thread-1", "turn": { "id": "turn-2" } }
        });
        assert_eq!(
            rewrite_for_client(Some(&retried_attempt_alias()), started.clone()),
            None
        );
        assert_eq!(rewrite_for_client(None, started.clone()), Some(started));
    }

    fn terminal_error(info: Value, message: &str) -> Value {
        json!({
            "method": "error",
            "params": {
                "error": {
                    "codexErrorInfo": info,
                    "message": message,
                    "additionalDetails": null
                },
                "threadId": "thread-1",
                "turnId": "turn-1",
                "willRetry": false
            }
        })
    }

    fn rate_limit_error() -> Value {
        terminal_error(
            json!("rateLimitExceeded"),
            "rate limit exceeded: The service is temporarily unavailable.",
        )
    }

    #[test]
    fn classifies_transient_provider_errors() {
        assert!(is_transient_provider_error(&rate_limit_error()));
        for message in [
            "stream disconnected before completion: Incomplete response returned, reason: unknown",
            "stream disconnected before completion: idle timeout waiting for SSE",
            "stream disconnected before completion: The server had an error while processing your request. Sorry about that!",
        ] {
            assert!(
                is_transient_provider_error(&terminal_error(json!("other"), message)),
                "{message}"
            );
        }
        assert!(is_transient_provider_error(&terminal_error(
            json!({ "responseStreamDisconnected": { "httpStatusCode": null } }),
            "Reconnecting... 5/5",
        )));
    }

    #[test]
    fn does_not_classify_permanent_provider_errors() {
        assert!(!is_transient_provider_error(&terminal_error(
            json!("other"),
            "stream disconnected before completion: Access denied: web search is not authorized for this identity.",
        )));
        assert!(!is_transient_provider_error(&terminal_error(
            json!("usageLimitExceeded"),
            "You've hit your usage limit.",
        )));
        assert!(!is_transient_provider_error(&terminal_error(
            json!("other"),
            "boom"
        )));
        assert!(!is_transient_provider_error(&engine_error()));
        assert!(!is_transient_provider_error(&json!({
            "method": "error",
            "params": {}
        })));
    }

    #[test]
    fn withholds_provider_error_after_output_with_progress_flags() {
        let mut guard = TurnGuard::default();
        for event in [
            json!({ "method": "item/started", "params": {} }),
            json!({ "method": "item/completed", "params": {} }),
            system_error_status(),
        ] {
            assert!(matches!(guard.observe(event, false), GuardStep::Forward(_)));
        }
        match guard.observe(rate_limit_error(), true) {
            GuardStep::RetryProvider {
                withheld,
                streamed,
                progressed,
            } => {
                assert_eq!(methods(&withheld), vec!["thread/status/changed", "error"]);
                assert!(streamed);
                assert!(progressed);
            }
            _ => panic!("expected a provider retry"),
        }
    }

    #[test]
    fn provider_error_before_output_is_not_progress() {
        let mut guard = TurnGuard::default();
        match guard.observe(rate_limit_error(), true) {
            GuardStep::RetryProvider {
                streamed,
                progressed,
                ..
            } => {
                assert!(!streamed);
                assert!(!progressed);
            }
            _ => panic!("expected a provider retry"),
        }
    }

    #[test]
    fn permanent_error_is_forwarded_not_retried() {
        let permanent = terminal_error(
            json!("other"),
            "stream disconnected before completion: Access denied: web search is not authorized",
        );
        let (forwarded, withheld) = drive(vec![(turn_started(), false), (permanent, true)]);
        assert_eq!(withheld, None);
        assert_eq!(forwarded, vec!["turn/started", "error"]);
    }

    #[test]
    fn transient_retry_policy_parses_env_values() {
        let default = TransientRetryPolicy::parse(None, None);
        assert_eq!(default.max_retries, 6);
        assert_eq!(default.base, Duration::from_secs(10));
        let custom = TransientRetryPolicy::parse(Some(" 3 "), Some("2"));
        assert_eq!(custom.max_retries, 3);
        assert_eq!(custom.base, Duration::from_secs(2));
        assert_eq!(TransientRetryPolicy::parse(Some("0"), None).max_retries, 0);
        assert_eq!(TransientRetryPolicy::parse(Some("x"), Some("y")), default);
    }

    #[test]
    fn transient_retry_delay_doubles_caps_and_jitters() {
        let policy = TransientRetryPolicy::parse(None, None);
        assert_eq!(policy.delay(1, 0.0), Duration::from_secs(10));
        assert_eq!(policy.delay(2, 0.0), Duration::from_secs(20));
        assert_eq!(policy.delay(3, 0.0), Duration::from_secs(40));
        assert_eq!(policy.delay(4, 0.0), Duration::from_secs(80));
        assert_eq!(policy.delay(5, 0.0), Duration::from_secs(120));
        assert_eq!(policy.delay(99, 0.0), Duration::from_secs(120));
        assert_eq!(policy.delay(1, 1.0), Duration::from_millis(12_500));
        assert_eq!(policy.delay(1, -1.0), Duration::from_millis(7_500));
        assert_eq!(policy.delay(1, 9.0), policy.delay(1, 1.0));
    }

    #[test]
    fn retry_notice_is_non_terminal_and_names_the_failure() {
        let notice = provider_retry_notice(&rate_limit_error(), 2, 6, Duration::from_secs(20));
        assert!(error_notification_will_retry(&notice));
        assert!(!is_terminal_notification(&notice, "thread-1", "turn-1"));
        assert_eq!(
            notice
                .pointer("/params/error/message")
                .and_then(Value::as_str),
            Some("Model provider error, retrying in 20s (2/6)")
        );
        assert_eq!(
            notice
                .pointer("/params/error/additionalDetails")
                .and_then(Value::as_str),
            Some("rate limit exceeded: The service is temporarily unavailable.")
        );
        assert_eq!(
            notice.pointer("/params/turnId").and_then(Value::as_str),
            Some("turn-1")
        );
    }

    #[test]
    fn provider_retry_wait_honors_interrupt_and_collects_steering() {
        let (tx, rx) = mpsc::channel();
        tx.send(CodexActiveTurnRequest::Steer {
            input: vec![UserInput::Text {
                text: "also check X".to_string(),
                text_elements: Vec::new(),
            }],
            client_user_message_id: None,
            traceparent: None,
        })
        .unwrap();
        match wait_for_provider_retry(Duration::from_millis(150), &rx) {
            ProviderRetryWait::Elapsed { steered } => assert_eq!(steered.len(), 1),
            ProviderRetryWait::Interrupted => panic!("unexpected interrupt"),
        }
        tx.send(CodexActiveTurnRequest::Interrupt).unwrap();
        assert!(matches!(
            wait_for_provider_retry(Duration::from_secs(30), &rx),
            ProviderRetryWait::Interrupted
        ));
    }

    #[test]
    fn notification_scope_preserves_parent_and_global_events() {
        for params in [
            json!({}),
            json!({"threadId": "parent"}),
            json!({"thread": {"id": "parent"}}),
            json!({"threadId": "parent", "turnId": "active"}),
            json!({"threadId": "parent", "turn": {"id": "active"}}),
        ] {
            assert!(notification_matches_scope(
                &json!({"params": params}),
                Some("parent"),
                Some("active"),
            ));
        }
    }

    #[test]
    fn notification_scope_rejects_children_and_stale_turns() {
        for params in [
            json!({"threadId": "child", "turnId": "active"}),
            json!({"thread": {"id": "child"}}),
            json!({"threadId": "parent", "turnId": "previous"}),
            json!({"threadId": "parent", "turn": {"id": "previous"}}),
        ] {
            assert!(!notification_matches_scope(
                &json!({"params": params}),
                Some("parent"),
                Some("active"),
            ));
        }
        assert!(!notification_matches_scope(
            &json!({"params": {"threadId": "child"}}),
            None,
            None,
        ));
    }
}
