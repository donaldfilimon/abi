//! `abi complete` — local completion, optional SEA `--learn`, neural demo,
//! soul-network blend, and explicit live Anthropic transport.
//!
//! Ported from the local and live paths of `src/cli/handlers/complete_handlers.zig`.
//! `--live` is Anthropic-only for HTTP providers. Apple `FoundationModels`
//! (`apple-fm` + `--confirm`) uses the Swift `@c` shim when linked on arm64
//! macOS; otherwise it reports honest unavailability.
//! `--soul <file.json>` loads a `SoulLayout`, bootstraps a `[3, 8, 3]` point net,
//! and blends with keyword routing via `--soul-alpha` (default 0.5).

use std::fmt::Write as _;
use std::path::Path;

use abi_ai::{PointNeuralNetwork, SoulLayout, complete, models, route_with_soul};
use abi_connectors::{
    Client, ConnectorConfig, DefaultTransport, Provider, fm_available, fm_bridge_linked,
    fm_complete_live, fm_config, is_local_bridge_model, local_bridge_complete,
    local_bridge_complete_stream, local_bridge_endpoint, local_bridge_extract, local_bridge_health,
    sse::completion_text,
};
use abi_foundation::credentials::{self, CredentialField};
use abi_sea::{LearnLoopConfig, LearnPersistenceStatus, run_learn_loop};

use crate::app::Outcome;
use crate::util;

mod neural;
mod report;

use neural::run_neural;
use report::{MetaReport, render_local};

const USAGE: &str = "usage: abi complete [--live] [--stream] [--learn] [--neural] [--soul <file>] [--soul-alpha <0..1>] [--model <id>] [--confirm] [--] <input>  (use --learn for self-learning persistence+adaptation+recall verification)";

fn run_local(input: &str, model: &str) -> Outcome {
    let Ok(result) = complete(input, model) else {
        return Outcome::stderr("error: completion input must not be empty\n".to_owned(), 1);
    };

    let (mut store, unavailable_status) = match util::open_store_result() {
        Ok(Some(store)) => (Some(store), None),
        Ok(None) => (None, Some("no persistent WDBX path configured")),
        Err(_) => (None, Some("wdbx store open failed")),
    };
    let (persisted, qid, rid, hex, kv, vectors, blocks, status) = if let Some(store) =
        store.as_mut()
    {
        let before = store.stats();
        let query = abi_ai::text_embedding(input);
        let response = abi_ai::text_embedding(&result.output);
        let persisted_record = store
            .record_vector_pair(
                &query,
                &response,
                result.selected_profile.label(),
                abi_foundation::time::unix_ms(),
                |query_id, response_id| {
                    (
                        abi_ai::completion::metadata_key(query_id),
                        abi_ai::completion::metadata_json(input, &result, query_id, response_id),
                    )
                },
            )
            .ok();
        let after = store.stats();
        let persisted = persisted_record.is_some();
        let (qid, rid, hex) = persisted_record.map_or((None, None, None), |recorded| {
            (
                Some(recorded.query_id),
                Some(recorded.response_id),
                Some(recorded.block_hash),
            )
        });
        (
            persisted,
            qid,
            rid,
            hex,
            after.kv_entries.saturating_sub(before.kv_entries),
            after.vectors.saturating_sub(before.vectors),
            after.blocks.saturating_sub(before.blocks),
            if persisted {
                None
            } else {
                Some("wdbx write outcome unknown")
            },
        )
    } else {
        (false, None, None, None, 0, 0, 0, unavailable_status)
    };

    let text = render_local(&MetaReport {
        requested_model: &result.model,
        profile: result.selected_profile.label(),
        audit_passed: result.audit.passed,
        escore: result.audit.escore,
        audit_vetoed: result.audit.vetoed,
        persisted,
        learn: None,
        kv,
        vectors,
        blocks,
        query_id: qid,
        response_id: rid,
        block_hex: hex.as_deref(),
        wdbx_status: status,
        output: &result.output,
    });
    Outcome {
        stdout: text,
        stderr: String::new(),
        exit_code: 0,
    }
}

fn run_learn(input: &str, model: &str) -> Outcome {
    let mut store = match util::open_store_result() {
        Ok(Some(store)) => store,
        Ok(None) => {
            return Outcome::stderr(
                "error: --learn requires a persistent WDBX store (set ABI_WDBX_PATH)\n".into(),
                1,
            );
        }
        Err(_) => return Outcome::stderr("error: WDBX store open failed\n".into(), 1),
    };
    let before = store.stats();
    let Ok(learned) = run_learn_loop(
        &mut store,
        input,
        model,
        LearnLoopConfig::default(),
        abi_foundation::time::unix_ms(),
    ) else {
        return Outcome::stderr("error: completion input must not be empty\n".to_owned(), 1);
    };
    let after = store.stats();
    let result = &learned.completion;
    let persisted = learned.persisted.is_some();
    let text = render_local(&MetaReport {
        requested_model: &result.model,
        profile: result.selected_profile.label(),
        audit_passed: result.audit.passed,
        escore: result.audit.escore,
        audit_vetoed: result.audit.vetoed,
        persisted,
        learn: Some((
            learned.evidence_count,
            learned.adapted,
            match learned.persistence_status {
                LearnPersistenceStatus::Committed => "persistence+adaptation+recall",
                LearnPersistenceStatus::AuditRejected | LearnPersistenceStatus::Disabled => {
                    "adaptation-only"
                }
                LearnPersistenceStatus::OutcomeUnknown => "adaptation-only+write-unknown",
            },
        )),
        kv: after.kv_entries.saturating_sub(before.kv_entries),
        vectors: after.vectors.saturating_sub(before.vectors),
        blocks: after.blocks.saturating_sub(before.blocks),
        query_id: learned.persisted.as_ref().map(|p| p.query_vector_id),
        response_id: learned.persisted.as_ref().map(|p| p.response_vector_id),
        block_hex: learned
            .persisted
            .as_ref()
            .map(|p| p.block_hash_hex.as_str()),
        wdbx_status: match learned.persistence_status {
            LearnPersistenceStatus::Committed => None,
            LearnPersistenceStatus::Disabled => Some("learning persistence disabled"),
            LearnPersistenceStatus::AuditRejected => Some("audit rejected; learning write skipped"),
            LearnPersistenceStatus::OutcomeUnknown => Some("wdbx write outcome unknown"),
        },
        output: &result.output,
    });
    Outcome {
        stdout: text,
        stderr: String::new(),
        exit_code: 0,
    }
}

/// On-device Apple `FoundationModels` path (`--live --model apple-fm --confirm`).
///
/// Links the Swift `@c` shim (`libabi_fm_shim.dylib`) on arm64 macOS when the
/// `foundationmodels` feature is enabled. Returns an honest unavailability error
/// when the bridge is not linked or the on-device model is not ready — never a
/// fabricated reply.
fn run_fm_complete(input: &str, model: &str, confirmed: bool) -> Outcome {
    if !confirmed {
        return Outcome::stderr(
            "error: on-device apple-fm requires --confirm (e.g. `abi complete --live --model apple-fm --confirm <input>`)\n".into(),
            2,
        );
    }
    if input.trim().is_empty() {
        return Outcome::stderr("error: completion input must not be empty\n".into(), 1);
    }
    if !fm_bridge_linked() || !fm_available() {
        return Outcome::stderr(
            format!(
                "error: on-device FoundationModels unavailable for model={model}: not built with FoundationModels FFI, not running on arm64 macOS, or the on-device runtime is not reachable on this host\n"
            ),
            1,
        );
    }
    match fm_complete_live(input, fm_config()) {
        Ok(resp) => Outcome {
            stdout: format!(
                "{}\n[model={model} | provider=foundationmodels | transport=on-device | status={}]\n",
                resp.body.trim_end(),
                resp.status
            ),
            stderr: String::new(),
            exit_code: 0,
        },
        Err(err) => Outcome::stderr(
            format!("error: on-device FoundationModels request failed: {err}\n"),
            1,
        ),
    }
}

/// Stage 2: live Anthropic path behind `--live` (Zig parity).
///
/// Only anthropic-provider models are supported; the API key is read from the
/// credential store and the request crosses the explicit live transport boundary.
fn run_live_complete(input: &str, model: &str, stream: bool) -> Outcome {
    if models::provider_of(model) != models::Provider::Anthropic {
        return Outcome::stderr(
            "error: --live currently supports anthropic models only (e.g. --model fable-5)\n"
                .into(),
            2,
        );
    }

    let Ok(creds) = credentials::load() else {
        return Outcome::stderr(
            "error: failed to load credentials. Run `abi auth signin anthropic`\n".into(),
            2,
        );
    };
    let Some(secret) = creds.get(CredentialField::ANTHROPIC_API_KEY) else {
        return Outcome::stderr(
            "error: no anthropic credentials configured; run `abi auth signin anthropic`\n".into(),
            2,
        );
    };

    let config = ConnectorConfig::new(secret.expose(), "https://api.anthropic.com").live();
    let client = Client::new(Provider::Anthropic, config);
    request_live(&client, &DefaultTransport::new(), input, model, stream)
}

// Check decoded values as well as the raw output. JSON escapes can split
// a credential even when the provider echoed it in one field.
fn echoes_secret(value: &serde_json::Value, secret: &str) -> bool {
    use serde_json::Value;
    match value {
        Value::String(text) => text.contains(secret),
        Value::Array(items) => items.iter().any(|item| echoes_secret(item, secret)),
        Value::Object(fields) => fields
            .iter()
            .any(|(name, item)| name.contains(secret) || echoes_secret(item, secret)),
        _ => false,
    }
}

fn request_live(
    client: &Client,
    transport: &dyn abi_connectors::Transport,
    input: &str,
    model: &str,
    stream: bool,
) -> Outcome {
    let response = if stream {
        client.complete_stream_live(transport, model, input)
    } else {
        client.complete_live(transport, model, input)
    };
    let resp = match response {
        Ok(resp) => resp,
        Err(err) => {
            let action = if stream { "stream" } else { "request" };
            return Outcome::stderr(format!("error: anthropic live {action} failed: {err}\n"), 1);
        }
    };
    // The HTTP transport has already buffered the response. Validate it before
    // exposing any bytes. The CLI entrypoint writes the returned Outcome once.
    let invalid = || Outcome::stderr("error: invalid anthropic live response\n".into(), 1);
    let stdout = if stream {
        let Ok(mut full) = completion_text(&resp.body) else {
            return invalid();
        };
        if !full.ends_with('\n') {
            full.push('\n');
        }
        let _ = writeln!(
            full,
            "model={model} provider=anthropic transport=live stream=sse"
        );
        full
    } else {
        let Ok(body) = resp.json() else {
            return invalid();
        };
        let Some(blocks) = body["content"].as_array() else {
            return invalid();
        };
        if blocks.is_empty()
            || blocks.iter().any(|block| match block["type"].as_str() {
                Some("text") => !block["text"].is_string(),
                Some(kind) => kind.trim().is_empty(),
                None => true,
            })
            || !body["error"].is_null()
            || body["type"] == "error"
            || echoes_secret(&body, &client.config().api_key)
        {
            return invalid();
        }
        format!(
            "model={model} provider=anthropic transport=live status={}\n{}\n",
            resp.status, resp.body
        )
    };
    // Check the combined text so a value split across deltas cannot leak.
    if stdout.contains(&client.config().api_key) {
        return invalid();
    }
    Outcome {
        stdout,
        stderr: String::new(),
        exit_code: 0,
    }
}

fn run_local_bridge(input: &str, model: &str, stream: bool) -> Outcome {
    let transport = DefaultTransport::new();
    let endpoint = local_bridge_endpoint(model, None);
    if !local_bridge_health(&transport, &endpoint) {
        let mut outcome = run_local(input, model);
        outcome.stderr.insert_str(
            0,
            "warning: local inference endpoint unavailable or not loopback. Falling back to in-process router\n",
        );
        return outcome;
    }
    // Keep both requests on the same verified endpoint. Omit private path
    // and query data from the output footer.
    let origin = endpoint
        .split_once("://")
        .map_or("local", |(scheme, rest)| {
            &endpoint[..scheme.len() + 3 + rest.find(['/', '?', '#']).unwrap_or(rest.len())]
        });
    // Once dispatched, never replay the prompt or substitute an offline answer.
    let result = if stream {
        local_bridge_complete_stream(&transport, model, input, Some(&endpoint))
            .and_then(|response| completion_text(&response.body))
    } else {
        local_bridge_complete(&transport, model, input, Some(&endpoint))
            .and_then(|response| local_bridge_extract(&response.body))
    };
    let mut stdout = match result {
        Ok(text) => text,
        Err(err) => {
            let action = if stream { "stream" } else { "request" };
            return Outcome::stderr(format!("error: local bridge {action} failed: {err}\n"), 1);
        }
    };
    if !stdout.ends_with('\n') {
        stdout.push('\n');
    }
    let mode = if stream { " | stream=sse" } else { "" };
    let _ = writeln!(
        stdout,
        "[model={model} | bridge={origin} | local=true{mode}]"
    );
    Outcome {
        stdout,
        stderr: String::new(),
        exit_code: 0,
    }
}

fn run_soul(input: &str, soul_path: &str, blend_alpha: f32) -> Outcome {
    if input.trim().is_empty() {
        return Outcome::stderr("error: completion input must not be empty\n".into(), 1);
    }
    let path = Path::new(soul_path);
    let json = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(err) => {
            return Outcome::stderr(
                format!("error: failed to read soul file '{soul_path}': {err}\n"),
                1,
            );
        }
    };
    if json.len() > 64 * 1024 {
        return Outcome::stderr("error: soul file exceeds 64 KiB limit\n".into(), 2);
    }
    let layout = match SoulLayout::from_json(&json) {
        Ok(layout) => layout,
        Err(err) => {
            return Outcome::stderr(format!("error: soul layout: {err}\n"), 2);
        }
    };
    let mut net = match PointNeuralNetwork::init(&[3, 8, 3], 0.01) {
        Ok(net) => net,
        Err(err) => {
            return Outcome::stderr(format!("error: soul network init failed: {err}\n"), 1);
        }
    };
    let (loss, report) = match layout.bootstrap(&mut net) {
        Ok(v) => v,
        Err(err) => {
            return Outcome::stderr(format!("error: soul bootstrap failed: {err}\n"), 1);
        }
    };
    let body = route_with_soul(input, Some(&net), blend_alpha);
    let text = format!(
        "model=soul-net profile_route=blended soul_alpha={blend_alpha:.3} bootstrap_loss={loss:.6} pruned={} records={}\n{body}\n",
        report.pruned_count,
        layout.records.len(),
    );
    Outcome {
        stdout: text,
        stderr: String::new(),
        exit_code: 0,
    }
}

/// Parsed `abi complete` flags after the command token.
#[allow(clippy::struct_excessive_bools)]
struct CompleteRequest {
    learn: bool,
    neural: bool,
    live: bool,
    stream: bool,
    confirm: bool,
    soul_path: Option<String>,
    soul_alpha: Option<f32>,
    model: String,
    input: String,
}

#[allow(clippy::too_many_lines)]
fn parse_complete_args(args: &[String]) -> Result<CompleteRequest, Outcome> {
    let mut learn = false;
    let mut neural = false;
    let mut live = false;
    let mut stream = false;
    let mut confirm = false;
    let mut soul_path: Option<String> = None;
    let mut soul_alpha: Option<f32> = None;
    let mut model = models::DEFAULT_MODEL.to_string();
    let mut input_parts: Vec<&str> = Vec::new();
    let mut saw_separator = false;
    let mut i = 0;
    while i < args.len() {
        let token = args[i].as_str();
        if !saw_separator {
            match token {
                "--" => {
                    saw_separator = true;
                    i += 1;
                    continue;
                }
                "--learn" => {
                    learn = true;
                    i += 1;
                    continue;
                }
                "--neural" => {
                    neural = true;
                    i += 1;
                    continue;
                }
                "--live" => {
                    live = true;
                    i += 1;
                    continue;
                }
                "--stream" => {
                    stream = true;
                    i += 1;
                    continue;
                }
                "--confirm" => {
                    confirm = true;
                    i += 1;
                    continue;
                }
                "--soul" => {
                    i += 1;
                    let Some(value) = args.get(i) else {
                        return Err(Outcome::stderr(
                            "error: --soul requires a JSON file path\n".into(),
                            2,
                        ));
                    };
                    soul_path = Some(value.clone());
                    i += 1;
                    continue;
                }
                "--soul-alpha" => {
                    i += 1;
                    let Some(value) = args.get(i) else {
                        return Err(Outcome::stderr(
                            "error: --soul-alpha requires a number in [0.0, 1.0]\n".into(),
                            2,
                        ));
                    };
                    let Ok(alpha) = value.parse::<f32>() else {
                        return Err(Outcome::stderr(
                            "error: --soul-alpha must be a number in [0.0, 1.0]\n".into(),
                            2,
                        ));
                    };
                    if !(0.0..=1.0).contains(&alpha) {
                        return Err(Outcome::stderr(
                            "error: --soul-alpha must be a number in [0.0, 1.0]\n".into(),
                            2,
                        ));
                    }
                    soul_alpha = Some(alpha);
                    i += 1;
                    continue;
                }
                "--model" => {
                    i += 1;
                    let Some(value) = args.get(i) else {
                        return Err(Outcome::stderr(format!("error: {USAGE}\n"), 2));
                    };
                    model = models::canonical(value).to_string();
                    i += 1;
                    continue;
                }
                flag if flag.starts_with('-') => {
                    return Err(Outcome::stderr(format!("error: {USAGE}\n"), 2));
                }
                _ => {}
            }
        }
        input_parts.push(token);
        i += 1;
    }

    if input_parts.is_empty() {
        return Err(Outcome::stderr(format!("error: {USAGE}\n"), 2));
    }
    if soul_alpha.is_some() && soul_path.is_none() {
        return Err(Outcome::stderr(
            "error: --soul-alpha requires --soul <file>\n".into(),
            2,
        ));
    }
    if soul_path.is_some() && (neural || live || learn) {
        return Err(Outcome::stderr(
            "error: --soul cannot combine with --neural, --live, or --learn\n".into(),
            2,
        ));
    }
    if neural && (learn || live) {
        return Err(Outcome::stderr(
            "error: --neural cannot combine with --live or --learn\n".into(),
            2,
        ));
    }
    if neural && model != models::DEFAULT_MODEL {
        return Err(Outcome::stderr(
            "error: --neural is mutually exclusive with --model\n".into(),
            2,
        ));
    }
    if learn && live {
        return Err(Outcome::stderr(
            "error: --learn cannot combine with --live\n".into(),
            2,
        ));
    }
    if learn && is_local_bridge_model(&model) {
        return Err(Outcome::stderr(
            "error: --learn does not support local-bridge models\n".into(),
            2,
        ));
    }
    Ok(CompleteRequest {
        learn,
        neural,
        live,
        stream,
        confirm,
        soul_path,
        soul_alpha,
        model,
        input: input_parts.join(" "),
    })
}

/// Dispatch `abi complete …` (args after the command token).
pub(crate) fn run(args: &[String]) -> Outcome {
    let req = match parse_complete_args(args) {
        Ok(req) => req,
        Err(outcome) => return outcome,
    };
    if let Some(path) = req.soul_path {
        return run_soul(&req.input, &path, req.soul_alpha.unwrap_or(0.5));
    }
    if req.neural {
        return run_neural(&req.input);
    }
    if req.live {
        if models::provider_of(&req.model) == models::Provider::Fm {
            return run_fm_complete(&req.input, &req.model, req.confirm);
        }
        return run_live_complete(&req.input, &req.model, req.stream);
    }
    // Local OpenAI-compatible bridge (llama/ollama/mlx/…) — explicit model id.
    if is_local_bridge_model(&req.model) {
        return run_local_bridge(&req.input, &req.model, req.stream);
    }
    if req.stream {
        return Outcome::stderr(
            "error: --stream requires --live (Anthropic SSE) or a local-bridge --model id\n".into(),
            2,
        );
    }
    if req.learn {
        run_learn(&req.input, &req.model)
    } else {
        run_local(&req.input, &req.model)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_complete_prints_persona_output_without_a_store() {
        let result = complete("hello world", "claude-fable-5").unwrap();
        let text = render_local(&MetaReport {
            requested_model: &result.model,
            profile: result.selected_profile.label(),
            audit_passed: result.audit.passed,
            escore: result.audit.escore,
            audit_vetoed: result.audit.vetoed,
            persisted: false,
            learn: None,
            kv: 0,
            vectors: 0,
            blocks: 0,
            query_id: None,
            response_id: None,
            block_hex: None,
            wdbx_status: Some("no persistent WDBX path configured"),
            output: &result.output,
        });
        assert!(text.contains("requested_model=claude-fable-5"));
        assert!(text.contains("provider=local transport=in-process"));
        assert!(text.contains("generation_engine=persona-template"));
        assert!(text.contains("policy_scope=lexical-signal"));
        assert!(text.contains("profile=abbey"));
        assert!(text.contains("persisted=false"));
        assert!(text.contains("Abbey: hello world"));
    }

    #[test]
    fn local_completion_evidence_uses_one_wdbx_transaction() {
        let _guard = abi_foundation::env::lock_for_test();
        let dir = std::env::temp_dir().join(format!("abi-atomic-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        abi_foundation::env::set_override(
            abi_foundation::env::WDBX_PATH,
            &dir.display().to_string(),
        );
        abi_foundation::env::set_override(abi_foundation::env::WDBX_PERSIST, "1");
        let output = run_local("ordinary completion", "claude-fable-5");
        abi_foundation::env::clear_override(abi_foundation::env::WDBX_PATH);
        abi_foundation::env::clear_override(abi_foundation::env::WDBX_PERSIST);
        assert_eq!(output.exit_code, 0);
        assert!(output.stdout.contains("persisted=true"));
        let store = abi_wdbx::VersionedStore::open(abi_wdbx::StorePaths::new(&dir)).unwrap();
        assert_eq!(store.snapshot().committed_transactions(), 1);
        drop(store);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn rejected_learning_and_failed_local_writes_have_distinct_statuses() {
        let _guard = abi_foundation::env::lock_for_test();
        let dir = std::env::temp_dir().join(format!("abi-status-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut seeded = abi_wdbx::VersionedStore::open(abi_wdbx::StorePaths::new(&dir)).unwrap();
        seeded.put_vector(&[1.0]).unwrap();
        drop(seeded);
        abi_foundation::env::set_override(
            abi_foundation::env::WDBX_PATH,
            &dir.display().to_string(),
        );
        abi_foundation::env::set_override(abi_foundation::env::WDBX_PERSIST, "1");
        let vetoed = run_learn("this will cause harm", "claude-fable-5");
        let failed = run_local("ordinary note", "claude-fable-5");
        abi_foundation::env::clear_override(abi_foundation::env::WDBX_PATH);
        abi_foundation::env::clear_override(abi_foundation::env::WDBX_PERSIST);

        assert!(vetoed.stdout.contains("persisted=false"));
        assert!(
            vetoed
                .stdout
                .contains("wdbx_status=audit rejected; learning write skipped")
        );
        // Additional coverage for self-learn recall/adaptation reporting (even on veto path).
        assert!(vetoed.stdout.contains("learn=true"));
        assert!(vetoed.stdout.contains("evidence_count="));
        assert!(vetoed.stdout.contains("adapted="));
        assert!(failed.stdout.contains("persisted=false"));
        assert!(
            failed
                .stdout
                .contains("wdbx_status=wdbx write outcome unknown")
        );
        let reopened = abi_wdbx::VersionedStore::open(abi_wdbx::StorePaths::new(&dir)).unwrap();
        assert_eq!(reopened.snapshot().committed_transactions(), 1);
        drop(reopened);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn configured_store_open_failure_is_not_reported_as_no_store() {
        let _guard = abi_foundation::env::lock_for_test();
        let obstruction = std::env::temp_dir().join(format!(
            "abi-complete-store-obstruction-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::write(&obstruction, b"not a store directory").expect("write scratch obstruction");
        abi_foundation::env::set_override(
            abi_foundation::env::WDBX_PATH,
            &obstruction.display().to_string(),
        );
        abi_foundation::env::set_override(abi_foundation::env::WDBX_PERSIST, "1");

        let local = run_local("hello world", "claude-fable-5");
        let learn = run_learn("hello world", "claude-fable-5");
        abi_foundation::env::set_override(abi_foundation::env::WDBX_PERSIST, "0");
        let disabled = run_local("hello world", "claude-fable-5");
        let disabled_learn = run_learn("hello world", "claude-fable-5");

        abi_foundation::env::clear_override(abi_foundation::env::WDBX_PATH);
        abi_foundation::env::clear_override(abi_foundation::env::WDBX_PERSIST);
        std::fs::remove_file(&obstruction).expect("remove scratch obstruction");
        assert_eq!(local.exit_code, 0);
        assert!(local.stdout.contains("persisted=false"));
        assert!(local.stdout.contains("wdbx_status=wdbx store open failed"));
        assert!(!local.stdout.contains("no persistent WDBX path configured"));
        assert_eq!(learn.exit_code, 1);
        assert!(learn.stderr.contains("WDBX store open failed"));
        assert_eq!(disabled.exit_code, 0);
        assert!(
            disabled
                .stdout
                .contains("no persistent WDBX path configured")
        );
        // --learn now errors with a clear message (no silent fallback to local complete).
        // This is a high-value clarity improvement for the self-learning path.
        assert_eq!(disabled_learn.exit_code, 1);
        assert!(
            disabled_learn
                .stderr
                .contains("requires a persistent WDBX store")
        );
    }

    #[test]
    fn missing_input_is_a_usage_error() {
        let outcome = run(&[]);
        assert_eq!(outcome.exit_code, 2);
        assert!(outcome.stderr.contains("usage: abi complete"));
    }

    #[test]
    fn live_without_credentials_is_honest() {
        // Serialize against auth tests that also mutate CREDENTIALS_PATH_ENV.
        let _lock = abi_foundation::env::lock_for_test();
        let isolated = std::env::temp_dir().join(format!(
            "abi-complete-live-creds-{}-{}.json",
            std::process::id(),
            abi_foundation::time::unix_ms()
        ));
        std::fs::write(&isolated, "{}").expect("write empty creds");
        abi_foundation::env::set_override(
            abi_foundation::credentials::CREDENTIALS_PATH_ENV,
            &isolated.to_string_lossy(),
        );
        abi_foundation::env::set_override(abi_foundation::credentials::BACKEND_ENV, "file");
        let outcome = run(&["--live".to_owned(), "hello".to_owned()]);
        abi_foundation::env::clear_override(abi_foundation::credentials::CREDENTIALS_PATH_ENV);
        abi_foundation::env::clear_override(abi_foundation::credentials::BACKEND_ENV);
        let _ = std::fs::remove_file(&isolated);
        assert_eq!(outcome.exit_code, 2, "{}", outcome.stderr);
        assert!(
            outcome.stderr.contains("anthropic") || outcome.stderr.contains("credentials"),
            "{}",
            outcome.stderr
        );
    }

    #[test]
    fn live_rejects_non_anthropic_models() {
        let outcome = run(&[
            "--live".to_owned(),
            "--model".to_owned(),
            "gpt-5".to_owned(),
            "hello".to_owned(),
        ]);
        assert_eq!(outcome.exit_code, 2);
        assert!(outcome.stderr.contains("anthropic models only"));
    }

    #[test]
    fn apple_fm_requires_confirm() {
        let outcome = run(&[
            "--live".to_owned(),
            "--model".to_owned(),
            "apple-fm".to_owned(),
            "hello".to_owned(),
        ]);
        assert_eq!(outcome.exit_code, 2);
        assert!(outcome.stderr.contains("--confirm"));
    }

    #[test]
    fn apple_fm_with_confirm_is_honest_or_live() {
        let outcome = run(&[
            "--live".to_owned(),
            "--model".to_owned(),
            "apple-fm".to_owned(),
            "--confirm".to_owned(),
            "hello".to_owned(),
        ]);
        // On hosts without the bridge / model: exit 1 with unavailable.
        // On arm64 macOS with Apple Intelligence ready: exit 0 with on-device text.
        if outcome.exit_code == 0 {
            assert!(outcome.stdout.contains("provider=foundationmodels"));
            assert!(outcome.stdout.contains("transport=on-device"));
        } else {
            assert_eq!(outcome.exit_code, 1);
            assert!(
                outcome.stderr.contains("FoundationModels unavailable")
                    || outcome.stderr.contains("FoundationModels request failed")
            );
        }
    }

    #[test]
    fn neural_flag_runs_char_lm_demo() {
        let outcome = run(&["--neural".to_owned(), "hello".to_owned()]);
        assert_eq!(outcome.exit_code, 0, "{}", outcome.stderr);
        assert!(outcome.stdout.contains("nn-char-lm"));
        assert!(outcome.stdout.contains("neural=true"));
    }

    #[test]
    fn stream_without_live_is_usage() {
        let outcome = run(&["--stream".to_owned(), "hello".to_owned()]);
        assert_eq!(outcome.exit_code, 2);
        assert!(outcome.stderr.contains("--live"));
    }

    #[test]
    fn soul_alpha_without_soul_is_usage() {
        let outcome = run(&[
            "--soul-alpha".to_owned(),
            "0.3".to_owned(),
            "hello".to_owned(),
        ]);
        assert_eq!(outcome.exit_code, 2);
        assert!(outcome.stderr.contains("--soul"));
    }

    #[test]
    fn soul_alpha_out_of_range_is_usage() {
        let outcome = run(&[
            "--soul".to_owned(),
            "missing.json".to_owned(),
            "--soul-alpha".to_owned(),
            "1.5".to_owned(),
            "hello".to_owned(),
        ]);
        assert_eq!(outcome.exit_code, 2);
        assert!(outcome.stderr.contains("[0.0, 1.0]"));
    }

    #[test]
    fn soul_complete_bootstraps_and_routes() {
        let dir = std::env::temp_dir().join(format!(
            "abi-soul-{}-{}",
            std::process::id(),
            abi_foundation::time::unix_ms()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("soul.json");
        std::fs::write(
            &path,
            r#"[
              {"label":"empathic teaching abbey"},
              {"label":"direct expert aviva concise"},
              {"label":"orchestration governance abi"}
            ]"#,
        )
        .unwrap();
        let outcome = run(&[
            "--soul".to_owned(),
            path.to_string_lossy().into_owned(),
            "--soul-alpha".to_owned(),
            "0.6".to_owned(),
            "analyze the logical structure".to_owned(),
        ]);
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(outcome.exit_code, 0, "{}", outcome.stderr);
        assert!(outcome.stdout.contains("model=soul-net"));
        assert!(outcome.stdout.contains("soul_alpha=0.600"));
        assert!(
            outcome.stdout.contains("Abbey:")
                || outcome.stdout.contains("Aviva")
                || outcome.stdout.contains("ABI"),
            "{}",
            outcome.stdout
        );
    }
}

#[cfg(test)]
#[path = "complete/learning_tests.rs"]
mod learning_tests;

#[cfg(test)]
mod live_tests;
