//! C12. All request bodies and response data here are synthetic.
use super::*;
use abi_connectors::{ConnectorError, RecordingTransport, Response};
use std::io::{BufRead, BufReader, Read, Write as _};
use std::net::{Ipv4Addr, TcpListener};
use std::time::{Duration, Instant};

const FIXTURE: &str = "private-fixture-value";

#[test]
fn c12_only_an_explicit_live_flag_opts_in() {
    for args in [
        &["--confirm", "local"][..],
        &["--", "--live", "literal"],
        &["--model", "claude-fable-5", "live"],
        &["--stream", "--", "--live"],
    ] {
        let request =
            parse_complete_args(&args.iter().map(|arg| (*arg).to_owned()).collect::<Vec<_>>())
                .unwrap();
        assert!(!request.live);
    }
    let request = parse_complete_args(&["--live".into(), "prompt".into()]).unwrap();
    assert!(request.live);
}

fn reply(listener: &TcpListener, method: &str, endpoint: &str, stream: bool, payload: &str) {
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut socket = loop {
        match listener.accept() {
            Ok((socket, _)) => break socket,
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock && Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(2));
            }
            _ => panic!("expected one local connection"),
        }
    };
    socket.set_nonblocking(false).unwrap();
    socket
        .set_read_timeout(Some(Duration::from_secs(3)))
        .unwrap();
    let mut reader = BufReader::new(&socket);
    let mut line = String::new();
    reader.read_line(&mut line).unwrap();
    assert!(line.starts_with(&format!("{method} {endpoint} ")));
    let mut length = None;
    loop {
        line.clear();
        assert_ne!(reader.read_line(&mut line).unwrap(), 0);
        if line == "\r\n" {
            break;
        }
        if let Some((key, value)) = line.split_once(':')
            && key.eq_ignore_ascii_case("content-length")
        {
            length = Some(value.trim().parse::<usize>().unwrap());
        }
    }
    if method == "POST" {
        let length = length.unwrap();
        assert!(length < 4096);
        let mut body = vec![0; length];
        reader.read_exact(&mut body).unwrap();
        let request: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(request["messages"][0]["content"], "Ångström");
        assert_eq!(request["stream"].as_bool().unwrap_or(false), stream);
    }
    write!(
        socket,
        "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{payload}",
        payload.len()
    )
    .unwrap();
}

#[test]
fn c12_only_opted_in_providers_can_reach_loopback() {
    // Never inherit a process-wide proxy for the disposable wire fixture.
    const PROXIES: [&str; 6] = [
        "ALL_PROXY",
        "all_proxy",
        "HTTPS_PROXY",
        "https_proxy",
        "HTTP_PROXY",
        "http_proxy",
    ];
    if PROXIES.iter().any(|name| std::env::var_os(name).is_some()) {
        let mut child = std::process::Command::new(std::env::current_exe().unwrap());
        for name in PROXIES {
            child.env_remove(name);
        }
        let result = child
            .args([
                "--exact",
                "complete::live_tests::c12_only_opted_in_providers_can_reach_loopback",
            ])
            .output()
            .unwrap();
        assert!(
            result.status.success() && String::from_utf8_lossy(&result.stdout).contains("1 passed")
        );
        return;
    }

    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    listener.set_nonblocking(true).unwrap();
    let config = ConnectorConfig::new(
        FIXTURE,
        format!("http://{}", listener.local_addr().unwrap()),
    )
    .with_timeout_ms(3000);
    let transport = DefaultTransport::new();
    for provider in [Provider::OpenAi, Provider::Anthropic, Provider::Grok] {
        let (endpoint, input) = match provider {
            Provider::Anthropic => ("/v1/messages", "Ångström"),
            _ => (
                "/v1/chat/completions",
                r#"[{"role":"user","content":"Ångström"}]"#,
            ),
        };
        for streaming in [false, true] {
            let send = |client: Client| {
                if streaming {
                    client.complete_stream_live(&transport, "fixture", input)
                } else {
                    client.complete_live(&transport, "fixture", input)
                }
            };
            let denied = send(Client::new(provider, config.clone()));
            assert_eq!(
                denied.unwrap_err(),
                ConnectorError::LiveTransportUnavailable
            );
            assert_eq!(
                listener.accept().unwrap_err().kind(),
                std::io::ErrorKind::WouldBlock
            );
            std::thread::scope(|scope| {
                let payload = if streaming { "data: [DONE]\n\n" } else { "{}" };
                let server = scope.spawn(|| reply(&listener, "POST", endpoint, streaming, payload));
                assert_eq!(
                    send(Client::new(provider, config.clone().live()))
                        .unwrap()
                        .status,
                    200
                );
                server.join().unwrap();
            });
            assert_eq!(
                listener.accept().unwrap_err().kind(),
                std::io::ErrorKind::WouldBlock
            );
        }
    }
}

fn live_result(body: &str, streaming: bool) -> Outcome {
    let client = Client::anthropic(ConnectorConfig::new(FIXTURE, "http://127.0.0.1").live());
    let transport = RecordingTransport::new().with_response(Ok(Response::ok(body)));
    request_live(&client, &transport, "fixture", "claude-fable-5", streaming)
}

#[test]
fn c12_retains_json_output_and_classifies_failures_without_their_bodies() {
    let body = r#"{"content":[{"type":"text","text":"Ice 🍧"}]}"#;
    let rendered = live_result(body, false);
    assert_eq!(rendered.exit_code, 0);
    assert_eq!(
        rendered.stdout,
        format!("model=claude-fable-5 provider=anthropic transport=live status=200\n{body}\n")
    );
    for (status, diagnostic) in [
        (403, "authentication failed"),
        (429, "rate limited"),
        (504, "timed out"),
        (502, "invalid response"),
    ] {
        let client = Client::anthropic(ConnectorConfig::new(FIXTURE, "http://127.0.0.1").live());
        let transport = RecordingTransport::new().with_response(Ok(Response {
            status,
            body: FIXTURE.into(),
        }));
        let result = request_live(&client, &transport, "fixture", "claude-fable-5", true);
        assert_eq!(result.exit_code, 1);
        assert_eq!(result.stdout, "");
        assert!(result.stderr.contains(diagnostic) && !result.stderr.contains(FIXTURE));
        assert_eq!(transport.requests().len(), 1);
    }
}

#[test]
fn c12_provider_errors_cannot_be_reported_as_success() {
    for (body, stream) in [
        (r#"{"error":{"message":"private-fixture-value"}}"#, false),
        (
            "event: error\ndata: {\"type\":\"error\",\"error\":{}}\n\n",
            true,
        ),
        ("not json", false),
        ("data: {\"delta\":{\"text\":\"truncated\"}}\n\n", true),
    ] {
        let outcome = live_result(body, stream);
        assert_eq!(outcome.exit_code, 1);
        assert_eq!(outcome.stdout, "");
        assert!(!outcome.stderr.contains(FIXTURE));
    }
}

#[test]
fn c12_success_cannot_echo_the_credential_even_split_across_deltas() {
    for (body, stream) in [
        (
            r#"{"content":[{"type":"text","text":"private-fixture-value"}]}"#,
            false,
        ),
        (
            concat!(
                "data: {\"delta\":{\"text\":\"private-\"}}\n\n",
                "data: {\"delta\":{\"text\":\"fixture-value\"}}\n\n",
                "event: message_stop\n\n",
            ),
            true,
        ),
    ] {
        let result = live_result(body, stream);
        assert_eq!(result.exit_code, 1);
        assert!(!result.stdout.contains(FIXTURE) && !result.stderr.contains(FIXTURE));
    }
}

#[test]
fn c12_diagnostics_mask_config_headers_request_and_response() {
    let client = Client::anthropic(ConnectorConfig::new(FIXTURE, "http://127.0.0.1").live());
    let request = client
        .build_completion_request("fixture", "prompt-for-redaction", false)
        .unwrap();
    let response = Response::ok(FIXTURE);
    let rendered = format!("{client:?} {request:?} {:?} {response:?}", request.headers);
    assert!(!rendered.contains(FIXTURE) && !rendered.contains("prompt-for-redaction"));
}

#[test]
fn c12_renderer_returns_complete_output() {
    let result = live_result(
        "data: {\"delta\":{\"text\":\"visible-once\"}}\n\nevent: message_stop\n\n",
        true,
    );
    assert_eq!(result.exit_code, 0);
    assert_eq!(
        result.stdout,
        "visible-once\nmodel=claude-fable-5 provider=anthropic transport=live stream=sse\n"
    );
}

#[test]
fn c12_stream_is_printed_once_via_the_cli_outcome() {
    // main() writes the returned Outcome. Any direct writes are duplicates.
    let child = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "complete::live_tests::c12_renderer_returns_complete_output",
            "--nocapture",
        ])
        .output()
        .unwrap();
    let output = String::from_utf8(child.stdout).unwrap();
    assert!(child.status.success() && output.contains("1 passed"));
    assert!(!output.contains("visible-once"));
}

#[test]
fn c12_invalid_content_is_not_rendered() {
    for blocks in ["[null]", "[]", "[{}]", r#"[{"type":"text","text":null}]"#] {
        let body = format!(r#"{{"content":{blocks}}}"#);
        let result = live_result(&body, false);
        assert_eq!(result.exit_code, 1);
        assert_eq!(result.stdout, "");
    }
}

#[test]
fn c12_escaped_fixture_values_do_not_reach_output() {
    for body in [
        r#"{"content":[{"type":"text","text":"private-\u0066ixture-value"}]}"#,
        r#"{"content":[{"type":"text","text":"valid"}],"extra":{"nested":["priv\u0061te-fixture-value"]}}"#,
    ] {
        let result = live_result(body, false);
        assert_eq!(result.exit_code, 1);
        assert_eq!(result.stdout, "");
        assert!(!result.stderr.contains(FIXTURE));
    }
}

#[test]
fn c12_bad_stop_event_discards_earlier_text() {
    let body = concat!(
        "data: {\"delta\":{\"text\":\"partial\"}}\n\n",
        "event: message_stop\ndata: {\"error\":{\"message\":\"failure\"}}\n\n"
    );
    let result = live_result(body, true);
    assert_eq!(result.exit_code, 1);
    assert_eq!(result.stdout, "");
}
