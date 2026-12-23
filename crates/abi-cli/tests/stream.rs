//! A real ABI process against a disposable, loopback-only SSE server.
//! The CLI accepts the profile through `HOME` and `ABI_WDBX_PATH`.

use std::io::{BufRead as _, BufReader, Read as _, Write as _};
use std::net::{Ipv4Addr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Output, Stdio};
use std::time::{Duration, Instant};

struct Bridge {
    listener: TcpListener,
    proxy: TcpListener,
    home: PathBuf,
}

impl Drop for Bridge {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.home);
    }
}

impl Bridge {
    fn new() -> Self {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        listener.set_nonblocking(true).unwrap();
        let proxy = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        proxy.set_nonblocking(true).unwrap();
        let home = abi_foundation::temp_path::temp_file_path("abi-stream", "profile");
        std::fs::create_dir(&home).unwrap();
        Self {
            listener,
            proxy,
            home,
        }
    }

    fn request(&self, expected: &str, stream: bool) -> TcpStream {
        let deadline = Instant::now() + Duration::from_secs(5);
        let socket = loop {
            match self.listener.accept() {
                Ok((socket, _)) => break socket,
                Err(e)
                    if e.kind() == std::io::ErrorKind::WouldBlock && Instant::now() < deadline =>
                {
                    std::thread::sleep(Duration::from_millis(2));
                }
                _ => panic!("missing request {expected}"),
            }
        };
        socket.set_nonblocking(false).unwrap();
        socket
            .set_read_timeout(Some(Duration::from_secs(4)))
            .unwrap();
        let mut reader = BufReader::new(&socket);
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        assert!(line.starts_with(expected));
        let mut len = 0_usize;
        loop {
            line.clear();
            assert_ne!(reader.read_line(&mut line).unwrap(), 0);
            if line == "\r\n" {
                break;
            }
            if let Some((key, value)) = line.split_once(':')
                && key.eq_ignore_ascii_case("content-length")
            {
                len = value.trim().parse().unwrap();
            }
        }
        assert!(len < 4096);
        let mut body = vec![0; len];
        reader.read_exact(&mut body).unwrap();
        if expected.starts_with("POST") {
            let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(json["stream"].as_bool().unwrap_or(false), stream);
            assert_eq!(json["messages"][0]["content"], "fixture");
        }
        socket
    }

    fn launch(&self, stream: bool) -> Child {
        let mut command = Command::new(env!("CARGO_BIN_EXE_abi"));
        command
            .env_clear()
            .envs(
                [
                    "DYLD_FALLBACK_LIBRARY_PATH",
                    "LD_LIBRARY_PATH",
                    "PATH",
                    "SYSTEMROOT",
                ]
                .into_iter()
                .filter_map(|name| std::env::var_os(name).map(|value| (name, value))),
            )
            .env("CFFIXED_USER_HOME", &self.home)
            .env("HOME", &self.home)
            .env("ABI_WDBX_PATH", ":memory:")
            .env("ABI_WDBX_PERSIST", "0")
            .env(
                "HTTP_PROXY",
                format!("http://{}", self.proxy.local_addr().unwrap()),
            )
            .env(
                "ABI_LLAMA_CPP_ENDPOINT",
                format!("http://{}/private", self.listener.local_addr().unwrap()),
            )
            .args(["complete", "--model", "llama/fixture"]);
        if stream {
            command.arg("--stream");
        }
        command
            .arg("fixture")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap()
    }

    fn start(&self, stream: bool) -> (Child, TcpStream) {
        let child = self.launch(stream);
        self.request("GET /private/health ", stream)
            .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}")
            .unwrap();
        let mut socket = self.request("POST /private/v1/chat/completions ", stream);
        let media = if stream {
            "text/event-stream"
        } else {
            "application/json"
        };
        write!(socket, "HTTP/1.1 200 OK\r\nContent-Type: {media}\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n").unwrap();
        (child, socket)
    }

    fn finish(&self, child: Child) -> Output {
        let result = child.wait_with_output().unwrap();
        for socket in [&self.listener, &self.proxy] {
            assert_eq!(
                socket.accept().unwrap_err().kind(),
                std::io::ErrorKind::WouldBlock
            );
        }
        result
    }

    fn run(&self, body: &[u8], stream: bool) -> Output {
        let (child, mut socket) = self.start(stream);
        // Split field names, CRLF boundaries and even UTF-8 code points.
        for part in body.chunks(2) {
            write!(socket, "{:x}\r\n", part.len()).unwrap();
            socket.write_all(part).unwrap();
            socket.write_all(b"\r\n").unwrap();
        }
        socket.write_all(b"0\r\n\r\n").unwrap();
        drop(socket);
        self.finish(child)
    }

    fn assert_fresh_completion(&self) {
        let body = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"ice 🍧\"}}]}\r\n\r\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"!\"}}]}\r\n\r\n",
            "data: [DONE]\r\n\r\ndata: [DONE]\r\n\r\n",
            "data: {\"delta\":{\"text\":\"late\"}}\n\n"
        );
        let result = self.run(body.as_bytes(), true);
        assert!(result.status.success());
        assert_eq!(
            String::from_utf8(result.stdout).unwrap(),
            format!(
                "ice 🍧!\n[model=llama/fixture | bridge=http://{} | local=true | stream=sse]\n",
                self.listener.local_addr().unwrap()
            )
        );
    }
}

#[test]
fn c12_only_an_unavailable_bridge_can_fall_back_before_dispatch() {
    let bridge = Bridge::new();
    let child = bridge.launch(true);
    bridge
        .request("GET /private/health ", true)
        .write_all(b"HTTP/1.1 503 Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
        .unwrap();
    let output = bridge.finish(child);
    assert!(output.status.success());
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(text.contains("provider=local transport=in-process"));
    assert!(!text.contains("bridge=") && !text.contains("stream=sse"));
    assert!(
        String::from_utf8(output.stderr)
            .unwrap()
            .contains("Falling back")
    );
}

#[test]
fn c12_empty_or_corrupt_replies_never_get_a_success_footer() {
    let bridge = Bridge::new();
    for body in [
        &b""[..],
        b"  \r\n",
        b"HTTP 200 but unrelated content",
        b"data: [DONE]\n\n",
        b"data: {\"choices\":[{\"delta\":{\"content\":\" \"}}]}\n\ndata: [DONE]\n\n",
        b"data: {\"choices\":[{\"delta\":{\"content\":\"bad\xff\"}}]}\n\ndata: [DONE]\n\n",
    ] {
        let result = bridge.run(body, true);
        assert_eq!(result.status.code(), Some(1));
        assert_eq!(result.stdout, b"");
    }
    let result = bridge.run(br#"{"choices":[{"message":{"content":"reply"}}]}"#, false);
    assert!(result.status.success());
    assert_eq!(
        String::from_utf8(result.stdout).unwrap(),
        format!(
            "reply\n[model=llama/fixture | bridge=http://{} | local=true]\n",
            bridge.listener.local_addr().unwrap()
        )
    );
    for body in [
        r#"{"choices":[{"message":{"content":""}}]}"#,
        r#"{"error":{},"choices":[{"message":{"content":"reply"}}]}"#,
    ] {
        let result = bridge.run(body.as_bytes(), false);
        assert_eq!(result.status.code(), Some(1));
        assert_eq!(result.stdout, b"");
    }
}

#[test]
fn c12_error_after_partial_never_succeeds_or_replays() {
    let bridge = Bridge::new();
    let partial = b"data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n";
    for ending in [
        "event: error\ndata: {\"error\":\"fixture-failure\"}\n\n",
        "event: cancelled\ndata: {}\n\ndata: [DONE]\n\n",
        "data: {\"choices\":[{\"finish_reason\":\"error\"}]}\n\n",
        "data: {\"choices\":[{\"delta\":{\"content\":false}}]}\n\ndata: [DONE]\n\n",
        "data: [DONE",
        "",
    ] {
        let result = bridge.run(&[&partial[..], ending.as_bytes()].concat(), true);
        assert_eq!(result.status.code(), Some(1), "accepted {ending:?}");
        assert_eq!(result.stdout, b"");
        let diagnostic = String::from_utf8(result.stderr).unwrap();
        assert!(diagnostic.contains("error:"));
        assert!(!diagnostic.contains("partial") && !diagnostic.contains("fixture-failure"));
    }
    // Drop the connection in the middle of a chunk, before a provider marker.
    let (child, mut socket) = bridge.start(true);
    write!(socket, "{:x}\r\n", partial.len() + 5).unwrap();
    socket.write_all(partial).unwrap();
    drop(socket);
    let result = bridge.finish(child);
    assert_eq!(result.status.code(), Some(1));
    assert_eq!(result.stdout, b"");
    bridge.assert_fresh_completion();
}

#[test]
fn c12_interruption_closes_stream_and_restart_is_independent() {
    let bridge = Bridge::new();
    let (child, mut socket) = bridge.start(true);
    let chunk = b"data: {\"choices\":[{\"delta\":{\"content\":\"unfinished\"}}]}\n\n";
    write!(socket, "{:x}\r\n", chunk.len()).unwrap();
    socket.write_all(chunk).unwrap();
    socket.write_all(b"\r\n").unwrap();
    #[cfg(unix)]
    assert!(
        Command::new("/bin/kill")
            .arg("-INT")
            .arg(child.id().to_string())
            .status()
            .unwrap()
            .success()
    );
    #[cfg(not(unix))]
    let mut child = child;
    #[cfg(not(unix))]
    child.kill().unwrap();
    let cancelled = bridge.finish(child);
    assert!(!cancelled.status.success() && cancelled.stdout.is_empty());
    match socket.read(&mut [0]) {
        Ok(0) => {}
        Err(e) if e.kind() == std::io::ErrorKind::ConnectionReset => {}
        _ => panic!("client remained connected after interruption"),
    }
    bridge.assert_fresh_completion();
}
