//! TLS-backed WebSocket client for live Discord / Twilio paths.
//!
//! Provides:
//! - Blocking `wss://` connect via **rustls** (no external TLS proxy).
//! - WebSocket upgrade + masked client frames (reuses [`crate::discord_ws`]).
//! - An injectable stream surface so offline tests can drive TLS peers
//!   without production Discord/Twilio credentials.
//!
//! Live network calls still require real credentials and DNS; when those are
//! missing or the peer closes, errors are **disclosed** (never fabricated).

#![cfg(feature = "live")]
#![allow(clippy::module_name_repetitions)]

use crate::discord_gateway::GatewayRead;
use crate::discord_ws::{
    Frame, WsError, build_handshake_request, encode_masked_text_frame, key_b64_from_seed,
    try_parse_server_frame,
};
use base64::Engine as _;
use rustls::ClientConfig;
use rustls::pki_types::ServerName;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Errors from TLS + WebSocket connect / I/O.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TlsWsError {
    /// DNS or TCP connect failed.
    Connect(String),
    /// TLS handshake failed.
    Tls(String),
    /// WebSocket handshake / framing failed.
    Ws(String),
    /// Peer closed.
    Closed,
    /// Missing credentials / configuration for a live path.
    NotConfigured(String),
}

impl std::fmt::Display for TlsWsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Connect(m) => write!(f, "tls-ws connect: {m}"),
            Self::Tls(m) => write!(f, "tls-ws handshake: {m}"),
            Self::Ws(m) => write!(f, "tls-ws websocket: {m}"),
            Self::Closed => write!(f, "tls-ws closed"),
            Self::NotConfigured(m) => write!(f, "tls-ws not configured: {m}"),
        }
    }
}

impl std::error::Error for TlsWsError {}

impl From<WsError> for TlsWsError {
    fn from(value: WsError) -> Self {
        Self::Ws(value.to_string())
    }
}

/// Build a rustls client config trusting webpki roots (production).
#[must_use]
pub fn production_client_config() -> Arc<ClientConfig> {
    let mut root_store = rustls::RootCertStore::empty();
    root_store.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
    let config = ClientConfig::builder()
        .with_root_certificates(root_store)
        .with_no_client_auth();
    Arc::new(config)
}

/// Build a rustls client config that trusts a single custom root (tests).
pub fn client_config_with_root(der: &[u8]) -> Result<Arc<ClientConfig>, TlsWsError> {
    let mut root_store = rustls::RootCertStore::empty();
    let cert = rustls_pki_types::CertificateDer::from(der.to_vec());
    root_store
        .add(cert)
        .map_err(|e| TlsWsError::Tls(e.to_string()))?;
    let config = ClientConfig::builder()
        .with_root_certificates(root_store)
        .with_no_client_auth();
    Ok(Arc::new(config))
}

/// A connected TLS stream over TCP.
pub type TlsStream = rustls::StreamOwned<rustls::ClientConnection, TcpStream>;

/// Open a TLS connection to `host:port` using `config`.
pub fn connect_tls(
    host: &str,
    port: u16,
    config: Arc<ClientConfig>,
    timeout: Duration,
) -> Result<TlsStream, TlsWsError> {
    let server_name = ServerName::try_from(host.to_string())
        .map_err(|e| TlsWsError::Connect(format!("invalid server name: {e}")))?;
    let addr = format!("{host}:{port}");
    let mut last_err = None;
    let mut tcp = None;
    for candidate in std::net::ToSocketAddrs::to_socket_addrs(&addr)
        .map_err(|e| TlsWsError::Connect(e.to_string()))?
    {
        match TcpStream::connect_timeout(&candidate, timeout) {
            Ok(s) => {
                tcp = Some(s);
                break;
            }
            Err(e) => last_err = Some(e),
        }
    }
    let tcp = tcp.ok_or_else(|| {
        TlsWsError::Connect(match last_err {
            Some(e) => e.to_string(),
            None => format!("no addresses for {addr}"),
        })
    })?;
    tcp.set_read_timeout(Some(timeout))
        .map_err(|e| TlsWsError::Connect(e.to_string()))?;
    tcp.set_write_timeout(Some(timeout))
        .map_err(|e| TlsWsError::Connect(e.to_string()))?;
    let conn = rustls::ClientConnection::new(config, server_name)
        .map_err(|e| TlsWsError::Tls(e.to_string()))?;
    Ok(rustls::StreamOwned::new(conn, tcp))
}

/// WebSocket client over any bidirectional stream (TLS or plaintext).
pub struct WsClient<S> {
    stream: S,
    read_buf: Vec<u8>,
    /// Rolling seed used to derive a fresh 4-byte mask per client frame.
    mask_seed: [u8; 16],
}

impl<S: Read + Write> WsClient<S> {
    /// Perform the HTTP upgrade on an already-connected stream.
    pub fn handshake(
        mut stream: S,
        host: &str,
        path: &str,
        key_seed: [u8; 16],
    ) -> Result<Self, TlsWsError> {
        let key = key_b64_from_seed(key_seed);
        let request = build_handshake_request(host, path, &key);
        stream
            .write_all(request.as_bytes())
            .map_err(|e| TlsWsError::Ws(e.to_string()))?;
        stream.flush().map_err(|e| TlsWsError::Ws(e.to_string()))?;

        let mut buf = Vec::new();
        let mut tmp = [0_u8; 1024];
        loop {
            let n = stream
                .read(&mut tmp)
                .map_err(|e| TlsWsError::Ws(e.to_string()))?;
            if n == 0 {
                return Err(TlsWsError::Closed);
            }
            buf.extend_from_slice(&tmp[..n]);
            if let Some(pos) = find_header_end(&buf) {
                let headers = std::str::from_utf8(&buf[..pos]).unwrap_or("");
                validate_ws_handshake_response(headers, &key)?;
                let leftover = buf[pos..].to_vec();
                return Ok(Self {
                    stream,
                    read_buf: leftover,
                    // Seed only; each frame regenerates a mask in send paths.
                    mask_seed: key_seed,
                });
            }
            if buf.len() > 16_384 {
                return Err(TlsWsError::Ws("handshake headers too large".into()));
            }
        }
    }

    /// Send a text WebSocket frame (client-masked with a fresh per-frame mask).
    pub fn send_text(&mut self, text: &str) -> Result<(), TlsWsError> {
        let mask = next_frame_mask(&mut self.mask_seed);
        let frame = encode_masked_text_frame(text.as_bytes(), mask);
        self.stream
            .write_all(&frame)
            .map_err(|e| TlsWsError::Ws(e.to_string()))?;
        self.stream
            .flush()
            .map_err(|e| TlsWsError::Ws(e.to_string()))
    }

    /// Read the next text frame, auto-responding to pings.
    pub fn read_text(&mut self) -> Result<Option<String>, TlsWsError> {
        match self.read_text_with(|stream, buf| stream.read(buf).map(Some))? {
            GatewayRead::Message(text) => Ok(Some(text)),
            GatewayRead::Closed => Ok(None),
            GatewayRead::HeartbeatDue => unreachable!("untimed read"),
        }
    }

    // The same decoder handles timed and untimed reads. A timer interrupt
    // leaves the incomplete frame in read_buf for the following read.
    fn read_text_with(
        &mut self,
        mut read: impl FnMut(&mut S, &mut [u8]) -> std::io::Result<Option<usize>>,
    ) -> Result<GatewayRead, TlsWsError> {
        loop {
            match try_parse_server_frame(&self.read_buf)? {
                Some((Frame::Text(payload), n)) => {
                    self.read_buf.drain(..n);
                    let s = String::from_utf8(payload)
                        .map_err(|e| TlsWsError::Ws(format!("non-utf8 text: {e}")))?;
                    return Ok(GatewayRead::Message(s));
                }
                Some((Frame::Close, n)) => {
                    self.read_buf.drain(..n);
                    return Ok(GatewayRead::Closed);
                }
                Some((Frame::Ping(payload), n)) => {
                    self.read_buf.drain(..n);
                    // Client→server pong must be masked (opcode 0xA).
                    let mask = next_frame_mask(&mut self.mask_seed);
                    let mut pong = Vec::with_capacity(2 + 4 + payload.len());
                    pong.push(0x8A);
                    let len = payload.len();
                    if len < 126 {
                        pong.push(0x80 | u8::try_from(len).unwrap_or(0));
                    } else {
                        return Err(TlsWsError::Ws("oversized ping".into()));
                    }
                    pong.extend_from_slice(&mask);
                    for (i, b) in payload.iter().enumerate() {
                        pong.push(b ^ mask[i % 4]);
                    }
                    self.stream
                        .write_all(&pong)
                        .map_err(|e| TlsWsError::Ws(e.to_string()))?;
                    self.stream
                        .flush()
                        .map_err(|e| TlsWsError::Ws(e.to_string()))?;
                }
                Some((Frame::Pong(_) | Frame::Binary(_), n)) => {
                    self.read_buf.drain(..n);
                }
                None => {
                    let mut tmp = [0_u8; 4096];
                    let Some(n) = read(&mut self.stream, &mut tmp)
                        .map_err(|e| TlsWsError::Ws(e.to_string()))?
                    else {
                        return Ok(GatewayRead::HeartbeatDue);
                    };
                    if n == 0 {
                        return if self.read_buf.is_empty() {
                            Ok(GatewayRead::Closed)
                        } else {
                            Err(TlsWsError::Ws("incomplete frame at eof".into()))
                        };
                    }
                    self.read_buf.extend_from_slice(&tmp[..n]);
                }
            }
        }
    }

    /// Close the underlying stream (best-effort).
    pub fn close(mut self) {
        let _ = self.stream.flush();
    }
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n").map(|p| p + 4)
}

/// RFC 6455 handshake accept: base64(SHA1(key + GUID)).
fn expected_sec_websocket_accept(key_b64: &str) -> String {
    use sha1::{Digest, Sha1};
    const GUID: &str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
    let mut hasher = Sha1::new();
    hasher.update(key_b64.as_bytes());
    hasher.update(GUID.as_bytes());
    let digest = hasher.finalize();
    base64::engine::general_purpose::STANDARD.encode(digest)
}

fn validate_ws_handshake_response(headers: &str, key_b64: &str) -> Result<(), TlsWsError> {
    let status = headers.lines().next().unwrap_or("");
    // Status line must be HTTP/x.y 101 … — not a free substring match for "101".
    let mut parts = status.split_whitespace();
    let http = parts.next().unwrap_or("");
    let code = parts.next().unwrap_or("");
    if !http.starts_with("HTTP/") || code != "101" {
        return Err(TlsWsError::Ws(format!("handshake failed: {status}")));
    }
    let expected = expected_sec_websocket_accept(key_b64);
    let mut saw_upgrade = false;
    let mut saw_connection_upgrade = false;
    let mut saw_accept = false;
    for line in headers.lines().skip(1) {
        if line.trim().is_empty() {
            break;
        }
        let Some((name, value)) = line.split_once(':') else {
            return Err(TlsWsError::Ws("malformed handshake header".into()));
        };
        if name.eq_ignore_ascii_case("upgrade") {
            saw_upgrade |= value
                .split(',')
                .any(|token| token.trim().eq_ignore_ascii_case("websocket"));
        } else if name.eq_ignore_ascii_case("connection") {
            saw_connection_upgrade |= value
                .split(',')
                .any(|token| token.trim().eq_ignore_ascii_case("upgrade"));
        } else if name.eq_ignore_ascii_case("sec-websocket-accept") {
            if saw_accept {
                return Err(TlsWsError::Ws("duplicate Sec-WebSocket-Accept".into()));
            }
            saw_accept = true;
            if value.trim() != expected {
                return Err(TlsWsError::Ws("sec-websocket-accept mismatch".into()));
            }
        }
    }
    if !saw_upgrade {
        return Err(TlsWsError::Ws(
            "handshake missing Upgrade: websocket".into(),
        ));
    }
    if !saw_connection_upgrade {
        return Err(TlsWsError::Ws(
            "handshake missing Connection: upgrade".into(),
        ));
    }
    if !saw_accept {
        return Err(TlsWsError::Ws(
            "handshake missing Sec-WebSocket-Accept".into(),
        ));
    }
    Ok(())
}

/// Advance a rolling seed and return a fresh 4-byte frame mask.
fn next_frame_mask(seed: &mut [u8; 16]) -> [u8; 4] {
    // xorshift-style mix of the seed so successive frames differ.
    let mut x = u64::from_le_bytes(seed[0..8].try_into().unwrap_or([0; 8]));
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    seed[0..8].copy_from_slice(&x.to_le_bytes());
    let y = u64::from_le_bytes(seed[8..16].try_into().unwrap_or([0; 8])).wrapping_add(0x9E37_79B9);
    seed[8..16].copy_from_slice(&y.to_le_bytes());
    [seed[0], seed[3], seed[7], seed[11]]
}

/// Connect to a `wss://` endpoint (production roots).
pub fn connect_wss(
    host: &str,
    port: u16,
    path: &str,
    timeout: Duration,
) -> Result<WsClient<TlsStream>, TlsWsError> {
    let tls = connect_tls(host, port, production_client_config(), timeout)?;
    // RFC 6455 requires a fresh random 16-byte key per handshake.
    let mut key_seed = [0_u8; 16];
    getrandom_seed(&mut key_seed);
    WsClient::handshake(tls, host, path, key_seed)
}

/// Fill `out` with process-unique bytes (not crypto-grade; enough for WS key).
fn getrandom_seed(out: &mut [u8; 16]) {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};
    use std::time::{SystemTime, UNIX_EPOCH};
    let mut h = DefaultHasher::new();
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos())
        .hash(&mut h);
    std::thread::current().id().hash(&mut h);
    let a = h.finish().to_le_bytes();
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(1, |d| d.as_nanos().wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .hash(&mut h);
    let b = h.finish().to_le_bytes();
    out[..8].copy_from_slice(&a);
    out[8..].copy_from_slice(&b);
}

/// Live Discord gateway transport over TLS WebSocket.
pub struct DiscordTlsTransport {
    client: WsClient<TlsStream>,
    token: String,
}

impl std::fmt::Debug for DiscordTlsTransport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DiscordTlsTransport")
            .field("token_configured", &!self.token.is_empty())
            .finish_non_exhaustive()
    }
}

impl DiscordTlsTransport {
    /// Connect to Discord gateway and prepare REST token for replies.
    ///
    /// # Errors
    ///
    /// DNS/TLS/WS failures, or empty token ([`TlsWsError::NotConfigured`]).
    pub fn connect(token: &str) -> Result<Self, TlsWsError> {
        if token.is_empty() {
            return Err(TlsWsError::NotConfigured(
                "DISCORD_TOKEN / credential empty — live gateway not attempted".into(),
            ));
        }
        let client = connect_wss(
            crate::discord_ws::GATEWAY_HOST,
            443,
            crate::discord_ws::GATEWAY_PATH,
            Duration::from_secs(15),
        )?;
        Ok(Self {
            client,
            token: token.to_string(),
        })
    }
}

impl crate::discord_gateway::GatewayTransport for DiscordTlsTransport {
    fn read_message(
        &mut self,
    ) -> std::result::Result<Option<String>, crate::discord_gateway::GatewayError> {
        self.client
            .read_text()
            .map_err(|e| crate::discord_gateway::GatewayError::Transport(e.to_string()))
    }

    fn read_until(
        &mut self,
        deadline: Instant,
    ) -> Result<GatewayRead, crate::discord_gateway::GatewayError> {
        use std::io::ErrorKind;

        self.client
            .read_text_with(|stream, buf| {
                // Recompute after each partial frame and control frame. Socket
                // timeouts alone restart on every read and can starve the timer.
                loop {
                    let left = deadline.saturating_duration_since(Instant::now());
                    if left.is_zero() {
                        return Ok(None);
                    }
                    stream.sock.set_read_timeout(Some(left))?;
                    match stream.read(buf) {
                        Err(e)
                            if matches!(
                                e.kind(),
                                ErrorKind::TimedOut
                                    | ErrorKind::WouldBlock
                                    | ErrorKind::Interrupted
                            ) => {}
                        other => return other.map(Some),
                    }
                }
            })
            .map_err(|e| crate::discord_gateway::GatewayError::Transport(e.to_string()))
    }

    fn send_text(
        &mut self,
        text: &str,
    ) -> std::result::Result<(), crate::discord_gateway::GatewayError> {
        self.client
            .send_text(text)
            .map_err(|e| crate::discord_gateway::GatewayError::Transport(e.to_string()))
    }

    fn send_reply(
        &mut self,
        channel_id: &str,
        content: &str,
    ) -> std::result::Result<(), crate::discord_gateway::GatewayError> {
        // Live REST reply over HTTPS (ureq + rustls) — not WS.
        let url = format!(
            "{}/channels/{channel_id}/messages",
            crate::discord_gateway::API_BASE
        );
        let body = serde_json::json!({ "content": content }).to_string();
        // Bounded, because this runs on the gateway thread, and no redirects:
        // following one would send the bot token to another address.
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .timeout_global(Some(std::time::Duration::from_secs(30)))
            .max_redirects(0)
            .build()
            .into();
        let result = agent
            .post(&url)
            .header("Authorization", &format!("Bot {}", self.token))
            .header("Content-Type", "application/json")
            .send(&body);
        match result {
            Ok(response) if response.status().is_success() => Ok(()),
            Ok(response) => Err(crate::discord_gateway::GatewayError::Transport(format!(
                "reply was not accepted: HTTP {}",
                response.status().as_u16()
            ))),
            Err(e) => Err(crate::discord_gateway::GatewayError::Transport(
                e.to_string(),
            )),
        }
    }

    fn close(&mut self) {
        // Gateway::run borrows this transport; it may remain alive after an
        // error or bounded run. Shut down TCP now, without a blocking flush.
        let _ = self.client.stream.sock.shutdown(std::net::Shutdown::Both);
        self.client.read_buf.clear();
    }
}

/// Twilio `ConversationRelay` / media WebSocket client (TLS).
///
/// Connects to a `wss://` URL; does not invent media events when the peer is
/// unavailable.
pub struct TwilioMediaClient {
    client: WsClient<TlsStream>,
}

impl std::fmt::Debug for TwilioMediaClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TwilioMediaClient").finish_non_exhaustive()
    }
}

impl TwilioMediaClient {
    /// Connect to Twilio media / `ConversationRelay` over `wss://`.
    ///
    /// `wss_url` must be `wss://host[:port]/path`. Auth must be a non-empty
    /// `token` or `AuthToken` query value, or a non-empty `auth_token` appended
    /// as `?token=` / `&token=` when the URL has no such value.
    pub fn connect(wss_url: &str, auth_token: &str) -> Result<Self, TlsWsError> {
        let (host, port, path) = parse_wss_url(wss_url)?;
        let path = twilio_path_with_auth(path, auth_token)?;
        let client = connect_wss(&host, port, &path, Duration::from_secs(15))?;
        Ok(Self { client })
    }

    /// Send a `ConversationRelay` JSON event.
    pub fn send_event(&mut self, json: &str) -> Result<(), TlsWsError> {
        self.client.send_text(json)
    }

    /// Read next JSON text event.
    pub fn read_event(&mut self) -> Result<Option<String>, TlsWsError> {
        self.client.read_text()
    }
}

fn twilio_path_with_auth(mut path: String, auth_token: &str) -> Result<String, TlsWsError> {
    let url_has_secret = has_twilio_token(&path);
    if auth_token.is_empty() && !url_has_secret {
        return Err(TlsWsError::NotConfigured(
            "TWILIO auth missing — pass a Twilio stream URL with embedded auth or a non-empty auth_token"
                .into(),
        ));
    }
    if !auth_token.is_empty() && !url_has_secret {
        if path.contains('?') {
            path.push_str("&token=");
        } else {
            path.push_str("?token=");
        }
        append_encoded_query_value(&mut path, auth_token);
    }
    Ok(path)
}

fn append_encoded_query_value(path: &mut String, value: &str) {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    for byte in value.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            path.push(char::from(byte));
        } else {
            path.push('%');
            path.push(char::from(HEX[usize::from(byte >> 4)]));
            path.push(char::from(HEX[usize::from(byte & 0x0F)]));
        }
    }
}

fn parse_wss_url(url: &str) -> Result<(String, u16, String), TlsWsError> {
    const INVALID: &str = "invalid wss URL";
    let uri: http::Uri = url
        .parse()
        .map_err(|_| TlsWsError::Connect(INVALID.into()))?;
    if uri.scheme_str() != Some("wss") || url.contains('#') {
        return Err(TlsWsError::Connect(INVALID.into()));
    }
    let authority = uri
        .authority()
        .ok_or_else(|| TlsWsError::Connect(INVALID.into()))?;
    // A userinfo-looking prefix is not sent as Twilio authentication. Reject
    // it instead of mistaking it for a credential or a destination host.
    if authority.as_str().contains('@') || authority.host().is_empty() {
        return Err(TlsWsError::Connect(INVALID.into()));
    }
    let host = authority.host();
    let suffix = authority
        .as_str()
        .strip_prefix(host)
        .ok_or_else(|| TlsWsError::Connect(INVALID.into()))?;
    let port = if suffix.is_empty() {
        443
    } else {
        suffix
            .strip_prefix(':')
            .ok_or_else(|| TlsWsError::Connect(INVALID.into()))?
            .parse::<u16>()
            .map_err(|_| TlsWsError::Connect("invalid wss port".into()))?
    };
    let path = uri.path_and_query().map_or("/", |value| value.as_str());
    let path = if path.starts_with('?') {
        format!("/{path}")
    } else {
        path.to_string()
    };
    Ok((host.to_string(), port, path))
}

fn has_twilio_token(path: &str) -> bool {
    let Some((_, query)) = path.split_once('?') else {
        return false;
    };
    query.split('&').any(|field| {
        field.split_once('=').is_some_and(|(name, value)| {
            !value.is_empty()
                && (name.eq_ignore_ascii_case("token") || name.eq_ignore_ascii_case("AuthToken"))
        })
    })
}

/// Attempt live Discord connect; returns a disclosed error string when not configured.
pub fn try_discord_live_connect(token: Option<&str>) -> Result<DiscordTlsTransport, String> {
    let token = token.unwrap_or("");
    DiscordTlsTransport::connect(token).map_err(|e| e.to_string())
}

/// Attempt live Twilio media connect; disclosed error when not configured.
pub fn try_twilio_media_connect(
    wss_url: Option<&str>,
    auth_token: Option<&str>,
) -> Result<TwilioMediaClient, String> {
    let url = wss_url.unwrap_or("");
    let token = auth_token.unwrap_or("");
    if url.is_empty() {
        return Err(
            "tls-ws not configured: TWILIO media wss URL missing — live path not attempted".into(),
        );
    }
    TwilioMediaClient::connect(url, token).map_err(|e| e.to_string())
}

#[cfg(test)]
mod heartbeat_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use rustls::ServerConfig;
    use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};
    use std::net::TcpListener;
    use std::sync::mpsc;
    use std::thread;

    pub(super) fn test_cert() -> (CertificateDer<'static>, PrivateKeyDer<'static>, Vec<u8>) {
        let key_pair = rcgen::KeyPair::generate().expect("key");
        let cert = rcgen::CertificateParams::new(vec!["localhost".into()])
            .expect("params")
            .self_signed(&key_pair)
            .expect("cert");
        let cert_der = CertificateDer::from(cert.der().to_vec());
        let key_der = PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(key_pair.serialize_der()));
        let root_bytes = cert.der().to_vec();
        (cert_der, key_der, root_bytes)
    }

    #[test]
    fn empty_discord_token_is_disclosed_not_fabricated() {
        let err = DiscordTlsTransport::connect("").expect_err("must refuse");
        assert!(matches!(err, TlsWsError::NotConfigured(_)));
        assert!(err.to_string().contains("not attempted"));
    }

    #[test]
    fn discord_transport_close_releases_socket_before_transport_is_dropped() {
        use crate::discord_gateway::GatewayTransport;
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let tcp = TcpStream::connect(listener.local_addr().expect("address")).expect("connect");
        let (mut peer, _) = listener.accept().expect("accept");
        peer.set_read_timeout(Some(Duration::from_secs(1)))
            .expect("timeout");
        let connection = rustls::ClientConnection::new(
            production_client_config(),
            ServerName::try_from("localhost").expect("name"),
        )
        .expect("connection");
        let mut transport = DiscordTlsTransport {
            client: WsClient {
                stream: rustls::StreamOwned::new(connection, tcp),
                read_buf: Vec::new(),
                mask_seed: [0; 16],
            },
            token: "fixture".into(),
        };
        transport.close();
        transport.close();
        let mut byte = [0];
        assert_eq!(
            peer.read(&mut byte).expect("peer observes socket shutdown"),
            0
        );
        // Keep the transport alive until after the peer observes EOF.
        assert_eq!(transport.token, "fixture");
    }

    #[test]
    fn empty_twilio_token_is_disclosed() {
        let err = TwilioMediaClient::connect("wss://example.com/media", "").expect_err("refuse");
        assert!(matches!(err, TlsWsError::NotConfigured(_)));
    }

    #[test]
    fn websocket_handshake_requires_real_accept_and_exact_upgrade_headers() {
        let key = "dGhlIHNhbXBsZSBub25jZQ==";
        let accept = expected_sec_websocket_accept(key);
        let valid = format!(
            "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: keep-alive, Upgrade\r\nSec-WebSocket-Accept: {accept}\r\n\r\n"
        );
        assert!(validate_ws_handshake_response(&valid, key).is_ok());

        for invalid in [
            "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nX-Abi-Test-Peer: 1\r\n\r\n".to_string(),
            format!("HTTP/1.1 101 Switching Protocols\r\nX-Note: Upgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {accept}\r\n\r\n"),
            format!("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: keep-alive\r\nX-Note: upgrade\r\nSec-WebSocket-Accept: {accept}\r\n\r\n"),
        ] {
            assert!(validate_ws_handshake_response(&invalid, key).is_err(), "{invalid}");
        }
    }

    #[test]
    fn process_local_tls_ws_handshake_and_frame_round_trip() {
        let (cert_der, key_der, root_bytes) = test_cert();
        let server_config = ServerConfig::builder()
            .with_no_client_auth()
            .with_single_cert(vec![cert_der], key_der)
            .expect("server config");
        let server_config = Arc::new(server_config);

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let (tx, rx) = mpsc::channel::<String>();

        thread::spawn(move || {
            let (tcp, _) = listener.accept().expect("accept");
            let conn = rustls::ServerConnection::new(server_config).expect("server conn");
            let mut stream = rustls::StreamOwned::new(conn, tcp);
            // Read HTTP upgrade request
            let mut buf = Vec::new();
            let mut tmp = [0_u8; 1024];
            loop {
                let n = stream.read(&mut tmp).expect("read req");
                buf.extend_from_slice(&tmp[..n]);
                if find_header_end(&buf).is_some() {
                    break;
                }
            }
            let request = std::str::from_utf8(&buf).expect("utf8 request");
            let key = request
                .lines()
                .find_map(|line| {
                    let (name, value) = line.split_once(':')?;
                    name.eq_ignore_ascii_case("sec-websocket-key")
                        .then(|| value.trim())
                })
                .expect("websocket key");
            let accept = expected_sec_websocket_accept(key);
            let response = format!(
                "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {accept}\r\n\r\n"
            );
            stream.write_all(response.as_bytes()).expect("write 101");
            stream.flush().expect("flush");
            // Send one unmasked text frame
            let payload = br#"{"op":10,"d":{"heartbeat_interval":45000}}"#;
            let mut frame = vec![0x81, u8::try_from(payload.len()).unwrap()];
            frame.extend_from_slice(payload);
            stream.write_all(&frame).expect("write frame");
            stream.flush().expect("flush frame");
            // Read client masked frame and unmask
            let mut inbuf = Vec::new();
            loop {
                let n = stream.read(&mut tmp).expect("read client");
                if n == 0 {
                    break;
                }
                inbuf.extend_from_slice(&tmp[..n]);
                if let Ok(Some((Frame::Text(p), _))) = crate::discord_ws::try_parse_frame(&inbuf) {
                    let s = String::from_utf8_lossy(&p).into_owned();
                    let _ = tx.send(s);
                    break;
                }
            }
        });

        let config = client_config_with_root(&root_bytes).expect("client roots");
        let tls =
            connect_tls("localhost", port, config, Duration::from_secs(5)).expect("tls connect");
        let mut client = WsClient::handshake(tls, "localhost", "/?v=10&encoding=json", [9; 16])
            .expect("ws handshake");
        let hello = client.read_text().expect("read").expect("hello");
        assert!(hello.contains("heartbeat_interval"));
        client
            .send_text(r#"{"op":2,"d":{"token":"test"}}"#)
            .expect("send");
        let echoed = rx
            .recv_timeout(Duration::from_secs(5))
            .expect("server saw frame");
        assert!(echoed.contains("\"op\":2"));
    }

    #[test]
    fn parse_wss_url_defaults_port_and_path() {
        let (h, p, path) = parse_wss_url("wss://media.twilio.com/v1/stream").unwrap();
        assert_eq!(h, "media.twilio.com");
        assert_eq!(p, 443);
        assert_eq!(path, "/v1/stream");

        let (h, p, path) = parse_wss_url("wss://media.twilio.com:8443?token=abc").unwrap();
        assert_eq!(h, "media.twilio.com");
        assert_eq!(p, 8443);
        assert_eq!(path, "/?token=abc");
    }

    #[test]
    fn twilio_url_auth_requires_a_nonempty_query_value() {
        for path in [
            "/stream/token=abc",
            "/stream/@mention",
            "/stream?token=",
            "/stream?mytoken=abc",
            "/stream?hint=token=abc",
        ] {
            assert!(!has_twilio_token(path), "{path} is not auth");
        }
        for path in ["/stream?token=abc", "/stream?x=1&AuthToken=abc"] {
            assert!(has_twilio_token(path), "{path} carries auth");
        }
    }

    #[test]
    fn twilio_url_rejects_userinfo_instead_of_treating_it_as_auth() {
        let error = parse_wss_url("wss://name:secret@media.twilio.com/stream").unwrap_err();
        assert!(!error.to_string().contains("secret"));
    }

    #[test]
    fn malformed_twilio_urls_never_echo_embedded_tokens() {
        for url in [
            "ws://media.twilio.com/stream?token=private-test-token",
            "wss://media.twilio.com:bad/stream?token=private-test-token",
        ] {
            let error = try_twilio_media_connect(Some(url), None).unwrap_err();
            assert!(!error.contains("private-test-token"), "{error}");
            assert!(!error.contains(url), "{error}");
        }
    }

    #[test]
    fn at_sign_in_twilio_path_is_not_authentication() {
        assert!(matches!(
            TwilioMediaClient::connect("wss://localhost:0/stream/@mention", ""),
            Err(TlsWsError::NotConfigured(_))
        ));
    }

    #[test]
    fn supplied_twilio_token_is_one_encoded_query_value() {
        let path =
            twilio_path_with_auth("/stream?mode=live".to_string(), "a&b? c\r\nX-Injected: yes")
                .unwrap();
        assert_eq!(
            path,
            "/stream?mode=live&token=a%26b%3F%20c%0D%0AX-Injected%3A%20yes"
        );
        let request = build_handshake_request("localhost", &path, "test-key");
        assert_eq!(request.matches("\r\nX-Injected:").count(), 0);
        assert_eq!(request.matches("\r\n").count(), 7);

        assert_eq!(
            twilio_path_with_auth("/stream".to_string(), "é+%").unwrap(),
            "/stream?token=%C3%A9%2B%25"
        );
        assert_eq!(
            twilio_path_with_auth("/stream?AuthToken=existing".to_string(), "new").unwrap(),
            "/stream?AuthToken=existing"
        );
    }

    #[test]
    fn websocket_reader_rejects_oversized_frame_header_without_waiting_for_body() {
        let declared =
            u64::try_from(crate::discord_ws::MAX_SERVER_FRAME_PAYLOAD_BYTES).unwrap() + 1;
        let mut header = vec![0x81, 0x7f];
        header.extend_from_slice(&declared.to_be_bytes());
        let mut client = WsClient {
            stream: std::io::Cursor::new(header),
            read_buf: Vec::new(),
            mask_seed: [0; 16],
        };
        assert_eq!(
            client.read_text(),
            Err(TlsWsError::Ws("malformed websocket frame".into()))
        );
    }

    #[test]
    fn websocket_reader_rejects_masked_server_header_without_waiting_for_body() {
        let mut client = WsClient {
            stream: std::io::Cursor::new(vec![0x81, 0x80]),
            read_buf: Vec::new(),
            mask_seed: [0; 16],
        };
        assert_eq!(
            client.read_text(),
            Err(TlsWsError::Ws("malformed websocket frame".into()))
        );
    }
}
