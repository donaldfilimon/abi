//! Exercise the actual TLS reader and WebSocket frame buffer without Discord.

use super::*;
use crate::discord_gateway::{Gateway, GatewayConfig, GatewayTransport};
use serde_json::{Value, json};
use std::net::TcpListener;
use std::thread;

type Peer = rustls::StreamOwned<rustls::ServerConnection, TcpStream>;

fn pair() -> (DiscordTlsTransport, Peer) {
    let (cert, key, root) = super::tests::test_cert();
    let server = rustls::ServerConfig::builder()
        .with_no_client_auth()
        .with_single_cert(vec![cert], key)
        .unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let timeout = Duration::from_secs(5);
    let stream = connect_tls(
        "localhost",
        listener.local_addr().unwrap().port(),
        client_config_with_root(&root).unwrap(),
        timeout,
    )
    .unwrap();
    let (socket, _) = listener.accept().unwrap();
    socket.set_read_timeout(Some(timeout)).unwrap();
    socket.set_write_timeout(Some(timeout)).unwrap();
    let peer = Peer::new(
        rustls::ServerConnection::new(Arc::new(server)).unwrap(),
        socket,
    );
    let transport = DiscordTlsTransport {
        client: WsClient {
            stream,
            read_buf: Vec::new(),
            mask_seed: [9; 16],
        },
        token: "offline".into(),
    };
    (transport, peer)
}

fn frame(message: &str) -> Vec<u8> {
    assert!(message.len() < 126);
    let mut bytes = vec![0x81, u8::try_from(message.len()).unwrap()];
    bytes.extend_from_slice(message.as_bytes());
    bytes
}

fn receive(peer: &mut Peer, pending: &mut Vec<u8>) -> Value {
    loop {
        if let Some((Frame::Text(data), count)) =
            crate::discord_ws::try_parse_frame(pending).unwrap()
        {
            pending.drain(..count);
            return serde_json::from_slice(&data).unwrap();
        }
        let mut buf = [0; 1024];
        let n = peer.read(&mut buf).unwrap();
        assert_ne!(n, 0, "unexpected end of client stream");
        pending.extend_from_slice(&buf[..n]);
    }
}

#[test]
fn deadline_preserves_a_split_frame_across_heartbeat() {
    let (mut transport, mut peer) = pair();
    let task = thread::spawn(move || {
        let ack = frame(r#"{"op":11}"#);
        peer.write_all(&[frame("ready"), ack[..4].to_vec()].concat())
            .unwrap();
        peer.flush().unwrap();
        assert_eq!(
            receive(&mut peer, &mut Vec::new()),
            json!({"op":1,"d":null})
        );
        peer.write_all(&ack[4..]).unwrap();
        peer.flush().unwrap();
    });
    assert_eq!(transport.read_message().unwrap().as_deref(), Some("ready"));
    let until = Instant::now() + Duration::from_millis(100);
    assert_eq!(
        transport.read_until(until).unwrap(),
        GatewayRead::HeartbeatDue
    );
    assert_eq!(transport.client.read_buf.len(), 4);
    transport.send_text(r#"{"op":1,"d":null}"#).unwrap();
    assert_eq!(
        transport
            .read_until(Instant::now() + Duration::from_secs(5))
            .unwrap(),
        GatewayRead::Message(r#"{"op":11}"#.into())
    );
    task.join().unwrap();
}

#[test]
fn idle_gateway_sends_latest_sequence_and_stops_on_missing_ack() {
    let (mut transport, mut peer) = pair();
    let task = thread::spawn(move || {
        let hello = frame(r#"{"op":10,"d":{"heartbeat_interval":400}}"#);
        let dispatch = frame(r#"{"op":0,"s":42,"t":"READY","d":{}}"#);
        peer.write_all(&[hello, dispatch].concat()).unwrap();
        peer.flush().unwrap();
        let mut pending = Vec::new();
        assert_eq!(receive(&mut peer, &mut pending)["op"], 2);
        let expected = json!({"op":1,"d":42});
        assert_eq!(receive(&mut peer, &mut pending), expected);
        peer.write_all(&frame(r#"{"op":11}"#)).unwrap();
        peer.flush().unwrap();
        assert_eq!(receive(&mut peer, &mut pending), expected);
        // No ACK this time. The client must close, with no third heartbeat.
        assert_eq!(pending, [] as [u8; 0]);
        let mut buf = [0; 32];
        match peer.read(&mut buf) {
            Ok(n) => assert_eq!(n, 0),
            Err(e) => assert!(matches!(
                e.kind(),
                std::io::ErrorKind::UnexpectedEof | std::io::ErrorKind::ConnectionReset
            )),
        }
    });
    let error = Gateway::new(GatewayConfig::new("offline", true))
        .run(&mut transport, None)
        .unwrap_err();
    assert!(error.to_string().contains("heartbeat ACK"), "{error}");
    task.join().unwrap();
}
