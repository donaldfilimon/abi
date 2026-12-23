//! Server-Sent Events parsing for streaming completions.
//!
//! Ported from `src/connectors/sse_stream.zig`. Handles both provider dialects:
//!
//! - **`OpenAI`**: `data: {"choices":[{"delta":{"content":"tok"},"finish_reason":null}]}`,
//!   terminated by `data: [DONE]`.
//! - **Anthropic**: `event: content_block_delta` / `data: {"delta":{"text":"tok"}}`,
//!   terminated by `event: message_stop`.
//!
//! The Zig version passed a `*const fn (ctx: *anyopaque, ...)` plus an untyped
//! context pointer — the usual closure workaround. Here the sink is a `FnMut`, so
//! captured state needs no manual threading.

use crate::connector::{ConnectorError, Result};

/// One token delta from a stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamChunk {
    /// The token text. Empty when `done` is set.
    pub delta: String,
    /// Whether this marks the end of the stream.
    pub done: bool,
}

impl StreamChunk {
    /// A content delta.
    #[must_use]
    pub fn delta(text: impl Into<String>) -> Self {
        Self {
            delta: text.into(),
            done: false,
        }
    }

    /// The terminal marker.
    #[must_use]
    pub fn done() -> Self {
        Self {
            delta: String::new(),
            done: true,
        }
    }
}

/// Parse a complete SSE body, invoking `on_chunk` per delta.
///
/// Returns the concatenated token text. A `done` chunk is always delivered last,
/// even if the body carried no explicit terminator — callers rely on it to know
/// the stream finished rather than stalled.
///
/// `on_chunk` returning an error aborts parsing and propagates.
pub fn parse_stream<F>(body: &str, mut on_chunk: F) -> Result<String>
where
    F: FnMut(StreamChunk) -> Result<()>,
{
    let (text, _) = parse_body(body, &mut on_chunk)?;
    on_chunk(StreamChunk::done())?;
    Ok(text)
}

/// Return a complete response for a single-output consumer such as the CLI.
/// The end-of-input callback in [`parse_stream`] can also mark a truncated stream.
/// Only a successful provider terminator may commit text to the caller.
pub fn completion_text(body: &str) -> Result<String> {
    let (text, complete) = parse_body(body, &mut |_| Ok(()))?;
    if !complete || text.trim().is_empty() {
        return Err(ConnectorError::InvalidResponse);
    }
    Ok(text)
}

fn parse_body<F>(body: &str, on_chunk: &mut F) -> Result<(String, bool)>
where
    F: FnMut(StreamChunk) -> Result<()>,
{
    if body.len() > crate::transport::MAX_RESPONSE_BYTES {
        return Err(ConnectorError::InvalidResponse);
    }
    let mut accumulated = String::new();
    let mut data_buffer = String::new();
    let mut event = "";

    // Include a final boundary for a frame with no trailing blank line.
    for raw_line in body.split('\n').chain(std::iter::once("")) {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        if line.is_empty() {
            if process_event(event, &data_buffer, on_chunk, &mut accumulated)? {
                return Ok((accumulated, true));
            }
            event = "";
            data_buffer.clear();
        } else if let Some(name) = line.strip_prefix("event:") {
            event = name.trim();
        } else if let Some(rest) = line.strip_prefix("data:") {
            data_buffer.push_str(rest.trim_matches([' ', '\t']));
            data_buffer.push('\n');
        }
    }

    Ok((accumulated, false))
}

fn failed(kind: &str) -> bool {
    matches!(
        kind.strip_prefix("response.").unwrap_or(kind),
        "error" | "failed" | "cancelled" | "canceled" | "incomplete"
    )
}

/// Interpret one payload and report whether this provider has finished.
fn process_event<F>(
    event: &str,
    event_data: &str,
    on_chunk: &mut F,
    accumulated: &mut String,
) -> Result<bool>
where
    F: FnMut(StreamChunk) -> Result<()>,
{
    if failed(event) {
        return Err(ConnectorError::InvalidResponse);
    }
    let trimmed = event_data.trim_matches([' ', '\t', '\n', '\r']);
    if trimmed.is_empty() {
        // A bare message_stop is valid. Any attached payload still needs
        // validation before previously accumulated text can be returned.
        return Ok(event == "message_stop");
    }
    if trimmed == "[DONE]" && event != "message_stop" {
        on_chunk(StreamChunk::done())?;
        return Ok(true);
    }
    let value: serde_json::Value =
        serde_json::from_str(trimmed).map_err(|_| ConnectorError::InvalidResponse)?;
    let Some(root) = value.as_object() else {
        return Err(ConnectorError::InvalidResponse);
    };
    if value["type"].as_str().is_some_and(failed)
        || !value["error"].is_null()
        || (event == "message_stop" && value["type"] != "message_stop")
    {
        return Err(ConnectorError::InvalidResponse);
    }
    if value["type"] == "message_stop" {
        return Ok(true);
    }

    let (delta, field, finished) = if let Some(choices) = root.get("choices") {
        let choices = choices.as_array().ok_or(ConnectorError::InvalidResponse)?;
        let Some(choice) = choices.first() else {
            return Ok(false); // Usage-only frame.
        };
        if !choice.is_object() || !choice["error"].is_null() {
            return Err(ConnectorError::InvalidResponse);
        }
        let finished = match &choice["finish_reason"] {
            serde_json::Value::Null => false,
            serde_json::Value::String(reason) if !reason.trim().is_empty() && !failed(reason) => {
                true
            }
            _ => return Err(ConnectorError::InvalidResponse),
        };
        (&choice["delta"], "content", finished)
    } else {
        (&value["delta"], "text", false)
    };
    if !(delta.is_null() || delta.is_object())
        || !(delta[field].is_null() || delta[field].is_string())
    {
        return Err(ConnectorError::InvalidResponse);
    }
    if let Some(text) = delta[field].as_str().filter(|s| !s.is_empty()) {
        accumulated.push_str(text);
        on_chunk(StreamChunk::delta(text))?;
    }
    if finished {
        // Preserve the choice-level completion notification in addition to
        // the final stream notification expected by existing consumers.
        on_chunk(StreamChunk::done())?;
    }
    Ok(finished)
}

/// Parse an SSE body, collecting deltas without a caller-supplied sink.
pub fn collect_stream(body: &str) -> Result<Vec<StreamChunk>> {
    let mut chunks = Vec::new();
    parse_stream(body, |chunk| {
        chunks.push(chunk);
        Ok(())
    })?;
    Ok(chunks)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn c12_no_deltas_after_terminal_markers() {
        for marker in [
            "data: [DONE]",
            "event: message_stop",
            "data: {\"type\":\"message_stop\"}",
            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}",
        ] {
            let body = format!(
                "data: {{\"delta\":{{\"text\":\"first\"}}}}\n\n{marker}\n\ndata: {{\"delta\":{{\"text\":\"later\"}}}}\n\n"
            );
            assert_eq!(deltas(&body), ["first"]);
            assert_eq!(completion_text(&body).unwrap(), "first");
        }
    }

    #[test]
    fn c12_commits_only_complete_text_and_preserves_repeated_tokens() {
        let body = concat!(
            "data: {\"delta\":{\"text\":\"ha\"}}\n\n",
            "data: {\"delta\":{\"text\":\"ha\"}}\n\n"
        );
        assert_eq!(completion_text(body), Err(ConnectorError::InvalidResponse));
        for invalid in [
            r#"{"type":"response.cancelled"}"#,
            r#"{"delta":{"text":[]}}"#,
            r#"{"choices":[{"finish_reason":false}]}"#,
            r#"{"choices":[{"error":{"code":1}}]}"#,
        ] {
            let failed = format!("{body}data: {invalid}\n\ndata: [DONE]\n\n");
            assert_eq!(
                completion_text(&failed),
                Err(ConnectorError::InvalidResponse)
            );
        }
        let valid = format!("{body}event: message_stop\n\nevent: message_stop\n\n");
        assert_eq!(completion_text(&valid).unwrap(), "haha");
    }

    #[test]
    fn c12_error_frames_never_surface_payloads_or_continue() {
        for frame in [
            "event: error\ndata: {}",
            "data: {\"type\":\"error\"}",
            "data: {\"error\":{\"message\":\"fixture\"}}",
        ] {
            let body = format!("{frame}\n\ndata: {{\"delta\":{{\"text\":\"late\"}}}}\n\n");
            assert_eq!(
                parse_stream(&body, |_| Ok(())),
                Err(ConnectorError::InvalidResponse)
            );
        }
    }

    #[test]
    fn c12_refuses_oversize_body_before_delivering_any_payload() {
        let mut body = String::from("data: {\"delta\":{\"text\":\"early\"}}\n\n");
        body.push_str(&" ".repeat(10 * 1024 * 1024));
        assert_eq!(
            parse_stream(&body, |_| panic!("oversized stream reached sink")),
            Err(ConnectorError::InvalidResponse)
        );
    }

    #[test]
    fn c12_stop_event_validates_its_payload_before_success() {
        for tail in [
            "not-json",
            r#"{"type":"error"}"#,
            r#"{"type":"message_stop","error":{"message":"failed"}}"#,
            r#"{"delta":{"text":"invalid stop"}}"#,
        ] {
            let body = format!(
                "data: {{\"delta\":{{\"text\":\"first\"}}}}\n\nevent: message_stop\ndata: {tail}\n\n"
            );
            assert_eq!(collect_stream(&body), Err(ConnectorError::InvalidResponse));
        }
        let body = "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";
        assert_eq!(collect_stream(body).unwrap(), [StreamChunk::done()]);
    }

    #[test]
    fn c12_explicit_done_and_final_callback_remain_distinct() {
        assert_eq!(
            collect_stream("data: [DONE]\n\n").unwrap(),
            [StreamChunk::done(), StreamChunk::done()]
        );
    }

    fn deltas(body: &str) -> Vec<String> {
        collect_stream(body)
            .expect("parses")
            .into_iter()
            .filter(|c| !c.done)
            .map(|c| c.delta)
            .collect()
    }

    #[test]
    fn parses_an_openai_stream() {
        let body = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"Hello\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\" world\"}}]}\n\n",
            "data: [DONE]\n\n"
        );
        let text = parse_stream(body, |_| Ok(())).expect("parses");
        assert_eq!(text, "Hello world");
        assert_eq!(deltas(body), ["Hello", " world"]);
    }

    #[test]
    fn parses_an_anthropic_stream() {
        let body = concat!(
            "event: content_block_delta\ndata: {\"delta\":{\"text\":\"Hi\"}}\n\n",
            "event: content_block_delta\ndata: {\"delta\":{\"text\":\" there\"}}\n\n",
            "event: message_stop\n\n"
        );
        let text = parse_stream(body, |_| Ok(())).expect("parses");
        assert_eq!(text, "Hi there");
    }

    #[test]
    fn always_delivers_a_terminal_done_chunk() {
        // Callers use this to distinguish "finished" from "stalled".
        for body in [
            "data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n\n",
            "data: [DONE]\n\n",
            "",
        ] {
            let chunks = collect_stream(body).expect("parses");
            assert!(
                chunks.last().is_some_and(|c| c.done),
                "no terminal done chunk for {body:?}"
            );
        }
    }

    #[test]
    fn finish_reason_null_does_not_end_the_stream() {
        // A present-but-null finish_reason is the normal mid-stream state.
        let body = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"a\"},\"finish_reason\":null}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"b\"},\"finish_reason\":null}]}\n\n"
        );
        let chunks = collect_stream(body).expect("parses");
        let done_count = chunks.iter().filter(|c| c.done).count();
        assert_eq!(
            done_count, 1,
            "only the synthetic terminator should be done"
        );
        assert_eq!(deltas(body), ["a", "b"]);
    }

    #[test]
    fn a_non_null_finish_reason_ends_the_stream() {
        let body =
            "data: {\"choices\":[{\"delta\":{\"content\":\"a\"},\"finish_reason\":\"stop\"}]}\n\n";
        let chunks = collect_stream(body).expect("parses");
        assert_eq!(chunks.iter().filter(|c| c.done).count(), 2);
    }

    #[test]
    fn handles_crlf_framing() {
        let body =
            "data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\r\n\r\ndata: [DONE]\r\n\r\n";
        assert_eq!(parse_stream(body, |_| Ok(())).expect("parses"), "x");
    }

    #[test]
    fn tolerates_extra_whitespace_after_the_field_name() {
        let body = "data:{\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\ndata:   {\"choices\":[{\"delta\":{\"content\":\"b\"}}]}\n\n";
        assert_eq!(parse_stream(body, |_| Ok(())).expect("parses"), "ab");
    }

    #[test]
    fn ignores_empty_content_deltas() {
        // Providers emit a role-only opening frame with empty content.
        let body = concat!(
            "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"real\"}}]}\n\n"
        );
        assert_eq!(deltas(body), ["real"]);
    }

    #[test]
    fn ignores_frames_with_no_content_field() {
        let body = concat!(
            "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n",
            "data: {\"choices\":[]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"kept\"}}]}\n\n"
        );
        assert_eq!(deltas(body), ["kept"]);
    }

    #[test]
    fn a_malformed_data_frame_is_an_invalid_response() {
        let body = "data: {not json}\n\n";
        assert_eq!(
            parse_stream(body, |_| Ok(())).unwrap_err(),
            ConnectorError::InvalidResponse
        );
    }

    #[test]
    fn a_non_object_data_frame_is_an_invalid_response() {
        assert_eq!(
            parse_stream("data: [1,2,3]\n\n", |_| Ok(())).unwrap_err(),
            ConnectorError::InvalidResponse
        );
    }

    #[test]
    fn a_trailing_frame_without_a_blank_line_is_still_processed() {
        // Real streams get cut off; the last frame must not be dropped.
        let body = "data: {\"choices\":[{\"delta\":{\"content\":\"tail\"}}]}";
        assert_eq!(parse_stream(body, |_| Ok(())).expect("parses"), "tail");
    }

    #[test]
    fn a_sink_error_aborts_parsing() {
        let body = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"b\"}}]}\n\n"
        );
        let mut seen = 0;
        let result = parse_stream(body, |_| {
            seen += 1;
            Err(ConnectorError::ReadFailed)
        });
        assert_eq!(result.unwrap_err(), ConnectorError::ReadFailed);
        assert_eq!(seen, 1, "parsing must stop at the first sink error");
    }

    #[test]
    fn round_trips_the_synthesized_local_streams() {
        // The local transport's output must be parseable by this parser.
        let openai = crate::payload::openai_local_stream("gpt-4", "[]", 30);
        let text = parse_stream(&openai, |_| Ok(())).expect("parses openai local stream");
        assert!(text.starts_with("OpenAI-compatible local stream"));

        let anthropic = crate::payload::anthropic_local_stream("m", "p", 16, 20);
        let text = parse_stream(&anthropic, |_| Ok(())).expect("parses anthropic local stream");
        assert!(text.starts_with("Anthropic-compatible local stream"));
    }
}
