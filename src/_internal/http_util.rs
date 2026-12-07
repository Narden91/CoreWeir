//! Shared minimal HTTP/1.1 request parser, response writers, and epoch clock helpers.

use std::fmt;
use std::io::{BufRead, Write};
use std::time::{SystemTime, UNIX_EPOCH};

/// Parsed HTTP/1.1 request line, query-stripped path, and raw body bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpRequest {
    pub method: String,
    pub path: String,
    pub body: Vec<u8>,
}

/// Errors produced while parsing an incoming HTTP/1.1 request.
#[derive(Debug)]
pub enum HttpParseError {
    /// Request `Content-Length` exceeds the configured `max_body_bytes` cap (HTTP 413).
    BodyTooLarge {
        content_length: usize,
        max_body_bytes: usize,
    },
    /// Request line or headers were missing or malformed (HTTP 400).
    Malformed(String),
    /// Underlying stream I/O failure.
    Io(std::io::Error),
}

impl fmt::Display for HttpParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BodyTooLarge {
                content_length,
                max_body_bytes,
            } => write!(
                f,
                "Request body of {content_length} bytes exceeds maximum allowed {max_body_bytes} bytes"
            ),
            Self::Malformed(msg) => write!(f, "Malformed HTTP request: {msg}"),
            Self::Io(err) => write!(f, "HTTP I/O error: {err}"),
        }
    }
}

impl std::error::Error for HttpParseError {}

impl From<std::io::Error> for HttpParseError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

/// Returns current Unix epoch time in milliseconds (`0` if system clock precedes epoch).
pub fn epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Parses an HTTP/1.1 request from `reader`, rejecting bodies exceeding `max_body_bytes`
/// explicitly with [`HttpParseError::BodyTooLarge`] instead of silently truncating.
pub fn parse_http_request<R: BufRead>(
    reader: &mut R,
    max_body_bytes: usize,
) -> std::result::Result<HttpRequest, HttpParseError> {
    let mut request_line = String::new();
    if reader.read_line(&mut request_line)? == 0 {
        return Err(HttpParseError::Malformed("empty HTTP request".to_string()));
    }
    let mut parts = request_line.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| HttpParseError::Malformed("missing HTTP method".to_string()))?
        .to_string();
    let raw_target = parts
        .next()
        .ok_or_else(|| HttpParseError::Malformed("missing HTTP request target".to_string()))?;
    let path = raw_target
        .split('?')
        .next()
        .unwrap_or(raw_target)
        .to_string();

    let mut content_length: usize = 0;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line)? == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                let len = v.trim().parse::<usize>().map_err(|_| {
                    HttpParseError::Malformed(format!("invalid Content-Length '{}'", v.trim()))
                })?;
                if len > max_body_bytes {
                    return Err(HttpParseError::BodyTooLarge {
                        content_length: len,
                        max_body_bytes,
                    });
                }
                content_length = len;
            }
        }
    }

    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body)?;
    }
    Ok(HttpRequest { method, path, body })
}

/// Writes an HTTP/1.1 response with `Content-Type`, `Content-Length`, `extra_headers`,
/// `Cache-Control: no-store`, `X-Content-Type-Options: nosniff`, and `Connection: close`.
pub fn write_http_response_with_headers<W: Write>(
    stream: &mut W,
    status: &str,
    content_type: &str,
    extra_headers: &str,
    body: &[u8],
) -> std::io::Result<()> {
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\n{extra_headers}Cache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()
}

/// Writes an HTTP/1.1 response without extra headers.
pub fn write_http_response<W: Write>(
    stream: &mut W,
    status: &str,
    content_type: &str,
    body: &[u8],
) -> std::io::Result<()> {
    write_http_response_with_headers(stream, status, content_type, "", body)
}

/// Writes a JSON `{ "error": msg }` response with extra HTTP headers.
pub fn write_json_error_with_headers<W: Write>(
    stream: &mut W,
    status: &str,
    extra_headers: &str,
    msg: &str,
) {
    let body = serde_json::json!({ "error": msg }).to_string();
    let _ = write_http_response_with_headers(
        stream,
        status,
        "application/json; charset=utf-8",
        extra_headers,
        body.as_bytes(),
    );
}

/// Writes a JSON `{ "error": msg }` response.
pub fn write_json_error<W: Write>(stream: &mut W, status: &str, msg: &str) {
    write_json_error_with_headers(stream, status, "", msg);
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    #[test]
    fn parse_http_request_extracts_method_path_and_body() {
        let raw = b"POST /api/plan?debug=1 HTTP/1.1\r\nHost: 127.0.0.1:7878\r\nContent-Length: 14\r\n\r\n{\"burst\":true}";
        let mut cursor = Cursor::new(&raw[..]);
        let req = parse_http_request(&mut cursor, 1024).expect("request must parse");
        assert_eq!(req.method, "POST");
        assert_eq!(req.path, "/api/plan");
        assert_eq!(req.body, br#"{"burst":true}"#);
    }

    #[test]
    fn parse_http_request_rejects_oversized_body_without_truncating() {
        let raw = b"POST /api/plan HTTP/1.1\r\nContent-Length: 129\r\n\r\n{}";
        let mut cursor = Cursor::new(&raw[..]);
        let err = parse_http_request(&mut cursor, 128).expect_err("oversized body must fail");
        assert!(matches!(
            err,
            HttpParseError::BodyTooLarge {
                content_length: 129,
                max_body_bytes: 128
            }
        ));
    }

    #[test]
    fn parse_http_request_rejects_malformed_content_length_and_empty_stream() {
        let raw_bad_len = b"POST /api/plan HTTP/1.1\r\nContent-Length: nope\r\n\r\n";
        let mut cursor = Cursor::new(&raw_bad_len[..]);
        assert!(matches!(
            parse_http_request(&mut cursor, 128),
            Err(HttpParseError::Malformed(_))
        ));

        let mut empty = Cursor::new(b"" as &[u8]);
        assert!(matches!(
            parse_http_request(&mut empty, 128),
            Err(HttpParseError::Malformed(_))
        ));
    }

    #[test]
    fn write_json_error_formats_valid_http_response() {
        let mut out = Vec::new();
        write_json_error(&mut out, "413 Payload Too Large", "too big");
        let text = String::from_utf8(out).expect("utf-8 HTTP output");
        assert!(text.starts_with("HTTP/1.1 413 Payload Too Large\r\n"));
        assert!(text.contains("Content-Type: application/json; charset=utf-8\r\n"));
        assert!(text.contains("X-Content-Type-Options: nosniff\r\n"));
        assert!(text.ends_with(r#"{"error":"too big"}"#));
    }
}
