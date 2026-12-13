//! Shared minimal HTTP/1.1 request parser, response writers, and epoch clock helpers.

use std::fmt;
use std::io::{BufRead, Read, Write};
use std::time::{SystemTime, UNIX_EPOCH};

const MAX_REQUEST_LINE_BYTES: usize = 4096;
const MAX_HEADER_LINE_BYTES: usize = 8192;
const MAX_HEADER_COUNT: usize = 64;

/// Parsed HTTP/1.1 request line, security-relevant headers, query-stripped path, and raw body bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpRequest {
    pub method: String,
    pub path: String,
    pub host: Option<String>,
    pub origin: Option<String>,
    pub content_type: Option<String>,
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

fn read_line_bounded<R: BufRead>(
    reader: &mut R,
    max_bytes: usize,
    label: &str,
) -> std::result::Result<Option<String>, HttpParseError> {
    let mut buf = Vec::with_capacity(max_bytes.min(256));
    let mut limited = reader.take((max_bytes + 1) as u64);
    let n = limited.read_until(b'\n', &mut buf)?;
    if n == 0 {
        return Ok(None);
    }
    if buf.len() > max_bytes {
        return Err(HttpParseError::Malformed(format!(
            "{label} exceeds maximum length of {max_bytes} bytes"
        )));
    }
    String::from_utf8(buf)
        .map(Some)
        .map_err(|_| HttpParseError::Malformed(format!("non-UTF-8 {label}")))
}

/// Parses an HTTP/1.1 request from `reader`, bounding header line length, header count,
/// and body size (`max_body_bytes`) explicitly instead of silently truncating.
pub fn parse_http_request<R: BufRead>(
    reader: &mut R,
    max_body_bytes: usize,
) -> std::result::Result<HttpRequest, HttpParseError> {
    let request_line = read_line_bounded(reader, MAX_REQUEST_LINE_BYTES, "request line")?
        .ok_or_else(|| HttpParseError::Malformed("empty HTTP request".to_string()))?;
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
    let mut host: Option<String> = None;
    let mut origin: Option<String> = None;
    let mut content_type: Option<String> = None;
    let mut header_count: usize = 0;

    loop {
        let Some(line) = read_line_bounded(reader, MAX_HEADER_LINE_BYTES, "header line")? else {
            break;
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            break;
        }
        header_count += 1;
        if header_count > MAX_HEADER_COUNT {
            return Err(HttpParseError::Malformed(format!(
                "too many HTTP headers (>{MAX_HEADER_COUNT})"
            )));
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            let val = v.trim();
            if k.eq_ignore_ascii_case("content-length") {
                let len = val.parse::<usize>().map_err(|_| {
                    HttpParseError::Malformed(format!("invalid Content-Length '{val}'"))
                })?;
                if len > max_body_bytes {
                    return Err(HttpParseError::BodyTooLarge {
                        content_length: len,
                        max_body_bytes,
                    });
                }
                content_length = len;
            } else if k.eq_ignore_ascii_case("host") {
                host = Some(val.to_string());
            } else if k.eq_ignore_ascii_case("origin") {
                origin = Some(val.to_string());
            } else if k.eq_ignore_ascii_case("content-type") {
                content_type = Some(val.to_string());
            }
        }
    }

    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body)?;
    }
    Ok(HttpRequest {
        method,
        path,
        host,
        origin,
        content_type,
        body,
    })
}

fn is_valid_port(port: &str) -> bool {
    !port.is_empty() && port.bytes().all(|b| b.is_ascii_digit()) && port.parse::<u16>().is_ok()
}

fn is_loopback_host(host: &str) -> bool {
    let trimmed = host.trim();
    if trimmed.is_empty()
        || trimmed
            .bytes()
            .any(|b| b.is_ascii_whitespace() || matches!(b, b'@' | b'/' | b'\\' | b'?' | b'#'))
    {
        return false;
    }
    if let Some(rest) = trimmed.strip_prefix('[') {
        let Some((addr, after)) = rest.split_once(']') else {
            return false;
        };
        if addr != "::1" {
            return false;
        }
        return after.is_empty() || after.strip_prefix(':').is_some_and(is_valid_port);
    }
    let (host_only, port_opt) = match trimmed.split_once(':') {
        Some((h, p)) => (h, Some(p)),
        None => (trimmed, None),
    };
    if let Some(port) = port_opt {
        if !is_valid_port(port) {
            return false;
        }
    }
    host_only.eq_ignore_ascii_case("localhost") || host_only == "127.0.0.1"
}

fn extract_origin_host(origin: &str) -> Option<&str> {
    let rest = origin
        .trim()
        .strip_prefix("http://")
        .or_else(|| origin.trim().strip_prefix("https://"))?;
    let authority = rest.split('/').next()?;
    if authority.is_empty() {
        None
    } else {
        Some(authority)
    }
}

/// Rejects cross-origin browser CSRF against local loopback `POST` routes.
///
/// Direct local clients (`curl`, Rust tests) that omit `Origin` are allowed on loopback hosts;
/// browser requests carrying `Origin` must originate from loopback, match `Host` when present,
/// and use `application/json` if `Content-Type` is sent.
pub fn validate_same_origin_post(req: &HttpRequest) -> std::result::Result<(), &'static str> {
    if let Some(ref h) = req.host {
        if !is_loopback_host(h) {
            return Err("Rejected non-loopback Host header on mutating POST route");
        }
    }
    if let Some(ref origin) = req.origin {
        let Some(origin_auth) = extract_origin_host(origin) else {
            return Err("Rejected malformed Origin header on mutating POST route");
        };
        if !is_loopback_host(origin_auth) {
            return Err("Rejected cross-origin POST request");
        }
        if let Some(ref host) = req.host {
            if !origin_auth.eq_ignore_ascii_case(host.trim()) {
                return Err("Rejected Origin/Host mismatch on mutating POST route");
            }
        }
        if let Some(ref ct) = req.content_type {
            let mime = ct.split(';').next().unwrap_or("").trim();
            if !mime.eq_ignore_ascii_case("application/json") {
                return Err("Browser POST requests must use Content-Type: application/json");
            }
        }
    }
    Ok(())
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

    #[test]
    fn parse_http_request_bounds_header_line_and_count_and_checks_same_origin() {
        let huge_line = format!("GET /{} HTTP/1.1\r\n\r\n", "a".repeat(MAX_REQUEST_LINE_BYTES + 16));
        let mut cursor = Cursor::new(huge_line.as_bytes());
        assert!(matches!(
            parse_http_request(&mut cursor, 1024),
            Err(HttpParseError::Malformed(_))
        ));

        let mut many_headers = String::from("GET / HTTP/1.1\r\n");
        for i in 0..=MAX_HEADER_COUNT {
            many_headers.push_str(&format!("X-H-{i}: v\r\n"));
        }
        many_headers.push_str("\r\n");
        let mut cursor = Cursor::new(many_headers.as_bytes());
        assert!(matches!(
            parse_http_request(&mut cursor, 1024),
            Err(HttpParseError::Malformed(_))
        ));

        let csrf = b"POST /api/slice HTTP/1.1\r\nHost: 127.0.0.1:7878\r\nOrigin: https://evil.example\r\nContent-Type: text/plain\r\nContent-Length: 2\r\n\r\n{}";
        let mut cursor = Cursor::new(&csrf[..]);
        let req = parse_http_request(&mut cursor, 1024).expect("parses CSRF request");
        assert!(validate_same_origin_post(&req).is_err());

        let same_origin_text = b"POST /api/slice HTTP/1.1\r\nHost: 127.0.0.1:7878\r\nOrigin: http://127.0.0.1:7878\r\nContent-Type: text/plain\r\nContent-Length: 2\r\n\r\n{}";
        let mut cursor = Cursor::new(&same_origin_text[..]);
        let req = parse_http_request(&mut cursor, 1024).expect("parses text/plain request");
        assert!(validate_same_origin_post(&req).is_err());

        let ok_browser = b"POST /api/slice HTTP/1.1\r\nHost: 127.0.0.1:7878\r\nOrigin: http://127.0.0.1:7878\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: 2\r\n\r\n{}";
        let mut cursor = Cursor::new(&ok_browser[..]);
        let req = parse_http_request(&mut cursor, 1024).expect("parses browser JSON request");
        assert!(validate_same_origin_post(&req).is_ok());

        let ok_cli = b"POST /api/slice HTTP/1.1\r\nHost: localhost:7878\r\nContent-Length: 2\r\n\r\n{}";
        let mut cursor = Cursor::new(&ok_cli[..]);
        let req = parse_http_request(&mut cursor, 1024).expect("parses CLI request");
        assert!(validate_same_origin_post(&req).is_ok());

        for spoofed in [
            "POST /api/slice HTTP/1.1\r\nHost: 127.0.0.1:7878@evil.example\r\nContent-Length: 2\r\n\r\n{}",
            "POST /api/slice HTTP/1.1\r\nHost: [::1]evil.example\r\nContent-Length: 2\r\n\r\n{}",
            "POST /api/slice HTTP/1.1\r\nHost: 127.0.0.1:7878\r\nOrigin: http://127.0.0.1:7878@evil.example\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{}",
            "POST /api/slice HTTP/1.1\r\nHost: [::1]:7878\r\nOrigin: http://[::1]evil.example\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{}",
        ] {
            let mut cursor = Cursor::new(spoofed.as_bytes());
            let req = parse_http_request(&mut cursor, 1024).expect("parses spoofed request");
            assert!(
                validate_same_origin_post(&req).is_err(),
                "expected spoofed authority to be rejected: {spoofed}"
            );
        }

        let ok_ipv6 = b"POST /api/slice HTTP/1.1\r\nHost: [::1]:7878\r\nOrigin: http://[::1]:7878\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{}";
        let mut cursor = Cursor::new(&ok_ipv6[..]);
        let req = parse_http_request(&mut cursor, 1024).expect("parses IPv6 loopback request");
        assert!(validate_same_origin_post(&req).is_ok());
    }
}
