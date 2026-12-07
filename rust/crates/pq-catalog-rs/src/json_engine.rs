#![forbid(unsafe_code)]

use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashSet};
use thiserror::Error;

const MAX_DEPTH: usize = 512;

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum JsonError {
    #[error("invalid UTF-8")]
    InvalidUtf8,
    #[error("duplicate field {0}")]
    DuplicateKey(String),
    #[error("invalid number {0}")]
    NonFiniteConstant(String),
    #[error("invalid JSON: {0}")]
    Syntax(String),
    #[error("JSON nesting depth exceeded")]
    DepthLimit,
}

#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Int(String),
    Float(f64),
    Str(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
    reject_constants: bool,
    depth: usize,
}

impl<'a> Parser<'a> {
    fn new(text: &'a str, reject_constants: bool) -> Self {
        Self {
            bytes: text.as_bytes(),
            pos: 0,
            reject_constants,
            depth: 0,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn bump(&mut self) -> Option<u8> {
        let b = self.bytes.get(self.pos).copied()?;
        self.pos += 1;
        Some(b)
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn starts_with(&self, lit: &[u8]) -> bool {
        self.bytes
            .get(self.pos..self.pos + lit.len())
            .is_some_and(|s| s == lit)
    }

    fn parse_hex4(&mut self) -> Result<u16, JsonError> {
        let slice = self
            .bytes
            .get(self.pos..self.pos + 4)
            .ok_or_else(|| JsonError::Syntax("truncated \\u escape".to_string()))?;
        if !slice.iter().all(u8::is_ascii_hexdigit) {
            return Err(JsonError::Syntax("invalid hex in \\u escape".to_string()));
        }
        let s = std::str::from_utf8(slice)
            .map_err(|_| JsonError::Syntax("invalid \\u escape".to_string()))?;
        let val = u16::from_str_radix(s, 16)
            .map_err(|_| JsonError::Syntax("invalid hex in \\u escape".to_string()))?;
        self.pos += 4;
        Ok(val)
    }

    fn parse_string(&mut self) -> Result<String, JsonError> {
        if self.bump() != Some(b'"') {
            return Err(JsonError::Syntax("expected '\"'".to_string()));
        }
        let start = self.pos;
        // Fast path: scan for closing quote without escapes or control chars.
        while let Some(b) = self.peek() {
            if b == b'"' {
                let s = std::str::from_utf8(
                    self.bytes
                        .get(start..self.pos)
                        .ok_or_else(|| JsonError::Syntax("invalid string slice".to_string()))?,
                )
                .map_err(|_| JsonError::InvalidUtf8)?;
                self.pos += 1;
                return Ok(s.to_string());
            }
            if b == b'\\' || b < 0x20 {
                break;
            }
            self.pos += 1;
        }

        // Slow path: string has escapes or control chars.
        let mut out = String::new();
        if self.pos > start {
            let prefix = std::str::from_utf8(
                self.bytes
                    .get(start..self.pos)
                    .ok_or_else(|| JsonError::Syntax("invalid string prefix".to_string()))?,
            )
            .map_err(|_| JsonError::InvalidUtf8)?;
            out.push_str(prefix);
        }

        loop {
            let b = self
                .bump()
                .ok_or_else(|| JsonError::Syntax("unterminated string".to_string()))?;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = self
                        .bump()
                        .ok_or_else(|| JsonError::Syntax("unterminated escape".to_string()))?;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\x08'),
                        b'f' => out.push('\x0c'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            if (0xD800..=0xDBFF).contains(&code) {
                                if self.starts_with(b"\\u") {
                                    self.pos += 2;
                                    let low = self.parse_hex4()?;
                                    if (0xDC00..=0xDFFF).contains(&low) {
                                        let combined = 0x10000
                                            + (((u32::from(code) - 0xD800) << 10)
                                                | (u32::from(low) - 0xDC00));
                                        let ch = char::from_u32(combined).ok_or_else(|| {
                                            JsonError::Syntax("invalid surrogate pair".to_string())
                                        })?;
                                        out.push(ch);
                                    } else {
                                        return Err(JsonError::Syntax(
                                            "unpaired high surrogate".to_string(),
                                        ));
                                    }
                                } else {
                                    return Err(JsonError::Syntax(
                                        "unpaired high surrogate".to_string(),
                                    ));
                                }
                            } else if (0xDC00..=0xDFFF).contains(&code) {
                                return Err(JsonError::Syntax(
                                    "unpaired low surrogate".to_string(),
                                ));
                            } else {
                                let ch = char::from_u32(u32::from(code)).ok_or_else(|| {
                                    JsonError::Syntax("invalid unicode scalar".to_string())
                                })?;
                                out.push(ch);
                            }
                        }
                        _ => {
                            return Err(JsonError::Syntax(format!(
                                "invalid escape \\{}",
                                esc as char
                            )));
                        }
                    }
                }
                0x00..=0x1F => {
                    return Err(JsonError::Syntax(
                        "unescaped control character in string".to_string(),
                    ));
                }
                _ => {
                    // Multi-byte UTF-8 sequence or plain ASCII byte.
                    let char_start = self.pos - 1;
                    while let Some(next_b) = self.peek() {
                        if next_b == b'"' || next_b == b'\\' || next_b < 0x20 {
                            break;
                        }
                        self.pos += 1;
                    }
                    let chunk =
                        std::str::from_utf8(self.bytes.get(char_start..self.pos).ok_or_else(
                            || JsonError::Syntax("invalid string chunk".to_string()),
                        )?)
                        .map_err(|_| JsonError::InvalidUtf8)?;
                    out.push_str(chunk);
                }
            }
        }
    }

    fn parse_number(&mut self) -> Result<JsonValue, JsonError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(JsonError::Syntax("invalid number".to_string())),
        }
        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(JsonError::Syntax("expected digit after '.'".to_string()));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(JsonError::Syntax("expected digit in exponent".to_string()));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let raw_num = std::str::from_utf8(
            self.bytes
                .get(start..self.pos)
                .ok_or_else(|| JsonError::Syntax("invalid number slice".to_string()))?,
        )
        .map_err(|_| JsonError::InvalidUtf8)?;

        if is_float {
            let f: f64 = raw_num
                .parse()
                .map_err(|_| JsonError::Syntax("invalid float".to_string()))?;
            if !f.is_finite() && self.reject_constants {
                let name = if f.is_nan() {
                    "NaN"
                } else if f.is_sign_negative() {
                    "-Infinity"
                } else {
                    "Infinity"
                };
                return Err(JsonError::NonFiniteConstant(name.to_string()));
            }
            Ok(JsonValue::Float(f))
        } else {
            // Normalize "-0" integer to "0" to match Python json.loads("-0") == 0
            if raw_num == "-0" {
                Ok(JsonValue::Int("0".to_string()))
            } else {
                Ok(JsonValue::Int(raw_num.to_string()))
            }
        }
    }

    fn validate_value(&mut self) -> Result<(), JsonError> {
        self.skip_ws();
        let b = self
            .peek()
            .ok_or_else(|| JsonError::Syntax("unexpected EOF".to_string()))?;
        match b {
            b'{' => {
                self.depth += 1;
                if self.depth > MAX_DEPTH {
                    return Err(JsonError::DepthLimit);
                }
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(());
                }
                let mut seen = HashSet::new();
                loop {
                    self.skip_ws();
                    let key = self.parse_string()?;
                    if !seen.insert(key.clone()) {
                        return Err(JsonError::DuplicateKey(key));
                    }
                    self.skip_ws();
                    if self.bump() != Some(b':') {
                        return Err(JsonError::Syntax("expected ':'".to_string()));
                    }
                    self.validate_value()?;
                    self.skip_ws();
                    match self.bump() {
                        Some(b',') => continue,
                        Some(b'}') => break,
                        _ => return Err(JsonError::Syntax("expected ',' or '}'".to_string())),
                    }
                }
                self.depth -= 1;
                Ok(())
            }
            b'[' => {
                self.depth += 1;
                if self.depth > MAX_DEPTH {
                    return Err(JsonError::DepthLimit);
                }
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(());
                }
                loop {
                    self.validate_value()?;
                    self.skip_ws();
                    match self.bump() {
                        Some(b',') => continue,
                        Some(b']') => break,
                        _ => return Err(JsonError::Syntax("expected ',' or ']'".to_string())),
                    }
                }
                self.depth -= 1;
                Ok(())
            }
            b'"' => {
                let _ = self.parse_string()?;
                Ok(())
            }
            b't' => {
                if self.starts_with(b"true") {
                    self.pos += 4;
                    Ok(())
                } else {
                    Err(JsonError::Syntax("invalid token".to_string()))
                }
            }
            b'f' => {
                if self.starts_with(b"false") {
                    self.pos += 5;
                    Ok(())
                } else {
                    Err(JsonError::Syntax("invalid token".to_string()))
                }
            }
            b'n' => {
                if self.starts_with(b"null") {
                    self.pos += 4;
                    Ok(())
                } else {
                    Err(JsonError::Syntax("invalid token".to_string()))
                }
            }
            b'N' => {
                if self.starts_with(b"NaN") {
                    self.pos += 3;
                    if self.reject_constants {
                        Err(JsonError::NonFiniteConstant("NaN".to_string()))
                    } else {
                        Ok(())
                    }
                } else {
                    Err(JsonError::Syntax("invalid token".to_string()))
                }
            }
            b'I' => {
                if self.starts_with(b"Infinity") {
                    self.pos += 8;
                    if self.reject_constants {
                        Err(JsonError::NonFiniteConstant("Infinity".to_string()))
                    } else {
                        Ok(())
                    }
                } else {
                    Err(JsonError::Syntax("invalid token".to_string()))
                }
            }
            b'-' => {
                if self.starts_with(b"-Infinity") {
                    self.pos += 9;
                    if self.reject_constants {
                        Err(JsonError::NonFiniteConstant("-Infinity".to_string()))
                    } else {
                        Ok(())
                    }
                } else {
                    let _ = self.parse_number()?;
                    Ok(())
                }
            }
            b'0'..=b'9' => {
                let _ = self.parse_number()?;
                Ok(())
            }
            _ => Err(JsonError::Syntax(format!("unexpected byte 0x{:02x}", b))),
        }
    }

    fn parse_value(&mut self) -> Result<JsonValue, JsonError> {
        self.skip_ws();
        let b = self
            .peek()
            .ok_or_else(|| JsonError::Syntax("unexpected EOF".to_string()))?;
        match b {
            b'{' => {
                self.depth += 1;
                if self.depth > MAX_DEPTH {
                    return Err(JsonError::DepthLimit);
                }
                self.pos += 1;
                self.skip_ws();
                let mut map = BTreeMap::new();
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(JsonValue::Object(map));
                }
                loop {
                    self.skip_ws();
                    let key = self.parse_string()?;
                    if map.contains_key(&key) {
                        return Err(JsonError::DuplicateKey(key));
                    }
                    self.skip_ws();
                    if self.bump() != Some(b':') {
                        return Err(JsonError::Syntax("expected ':'".to_string()));
                    }
                    let val = self.parse_value()?;
                    map.insert(key, val);
                    self.skip_ws();
                    match self.bump() {
                        Some(b',') => continue,
                        Some(b'}') => break,
                        _ => return Err(JsonError::Syntax("expected ',' or '}'".to_string())),
                    }
                }
                self.depth -= 1;
                Ok(JsonValue::Object(map))
            }
            b'[' => {
                self.depth += 1;
                if self.depth > MAX_DEPTH {
                    return Err(JsonError::DepthLimit);
                }
                self.pos += 1;
                self.skip_ws();
                let mut items = Vec::new();
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(JsonValue::Array(items));
                }
                loop {
                    items.push(self.parse_value()?);
                    self.skip_ws();
                    match self.bump() {
                        Some(b',') => continue,
                        Some(b']') => break,
                        _ => return Err(JsonError::Syntax("expected ',' or ']'".to_string())),
                    }
                }
                self.depth -= 1;
                Ok(JsonValue::Array(items))
            }
            b'"' => Ok(JsonValue::Str(self.parse_string()?)),
            b't' => {
                if self.starts_with(b"true") {
                    self.pos += 4;
                    Ok(JsonValue::Bool(true))
                } else {
                    Err(JsonError::Syntax("invalid token".to_string()))
                }
            }
            b'f' => {
                if self.starts_with(b"false") {
                    self.pos += 5;
                    Ok(JsonValue::Bool(false))
                } else {
                    Err(JsonError::Syntax("invalid token".to_string()))
                }
            }
            b'n' => {
                if self.starts_with(b"null") {
                    self.pos += 4;
                    Ok(JsonValue::Null)
                } else {
                    Err(JsonError::Syntax("invalid token".to_string()))
                }
            }
            b'N' => {
                if self.starts_with(b"NaN") {
                    self.pos += 3;
                    if self.reject_constants {
                        Err(JsonError::NonFiniteConstant("NaN".to_string()))
                    } else {
                        Ok(JsonValue::Float(f64::NAN))
                    }
                } else {
                    Err(JsonError::Syntax("invalid token".to_string()))
                }
            }
            b'I' => {
                if self.starts_with(b"Infinity") {
                    self.pos += 8;
                    if self.reject_constants {
                        Err(JsonError::NonFiniteConstant("Infinity".to_string()))
                    } else {
                        Ok(JsonValue::Float(f64::INFINITY))
                    }
                } else {
                    Err(JsonError::Syntax("invalid token".to_string()))
                }
            }
            b'-' => {
                if self.starts_with(b"-Infinity") {
                    self.pos += 9;
                    if self.reject_constants {
                        Err(JsonError::NonFiniteConstant("-Infinity".to_string()))
                    } else {
                        Ok(JsonValue::Float(f64::NEG_INFINITY))
                    }
                } else {
                    self.parse_number()
                }
            }
            b'0'..=b'9' => self.parse_number(),
            _ => Err(JsonError::Syntax(format!("unexpected byte 0x{:02x}", b))),
        }
    }
}

/// Validate strict JSON (rejecting duplicate keys at every nesting depth and optionally
/// rejecting NaN/Infinity/-Infinity) and return the SHA-256 digest of `raw`.
pub fn strict_json_validate_and_hash(
    raw: &[u8],
    reject_constants: bool,
) -> Result<[u8; 32], JsonError> {
    let text = simdutf8::basic::from_utf8(raw).map_err(|_| JsonError::InvalidUtf8)?;
    let mut parser = Parser::new(text, reject_constants);
    parser.validate_value()?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(JsonError::Syntax(
            "trailing data after JSON value".to_string(),
        ));
    }
    let digest = Sha256::digest(raw);
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    Ok(out)
}

fn write_escaped_str(s: &str, ensure_ascii: bool, out: &mut Vec<u8>) {
    out.push(b'"');
    for ch in s.chars() {
        match ch {
            '"' => out.extend_from_slice(b"\\\""),
            '\\' => out.extend_from_slice(b"\\\\"),
            '\x08' => out.extend_from_slice(b"\\b"),
            '\x0c' => out.extend_from_slice(b"\\f"),
            '\n' => out.extend_from_slice(b"\\n"),
            '\r' => out.extend_from_slice(b"\\r"),
            '\t' => out.extend_from_slice(b"\\t"),
            c if (c as u32) < 0x20 => {
                let esc = format!("\\u{:04x}", c as u32);
                out.extend_from_slice(esc.as_bytes());
            }
            c if ensure_ascii && ((c as u32) >= 0x7F) => {
                let code = c as u32;
                if code <= 0xFFFF {
                    let esc = format!("\\u{:04x}", code);
                    out.extend_from_slice(esc.as_bytes());
                } else {
                    let mut buf = [0u16; 2];
                    let units = c.encode_utf16(&mut buf);
                    for u in units {
                        let esc = format!("\\u{:04x}", u);
                        out.extend_from_slice(esc.as_bytes());
                    }
                }
            }
            c => {
                let mut buf = [0u8; 4];
                out.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
            }
        }
    }
    out.push(b'"');
}

/// Format an `f64` identically to Python's `json.dumps` / `float.__repr__`.
pub fn format_python_float(f: f64, out: &mut Vec<u8>) {
    if f.is_nan() {
        out.extend_from_slice(b"NaN");
        return;
    }
    if f.is_infinite() {
        if f.is_sign_negative() {
            out.extend_from_slice(b"-Infinity");
        } else {
            out.extend_from_slice(b"Infinity");
        }
        return;
    }
    if f == 0.0 {
        if f.is_sign_negative() {
            out.extend_from_slice(b"-0.0");
        } else {
            out.extend_from_slice(b"0.0");
        }
        return;
    }

    let abs = f.abs();
    if !(1e-4..1e16).contains(&abs) {
        // Scientific notation: format using shortest representation via Rust's {:e}
        let s = format!("{:e}", f);
        // Rust outputs e.g. "1e-5", "1.5e20", "-1e-5". Python wants "1e-05", "1.5e+20", "-1e-05".
        if let Some((mantissa, exp_str)) = s.split_once('e') {
            out.extend_from_slice(mantissa.as_bytes());
            out.push(b'e');
            let (sign, digits) = if let Some(rest) = exp_str.strip_prefix('-') {
                (b'-', rest)
            } else if let Some(rest) = exp_str.strip_prefix('+') {
                (b'+', rest)
            } else {
                (b'+', exp_str)
            };
            out.push(sign);
            if digits.len() == 1 {
                out.push(b'0');
            }
            out.extend_from_slice(digits.as_bytes());
            return;
        }
    }

    // Fixed-point notation: Rust's Display for f64 uses shortest round-trip (Dragonbox/Grisu3).
    let s = format!("{}", f);
    out.extend_from_slice(s.as_bytes());
    if !s.contains('.') && !s.contains('e') && !s.contains('E') {
        out.extend_from_slice(b".0");
    }
}

fn encode_value(val: &JsonValue, ensure_ascii: bool, out: &mut Vec<u8>) {
    match val {
        JsonValue::Null => out.extend_from_slice(b"null"),
        JsonValue::Bool(true) => out.extend_from_slice(b"true"),
        JsonValue::Bool(false) => out.extend_from_slice(b"false"),
        JsonValue::Int(s) => out.extend_from_slice(s.as_bytes()),
        JsonValue::Float(f) => format_python_float(*f, out),
        JsonValue::Str(s) => write_escaped_str(s, ensure_ascii, out),
        JsonValue::Array(items) => {
            out.push(b'[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                encode_value(item, ensure_ascii, out);
            }
            out.push(b']');
        }
        JsonValue::Object(map) => {
            out.push(b'{');
            for (i, (k, v)) in map.iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                write_escaped_str(k, ensure_ascii, out);
                out.push(b':');
                encode_value(v, ensure_ascii, out);
            }
            out.push(b'}');
        }
    }
}

/// Parse strict JSON, canonically encode with `sort_keys=True, separators=(",", ":"), ensure_ascii`,
/// and return `(canonical_bytes, sha256_digest)`.
pub fn canonical_encode_and_hash(
    raw: &[u8],
    ensure_ascii: bool,
    allow_nan: bool,
) -> Result<(Vec<u8>, [u8; 32]), JsonError> {
    let text = simdutf8::basic::from_utf8(raw).map_err(|_| JsonError::InvalidUtf8)?;
    let mut parser = Parser::new(text, !allow_nan);
    let value = parser.parse_value()?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(JsonError::Syntax(
            "trailing data after JSON value".to_string(),
        ));
    }
    let mut out = Vec::with_capacity(raw.len());
    encode_value(&value, ensure_ascii, &mut out);
    let digest = Sha256::digest(&out);
    let mut hash = [0u8; 32];
    hash.copy_from_slice(&digest);
    Ok((out, hash))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_duplicate_keys_nested() {
        let raw = br#"{"a": 1, "b": {"x": 2, "x": 3}}"#;
        assert_eq!(
            strict_json_validate_and_hash(raw, true),
            Err(JsonError::DuplicateKey("x".to_string()))
        );
    }

    #[test]
    fn rejects_non_finite_constants_when_strict() {
        for (raw, name) in [
            (br#"{"v": NaN}"#.as_slice(), "NaN"),
            (br#"{"v": Infinity}"#.as_slice(), "Infinity"),
            (br#"{"v": -Infinity}"#.as_slice(), "-Infinity"),
        ] {
            assert_eq!(
                strict_json_validate_and_hash(raw, true),
                Err(JsonError::NonFiniteConstant(name.to_string()))
            );
            assert!(strict_json_validate_and_hash(raw, false).is_ok());
        }
    }

    #[test]
    fn canonical_encode_sorts_keys_and_formats_floats_and_unicode() {
        let raw =
            "{\"z\": -0.0, \"a\": 123456789012345678901234567890, \"u\": \"😀\\u0001\"}".as_bytes();
        let (ascii_bytes, _) = canonical_encode_and_hash(raw, true, false).unwrap_or_default();
        assert_eq!(
            String::from_utf8_lossy(&ascii_bytes),
            r#"{"a":123456789012345678901234567890,"u":"\ud83d\ude00\u0001","z":-0.0}"#
        );
        let (utf8_bytes, _) = canonical_encode_and_hash(raw, false, false).unwrap_or_default();
        assert_eq!(
            String::from_utf8_lossy(&utf8_bytes),
            "{\"a\":123456789012345678901234567890,\"u\":\"😀\\u0001\",\"z\":-0.0}"
        );
    }
}
