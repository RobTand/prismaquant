//! CPython `json` semantics for the values a shipcard digests.
//!
//! `parse` accepts what `json.loads` accepts and returns `Err` for every input
//! whose Python value this type cannot hold (lone surrogates, integers past
//! CPython's 4300-digit limit, deep nesting). `Err` therefore means "decline",
//! never "Python refuses". `write` reproduces `json.dumps(..., sort_keys=True,
//! separators=(",", ":"), ensure_ascii=True, allow_nan=True)` byte for byte.

use std::collections::HashMap;
use std::fmt::Write as _;

#[derive(Clone, Debug, PartialEq)]
pub enum J {
    Null,
    Bool(bool),
    /// Decimal digits with an optional leading `-`, already normalised (`-0` is `0`).
    Int(String),
    Float(f64),
    Str(String),
    Arr(Vec<J>),
    /// Insertion order; a duplicate key keeps its first position and its last value.
    Obj(Vec<(String, J)>),
}

const MAX_DEPTH: usize = 200;

impl J {
    pub fn get(&self, key: &str) -> Option<&J> {
        match self {
            J::Obj(items) => items.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    /// `mapping.get(key)` read as Python does: a missing key and JSON `null` are both `None`.
    pub fn get_some(&self, key: &str) -> Option<&J> {
        self.get(key).filter(|v| **v != J::Null)
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            J::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_u128(&self) -> Option<u128> {
        match self {
            J::Int(s) if s.len() <= 38 => s.parse().ok(),
            _ => None,
        }
    }
}

pub fn obj(items: Vec<(&str, J)>) -> J {
    J::Obj(items.into_iter().map(|(k, v)| (k.to_owned(), v)).collect())
}

pub fn int(n: impl Into<i128>) -> J {
    J::Int(n.into().to_string())
}

/// Parse UTF-8 bytes. `strict` adds the shipcard strict reader's refusals:
/// duplicate keys and the `NaN`/`Infinity` constants. `int_digits` is the
/// caller's `sys.get_int_max_str_digits()` (0: unlimited); a longer integer
/// literal is an error, as CPython refuses to build it.
pub fn parse(bytes: &[u8], strict: bool, int_digits: usize) -> Result<J, String> {
    let text = std::str::from_utf8(bytes).map_err(|e| e.to_string())?;
    let mut p = Parser {
        s: text.as_bytes(),
        i: 0,
        strict,
        int_digits,
    };
    p.ws();
    let value = p.value(0)?;
    p.ws();
    if p.i != p.s.len() {
        return Err("extra data".into());
    }
    Ok(value)
}

struct Parser<'a> {
    s: &'a [u8],
    i: usize,
    strict: bool,
    int_digits: usize,
}

impl Parser<'_> {
    fn ws(&mut self) {
        while matches!(self.s.get(self.i), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.i += 1;
        }
    }

    fn eat(&mut self, lit: &str) -> bool {
        let ok = self.s[self.i..].starts_with(lit.as_bytes());
        if ok {
            self.i += lit.len();
        }
        ok
    }

    fn constant(&mut self, value: f64) -> Result<J, String> {
        if self.strict {
            Err("nonfinite constant".into())
        } else {
            Ok(J::Float(value))
        }
    }

    fn value(&mut self, depth: usize) -> Result<J, String> {
        if depth > MAX_DEPTH {
            return Err("nesting".into());
        }
        match self.s.get(self.i) {
            Some(b'{') => self.object(depth),
            Some(b'[') => self.array(depth),
            Some(b'"') => self.string().map(J::Str),
            _ if self.eat("null") => Ok(J::Null),
            _ if self.eat("true") => Ok(J::Bool(true)),
            _ if self.eat("false") => Ok(J::Bool(false)),
            _ if self.eat("NaN") => self.constant(f64::NAN),
            _ if self.eat("Infinity") => self.constant(f64::INFINITY),
            _ if self.eat("-Infinity") => self.constant(f64::NEG_INFINITY),
            _ => self.number(),
        }
    }

    fn object(&mut self, depth: usize) -> Result<J, String> {
        self.i += 1;
        let mut items: Vec<(String, J)> = Vec::new();
        let mut index: HashMap<String, usize> = HashMap::new();
        self.ws();
        if self.eat("}") {
            return Ok(J::Obj(items));
        }
        loop {
            self.ws();
            if self.s.get(self.i) != Some(&b'"') {
                return Err("expected key".into());
            }
            let key = self.string()?;
            self.ws();
            if !self.eat(":") {
                return Err("expected ':'".into());
            }
            self.ws();
            let value = self.value(depth + 1)?;
            match index.get(&key) {
                Some(_) if self.strict => return Err("duplicate key".into()),
                Some(&at) => items[at].1 = value,
                None => {
                    index.insert(key.clone(), items.len());
                    items.push((key, value));
                }
            }
            self.ws();
            if self.eat("}") {
                return Ok(J::Obj(items));
            }
            if !self.eat(",") {
                return Err("expected ','".into());
            }
        }
    }

    fn array(&mut self, depth: usize) -> Result<J, String> {
        self.i += 1;
        let mut items = Vec::new();
        self.ws();
        if self.eat("]") {
            return Ok(J::Arr(items));
        }
        loop {
            self.ws();
            items.push(self.value(depth + 1)?);
            self.ws();
            if self.eat("]") {
                return Ok(J::Arr(items));
            }
            if !self.eat(",") {
                return Err("expected ','".into());
            }
        }
    }

    fn hex4(&mut self) -> Result<u32, String> {
        let digits = self.s.get(self.i..self.i + 4).ok_or("short escape")?;
        let text = std::str::from_utf8(digits).map_err(|_| "bad escape")?;
        if !text.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err("bad escape".into());
        }
        self.i += 4;
        u32::from_str_radix(text, 16).map_err(|e| e.to_string())
    }

    fn string(&mut self) -> Result<String, String> {
        self.i += 1;
        let mut out = String::new();
        loop {
            let start = self.i;
            while matches!(self.s.get(self.i), Some(b) if *b != b'"' && *b != b'\\' && *b >= 0x20) {
                self.i += 1;
            }
            out.push_str(std::str::from_utf8(&self.s[start..self.i]).map_err(|e| e.to_string())?);
            match self.s.get(self.i) {
                Some(b'"') => {
                    self.i += 1;
                    return Ok(out);
                }
                Some(b'\\') => {
                    let escape = *self.s.get(self.i + 1).ok_or("short escape")?;
                    self.i += 2;
                    let simple = match escape {
                        b'"' => '"',
                        b'\\' => '\\',
                        b'/' => '/',
                        b'b' => '\u{8}',
                        b'f' => '\u{c}',
                        b'n' => '\n',
                        b'r' => '\r',
                        b't' => '\t',
                        b'u' => {
                            let unit = self.hex4()?;
                            let code = match unit {
                                0xd800..=0xdbff if self.eat("\\u") => {
                                    let low = self.hex4()?;
                                    if !(0xdc00..=0xdfff).contains(&low) {
                                        return Err("lone surrogate".into());
                                    }
                                    0x10000 + ((unit - 0xd800) << 10) + (low - 0xdc00)
                                }
                                _ => unit,
                            };
                            char::from_u32(code).ok_or("lone surrogate")?
                        }
                        _ => return Err("bad escape".into()),
                    };
                    out.push(simple);
                }
                _ => return Err("unterminated string or control character".into()),
            }
        }
    }

    fn number(&mut self) -> Result<J, String> {
        let start = self.i;
        let digits = |p: &mut Self| {
            let from = p.i;
            while p.s.get(p.i).is_some_and(u8::is_ascii_digit) {
                p.i += 1;
            }
            p.i - from
        };
        self.eat("-");
        let int_start = self.i;
        match digits(self) {
            0 => return Err("expecting value".into()),
            n if n > 1 && self.s[int_start] == b'0' => self.i = int_start + 1,
            _ => {}
        }
        let mut float = false;
        let mark = self.i;
        if self.eat(".") {
            if digits(self) == 0 {
                self.i = mark;
            } else {
                float = true;
            }
        }
        let mark = self.i;
        if self.eat("e") || self.eat("E") {
            let _ = self.eat("+") || self.eat("-");
            if digits(self) == 0 {
                self.i = mark;
            } else {
                float = true;
            }
        }
        let text = std::str::from_utf8(&self.s[start..self.i]).map_err(|e| e.to_string())?;
        if float {
            return text.parse::<f64>().map(J::Float).map_err(|e| e.to_string());
        }
        let magnitude = text.trim_start_matches('-');
        if self.int_digits > 0 && magnitude.len() > self.int_digits {
            return Err("integer exceeds CPython's digit limit".into());
        }
        Ok(J::Int(if magnitude == "0" {
            "0".into()
        } else {
            text.into()
        }))
    }
}

/// Python `==` between two decoded JSON values (`True == 1 == 1.0`).
pub fn py_eq(a: &J, b: &J) -> bool {
    match (a, b) {
        (J::Null, J::Null) => true,
        (J::Str(x), J::Str(y)) => x == y,
        (J::Arr(x), J::Arr(y)) => x.len() == y.len() && x.iter().zip(y).all(|(p, q)| py_eq(p, q)),
        (J::Obj(x), J::Obj(y)) => {
            x.len() == y.len() && x.iter().all(|(k, v)| b.get(k).is_some_and(|w| py_eq(v, w)))
        }
        _ => match (numeric(a), numeric(b)) {
            (Some(x), Some(y)) => num_eq(&x, &y),
            _ => false,
        },
    }
}

enum Num {
    Int(String),
    Float(f64),
}

fn numeric(v: &J) -> Option<Num> {
    match v {
        J::Bool(b) => Some(Num::Int(if *b { "1" } else { "0" }.into())),
        J::Int(s) => Some(Num::Int(s.clone())),
        J::Float(f) => Some(Num::Float(*f)),
        _ => None,
    }
}

fn num_eq(a: &Num, b: &Num) -> bool {
    match (a, b) {
        (Num::Int(x), Num::Int(y)) => x == y,
        (Num::Float(x), Num::Float(y)) => x == y,
        // CPython compares an int and a float exactly; an integral finite
        // double prints exactly with zero decimals.
        (Num::Int(i), Num::Float(f)) | (Num::Float(f), Num::Int(i)) => {
            let (int_negative, magnitude) = match i.strip_prefix('-') {
                Some(m) => (true, m),
                None => (false, i.as_str()),
            };
            f.is_finite()
                && f.fract() == 0.0
                && format!("{:.0}", f.abs()) == magnitude
                && (int_negative == (*f < 0.0) || magnitude == "0")
        }
    }
}

/// `json.dumps(value, sort_keys=sort, separators=(",", ":"), ensure_ascii=True, allow_nan=True)`.
pub fn write(value: &J, sort: bool, out: &mut String) {
    match value {
        J::Null => out.push_str("null"),
        J::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        J::Int(s) => out.push_str(s),
        J::Float(f) => py_float_repr(*f, out),
        J::Str(s) => write_str(s, out),
        J::Arr(items) => {
            out.push('[');
            for (n, item) in items.iter().enumerate() {
                if n > 0 {
                    out.push(',');
                }
                write(item, sort, out);
            }
            out.push(']');
        }
        J::Obj(items) => {
            let mut refs: Vec<&(String, J)> = items.iter().collect();
            if sort {
                refs.sort_by(|a, b| a.0.cmp(&b.0));
            }
            out.push('{');
            for (n, (k, v)) in refs.into_iter().enumerate() {
                if n > 0 {
                    out.push(',');
                }
                write_str(k, out);
                out.push(':');
                write(v, sort, out);
            }
            out.push('}');
        }
    }
}

pub fn canonical(value: &J) -> String {
    let mut out = String::new();
    write(value, true, &mut out);
    out
}

fn write_str(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            ' '..='~' => out.push(c),
            _ => {
                let mut units = [0u16; 2];
                for unit in c.encode_utf16(&mut units) {
                    let _ = write!(out, "\\u{unit:04x}");
                }
            }
        }
    }
    out.push('"');
}

/// Digits and decimal exponent of Rust's `{:e}` text.
fn sci_digits(text: &str) -> (Vec<u8>, i32) {
    let (mantissa, exponent) = text.split_once('e').unwrap_or((text, "0"));
    (
        mantissa.bytes().filter(|b| *b != b'.').collect(),
        exponent.parse().unwrap_or(0),
    )
}

/// The `n`-digit decimal nearest to `x`, an exact tie going to the even digit,
/// as CPython's `dtoa` mode 0 chooses. Rust's own rounding decides only when
/// there is no exact tie: then every correct rounding agrees.
fn nearest_digits(x: f64, n: usize) -> (Vec<u8>, i32) {
    let (wider, _) = sci_digits(&format!("{:.*e}", n, x));
    if wider.last() == Some(&b'5') {
        // f64 has at most 767 significant digits, so this expansion is exact.
        let (exact, mut exponent) = sci_digits(&format!("{x:.1100e}"));
        let tie = exact.get(n) == Some(&b'5') && exact[n + 1..].iter().all(|b| *b == b'0');
        if tie {
            let mut digits = exact[..n].to_vec();
            if digits[n - 1] % 2 == 1 {
                let mut i = n;
                while i > 0 && digits[i - 1] == b'9' {
                    digits[i - 1] = b'0';
                    i -= 1;
                }
                if i == 0 {
                    digits.insert(0, b'1');
                    digits.truncate(n);
                    exponent += 1;
                } else {
                    digits[i - 1] += 1;
                }
            }
            return (digits, exponent);
        }
    }
    sci_digits(&format!("{:.*e}", n.saturating_sub(1), x))
}

/// CPython's `repr` digits for a finite positive double: the shortest that
/// round-trip, and of those the nearest.
fn repr_digits(x: f64) -> (String, i32) {
    let shortest = sci_digits(&format!("{x:e}"));
    let nearest = nearest_digits(x, shortest.0.len());
    let text = |(d, e): &(Vec<u8>, i32)| format!("0.{}e{}", String::from_utf8_lossy(d), e + 1);
    let (digits, exponent) =
        if nearest.0.len() == shortest.0.len() && text(&nearest).parse() == Ok(x) {
            nearest
        } else {
            shortest
        };
    (String::from_utf8_lossy(&digits).into_owned(), exponent)
}

/// CPython `float.__repr__`: shortest round-trip digits, fixed notation for
/// decimal-point positions in (-4, 16], exponent notation otherwise.
pub fn py_float_repr(x: f64, out: &mut String) {
    if x.is_nan() {
        return out.push_str("NaN");
    }
    if x.is_infinite() {
        return out.push_str(if x > 0.0 { "Infinity" } else { "-Infinity" });
    }
    if x.is_sign_negative() {
        out.push('-');
    }
    if x == 0.0 {
        return out.push_str("0.0");
    }
    let (digits, exponent) = repr_digits(x.abs());
    let decpt = exponent + 1;
    let n = digits.len() as i32;
    if -4 < decpt && decpt <= 0 {
        out.push_str("0.");
        out.extend(std::iter::repeat_n('0', (-decpt) as usize));
        out.push_str(&digits);
    } else if 0 < decpt && decpt < n {
        out.push_str(&digits[..decpt as usize]);
        out.push('.');
        out.push_str(&digits[decpt as usize..]);
    } else if n <= decpt && decpt <= 16 {
        out.push_str(&digits);
        out.extend(std::iter::repeat_n('0', (decpt - n) as usize));
        out.push_str(".0");
    } else {
        out.push_str(&digits[..1]);
        if n > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        let e = decpt - 1;
        let _ = write!(out, "e{}{:02}", if e < 0 { '-' } else { '+' }, e.abs());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dump(text: &str) -> String {
        canonical(&parse(text.as_bytes(), false, 4300).expect("parse"))
    }

    #[test]
    fn floats_match_cpython_repr() {
        for (input, repr) in [
            ("1.0", "1.0"),
            ("1e16", "1e+16"),
            ("1e15", "1000000000000000.0"),
            ("0.0001", "0.0001"),
            ("0.00001", "1e-05"),
            ("-0.0", "-0.0"),
            ("1e400", "Infinity"),
            ("-1e400", "-Infinity"),
            ("123.456", "123.456"),
            ("1.5e-7", "1.5e-07"),
            ("1e100", "1e+100"),
            ("0.1", "0.1"),
            ("5e-324", "5e-324"),
            ("1.7976931348623157e308", "1.7976931348623157e+308"),
            ("1654333496277095.2", "1654333496277095.2"),
            ("1654333496277095.3", "1654333496277095.2"),
            ("0.3", "0.3"),
            ("2.5", "2.5"),
            ("9007199254740993.0", "9007199254740992.0"),
        ] {
            assert_eq!(dump(input), repr, "{input}");
        }
    }

    #[test]
    fn objects_sort_and_keep_last_duplicate() {
        assert_eq!(
            dump(r#"{"b":1,"a":[true,null],"b":2}"#),
            r#"{"a":[true,null],"b":2}"#
        );
        assert!(parse(br#"{"a":1,"a":2}"#, true, 4300).is_err());
        assert!(parse(b"NaN", true, 4300).is_err());
        assert_eq!(dump("NaN"), "NaN");
        assert_eq!(dump("-0"), "0");
        let digits = "7".repeat(700);
        assert!(parse(digits.as_bytes(), false, 640).is_err());
        assert!(parse(digits.as_bytes(), false, 0).is_ok());
        assert!(parse(format!("-{digits}").as_bytes(), false, 700).is_ok());
    }

    #[test]
    fn strings_escape_like_ensure_ascii() {
        assert_eq!(
            dump(r#""\u00e9\ud83d\ude00\u007f\u0001\/""#),
            r#""\u00e9\ud83d\ude00\u007f\u0001/""#
        );
        assert!(parse(br#""\ud800""#, false, 4300).is_err());
        assert!(parse(b"\"\x01\"", false, 4300).is_err());
    }

    #[test]
    fn rejects_what_python_rejects() {
        for bad in [
            "01",
            "1.",
            "[1,]",
            "{\"a\":1,}",
            "\u{feff}1",
            "-",
            "1 2",
            ".5",
            "+1",
        ] {
            assert!(parse(bad.as_bytes(), false, 4300).is_err(), "{bad}");
        }
    }

    #[test]
    fn python_equality_crosses_numeric_types() {
        let p = |t: &str| parse(t.as_bytes(), false, 4300).expect("parse");
        assert!(py_eq(&p("1"), &p("1.0")));
        assert!(py_eq(&p("true"), &p("1")));
        assert!(py_eq(&p("0"), &p("-0.0")));
        assert!(!py_eq(&p("1"), &p("1.5")));
        assert!(!py_eq(&p("\"1\""), &p("1")));
        assert!(py_eq(
            &p(r#"{"a":1,"b":[2]}"#),
            &p(r#"{"b":[2.0],"a":true}"#)
        ));
        assert!(py_eq(&p("9007199254740993"), &p("9007199254740993")));
        assert!(!py_eq(&p("9007199254740993"), &p("9007199254740992.0")));
    }
}
