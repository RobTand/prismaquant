//! Strict JSON tree with Python `json.loads` semantics, and the Python value
//! rules the reader needs (`==`, `repr`, `str.strip`). Anything this parser
//! cannot read exactly as Python would is a `Stop::Defer`, never a guess.
use std::collections::HashSet;

#[derive(Clone, Debug)]
pub enum J {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Arr(Vec<J>),
    Obj(Vec<(String, J)>),
}

/// `Refuse` is a Python `RuntimePriceError`; `Defer` hands the decision to Python.
#[derive(Debug)]
pub enum Stop {
    Refuse(String),
    Defer(String),
}
pub type R<T> = Result<T, Stop>;

pub fn refuse<T>(m: impl Into<String>) -> R<T> {
    Err(Stop::Refuse(m.into()))
}
pub fn defer<T>(m: impl Into<String>) -> R<T> {
    Err(Stop::Defer(m.into()))
}

impl J {
    pub fn get(&self, k: &str) -> Option<&J> {
        match self {
            J::Obj(p) => p.iter().find(|(n, _)| n == k).map(|(_, v)| v),
            _ => None,
        }
    }
    pub fn has(&self, k: &str) -> bool {
        self.get(k).is_some()
    }
    pub fn is_obj(&self) -> bool {
        matches!(self, J::Obj(_))
    }
    pub fn is_null(&self) -> bool {
        matches!(self, J::Null)
    }
    pub fn keys(&self) -> Vec<&str> {
        match self {
            J::Obj(p) => p.iter().map(|(k, _)| k.as_str()).collect(),
            _ => Vec::new(),
        }
    }
    pub fn str(&self) -> Option<&str> {
        match self {
            J::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn int(&self) -> Option<i64> {
        match self {
            J::Int(i) => Some(*i),
            _ => None,
        }
    }
    pub fn arr(&self) -> &[J] {
        match self {
            J::Arr(a) => a,
            _ => &[],
        }
    }
    /// Python truthiness of a parsed value.
    pub fn truthy(&self) -> bool {
        match self {
            J::Null => false,
            J::Bool(b) => *b,
            J::Int(i) => *i != 0,
            J::Float(f) => *f != 0.0,
            J::Str(s) => !s.is_empty(),
            J::Arr(a) => !a.is_empty(),
            J::Obj(o) => !o.is_empty(),
        }
    }
    pub fn pytype(&self) -> &'static str {
        match self {
            J::Null => "NoneType",
            J::Bool(_) => "bool",
            J::Int(_) => "int",
            J::Float(_) => "float",
            J::Str(_) => "str",
            J::Arr(_) => "list",
            J::Obj(_) => "dict",
        }
    }
}

pub fn opt_int(v: Option<i64>) -> J {
    v.map_or(J::Null, J::Int)
}

// ---------------------------------------------------------------- parse

struct P<'a> {
    s: &'a [u8],
    text: &'a str,
    i: usize,
}

const MAX_DEPTH: usize = 64;

/// Parse a document as `strict_json_loads` does, or stop.
pub fn parse(raw: &[u8]) -> R<J> {
    let head = raw.get(..4).unwrap_or(raw);
    if head.contains(&0)
        || raw.starts_with(&[0xEF, 0xBB, 0xBF])
        || raw.starts_with(&[0xFF, 0xFE])
        || raw.starts_with(&[0xFE, 0xFF])
    {
        return defer("encoding detection");
    }
    let Ok(text) = std::str::from_utf8(raw) else {
        return defer("not utf-8");
    };
    let mut p = P { s: raw, text, i: 0 };
    let v = p.value(0)?;
    p.ws();
    if p.i != p.s.len() {
        return defer("trailing data");
    }
    Ok(v)
}

impl P<'_> {
    fn peek(&self) -> Option<u8> {
        self.s.get(self.i).copied()
    }
    fn ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.i = self.i.saturating_add(1);
        }
    }
    fn bump(&mut self) {
        self.i = self.i.saturating_add(1);
    }
    fn eat(&mut self, c: u8) -> R<()> {
        if self.peek() == Some(c) {
            self.bump();
            Ok(())
        } else {
            defer("syntax")
        }
    }
    fn lit(&mut self, word: &str, v: J) -> R<J> {
        let end = self.i.saturating_add(word.len());
        if self.s.get(self.i..end) == Some(word.as_bytes()) {
            self.i = end;
            Ok(v)
        } else {
            defer("syntax")
        }
    }
    fn value(&mut self, depth: usize) -> R<J> {
        self.ws();
        if depth > MAX_DEPTH {
            return defer("nesting");
        }
        match self.peek() {
            Some(b'{') => self.object(depth),
            Some(b'[') => self.array(depth),
            Some(b'"') => Ok(J::Str(self.string()?)),
            Some(b't') => self.lit("true", J::Bool(true)),
            Some(b'f') => self.lit("false", J::Bool(false)),
            Some(b'n') => self.lit("null", J::Null),
            Some(b'-' | b'0'..=b'9') => self.number(),
            _ => defer("syntax"),
        }
    }
    fn array(&mut self, depth: usize) -> R<J> {
        self.bump();
        let mut out = Vec::new();
        self.ws();
        if self.peek() == Some(b']') {
            self.bump();
            return Ok(J::Arr(out));
        }
        loop {
            out.push(self.value(depth.saturating_add(1))?);
            self.ws();
            match self.peek() {
                Some(b',') => self.bump(),
                Some(b']') => {
                    self.bump();
                    return Ok(J::Arr(out));
                }
                _ => return defer("syntax"),
            }
        }
    }
    fn object(&mut self, depth: usize) -> R<J> {
        self.bump();
        let mut out: Vec<(String, J)> = Vec::new();
        self.ws();
        if self.peek() == Some(b'}') {
            self.bump();
            return Ok(J::Obj(out));
        }
        loop {
            self.ws();
            let key = self.string()?;
            self.ws();
            self.eat(b':')?;
            let v = self.value(depth.saturating_add(1))?;
            out.push((key, v));
            self.ws();
            match self.peek() {
                Some(b',') => self.bump(),
                Some(b'}') => {
                    self.bump();
                    break;
                }
                _ => return defer("syntax"),
            }
        }
        // Small objects (every report row) compare pairwise: hashing each one costs more than it saves.
        let repeated = if out.len() <= 24 {
            out.iter()
                .enumerate()
                .any(|(i, (k, _))| out.iter().take(i).any(|(p, _)| p == k))
        } else {
            let mut seen = HashSet::new();
            out.iter().any(|(k, _)| !seen.insert(k.as_str()))
        };
        if repeated {
            return defer("duplicate JSON key; Python words it with the artifact path");
        }
        Ok(J::Obj(out))
    }
    fn hex4(&mut self) -> R<u32> {
        let end = self.i.saturating_add(4);
        let digits = self
            .s
            .get(self.i..end)
            .and_then(|b| std::str::from_utf8(b).ok());
        let n = digits
            .filter(|d| d.bytes().all(|b| b.is_ascii_hexdigit()))
            .and_then(|d| u32::from_str_radix(d, 16).ok());
        self.i = end;
        n.map_or_else(|| defer("syntax"), Ok)
    }
    fn string(&mut self) -> R<String> {
        self.eat(b'"')?;
        let mut out = String::new();
        loop {
            let start = self.i;
            while let Some(b) = self.peek() {
                if b == b'"' || b == b'\\' || b < 0x20 {
                    break;
                }
                self.bump();
            }
            out.push_str(self.text.get(start..self.i).unwrap_or(""));
            match self.peek() {
                Some(b'"') => {
                    self.bump();
                    return Ok(out);
                }
                Some(b'\\') => {
                    self.bump();
                    let c = self.peek();
                    self.bump();
                    match c {
                        Some(b'"') => out.push('"'),
                        Some(b'\\') => out.push('\\'),
                        Some(b'/') => out.push('/'),
                        Some(b'b') => out.push('\u{8}'),
                        Some(b'f') => out.push('\u{c}'),
                        Some(b'n') => out.push('\n'),
                        Some(b'r') => out.push('\r'),
                        Some(b't') => out.push('\t'),
                        Some(b'u') => {
                            let hi = self.hex4()?;
                            let cp = if (0xD800..0xDC00).contains(&hi) {
                                if self.s.get(self.i..self.i.saturating_add(2)) != Some(b"\\u") {
                                    return defer("lone surrogate");
                                }
                                self.i = self.i.saturating_add(2);
                                let lo = self.hex4()?;
                                if !(0xDC00..0xE000).contains(&lo) {
                                    return defer("lone surrogate");
                                }
                                0x10000_u32
                                    .saturating_add(
                                        (hi.saturating_sub(0xD800)).saturating_mul(0x400),
                                    )
                                    .saturating_add(lo.saturating_sub(0xDC00))
                            } else {
                                hi
                            };
                            match char::from_u32(cp) {
                                Some(ch) => out.push(ch),
                                None => return defer("lone surrogate"),
                            }
                        }
                        _ => return defer("syntax"),
                    }
                }
                _ => return defer("syntax"),
            }
        }
    }
    fn number(&mut self) -> R<J> {
        let start = self.i;
        if self.peek() == Some(b'-') {
            self.bump();
        }
        match self.peek() {
            Some(b'0') => self.bump(),
            Some(b'1'..=b'9') => self.digits(),
            _ => return defer("syntax"),
        }
        let mut float = false;
        if self.peek() == Some(b'.')
            && matches!(self.s.get(self.i.saturating_add(1)), Some(b'0'..=b'9'))
        {
            float = true;
            self.bump();
            self.digits();
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            let mut j = self.i.saturating_add(1);
            if matches!(self.s.get(j), Some(b'+' | b'-')) {
                j = j.saturating_add(1);
            }
            if matches!(self.s.get(j), Some(b'0'..=b'9')) {
                float = true;
                self.i = j;
                self.digits();
            }
        }
        let t = self.text.get(start..self.i).unwrap_or("");
        if float {
            t.parse::<f64>().map(J::Float).or_else(|_| defer("number"))
        } else {
            t.parse::<i64>()
                .map(J::Int)
                .or_else(|_| defer("integer outside i64"))
        }
    }
    fn digits(&mut self) {
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.bump();
        }
    }
}

// ---------------------------------------------------- Python value rules

/// `str.isspace`-class characters that `str.strip()` removes.
pub fn py_space(c: char) -> bool {
    matches!(c, '\t'..='\r' | '\u{1c}'..='\u{1f}' | ' ' | '\u{85}' | '\u{a0}' | '\u{1680}' | '\u{2000}'..='\u{200a}' | '\u{2028}' | '\u{2029}' | '\u{202f}' | '\u{205f}' | '\u{3000}')
}

pub fn repr_str(s: &str) -> R<String> {
    if !s.is_ascii() {
        return defer("non-ascii repr");
    }
    let q = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::from(q);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == q => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || c == '\u{7f}' => {
                out.push_str(&format!("\\x{:02x}", c as u32))
            }
            c => out.push(c),
        }
    }
    out.push(q);
    Ok(out)
}

/// Python `repr` of a parsed value; floats and non-ASCII text defer.
pub fn repr(v: &J) -> R<String> {
    Ok(match v {
        J::Null => "None".into(),
        J::Bool(true) => "True".into(),
        J::Bool(false) => "False".into(),
        J::Int(i) => i.to_string(),
        J::Float(_) => return defer("float repr"),
        J::Str(s) => repr_str(s)?,
        J::Arr(a) => format!(
            "[{}]",
            a.iter().map(repr).collect::<R<Vec<_>>>()?.join(", ")
        ),
        J::Obj(o) => format!(
            "{{{}}}",
            o.iter()
                .map(|(k, v)| Ok(format!("{}: {}", repr_str(k)?, repr(v)?)))
                .collect::<R<Vec<_>>>()?
                .join(", ")
        ),
    })
}

pub fn repr_strs<S: AsRef<str>>(items: &[S]) -> R<String> {
    Ok(format!(
        "[{}]",
        items
            .iter()
            .map(|s| repr_str(s.as_ref()))
            .collect::<R<Vec<_>>>()?
            .join(", ")
    ))
}

fn num(v: &J) -> Option<(Option<i64>, f64)> {
    match v {
        J::Bool(b) => Some((Some(i64::from(*b)), f64::from(u8::from(*b)))),
        J::Int(i) => Some((Some(*i), *i as f64)),
        J::Float(f) => Some((None, *f)),
        _ => None,
    }
}

/// Python `==` between two parsed values (`True == 1 == 1.0`).
pub fn py_eq(a: &J, b: &J) -> bool {
    match (a, b) {
        (J::Null, J::Null) => true,
        (J::Str(x), J::Str(y)) => x == y,
        (J::Arr(x), J::Arr(y)) => x.len() == y.len() && x.iter().zip(y).all(|(p, q)| py_eq(p, q)),
        (J::Obj(x), J::Obj(y)) => {
            x.len() == y.len() && x.iter().all(|(k, v)| b.get(k).is_some_and(|w| py_eq(v, w)))
        }
        _ => match (num(a), num(b)) {
            (Some((Some(i), _)), Some((Some(j), _))) => i == j,
            (Some((Some(i), _)), Some((None, f))) | (Some((None, f)), Some((Some(i), _))) => {
                (i64::MIN as f64..-(i64::MIN as f64)).contains(&f)
                    && f.fract() == 0.0
                    && f as i64 == i
            }
            (Some((None, f)), Some((None, g))) => f == g,
            _ => false,
        },
    }
}

fn same_type(a: &J, b: &J) -> bool {
    a.pytype() == b.pytype()
}

/// `runtime_provenance._equal`: `py_eq`, but a bool/int expectation also needs the same type.
/// Returns the message location of the first difference (nested keys extend it), or `None`.
pub fn py_equal_strict(actual: &J, expected: &J, w: &str) -> Option<String> {
    match (actual, expected) {
        (J::Obj(a), J::Obj(e)) => {
            if a.len() != e.len() || e.iter().any(|(k, _)| !actual.has(k)) {
                return Some(w.into());
            }
            e.iter().find_map(|(k, v)| {
                actual
                    .get(k)
                    .and_then(|x| py_equal_strict(x, v, &format!("{w} {k}")))
            })
        }
        (J::Arr(a), J::Arr(e)) => {
            if a.len() != e.len() {
                return Some(w.into());
            }
            a.iter().zip(e).find_map(|(x, y)| py_equal_strict(x, y, w))
        }
        _ => ((!same_type(actual, expected) && matches!(expected, J::Bool(_) | J::Int(_)))
            || !py_eq(actual, expected))
        .then(|| w.into()),
    }
}

// ------------------------------------------------------------ JSON output

pub fn write_str(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

pub fn write(out: &mut String, v: &J) {
    match v {
        J::Null => out.push_str("null"),
        J::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        J::Int(i) => out.push_str(&i.to_string()),
        J::Float(_) => out.push_str("null"),
        J::Str(s) => write_str(out, s),
        J::Arr(a) => {
            out.push('[');
            for (n, x) in a.iter().enumerate() {
                if n > 0 {
                    out.push(',');
                }
                write(out, x);
            }
            out.push(']');
        }
        J::Obj(o) => {
            out.push('{');
            for (n, (k, x)) in o.iter().enumerate() {
                if n > 0 {
                    out.push(',');
                }
                write_str(out, k);
                out.push(':');
                write(out, x);
            }
            out.push('}');
        }
    }
}
