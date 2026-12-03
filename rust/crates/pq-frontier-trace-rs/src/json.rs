//! A strict JSON reader that accepts only documents Python's `json.loads` reads to the same value.
//! Anything it is unsure of (duplicate keys, lone surrogates, integers beyond i64, deep nesting,
//! NaN/Infinity tokens, a BOM) yields `None`, which the caller turns into a decline.
use std::borrow::Cow;

const MAX_DEPTH: usize = 64;
const MAX_MEMBERS: usize = 512;

pub enum Value<'a> {
    Null,
    Bool,
    Int(i64),
    Float,
    Str(Cow<'a, str>),
    Arr(Vec<Value<'a>>),
    Obj(Vec<Member<'a>>),
}

pub struct Member<'a> {
    pub key: Cow<'a, str>,
    pub value: Value<'a>,
    /// Byte span of the value's own text in the source document.
    pub span: (usize, usize),
}

impl Value<'_> {
    pub fn member(&self, key: &str) -> Option<&Member<'_>> {
        match self {
            Value::Obj(members) => members.iter().find(|m| m.key == key),
            _ => None,
        }
    }
    /// `object.get(key)` with JSON null read as absent.
    pub fn get(&self, key: &str) -> Option<&Value<'_>> {
        self.member(key)
            .map(|m| &m.value)
            .filter(|v| !matches!(v, Value::Null))
    }
}

struct Parser<'a> {
    source: &'a str,
    text: &'a [u8],
    at: usize,
}

pub fn parse(text: &str) -> Option<Value<'_>> {
    let mut parser = Parser {
        source: text,
        text: text.as_bytes(),
        at: 0,
    };
    let value = parser.value(0)?;
    parser.space();
    (parser.at == parser.text.len()).then_some(value)
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<u8> {
        self.text.get(self.at).copied()
    }
    fn space(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.at += 1;
        }
    }
    fn eat(&mut self, byte: u8) -> Option<()> {
        (self.peek() == Some(byte)).then(|| self.at += 1)
    }
    fn word(&mut self, word: &str) -> Option<()> {
        let end = self.at.checked_add(word.len())?;
        (self.text.get(self.at..end)? == word.as_bytes()).then(|| self.at = end)
    }

    fn value(&mut self, depth: usize) -> Option<Value<'a>> {
        if depth > MAX_DEPTH {
            return None;
        }
        self.space();
        match self.peek()? {
            b'{' => self.object(depth),
            b'[' => self.array(depth),
            b'"' => self.string().map(Value::Str),
            b't' => self.word("true").map(|()| Value::Bool),
            b'f' => self.word("false").map(|()| Value::Bool),
            b'n' => self.word("null").map(|()| Value::Null),
            _ => self.number(),
        }
    }

    fn array(&mut self, depth: usize) -> Option<Value<'a>> {
        self.eat(b'[')?;
        let mut items = Vec::new();
        self.space();
        if self.eat(b']').is_some() {
            return Some(Value::Arr(items));
        }
        loop {
            items.push(self.value(depth + 1)?);
            self.space();
            if self.eat(b',').is_none() {
                self.eat(b']')?;
                return Some(Value::Arr(items));
            }
        }
    }

    fn object(&mut self, depth: usize) -> Option<Value<'a>> {
        self.eat(b'{')?;
        let mut members: Vec<Member<'a>> = Vec::new();
        self.space();
        if self.eat(b'}').is_some() {
            return Some(Value::Obj(members));
        }
        loop {
            self.space();
            let key = self.string()?;
            if members.len() >= MAX_MEMBERS || members.iter().any(|m| m.key == key) {
                return None;
            }
            self.space();
            self.eat(b':')?;
            self.space();
            let start = self.at;
            let value = self.value(depth + 1)?;
            members.push(Member {
                key,
                value,
                span: (start, self.at),
            });
            self.space();
            if self.eat(b',').is_none() {
                self.eat(b'}')?;
                return Some(Value::Obj(members));
            }
        }
    }

    fn hex4(&mut self) -> Option<u32> {
        let end = self.at.checked_add(4)?;
        let digits = std::str::from_utf8(self.text.get(self.at..end)?).ok()?;
        if !digits.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        self.at = end;
        u32::from_str_radix(digits, 16).ok()
    }

    /// The text of a string; borrowed from the source unless it holds an escape.
    fn string(&mut self) -> Option<Cow<'a, str>> {
        self.eat(b'"')?;
        let start = self.at;
        let len = self
            .text
            .get(start..)?
            .iter()
            .position(|&b| b == b'"' || b == b'\\' || b < 0x20)?;
        let end = start + len;
        if self.text.get(end) == Some(&b'"') {
            self.at = end + 1;
            return self.source.get(start..end).map(Cow::Borrowed);
        }
        self.escaped().map(Cow::Owned)
    }

    fn escaped(&mut self) -> Option<String> {
        let mut out = Vec::new();
        loop {
            let byte = self.peek()?;
            self.at += 1;
            match byte {
                b'"' => return String::from_utf8(out).ok(),
                0..=0x1f => return None,
                b'\\' => {
                    let escape = self.peek()?;
                    self.at += 1;
                    let ch = match escape {
                        b'"' => '"',
                        b'\\' => '\\',
                        b'/' => '/',
                        b'b' => '\u{8}',
                        b'f' => '\u{c}',
                        b'n' => '\n',
                        b'r' => '\r',
                        b't' => '\t',
                        b'u' => {
                            let first = self.hex4()?;
                            let code = if (0xd800..0xdc00).contains(&first) {
                                self.word("\\u")?;
                                let second = self.hex4()?;
                                if !(0xdc00..0xe000).contains(&second) {
                                    return None;
                                }
                                0x10000 + ((first - 0xd800) << 10) + (second - 0xdc00)
                            } else {
                                first
                            };
                            char::from_u32(code)?
                        }
                        _ => return None,
                    };
                    let mut buf = [0u8; 4];
                    out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
                _ => out.push(byte),
            }
        }
    }

    fn digits(&mut self) -> Option<()> {
        let start = self.at;
        while self.peek().is_some_and(|b| b.is_ascii_digit()) {
            self.at += 1;
        }
        (self.at > start).then_some(())
    }

    fn number(&mut self) -> Option<Value<'a>> {
        let start = self.at;
        self.eat(b'-');
        if self.peek()? == b'0' {
            self.at += 1;
        } else {
            self.digits()?;
        }
        let mut float = false;
        if self.eat(b'.').is_some() {
            float = true;
            self.digits()?;
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            float = true;
            self.at += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.at += 1;
            }
            self.digits()?;
        }
        let text = std::str::from_utf8(self.text.get(start..self.at)?).ok()?;
        if float {
            // Python reads 1e400 as infinity, which no reply may carry: decline instead.
            return text
                .parse::<f64>()
                .ok()
                .filter(|f| f.is_finite())
                .map(|_| Value::Float);
        }
        text.parse().ok().map(Value::Int)
    }
}
