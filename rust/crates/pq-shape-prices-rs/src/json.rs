//! Strict JSON reading. A repeated key is refused, and an integer stays distinct from a
//! float and from a boolean, as the Python reference's `type(value) is int` tests require.
use serde::de::{Deserialize, Deserializer, Error, MapAccess, SeqAccess, Visitor};
use std::collections::HashSet;
use std::fmt;

pub type Res<T> = Result<T, String>;

#[derive(Debug)]
pub enum Json {
    Null,
    Bool,
    Int(i128),
    Float(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

static NULL: Json = Json::Null;

struct Reader;

impl<'de> Visitor<'de> for Reader {
    type Value = Json;
    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("a JSON value")
    }
    fn visit_unit<E: Error>(self) -> Result<Json, E> {
        Ok(Json::Null)
    }
    fn visit_bool<E: Error>(self, _: bool) -> Result<Json, E> {
        Ok(Json::Bool)
    }
    fn visit_i64<E: Error>(self, v: i64) -> Result<Json, E> {
        Ok(Json::Int(i128::from(v)))
    }
    fn visit_u64<E: Error>(self, v: u64) -> Result<Json, E> {
        Ok(Json::Int(i128::from(v)))
    }
    fn visit_f64<E: Error>(self, v: f64) -> Result<Json, E> {
        Ok(Json::Float(v))
    }
    fn visit_str<E: Error>(self, v: &str) -> Result<Json, E> {
        Ok(Json::Str(v.to_owned()))
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Json, A::Error> {
        let mut items = Vec::new();
        while let Some(item) = seq.next_element::<Json>()? {
            items.push(item);
        }
        Ok(Json::Arr(items))
    }
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Json, A::Error> {
        // A small object is scanned; a large one (a unit's members) is indexed once it grows.
        let mut seen: Option<HashSet<String>> = None;
        let mut items: Vec<(String, Json)> = Vec::new();
        while let Some((key, value)) = map.next_entry::<String, Json>()? {
            let repeated = match seen.as_mut() {
                Some(set) => !set.insert(key.clone()),
                None => items.iter().any(|(k, _)| *k == key),
            };
            if repeated {
                return Err(A::Error::custom(format!("duplicate key {key:?}")));
            }
            if seen.is_none() && items.len() >= 16 {
                seen = Some(
                    items
                        .iter()
                        .map(|(k, _)| k.clone())
                        .chain([key.clone()])
                        .collect(),
                );
            }
            items.push((key, value));
        }
        Ok(Json::Obj(items))
    }
}

impl<'de> Deserialize<'de> for Json {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Json, D::Error> {
        d.deserialize_any(Reader)
    }
}

pub fn parse(bytes: &[u8]) -> Res<Json> {
    serde_json::from_slice::<Json>(bytes).map_err(|e| e.to_string())
}

impl Json {
    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(items) => items.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
}

/// The values of an object that has exactly `names` as its fields, in `names` order.
pub fn fields<'a, const N: usize>(
    value: &'a Json,
    names: [&str; N],
    at: &str,
) -> Res<[&'a Json; N]> {
    let refusal = || format!("{at}: expected exactly fields {names:?}");
    let Json::Obj(items) = value else {
        return Err(refusal());
    };
    if items.len() != N {
        return Err(refusal());
    }
    let mut out: [&'a Json; N] = [&NULL; N];
    for (slot, name) in out.iter_mut().zip(names) {
        *slot = value.get(name).ok_or_else(refusal)?;
    }
    Ok(out)
}

pub fn array<'a>(value: &'a Json, at: &str) -> Res<&'a [Json]> {
    match value {
        Json::Arr(items) => Ok(items),
        _ => Err(format!("{at}: expected a list")),
    }
}

/// Python's `str.isspace`: Unicode White_Space plus the four separators U+001C to U+001F.
fn is_py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// Python's `_string`: nonempty and unchanged by `strip()`.
pub fn string<'a>(value: &'a Json, at: &str) -> Res<&'a str> {
    match value {
        Json::Str(s)
            if matches!((s.chars().next(), s.chars().next_back()),
                (Some(a), Some(b)) if !is_py_space(a) && !is_py_space(b)) =>
        {
            Ok(s)
        }
        _ => Err(format!("{at}: expected a nonempty trimmed string")),
    }
}

/// Python's `_integer`: a true integer of at least `min`, and small enough to hold.
pub fn integer(value: &Json, at: &str, min: u64) -> Res<u64> {
    match value {
        Json::Int(i) => u64::try_from(*i).ok().filter(|n| *n >= min),
        _ => None,
    }
    .ok_or_else(|| format!("{at}: expected integer >= {min}"))
}

/// Python's `_number(positive=True)`: a finite number above zero, as a float.
pub fn number(value: &Json, at: &str) -> Res<f64> {
    match value {
        Json::Int(i) => Some(*i as f64),
        Json::Float(f) => Some(*f),
        _ => None,
    }
    .filter(|x| x.is_finite() && *x > 0.0)
    .ok_or_else(|| format!("{at}: expected finite positive number"))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests {
    use super::*;

    #[test]
    fn refuses_duplicates_and_keeps_types_apart() {
        assert!(parse(br#"{"a":1,"a":2}"#).is_err());
        assert!(matches!(parse(b"1").unwrap(), Json::Int(1)));
        assert!(matches!(parse(b"1.0").unwrap(), Json::Float(_)));
        assert!(matches!(parse(b"true").unwrap(), Json::Bool));
        assert!(parse(b"NaN").is_err() && parse(b"1e999").is_err() && parse(b"[1,]").is_err());
        assert!(integer(&parse(b"true").unwrap(), "x", 0).is_err());
        assert!(integer(&parse(b"2.0").unwrap(), "x", 0).is_err());
        assert!(integer(&parse(b"-1").unwrap(), "x", 0).is_err());
        assert!(number(&parse(b"0").unwrap(), "x").is_err());
        assert!(number(&parse(b"3").unwrap(), "x").unwrap() == 3.0);
    }

    #[test]
    fn trims_like_python() {
        for bad in [
            "\"\"",
            "\" a\"",
            "\"a\\u001c\"",
            "\"\\u001fa\"",
            "\"a\\u3000\"",
            "\"\\u0085\"",
        ] {
            assert!(
                string(&parse(bad.as_bytes()).unwrap(), "x").is_err(),
                "{bad}"
            );
        }
        assert!(string(&parse("\"a b\"".as_bytes()).unwrap(), "x").is_ok());
        assert!(string(&parse(b"\"\\u200ba\"").unwrap(), "x").is_ok());
    }
}
