//! `OperatorMeasurement.from_dict` acceptance and its sample median.
//!
//! This is an acceptor, not a validator: it says `Some(median)` only for an
//! object Python also accepts, and `None` ("decline") for everything else,
//! including inputs Python accepts but this subset does not model (non-ASCII
//! text, integers above 2^53, booleans). The caller re-runs Python on a decline.
use serde_json::Value;

const METHODS: [&str; 3] = ["cuda_events", "gpu_profiler", "synchronized_gpu_wall_clock"];
const FIELDS: [&str; 5] = [
    "method",
    "samples_ms",
    "warmup_iterations",
    "receipt_path",
    "receipt_sha256",
];
const EXACT: u64 = 1 << 53;

/// `value.strip() == value and value` for ASCII text, with Python's whitespace set.
fn trimmed(text: &str) -> bool {
    let space = |c: char| matches!(c, ' ' | '\t'..='\r' | '\x1c'..='\x1f');
    text.is_ascii()
        && text.chars().next().is_some_and(|c| !space(c))
        && text.chars().next_back().is_some_and(|c| !space(c))
}

fn sha256hex(text: &str) -> bool {
    text.len() == 64 && text.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Python's `type(v) in (int, float)` for a positive finite sample, as f64.
fn sample(value: &Value) -> Option<f64> {
    let Value::Number(n) = value else { return None };
    let v = if let Some(u) = n.as_u64() {
        if u > EXACT {
            return None;
        }
        u as f64
    } else if n.is_i64() {
        return None;
    } else {
        n.as_f64()?
    };
    (v.is_finite() && v > 0.0).then_some(v)
}

pub fn median_of(value: &Value) -> Option<f64> {
    let object = value.as_object()?;
    if object.len() != FIELDS.len() || FIELDS.iter().any(|f| !object.contains_key(*f)) {
        return None;
    }
    if !METHODS.contains(&object.get("method")?.as_str()?) {
        return None;
    }
    if object
        .get("warmup_iterations")?
        .as_u64()
        .is_none_or(|w| w < 1)
    {
        return None;
    }
    if !trimmed(object.get("receipt_path")?.as_str()?)
        || !sha256hex(object.get("receipt_sha256")?.as_str()?)
    {
        return None;
    }
    let samples = object.get("samples_ms")?.as_array()?;
    if samples.len() < 3 {
        return None;
    }
    let mut sorted = samples.iter().map(sample).collect::<Option<Vec<f64>>>()?;
    sorted.sort_unstable_by(f64::total_cmp);
    let n = sorted.len();
    let mid = if n % 2 == 1 {
        *sorted.get(n / 2)?
    } else {
        (sorted.get(n / 2 - 1)? + sorted.get(n / 2)?) / 2.0
    };
    mid.is_finite().then_some(mid)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn good() -> Value {
        json!({"method": "cuda_events", "samples_ms": [3.0, 1, 2.0], "warmup_iterations": 3,
               "receipt_path": "r.txt", "receipt_sha256": "a".repeat(64)})
    }

    #[test]
    fn accepts_and_takes_the_median() {
        assert_eq!(median_of(&good()), Some(2.0));
    }

    #[test]
    fn declines_each_refusal_class() {
        for (key, bad) in [
            ("method", json!("wall")),
            ("samples_ms", json!([1.0, 2.0])),
            ("samples_ms", json!([1.0, 2.0, 0.0])),
            ("samples_ms", json!([1.0, 2.0, true])),
            ("samples_ms", json!([1.0, 2.0, -3.0])),
            ("warmup_iterations", json!(0)),
            ("warmup_iterations", json!(1.0)),
            ("receipt_path", json!(" r")),
            ("receipt_path", json!("r\u{1f}")),
            ("receipt_path", json!("")),
            ("receipt_sha256", json!("A".repeat(64))),
        ] {
            let mut value = good();
            value[key] = bad;
            assert_eq!(median_of(&value), None, "{key}");
        }
        let mut extra = good();
        extra["note"] = json!(1);
        assert_eq!(median_of(&extra), None);
    }
}
