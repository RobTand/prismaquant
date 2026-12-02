//! The shape-time table: strict row and pool validation, and exact or pooled lookup.
//! Mirrors `prismaquant/shape_runtime_prices.py`; the Python reference is the oracle.
use crate::json::{array, fields, integer, number, string, Json, Res};
use serde_json::{json, Number, Value};
use std::collections::{BTreeMap, BTreeSet, HashMap};

const DENSE: &str = "dense";
const ROUTED: &str = "routed_moe";
const TIMING_METHODS: [&str; 2] = ["cuda_events", "gpu_profiler"];

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Key {
    pub structure: String,
    pub shape: String,
    pub family: String,
    pub rate: i128,
    pub m: i128,
}

pub struct Row {
    key: Key,
    rate: u64,
    m: u64,
    symbol: String,
    decoder: String,
    method: String,
    samples: Vec<f64>,
    warmup: u64,
    path: String,
    sha: String,
}

pub struct Pool {
    structure: String,
    shape: String,
    family: String,
    symbol: String,
    decoder: String,
    rates: Vec<u64>,
}

impl Pool {
    fn covers(&self, key: &Key) -> bool {
        self.structure == key.structure
            && self.shape == key.shape
            && self.family == key.family
            && self.rates.iter().any(|r| i128::from(*r) == key.rate)
    }
}

pub fn num(x: f64) -> Res<Value> {
    Number::from_f64(x)
        .map(Value::Number)
        .ok_or_else(|| "non-finite number".to_owned())
}

/// `statistics.median`: the middle sample, or the mean of the middle two.
fn median(samples: &[f64]) -> Res<f64> {
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    let at = |i: usize| {
        sorted
            .get(i)
            .copied()
            .ok_or_else(|| "median of no samples".to_owned())
    };
    if n % 2 == 1 {
        at(n / 2)
    } else {
        Ok((at((n / 2).wrapping_sub(1))? + at(n / 2)?) / 2.0)
    }
}

fn positive_digits(s: &str) -> bool {
    s.bytes().all(|b| b.is_ascii_digit()) && s.bytes().next().is_some_and(|b| b != b'0')
}

/// Decimal doubling of a digit string, so extents of any length compare exactly.
fn doubled(digits: &str) -> String {
    let mut carry = 0u8;
    let mut out = String::new();
    for b in digits.bytes().rev() {
        let v = b.saturating_sub(b'0') * 2 + carry;
        out.push(char::from(b'0' + v % 10));
        carry = v / 10;
    }
    if carry > 0 {
        out.push(char::from(b'0' + carry));
    }
    out.chars().rev().collect()
}

fn routed_shape(shape: &str) -> bool {
    let Some(rest) = shape.strip_prefix('E') else {
        return false;
    };
    let Some((n, rest)) = rest.split_once(":w13=") else {
        return false;
    };
    let Some((w13, w2)) = rest.split_once(":w2=") else {
        return false;
    };
    let (Some((a, b)), Some((c, d))) = (w13.split_once('x'), w2.split_once('x')) else {
        return false;
    };
    [n, a, b, c, d].into_iter().all(positive_digits) && a == doubled(d) && b == c
}

fn validate_shape(structure: &str, shape: &str, at: &str) -> Res<()> {
    let ok = match structure {
        DENSE => shape
            .split_once('x')
            .is_some_and(|(n, k)| positive_digits(n) && positive_digits(k)),
        ROUTED => routed_shape(shape),
        _ => return Err(format!("{at}: structure must be dense or routed_moe")),
    };
    if ok {
        Ok(())
    } else {
        Err(format!("{at}: shape {shape:?} is not a {structure} shape"))
    }
}

fn lane(value: &Json, at: &str) -> Res<(String, String)> {
    let [symbol, decoder] = fields(value, ["symbol", "decoder"], at)?;
    Ok((
        string(symbol, at)?.to_owned(),
        string(decoder, at)?.to_owned(),
    ))
}

fn parse_row(raw: &Json, at: &str, regimes: Option<&[u64]>) -> Res<Row> {
    let [structure, shape, family, rate, m, kernel_lane, measurement] = fields(
        raw,
        [
            "structure",
            "rank_local_shape",
            "family",
            "rate_q256",
            "m",
            "kernel_lane",
            "measurement",
        ],
        at,
    )?;
    let (structure, shape) = (string(structure, at)?, string(shape, at)?);
    validate_shape(structure, shape, at)?;
    let family = string(family, at)?;
    let (rate, m) = (integer(rate, at, 1)?, integer(m, at, 1)?);
    if regimes.is_some_and(|r| !r.contains(&m)) {
        return Err(format!("{at}: M={m} is not a regime the context declares"));
    }
    let [method, samples, warmup, path, sha] = fields(
        measurement,
        [
            "method",
            "samples_ms",
            "warmup_iterations",
            "receipt_path",
            "receipt_sha256",
        ],
        at,
    )?;
    let method = string(method, at)?;
    if !TIMING_METHODS.contains(&method) {
        return Err(format!("{at}: method must be one of {TIMING_METHODS:?}"));
    }
    let samples = array(samples, at)?;
    if samples.len() < 3 {
        return Err(format!("{at}: at least three repeated samples"));
    }
    let samples = samples
        .iter()
        .map(|v| number(v, at))
        .collect::<Res<Vec<f64>>>()?;
    let sha = match sha {
        Json::Str(s)
            if s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) =>
        {
            s
        }
        _ => return Err(format!("{at}: expected lowercase SHA-256")),
    };
    let (symbol, decoder) = lane(kernel_lane, at)?;
    Ok(Row {
        key: Key {
            structure: structure.to_owned(),
            shape: shape.to_owned(),
            family: family.to_owned(),
            rate: i128::from(rate),
            m: i128::from(m),
        },
        rate,
        m,
        symbol,
        decoder,
        method: method.to_owned(),
        samples,
        warmup: integer(warmup, at, 1)?,
        path: string(path, at)?.to_owned(),
        sha: sha.clone(),
    })
}

fn parse_pool(raw: &Json, at: &str) -> Res<Pool> {
    let [structure, shape, family, kernel_lane, rates] = fields(
        raw,
        [
            "structure",
            "rank_local_shape",
            "family",
            "kernel_lane",
            "rates_q256",
        ],
        at,
    )?;
    let (structure, shape) = (string(structure, at)?, string(shape, at)?);
    validate_shape(structure, shape, at)?;
    let rates = array(rates, at)?
        .iter()
        .map(|r| integer(r, at, 1))
        .collect::<Res<Vec<u64>>>()?;
    if rates.len() < 2 || rates.windows(2).any(|w| w.first() >= w.get(1)) {
        return Err(format!(
            "{at}: rates_q256 must list at least two ascending distinct rates"
        ));
    }
    let (symbol, decoder) = lane(kernel_lane, at)?;
    Ok(Pool {
        structure: structure.to_owned(),
        shape: shape.to_owned(),
        family: string(family, at)?.to_owned(),
        symbol,
        decoder,
        rates,
    })
}

fn row_json(row: &Row) -> Res<Value> {
    let samples = row
        .samples
        .iter()
        .map(|s| num(*s))
        .collect::<Res<Vec<Value>>>()?;
    Ok(json!({
        "structure": row.key.structure, "rank_local_shape": row.key.shape,
        "family": row.key.family, "rate_q256": row.rate, "m": row.m,
        "kernel_lane": {"symbol": row.symbol, "decoder": row.decoder},
        "measurement": {"method": row.method, "samples_ms": samples,
                        "warmup_iterations": row.warmup, "receipt_path": row.path,
                        "receipt_sha256": row.sha}}))
}

fn pool_json(pool: &Pool) -> Value {
    json!({"structure": pool.structure, "rank_local_shape": pool.shape, "family": pool.family,
           "kernel_lane": {"symbol": pool.symbol, "decoder": pool.decoder},
           "rates_q256": pool.rates})
}

/// Validate a table's rows against its declared regimes, then its pools against the rows.
/// Returns the rows sorted by key, as the reference does, and the pools in declared order.
pub fn parse_table(regimes: &[u64], rows: &Json, pools: &Json) -> Res<(Vec<Value>, Vec<Value>)> {
    let rows = array(rows, "shape table rows")?;
    if rows.is_empty() {
        return Err("shape table rows must be a nonempty list".to_owned());
    }
    let mut keyed = BTreeMap::new();
    for (i, raw) in rows.iter().enumerate() {
        let row = parse_row(raw, &format!("shape row {i}"), Some(regimes))?;
        if let Some(old) = keyed.insert(row.key.clone(), row) {
            return Err(format!("duplicate shape row {:?}", old.key));
        }
    }
    let seen: BTreeSet<u64> = keyed.values().map(|r| r.m).collect();
    if seen != regimes.iter().copied().collect() {
        return Err("context regimes differ from the rows' regimes".to_owned());
    }
    let mut parsed: Vec<Pool> = Vec::new();
    for (i, raw) in array(pools, "rate_pools")?.iter().enumerate() {
        let at = format!("rate pool {i}");
        let pool = parse_pool(raw, &at)?;
        if parsed.iter().any(|o| {
            (&o.structure, &o.shape, &o.family) == (&pool.structure, &pool.shape, &pool.family)
                && o.rates.iter().any(|r| pool.rates.contains(r))
        }) {
            return Err(format!("{at}: a rate may belong to one pool only"));
        }
        let mut sources = keyed.values().filter(|r| pool.covers(&r.key)).peekable();
        if sources.peek().is_none() {
            return Err(format!("{at}: no row measures any pooled rate"));
        }
        if sources.any(|r| (&r.symbol, &r.decoder) != (&pool.symbol, &pool.decoder)) {
            return Err(format!(
                "{at}: pooling is allowed only across rows that share the pool's kernel lane"
            ));
        }
        parsed.push(pool);
    }
    let rows = keyed.values().map(row_json).collect::<Res<Vec<Value>>>()?;
    Ok((rows, parsed.iter().map(pool_json).collect()))
}

pub struct Table {
    rows: Vec<Row>,
    index: HashMap<Key, usize>,
    pools: Vec<Pool>,
}

impl Table {
    /// A table the caller already holds, in the caller's row order, so answers name row indices.
    pub fn read(rows: &Json, pools: &Json) -> Res<Table> {
        let rows = array(rows, "rows")?
            .iter()
            .enumerate()
            .map(|(i, raw)| parse_row(raw, &format!("row {i}"), None))
            .collect::<Res<Vec<Row>>>()?;
        let mut index = HashMap::new();
        for (i, row) in rows.iter().enumerate() {
            if index.insert(row.key.clone(), i).is_some() {
                return Err(format!("duplicate shape row {:?}", row.key));
            }
        }
        let pools = array(pools, "rate_pools")?
            .iter()
            .enumerate()
            .map(|(i, raw)| parse_pool(raw, &format!("pool {i}")))
            .collect::<Res<Vec<Pool>>>()?;
        Ok(Table { rows, index, pools })
    }

    fn row_at(&self, key: &Key) -> Option<(usize, &Row)> {
        let i = *self.index.get(key)?;
        Some((i, self.rows.get(i)?))
    }

    /// `ShapeRuntimeTable.lookup` without the canonical fallback: a covering pool answers
    /// for its rates, otherwise the exact row does.
    pub fn lookup(&self, key: &Key) -> Res<Value> {
        let Some((p, pool)) = self.pools.iter().enumerate().find(|(_, p)| p.covers(key)) else {
            return match self.row_at(key) {
                Some((i, row)) => {
                    Ok(json!({"s": "row", "i": i, "median": num(median(&row.samples)?)?}))
                }
                None => Ok(json!({"s": "miss"})),
            };
        };
        let mut samples = Vec::new();
        let mut medians = Vec::new();
        for &rate in &pool.rates {
            let at = Key {
                rate: i128::from(rate),
                ..key.clone()
            };
            if let Some((_, row)) = self.row_at(&at) {
                samples.extend_from_slice(&row.samples);
                medians.push((rate, median(&row.samples)?));
            }
        }
        if medians.is_empty() {
            return Ok(json!({"s": "pool_empty"}));
        }
        let spread = if medians.len() > 1 {
            let hi = medians.iter().map(|m| m.1).fold(f64::MIN, f64::max);
            let lo = medians.iter().map(|m| m.1).fold(f64::MAX, f64::min);
            num(hi - lo)?
        } else {
            Value::Null
        };
        let rates: Vec<String> = pool.rates.iter().map(u64::to_string).collect();
        let pool_id = format!(
            "pool|{}|{}|{}|R{}|M{}",
            pool.structure,
            pool.shape,
            pool.family,
            rates.join("+"),
            key.m
        );
        let pairs = medians
            .iter()
            .map(|(r, v)| Ok(json!([r, num(*v)?])))
            .collect::<Res<Vec<Value>>>()?;
        let pooled = num(median(&samples)?)?;
        let samples = samples
            .iter()
            .map(|s| num(*s))
            .collect::<Res<Vec<Value>>>()?;
        Ok(
            json!({"s": "pool", "p": p, "median": pooled, "samples": samples,
                  "medians": pairs, "spread": spread, "pool_id": pool_id}),
        )
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests {
    use super::*;
    use crate::json::parse;

    fn row(shape: &str, rate: u64, m: u64, samples: &str) -> String {
        format!(
            r#"{{"structure":"dense","rank_local_shape":"{shape}","family":"F","rate_q256":{rate},"m":{m},
            "kernel_lane":{{"symbol":"s","decoder":"d"}},
            "measurement":{{"method":"cuda_events","samples_ms":{samples},"warmup_iterations":3,
            "receipt_path":"r.json","receipt_sha256":"{}"}}}}"#,
            "a".repeat(64)
        )
    }

    fn rows(items: &[String]) -> Json {
        parse(format!("[{}]", items.join(",")).as_bytes()).unwrap()
    }

    #[test]
    fn shapes_follow_the_reference_grammar() {
        assert!(validate_shape("dense", "4096x1024", "x").is_ok());
        for bad in ["0x4", "4x", "4x4x4", "04x4", "4 x4", ""] {
            assert!(validate_shape("dense", bad, "x").is_err(), "{bad}");
        }
        assert!(validate_shape("routed_moe", "E288:w13=2048x4096:w2=4096x1024", "x").is_ok());
        assert!(validate_shape("routed_moe", "E288:w13=2048x4096:w2=4096x1025", "x").is_err());
        let big = "9".repeat(40);
        let twice = doubled(&big);
        assert!(validate_shape("routed_moe", &format!("E1:w13={twice}x7:w2=7x{big}"), "x").is_ok());
        assert!(validate_shape("other", "1x1", "x").is_err());
    }

    #[test]
    fn parses_sorts_and_refuses() {
        let a = row("2x2", 10, 1, "[3,1,2.5]");
        let b = row("1x1", 10, 1, "[1,2,3]");
        let (out, _) = parse_table(&[1], &rows(&[a.clone(), b]), &rows(&[])).unwrap();
        assert_eq!(out[0]["rank_local_shape"], "1x1");
        assert!(parse_table(&[1], &rows(&[a.clone(), a.clone()]), &rows(&[])).is_err());
        assert!(parse_table(&[1, 2], &rows(std::slice::from_ref(&a)), &rows(&[])).is_err());
        assert!(parse_table(&[1], &rows(&[a.replace("[3,1,2.5]", "[3,1]")]), &rows(&[])).is_err());
        assert!(parse_table(
            &[1],
            &rows(&[a.replace("[3,1,2.5]", "[3,1,true]")]),
            &rows(&[])
        )
        .is_err());
        assert!(parse_table(
            &[1],
            &rows(&[a.replace("\"m\":1", "\"m\":1.0")]),
            &rows(&[])
        )
        .is_err());
        assert!(parse_table(&[1], &rows(&[]), &rows(&[])).is_err());
    }

    #[test]
    fn median_and_pool_lookup() {
        assert_eq!(median(&[4.0, 1.0, 3.0, 2.0]).unwrap(), 2.5);
        assert_eq!(median(&[5.0, 1.0, 3.0]).unwrap(), 3.0);
        let r1 = row("2x2", 10, 1, "[1,2,3]");
        let r2 = row("2x2", 20, 1, "[5,6,7]");
        let pool = r#"{"structure":"dense","rank_local_shape":"2x2","family":"F",
            "kernel_lane":{"symbol":"s","decoder":"d"},"rates_q256":[10,20,30]}"#
            .to_owned();
        let table = Table::read(&rows(&[r1, r2]), &rows(&[pool])).unwrap();
        let key = |rate| Key {
            structure: "dense".into(),
            shape: "2x2".into(),
            family: "F".into(),
            rate,
            m: 1,
        };
        let hit = table.lookup(&key(20)).unwrap();
        assert_eq!(hit["s"], "pool");
        assert_eq!(hit["median"], 4.0);
        assert_eq!(hit["pool_id"], "pool|dense|2x2|F|R10+20+30|M1");
        assert_eq!(hit["spread"], 4.0);
        assert_eq!(table.lookup(&key(40)).unwrap()["s"], "miss");
    }
}
