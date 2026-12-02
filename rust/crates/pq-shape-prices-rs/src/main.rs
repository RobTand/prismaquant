//! `pq-shape-prices-rs`: the shape-time price table core, one JSON request on stdin and
//! one JSON response on stdout (PQ #5645). Ops: `rows` (validate), `lookup`, `operators`.
//! A refusal is `{"ok": false}` with exit 0; the Python bridge then runs the reference,
//! which raises the exact error. Input is untrusted: nothing here may panic.
#![forbid(unsafe_code)]
#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic
)]

mod json;
mod operator;
mod table;

use json::{array, fields, integer, string, Json, Res};
use serde_json::{json, Map, Value};
use std::io::{Read, Write};
use std::process::ExitCode;
use table::{Key, Table};

const MAX_INPUT: u64 = 1 << 30;

fn key_of(raw: &Json) -> Res<Key> {
    match array(raw, "key")? {
        [Json::Str(structure), Json::Str(shape), Json::Str(family), Json::Int(rate), Json::Int(m)] => {
            Ok(Key {
                structure: structure.clone(),
                shape: shape.clone(),
                family: family.clone(),
                rate: *rate,
                m: *m,
            })
        }
        _ => Err("a key is [structure, shape, family, rate, m]".to_owned()),
    }
}

fn run(input: &[u8]) -> Res<Map<String, Value>> {
    let request = json::parse(input)?;
    let op = request.get("op").ok_or("no op")?;
    let mut out = Map::new();
    match string(op, "op")? {
        "rows" => {
            let [_, regimes, rows, pools] =
                fields(&request, ["op", "regimes", "rows", "rate_pools"], "rows")?;
            let regimes = array(regimes, "regimes")?
                .iter()
                .map(|r| integer(r, "regime", 1))
                .collect::<Res<Vec<u64>>>()?;
            let (rows, pools) = table::parse_table(&regimes, rows, pools)?;
            out.insert("rows".into(), Value::Array(rows));
            out.insert("rate_pools".into(), Value::Array(pools));
        }
        "lookup" => {
            let [_, rows, pools, keys] =
                fields(&request, ["op", "rows", "rate_pools", "keys"], "lookup")?;
            let table = Table::read(rows, pools)?;
            let answers = array(keys, "keys")?
                .iter()
                .map(|raw| table.lookup(&key_of(raw)?))
                .collect::<Res<Vec<Value>>>()?;
            out.insert("answers".into(), Value::Array(answers));
        }
        "operators" => {
            let [_, tp, units] = fields(&request, ["op", "tp", "units"], "operators")?;
            let tp = integer(tp, "tp", 1)?;
            let shapes = array(units, "units")?
                .iter()
                .map(|unit| {
                    let [structure, members] = fields(unit, ["structure", "members"], "unit")?;
                    Ok(operator::derive(structure, tp, members).map_or(Value::Null, Value::String))
                })
                .collect::<Res<Vec<Value>>>()?;
            out.insert("shapes".into(), Value::Array(shapes));
        }
        other => return Err(format!("unknown op {other:?}")),
    }
    Ok(out)
}

fn main() -> ExitCode {
    let mut input = Vec::new();
    let read = std::io::stdin()
        .lock()
        .take(MAX_INPUT + 1)
        .read_to_end(&mut input);
    if read.is_err() || input.len() as u64 > MAX_INPUT {
        eprintln!("pq-shape-prices-rs: cannot read the request");
        return ExitCode::from(2);
    }
    let response = match run(&input) {
        Ok(mut body) => {
            body.insert("ok".into(), Value::Bool(true));
            Value::Object(body)
        }
        Err(error) => json!({"ok": false, "error": error}),
    };
    let mut stdout = std::io::stdout().lock();
    if serde_json::to_writer(&mut stdout, &response).is_err() || stdout.flush().is_err() {
        eprintln!("pq-shape-prices-rs: cannot write the response");
        return ExitCode::from(2);
    }
    ExitCode::SUCCESS
}
