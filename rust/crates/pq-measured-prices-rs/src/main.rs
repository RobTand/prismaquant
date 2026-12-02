//! Standalone price kernels for `prismaquant.measured_runtime_prices`.
//!
//! One JSON request on stdin, one JSON reply on stdout. A reply of
//! `status: "decline"` is not a verdict: the Python reference decides.
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::indexing_slicing
    )
)]
mod bootstrap;
mod measure;
mod mt;

use serde::Deserialize;
use serde_json::{json, value::RawValue, Value};
use std::io::{Read, Write};

const REQUEST: &str = "prismaquant.measured_prices.request.v1";
const RESULT: &str = "prismaquant.measured_prices.result.v1";

#[derive(Deserialize)]
struct Op {
    op: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Measurements {
    schema: String,
    #[serde(rename = "op")]
    _op: String,
    items: Vec<Option<Box<RawValue>>>,
}

fn check_schema(schema: &str) -> Result<(), String> {
    if schema == REQUEST {
        Ok(())
    } else {
        Err(format!("unknown request schema {schema:?}"))
    }
}

fn bootstrap(input: &[u8]) -> Result<Value, String> {
    let req: bootstrap::Request =
        serde_json::from_slice(input).map_err(|e| format!("bad request: {e}"))?;
    check_schema(&req.schema)?;
    Ok(match bootstrap::run(&req) {
        Ok(values) => json!({"schema": RESULT, "status": "ok", "values": values}),
        Err(reason) => json!({"schema": RESULT, "status": "decline", "reason": reason}),
    })
}

fn measurements(input: &[u8]) -> Result<Value, String> {
    let req: Measurements =
        serde_json::from_slice(input).map_err(|e| format!("bad request: {e}"))?;
    check_schema(&req.schema)?;
    let medians: Vec<Option<f64>> = req
        .items
        .iter()
        .map(|item| {
            let value: Value = serde_json::from_str(item.as_ref()?.get()).ok()?;
            measure::median_of(&value)
        })
        .collect();
    Ok(json!({"schema": RESULT, "status": "ok", "medians": medians}))
}

fn run() -> Result<(), String> {
    let mut input = Vec::new();
    std::io::stdin()
        .read_to_end(&mut input)
        .map_err(|e| e.to_string())?;
    let Op { op } = serde_json::from_slice(&input).map_err(|e| format!("bad request: {e}"))?;
    let reply = match op.as_str() {
        "bootstrap" => bootstrap(&input)?,
        "measurements" => measurements(&input)?,
        other => return Err(format!("unknown op {other:?}")),
    };
    let mut out = std::io::stdout().lock();
    serde_json::to_writer(&mut out, &reply).map_err(|e| e.to_string())?;
    out.write_all(b"\n").map_err(|e| e.to_string())
}

fn main() {
    if let Err(message) = run() {
        eprintln!("pq-measured-prices-rs: {message}");
        std::process::exit(2);
    }
}

#[cfg(test)]
mod tests {
    // serde_json's default float parser is off by one ulp here; the differential suite found it.
    #[test]
    fn floats_parse_correctly_rounded() {
        let parsed: f64 = serde_json::from_str("1.2958287138638323e+149").unwrap();
        assert_eq!(parsed.to_bits(), 1.2958287138638323e149_f64.to_bits());
    }
}
