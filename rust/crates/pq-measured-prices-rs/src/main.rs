//! Standalone price kernel for `prismaquant.measured_runtime_prices`.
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
mod mt;

use serde_json::json;
use std::io::{Read, Write};

const REQUEST: &str = "prismaquant.measured_prices.request.v1";
const RESULT: &str = "prismaquant.measured_prices.result.v1";

fn run() -> Result<(), String> {
    let mut input = Vec::new();
    std::io::stdin()
        .read_to_end(&mut input)
        .map_err(|e| e.to_string())?;
    let req: bootstrap::Request =
        serde_json::from_slice(&input).map_err(|e| format!("bad request: {e}"))?;
    if req.schema != REQUEST || req.op != "bootstrap" {
        return Err(format!("unknown request {:?} {:?}", req.schema, req.op));
    }
    let reply = match bootstrap::run(&req) {
        Ok(values) => json!({"schema": RESULT, "status": "ok", "values": values}),
        Err(reason) => json!({"schema": RESULT, "status": "decline", "reason": reason}),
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
