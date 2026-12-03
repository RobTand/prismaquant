//! Read one fold request as JSON on stdin and write its result on stdout:
//! a JSON header line, then native-endian arrays (see `Fold::write`).
//! A total outside `i64` or finite `f64` is declined in the header (exit 0);
//! the caller runs its Python fold. Any invalid request exits 2 with the reason
//! on stderr.

use std::io::{BufWriter, Read, Write};
use std::process::ExitCode;

fn run() -> Result<(), String> {
    let mut text = String::new();
    std::io::stdin()
        .read_to_string(&mut text)
        .map_err(|e| format!("cannot read the request: {e}"))?;
    let request: pq_alloc_candidates_rs::Request =
        serde_json::from_str(&text).map_err(|e| format!("invalid request: {e}"))?;
    drop(text);
    let response = pq_alloc_candidates_rs::fold(&request)?;
    let mut out = BufWriter::new(std::io::stdout().lock());
    response
        .write(&mut out)
        .and_then(|()| out.flush())
        .map_err(|e| format!("cannot write the result: {e}"))
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(reason) => {
            eprintln!("pq-alloc-candidates-rs: {reason}");
            ExitCode::from(2)
        }
    }
}
