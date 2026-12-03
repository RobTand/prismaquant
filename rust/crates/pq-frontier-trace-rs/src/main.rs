//! Standalone exact engine for two pure-CPU PrismaQuant analyses: the prefill-frontier bootstrap
//! (`bootstrap`) and the Tessera route-trace parse and served-module analysis (`trace`).
//!
//! One request on stdin, one reply on stdout. Exit codes: 0 answered; 2 declined, meaning the input is
//! valid but outside the exact domain this engine reproduces, so the Python reference answers; 3 the
//! request itself is malformed. Any other status (a panic exits 101) is a failure the caller must raise.
//! Binary64 values cross the boundary as bit patterns, never as decimal text.
mod bootstrap;
mod json;
mod trace;

use std::io::{Read, Write};
use std::process::ExitCode;

const MAX_REQUEST_BYTES: u64 = 2 << 30;

/// Why no answer was produced.
pub enum Refusal {
    Decline(&'static str),
    Malformed(&'static str),
}

fn run(op: &str, input: &[u8]) -> Result<Vec<u8>, Refusal> {
    match op {
        "bootstrap" => bootstrap::run(input),
        "trace" => trace::run(input),
        _ => Err(Refusal::Malformed("unknown op")),
    }
}

fn main() -> ExitCode {
    let mut input = Vec::new();
    let read = std::io::stdin()
        .lock()
        .take(MAX_REQUEST_BYTES + 1)
        .read_to_end(&mut input);
    let op = std::env::args().nth(1).unwrap_or_default();
    let (code, message) = match read {
        Err(_) => (3, "stdin unreadable"),
        Ok(_) if input.len() as u64 > MAX_REQUEST_BYTES => (2, "request over the size limit"),
        Ok(_) => match run(&op, &input) {
            Ok(reply) => {
                let mut out = std::io::stdout().lock();
                return if out.write_all(&reply).and_then(|()| out.flush()).is_ok() {
                    ExitCode::SUCCESS
                } else {
                    ExitCode::from(3)
                };
            }
            Err(Refusal::Decline(why)) => (2, why),
            Err(Refusal::Malformed(why)) => (3, why),
        },
    };
    let _ = writeln!(std::io::stderr(), "pq-frontier-trace-rs {op}: {message}");
    ExitCode::from(code)
}
