//! Standalone exact engine for the Tessera route-trace parse and served-module analysis (`trace`).
//!
//! One request on stdin, one reply on stdout. The command line is `trace <max_str_digits>`, where the
//! second word is the caller's `sys.get_int_max_str_digits()` (0 means no limit): the engine declines
//! any shape dimension that Python would refuse to convert. Exit codes: 0 answered; 2 declined, meaning
//! the input is valid but outside the exact domain this engine reproduces, so the Python reference
//! answers; 3 the request itself is malformed (a bad or non-UTF-8 argument, unreadable stdin). Any other
//! status (a panic exits 101) is a failure the caller must raise.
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

fn run(args: &[String], input: &[u8]) -> Result<Vec<u8>, Refusal> {
    match args {
        [op, limit] if op == "trace" => {
            let max_digits = limit
                .parse()
                .map_err(|_| Refusal::Malformed("digit limit is not a number"))?;
            trace::run(input, max_digits)
        }
        _ => Err(Refusal::Malformed("usage: trace <max_str_digits>")),
    }
}

fn main() -> ExitCode {
    let args: Option<Vec<String>> = std::env::args_os()
        .skip(1)
        .map(|arg| arg.into_string().ok())
        .collect();
    let Some(args) = args else {
        let _ = writeln!(
            std::io::stderr(),
            "pq-frontier-trace-rs: an argument is not UTF-8"
        );
        return ExitCode::from(3);
    };
    let mut input = Vec::new();
    let read = std::io::stdin()
        .lock()
        .take(MAX_REQUEST_BYTES + 1)
        .read_to_end(&mut input);
    let (code, message) = match read {
        Err(_) => (3, "stdin unreadable"),
        Ok(_) if input.len() as u64 > MAX_REQUEST_BYTES => (2, "request over the size limit"),
        Ok(_) => match run(&args, &input) {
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
    let _ = writeln!(std::io::stderr(), "pq-frontier-trace-rs: {message}");
    ExitCode::from(code)
}
