//! `pq-resource-report-rs <read|consume>`: line 1 of stdin is the expected run
//! identity (JSON, `null` for none); the rest is the report. One JSON outcome on
//! stdout. Exit 2 means a malformed request, never a verdict.
use std::io::{Read, Write};
use std::process::ExitCode;

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let (Some(mode), None) = (args.next(), args.next()) else {
        eprintln!("usage: pq-resource-report-rs <read|consume> < request");
        return ExitCode::from(2);
    };
    let mut input = Vec::new();
    if std::io::stdin().lock().read_to_end(&mut input).is_err() {
        eprintln!("cannot read stdin");
        return ExitCode::from(2);
    }
    let Some(cut) = input.iter().position(|b| *b == b'\n') else {
        eprintln!("request carries no expected-identity line");
        return ExitCode::from(2);
    };
    let (expected, raw) = input.split_at(cut);
    let out = pq_resource_report_rs::run(&mode, expected, raw.get(1..).unwrap_or(&[]));
    match std::io::stdout().lock().write_all(out.as_bytes()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(_) => ExitCode::from(2),
    }
}
