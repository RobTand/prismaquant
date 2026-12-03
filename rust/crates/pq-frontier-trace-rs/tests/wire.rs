//! Exit-code and wire contract of the standalone binary.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]
use std::io::Write;
use std::process::{Command, Stdio};

fn run(op: &str, input: &[u8]) -> (i32, Vec<u8>) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_pq-frontier-trace-rs"))
        .arg(op)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(input).unwrap();
    let done = child.wait_with_output().unwrap();
    (done.status.code().unwrap(), done.stdout)
}

fn request(draws: u64, seed: u64, offset: f64, rows: &[&[f64]]) -> Vec<u8> {
    let mut words = vec![draws, seed, offset.to_bits(), rows.len() as u64];
    for row in rows {
        words.push(row.len() as u64);
        words.extend(row.iter().map(|x| x.to_bits()));
    }
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

#[test]
fn bootstrap_answers_three_bit_patterns() {
    let (code, out) = run(
        "bootstrap",
        &request(400, 237, 3.0, &[&[1.0, 2.0, 4.0], &[2.5, 2.5]]),
    );
    assert_eq!((code, out.len()), (0, 24));
}

#[test]
fn bootstrap_declines_outside_the_domain() {
    assert_eq!(run("bootstrap", &request(0, 1, 0.0, &[&[1.0]])).0, 2);
    assert_eq!(run("bootstrap", &request(5, 1, 0.0, &[&[]])).0, 2);
    assert_eq!(run("bootstrap", &request(5, 1, 0.0, &[&[f64::NAN]])).0, 2);
    assert_eq!(
        run("bootstrap", &request(5, 1, f64::INFINITY, &[&[1.0]])).0,
        2
    );
}

#[test]
fn malformed_requests_are_not_declines() {
    let mut truncated = request(5, 1, 0.0, &[&[1.0, 2.0]]);
    truncated.pop();
    assert_eq!(run("bootstrap", &truncated).0, 3);
    let mut trailing = request(5, 1, 0.0, &[&[1.0]]);
    trailing.push(0);
    assert_eq!(run("bootstrap", &trailing).0, 3);
    assert_eq!(run("nope", b"").0, 3);
}

const TRACE: &str = r#"{"schema":"tessera.route_trace/1","entries":[{"policy":"fam:res","shape":"M1:N2:K3","symbol":"s","decoder":"d","contract":"c","kind":"dense","launches":1,"modules":2}]}"#;

#[test]
fn trace_answers_a_legacy_histogram() {
    let (code, out) = run("trace", TRACE.as_bytes());
    let text = String::from_utf8(out).unwrap();
    assert_eq!(code, 0);
    assert!(
        text.contains(r#""grade":"histogram""#)
            && text.contains(r#""histogram":{"fam/dense/c":2}"#),
        "{text}"
    );
}

#[test]
fn trace_declines_what_python_must_word() {
    for bad in [
        TRACE.replace("M1:", "M*:"),
        TRACE.replace(
            r#""schema":"tessera.route_trace/1","#,
            r#""schema":"tessera.route_trace/1","schema":"x","#,
        ),
        TRACE.replace("\"launches\":1", "\"launches\":true"),
        TRACE.replace("M1:N2:K3", "M1:N2:K3\\n"),
        String::from("{"),
    ] {
        assert_eq!(run("trace", bad.as_bytes()).0, 2, "{bad}");
    }
}
