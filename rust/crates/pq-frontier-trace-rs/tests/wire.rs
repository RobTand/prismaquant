//! Exit-code and wire contract of the standalone binary.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]
use std::ffi::OsString;
use std::io::Write;
use std::os::unix::ffi::OsStringExt;
use std::process::{Command, Stdio};

fn run_args(args: &[OsString], input: &[u8]) -> (i32, Vec<u8>) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_pq-frontier-trace-rs"))
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(input).unwrap();
    let done = child.wait_with_output().unwrap();
    (done.status.code().unwrap(), done.stdout)
}

/// `trace <max_str_digits>`: the caller's `sys.get_int_max_str_digits()`.
fn run_limit(limit: &str, input: &[u8]) -> (i32, Vec<u8>) {
    run_args(&["trace".into(), limit.into()], input)
}

fn run(input: &[u8]) -> (i32, Vec<u8>) {
    run_limit("4300", input)
}

#[test]
fn malformed_requests_are_not_declines() {
    for args in [
        vec!["nope", "4300"],
        vec!["trace"],
        vec!["trace", "x"],
        vec!["trace", "-1"],
        vec![],
    ] {
        let args: Vec<OsString> = args.into_iter().map(Into::into).collect();
        assert_eq!(run_args(&args, b"").0, 3, "{args:?}");
    }
}

#[test]
fn a_non_utf8_argument_is_malformed_not_a_panic() {
    for args in [
        vec![OsString::from_vec(vec![0xff]), "4300".into()],
        vec!["trace".into(), OsString::from_vec(vec![b'4', 0xfe])],
    ] {
        assert_eq!(run_args(&args, b"").0, 3);
    }
}

const TRACE: &str = r#"{"schema":"tessera.route_trace/1","entries":[{"policy":"fam:res","shape":"M1:N2:K3","symbol":"s","decoder":"d","contract":"c","kind":"dense","launches":1,"modules":2}]}"#;

#[test]
fn trace_answers_a_legacy_histogram() {
    let (code, out) = run(TRACE.as_bytes());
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
        assert_eq!(run(bad.as_bytes()).0, 2, "{bad}");
    }
}

#[test]
fn every_shape_dimension_obeys_the_digit_limit() {
    let digits = "7".repeat(4304);
    for shape in [
        format!("M1:N{digits}:K3"),
        format!("M1:N2:K{digits}"),
        format!("M{digits}:N2:K3"),
    ] {
        let doc = TRACE.replace("M1:N2:K3", &shape);
        assert_eq!(
            run_limit("4300", doc.as_bytes()).0,
            2,
            "limit 4300: {}",
            &shape[..12]
        );
        assert_eq!(
            run_limit("5000", doc.as_bytes()).0,
            if shape.starts_with("M1") { 0 } else { 2 },
            "limit 5000"
        );
    }
    let n_only = TRACE.replace("M1:N2:K3", &format!("M1:N{digits}:K3"));
    assert_eq!(
        run_limit("0", n_only.as_bytes()).0,
        0,
        "0 disables the limit"
    );
}

#[test]
fn a_number_that_overflows_to_infinity_declines() {
    let doc = TRACE.replace(r#""schema""#, r#""x":1e400,"schema""#);
    assert_eq!(run(doc.as_bytes()).0, 2);
    let fine = TRACE.replace(r#""schema""#, r#""x":1e300,"schema""#);
    assert_eq!(run(fine.as_bytes()).0, 0);
}
