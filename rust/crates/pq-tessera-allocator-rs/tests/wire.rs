//! Process-boundary checks: strict decoding, fail-closed refusals and exact replies.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
use std::io::Write;
use std::process::{Command, Stdio};

fn run(input: &str) -> (i32, String, String) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_pq-tessera-allocator-rs"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(input.as_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8(out.stdout).unwrap(),
        String::from_utf8(out.stderr).unwrap(),
    )
}

fn bits(value: f64) -> u64 {
    value.to_bits()
}

fn frontier(candidates: &str) -> String {
    format!(
        r#"{{"schema":"prismaquant.tessera_allocator_rs.request.v1","op":"frontier","candidates":[{candidates}]}}"#
    )
}

fn candidate(bytes: u64, loss: u64, key: &str) -> String {
    format!(r#"{{"bytes":{bytes},"objective":{loss},"mean":{loss},"key":"{key}","recipe":"r"}}"#)
}

#[test]
fn frontier_reply_is_exact() {
    let menu = [
        candidate(10, bits(8.0), "a"),
        candidate(20, bits(4.0), "b"),
        candidate(30, bits(4.5), "c"),
    ];
    let (code, out, _) = run(&frontier(&menu.join(",")));
    assert_eq!(code, 0);
    assert_eq!(
        out,
        r#"{"schema":"prismaquant.tessera_allocator_rs.response.v1","indices":[0,1],"marginals":[["2","5","2","5"]]}"#
    );
}

#[test]
fn every_malformed_request_exits_one_with_a_protocol_fault_and_no_stdout() {
    let good = candidate(10, bits(8.0), "a");
    let nan = candidate(10, bits(f64::NAN), "a");
    let infinity = candidate(10, bits(f64::INFINITY), "a");
    let negative = candidate(10, bits(-1.0), "a");
    let float_bytes = good.replace(r#""bytes":10"#, r#""bytes":10.0"#);
    let bool_bytes = good.replace(r#""bytes":10"#, r#""bytes":true"#);
    let too_big = good.replace(r#""bytes":10"#, r#""bytes":18446744073709551616"#);
    let duplicate = good.replace(r#""bytes":10"#, r#""bytes":10,"bytes":11"#);
    let unknown = good.replace(r#""bytes":10"#, r#""bytes":10,"extra":1"#);
    let bad = [
        String::new(),
        "{}".into(),
        frontier(&nan),
        frontier(&infinity),
        frontier(&negative),
        frontier(&float_bytes),
        frontier(&bool_bytes),
        frontier(&too_big),
        frontier(&duplicate),
        frontier(&unknown),
        format!("{} trailing", frontier(&good)),
        frontier(&good).replace("request.v1", "request.v0"),
        frontier(&good).replace("\"frontier\"", "\"unknown\""),
        frontier(&good).replace("\"schema\"", "\"schema\":\"x\",\"schema\""),
        frontier(&good).replacen(r#""bytes":10"#, r#""bytes":NaN"#, 1),
    ];
    for request in bad {
        let (code, out, err) = run(&request);
        assert_eq!((code, out.as_str()), (1, ""), "{request}: {err}");
        assert!(err.contains(r#""kind":"protocol""#), "{request}: {err}");
    }
}

#[test]
fn a_declined_well_formed_request_exits_two_with_a_domain_fault() {
    let tie = frontier(&format!(
        "{},{}",
        candidate(10, bits(8.0), "a"),
        candidate(10, bits(8.0), "a")
    ));
    let overflow = format!(
        r#"{{"schema":"prismaquant.tessera_allocator_rs.request.v1","op":"refine","alpha":null,"max_new_points":1,"minimum_q256_gap":2,"observed":[{lo},{hi}],"segments":[{{"q_lo":{lo},"q_hi":{hi},"width":{w},"cheaper":"a","dearer":"b"}}]}}"#,
        lo = i64::MAX - 8,
        hi = i64::MAX,
        w = bits(1.0)
    );
    for request in [tie, overflow] {
        let (code, out, err) = run(&request);
        assert_eq!((code, out.as_str()), (2, ""), "{request}: {err}");
        assert!(err.contains(r#""kind":"domain""#), "{request}: {err}");
    }
}

#[test]
fn the_widest_possible_rate_span_neither_panics_nor_overflows() {
    let wide = format!(
        r#"{{"schema":"prismaquant.tessera_allocator_rs.request.v1","op":"refine","alpha":null,"max_new_points":1,"minimum_q256_gap":2,"observed":[{lo},{hi}],"segments":[{{"q_lo":{lo},"q_hi":{hi},"width":{w},"cheaper":"a","dearer":"b"}}]}}"#,
        lo = i64::MIN,
        hi = i64::MAX,
        w = bits(1.0)
    );
    let (code, out, err) = run(&wide);
    assert_eq!(code, 0, "{err}");
    assert!(
        out.contains(r#""selected":[[0,-9223372036854775808,9223372036854775807,0]"#),
        "{out}"
    );
}

#[test]
fn negative_zero_loss_is_accepted() {
    let (code, out, _) = run(&frontier(&candidate(10, bits(-0.0), "a")));
    assert_eq!((code, out.contains(r#""indices":[0]"#)), (0, true));
}

#[test]
fn hull_and_refine_round_trip() {
    let hull = format!(
        r#"{{"schema":"prismaquant.tessera_allocator_rs.request.v1","op":"hull","points":[{{"bytes":0,"objective":{a},"mean":{a}}},{{"bytes":10,"objective":{b},"mean":{b}}},{{"bytes":20,"objective":{c},"mean":{c}}}]}}"#,
        a = bits(10.0),
        b = bits(9.5),
        c = bits(0.0)
    );
    let (code, out, _) = run(&hull);
    assert_eq!(code, 0);
    assert!(out.contains(r#""indices":[0,2]"#), "{out}");
    let refine = format!(
        r#"{{"schema":"prismaquant.tessera_allocator_rs.request.v1","op":"refine","alpha":null,"max_new_points":2,"minimum_q256_gap":2,"observed":[0,8],"segments":[{{"q_lo":0,"q_hi":8,"width":{w},"cheaper":"a","dearer":"b"}}]}}"#,
        w = bits(1.0)
    );
    let (code, out, _) = run(&refine);
    assert_eq!(code, 0);
    assert!(
        out.contains(r#""selected":[[0,0,8,0],[0,0,4,1]]"#)
            && out.contains(r#""pending":[[0,4,8,1]]"#),
        "{out}"
    );
}
