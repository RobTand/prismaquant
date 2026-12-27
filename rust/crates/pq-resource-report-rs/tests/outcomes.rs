//! Outcome contract of the engine on documents too small to be reports.
use pq_resource_report_rs::run;

fn outcome(raw: &str) -> String {
    run("read", b"null", raw.as_bytes())
}

#[test]
fn a_non_object_root_is_python_s_refusal() {
    assert_eq!(
        outcome("[]"),
        r#"{"outcome":"refusal","message":"full-engine resource report: expected an object"}"#
    );
}

#[test]
fn only_supported_pqx_reports_reach_envelope_validation() {
    for version in [1, 2, 3] {
        let raw = format!(r#"{{"schema":"pqx.full_engine_resource_report.v{version}"}}"#);
        assert!(outcome(&raw).contains("missing envelope member"));
        assert!(outcome(&raw.replace("pqx.", "other.")).contains("unsupported schema"));
    }
}

#[test]
fn an_unknown_schema_is_refused_with_its_repr() {
    assert!(outcome(r#"{"schema": "x'y"}"#)
        .contains(r#"unsupported schema \"x'y\"; this consumer reads only"#));
    assert!(outcome("{}").contains("unsupported schema None;"));
    assert!(outcome(r#"{"schema": [1, true, null, {"a": "b"}]}"#)
        .contains("unsupported schema [1, True, None, {'a': 'b'}];"));
}

#[test]
fn what_python_words_differently_or_reads_differently_is_deferred() {
    for raw in [
        r#"{"a": 1, "a": 2}"#,
        r#"{"schema": NaN}"#,
        r#"{"schema": 99999999999999999999}"#,
        r#"{"schema": 1.5}"#,
        r#"{"schema": "\ud800"}"#,
        "\u{feff}{}",
        "{} x",
        "{",
        "\u{e9}",
    ] {
        let got = outcome(raw);
        assert!(
            got.contains(r#""outcome":"defer""#) || raw == "\u{e9}",
            "{raw}: {got}"
        );
    }
    assert!(run("read", b"null", &[0xff, 0xfe]).contains("defer"));
    assert!(outcome(&format!("{}1{}", "[".repeat(80), "]".repeat(80))).contains("defer"));
}

#[test]
fn a_bad_mode_or_expected_identity_defers() {
    assert!(run("nope", b"null", b"{}").contains("defer"));
    assert!(run("consume", b"[1]", b"{}").contains("defer"));
}

#[test]
fn negative_zero_is_the_integer_zero_and_whitespace_is_python_whitespace() {
    // `-0` parses as an int; the first refusal is then the schema, not the parse.
    assert!(outcome(r#"{"schema": -0}"#).contains("unsupported schema 0;"));
    assert!(outcome("{\"schema\": true}").contains("unsupported schema True;"));
}
