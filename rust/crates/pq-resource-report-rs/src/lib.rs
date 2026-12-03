//! Pure-CPU reader and recomputation engine for
//! `tessera.full_engine_resource_report` v1/v2/v3.
//!
//! Bytes in, outcome out: no file is opened here. Python keeps the read and the
//! digest check (`ArtifactReader`), so the Rust engine sees only bytes whose
//! SHA-256 already matched. An outcome is a verdict, a refusal with the exact
//! Python message, or `defer` for anything Python must decide (see `json.rs`).
mod check;
mod json;
mod recompute;

use json::{write, write_str, Stop, J};

fn emit(outcome: &str, key: &str, text: &str) -> String {
    let mut out = format!("{{\"outcome\":\"{outcome}\",\"{key}\":");
    write_str(&mut out, text);
    out.push('}');
    out
}

fn verdict_json(v: &recompute::Verdict) -> String {
    let strings = |items: &[String]| J::Arr(items.iter().cloned().map(J::Str).collect());
    let terms = J::Obj(
        check::TERMS
            .iter()
            .map(|t| t.to_string())
            .zip(v.terms.iter().cloned())
            .collect(),
    );
    let body = J::Obj(vec![
        ("outcome".into(), J::Str("verdict".into())),
        ("schema".into(), J::Str(v.schema.clone())),
        (
            "fixture_provenance".into(),
            v.fixture.clone().map_or(J::Null, J::Str),
        ),
        ("terms".into(), terms),
        ("budget".into(), json::opt_int(v.budget)),
        ("non_step".into(), json::opt_int(v.non_step)),
        ("obligation".into(), json::opt_int(v.obligation)),
        ("open_domains".into(), strings(&v.open_domains)),
        ("unclassified".into(), strings(&v.unclassified)),
        ("disagreements".into(), strings(&v.disagreements)),
        ("blocking".into(), strings(&v.blocking)),
    ]);
    let mut out = String::new();
    write(&mut out, &body);
    out
}

fn run_inner(mode: &str, expected: &[u8], raw: &[u8]) -> Result<String, Stop> {
    if !matches!(mode, "read" | "consume") {
        return json::defer("unknown mode");
    }
    let report = json::parse(raw)?;
    let expected = match json::parse(expected)? {
        J::Null => None,
        e @ J::Obj(_) => Some(e),
        _ => return json::defer("expected identity is not an object"),
    };
    let read = check::read(&report)?;
    match mode {
        "read" => Ok("{\"outcome\":\"ok\"}".into()),
        _ => Ok(verdict_json(&recompute::consume(
            &report,
            &read,
            expected.as_ref(),
        )?)),
    }
}

/// One request: `mode` is `read` or `consume`; `expected` is a JSON document
/// (`null` or the `expected_run_identity` object); `raw` is the report bytes.
pub fn run(mode: &str, expected: &[u8], raw: &[u8]) -> String {
    match run_inner(mode, expected, raw) {
        Ok(text) => text,
        Err(Stop::Refuse(m)) => emit("refusal", "message", &m),
        Err(Stop::Defer(m)) => emit("defer", "why", &m),
    }
}
