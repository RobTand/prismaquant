//! Standalone engine for the Tessera allocator's exact-byte frontier, hull and bracket refinement.
//!
//! One JSON request on stdin, one JSON response on stdout. Any invalid input or refused arithmetic
//! exits 2 with a diagnostic on stderr and nothing on stdout; the Python caller then runs its
//! reference implementation. Binary64 values cross the boundary as bit patterns, never as decimal text.
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used, clippy::panic))]
mod exact;
mod frontier;
mod refine;

use exact::Res;
use frontier::{Candidate, Chosen, Point};
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};
use std::process::ExitCode;

const SCHEMA: &str = "prismaquant.tessera_allocator_rs.request.v1";
const RESPONSE: &str = "prismaquant.tessera_allocator_rs.response.v1";
const ERROR: &str = "prismaquant.tessera_allocator_rs.error.v1";
const MAX_REQUEST_BYTES: u64 = 256 << 20;

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum Request {
    Frontier(FrontierRequest),
    Hull(HullRequest),
    Refine(refine::Request),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FrontierRequest {
    schema: String,
    candidates: Vec<Candidate>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct HullRequest {
    schema: String,
    points: Vec<Point>,
}

#[derive(Serialize)]
struct Found {
    schema: &'static str,
    indices: Vec<usize>,
    /// Per segment: objective numerator, objective denominator, mean numerator, mean denominator.
    marginals: Vec<[String; 4]>,
}

#[derive(Serialize)]
struct Refined {
    schema: &'static str,
    selected: Vec<refine::Row>,
    pending: Vec<refine::Row>,
}

fn chosen(found: Chosen) -> Found {
    let marginals = found
        .segments
        .iter()
        .map(|s| {
            [
                s.objective.num.to_string(),
                s.objective.den.to_string(),
                s.mean.num.to_string(),
                s.mean.den.to_string(),
            ]
        })
        .collect();
    Found {
        schema: RESPONSE,
        indices: found.indices,
        marginals,
    }
}

fn schema(found: &str) -> Res<()> {
    if found == SCHEMA {
        Ok(())
    } else {
        Err(format!("unsupported schema {found:?}"))
    }
}

fn solve(input: &[u8]) -> Res<Vec<u8>> {
    let request: Request = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    let reply = match request {
        Request::Frontier(r) => {
            schema(&r.schema)?;
            serde_json::to_vec(&chosen(frontier::frontier(&r.candidates)?))
        }
        Request::Hull(r) => {
            schema(&r.schema)?;
            serde_json::to_vec(&chosen(frontier::hull(&r.points)?))
        }
        Request::Refine(r) => {
            schema(&r.schema)?;
            let done = refine::refine(&r)?;
            serde_json::to_vec(&Refined {
                schema: RESPONSE,
                selected: done.selected,
                pending: done.pending,
            })
        }
    };
    reply.map_err(|e| e.to_string())
}

/// Peak resident set of this process in KiB, for the opt-in profile line.
fn peak_rss_kib() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|l| l.starts_with("VmHWM:"))?;
    line.split_whitespace().nth(1)?.parse().ok()
}

fn main() -> ExitCode {
    let started = std::time::Instant::now();
    let mut input = Vec::new();
    let read = std::io::stdin()
        .take(MAX_REQUEST_BYTES + 1)
        .read_to_end(&mut input);
    let result = match read {
        Ok(_) if input.len() as u64 > MAX_REQUEST_BYTES => {
            Err("request exceeds the size limit".to_string())
        }
        Ok(_) => solve(&input),
        Err(error) => Err(error.to_string()),
    };
    if std::env::var_os("PQ_TESSERA_ALLOCATOR_RS_PROFILE").is_some() {
        let profile = serde_json::json!({
            "request_bytes": input.len(),
            "seconds": started.elapsed().as_secs_f64(),
            "peak_rss_kib": peak_rss_kib(),
        });
        let _ = writeln!(std::io::stderr(), "{profile}");
    }
    match result {
        Ok(reply) => match std::io::stdout().write_all(&reply) {
            Ok(()) => ExitCode::SUCCESS,
            Err(_) => ExitCode::from(2),
        },
        Err(message) => {
            let body = serde_json::json!({"schema": ERROR, "error": message});
            let _ = writeln!(std::io::stderr(), "{body}");
            ExitCode::from(2)
        }
    }
}
