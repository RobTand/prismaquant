#![forbid(unsafe_code)]
mod bounds;
mod integer;
mod model;
mod skyline;

use anyhow::{Result, ensure};
use bounds::Bounds;
use indexmap::IndexMap;
use integer::{Values, ZERO, plus, zeros};
use model::{Budget, Counters, Fold, Goal, Mask, Point, Refusal, Request, maxima};
use num::Zero;
use serde::Serialize;
use skyline::{Row, skyline};
use std::{
    fmt,
    io::{self, Read},
    time::{Duration, Instant},
};

#[derive(Serialize)]
struct Reply {
    schema: &'static str,
    status: &'static str,
    first_refusal: Option<String>,
    counters: Counters,
    points: Vec<Point>,
}

fn search(req: &Request, b: &mut Budget) -> Result<Vec<Point>> {
    ensure!(
        b.stats.tuple_extensions <= b.limits.max_transitions,
        Refusal::Limit("max_transitions during block menu construction".into())
    );
    b.retain(1, 0)?;
    let start = Instant::now();
    let f = Fold::new(req, b)?;
    let folded = Instant::now();
    let optimum = req.goal == Goal::Optimum;
    let mut bounds = Bounds::new(&f, optimum && req.limits.use_lagrangian);
    let priced = Instant::now();
    let mut skyline_time = Duration::ZERO;
    let n = f.menus.len();
    let seed = Row {
        sums: f.seed.clone(),
        code: Zero::zero(),
        peaks: zeros(2 * req.placement.fixed.len()),
    };
    let mut front = IndexMap::from([((f.fixed.clone(), 0usize), vec![seed])]);
    for (i, menu) in f.menus.iter().enumerate() {
        let mut candidates: IndexMap<(Mask, usize), Vec<Row>> = IndexMap::new();
        for ((ids, exit), rows) in front {
            let moves: Vec<_> = menu
                .iter()
                .enumerate()
                .map(|(k, o)| ((&ids | &o.needs, o.exit), f.sums(&ids, i, exit, k)))
                .collect();
            let mut slots = vec![None; menu.len()];
            for old in rows {
                for (k, (o, (key, sums))) in menu.iter().zip(&moves).enumerate() {
                    b.extend(i, false)?;
                    let sums = plus(&old.sums, sums);
                    let peaks: Values = old
                        .peaks
                        .iter()
                        .zip(&o.peaks)
                        .map(|(x, y)| x.max(y).clone())
                        .collect();
                    if !bounds.fits(&sums, &peaks, i + 1) {
                        continue;
                    }
                    if bounds.loses(&sums, i + 1, o.exit) {
                        b.stats.pruned_by_bound += 1;
                        continue;
                    }
                    if optimum
                        && i + 1 == n
                        && bounds
                            .incumbent
                            .as_ref()
                            .is_none_or(|v| &sums[0] + &f.offset[0] < *v)
                    {
                        let v = f.terminal(&sums, &peaks, &key.0, o.exit);
                        if f.gaps(&v).iter().all(|z| z <= &ZERO) {
                            bounds.incumbent = Some(v[0].clone());
                        }
                    }
                    let slot = *slots[k].get_or_insert_with(|| {
                        let e = candidates.entry(key.clone());
                        let index = e.index();
                        e.or_default();
                        index
                    });
                    candidates[slot].push(Row {
                        sums,
                        peaks,
                        code: &old.code + &o.code,
                    });
                }
            }
        }
        front = IndexMap::new();
        let mut kept = 0;
        let t = Instant::now();
        for (key, rows) in candidates {
            let axes = if optimum {
                bounds.active(maxima(rows.iter().map(|r| &r.sums)), &key.0, i + 1)
            } else {
                (1..f.offset.len()).collect()
            };
            let rows = skyline(rows, axes, b, i, Some(kept))?;
            kept += rows.len();
            front.insert(key, rows);
        }
        skyline_time += t.elapsed();
        if front.is_empty() {
            break;
        }
    }
    let mut terminal = Vec::new();
    for ((ids, exit), rows) in front {
        for r in rows {
            let v = f.terminal(&r.sums, &r.peaks, &ids, exit);
            if f.gaps(&v).iter().all(|z| z <= &ZERO) {
                terminal.push(Row {
                    sums: v,
                    code: r.code,
                    peaks: Values::new(),
                });
            }
        }
    }
    let winners = if optimum {
        terminal.into_iter().min().into_iter().collect()
    } else {
        let ranks = req.placement.fixed.len();
        let mut axes: Vec<_> = (1..3 + ranks).collect();
        for j in 3..3 + ranks {
            if terminal.first().is_some_and(|first| {
                let delta = &first.sums[j + ranks] - &first.sums[j];
                terminal
                    .iter()
                    .any(|r| &r.sums[j + ranks] - &r.sums[j] != delta)
            }) {
                axes.push(j + ranks);
            }
        }
        skyline(terminal, axes, b, n, None)?
    };
    let mut points = Vec::new();
    for r in winners {
        let p = f.price(&f.indices(r.code));
        ensure!(
            p.vector == r.sums,
            "folded terminal disagrees with original signed prices"
        );
        points.push(p);
    }
    if std::env::var_os("PACT_SOLVE_RS_PROFILE").is_some() {
        eprintln!(
            "pact-solve-rs fold={:?} bounds_incumbent={:?} search={:?} skyline_within_search={:?}",
            folded - start,
            priced - folded,
            priced.elapsed(),
            skyline_time
        );
    }
    Ok(points)
}
const MAX_REQUEST_BYTES: u64 = 256 * 1024 * 1024;

#[derive(Debug)]
struct RequestTooLarge;
impl std::error::Error for RequestTooLarge {}
impl fmt::Display for RequestTooLarge {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(out, "request exceeds {MAX_REQUEST_BYTES} bytes")
    }
}

// Both request versions share the frame limit and the signed price checks.
fn read_request(input: impl Read) -> Result<Request> {
    let mut frame = Vec::new();
    input.take(MAX_REQUEST_BYTES + 1).read_to_end(&mut frame)?;
    ensure!(frame.len() as u64 <= MAX_REQUEST_BYTES, RequestTooLarge);
    let req: Request = serde_json::from_slice(&frame)?;
    drop(frame);
    req.validate()?;
    Ok(req)
}

fn run() -> Result<()> {
    ensure!(
        std::env::args_os().len() == 1,
        "expected one JSON request on stdin"
    );
    let req = read_request(io::stdin().lock())?;
    let mut budget = Budget::new(&req.limits, req.tuple_extensions.clone());
    let (status, first_refusal, points) = match search(&req, &mut budget) {
        Ok(p) => (
            if p.is_empty() {
                "infeasible"
            } else {
                "complete"
            },
            None,
            p,
        ),
        Err(e) => {
            let status = match e.downcast_ref::<Refusal>() {
                Some(Refusal::Limit(_)) => "search_limit",
                Some(Refusal::Coverage(_)) => "coverage_error",
                None => return Err(e),
            };
            (status, Some(e.to_string()), vec![])
        }
    };
    serde_json::to_writer(
        io::stdout().lock(),
        &Reply {
            schema: "prismaquant.pact_solve.result.v1",
            status,
            first_refusal,
            counters: budget.stats,
            points,
        },
    )?;
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        let code = if e.is::<RequestTooLarge>() {
            "request_too_large"
        } else {
            "invalid_request"
        };
        eprintln!(
            "{}",
            serde_json::json!({
                "schema": "prismaquant.pact_solve.error.v1", "code": code, "message": e.to_string()
            })
        );
        std::process::exit(2);
    }
}
