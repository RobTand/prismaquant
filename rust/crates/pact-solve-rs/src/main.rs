#![forbid(unsafe_code)]
mod bounds;
mod integer;
mod model;
mod skyline;

use anyhow::{Result, ensure};
use bounds::Bounds;
use indexmap::IndexMap;
use integer::{ZERO, plus, zeros};
use model::{BATCH, Budget, Case, Counters, Fold, Goal, Mask, Point, Refusal, Request, maxima};
use serde::Serialize;
use skyline::{Code, Row, skyline};
use std::{
    fmt,
    io::{self, Read},
    num::NonZero,
    rc::Rc,
    sync::atomic::{AtomicUsize, Ordering},
    time::{Duration, Instant},
};

#[derive(Serialize)]
struct Batch {
    schema: &'static str,
    results: Vec<Indexed>,
}

// The worker that solves a case files its index with the reply, so the reader can detect a swap.
#[derive(Serialize)]
struct Indexed {
    case_index: usize,
    #[serde(flatten)]
    reply: Reply,
}

#[derive(Serialize)]
struct Reply {
    schema: &'static str,
    status: &'static str,
    first_refusal: Option<String>,
    counters: Counters,
    points: Vec<Point>,
}

fn search(req: &Request, case: &Case, b: &mut Budget) -> Result<Vec<Point>> {
    ensure!(
        b.stats.tuple_extensions <= b.limits.max_transitions,
        Refusal::Limit("max_transitions during block menu construction".into())
    );
    b.retain(1, 0)?;
    let start = Instant::now();
    let f = Fold::new(req, case, b)?;
    let folded = Instant::now();
    let optimum = case.goal == Goal::Optimum;
    let mut bounds = Bounds::new(&f, optimum && case.limits.use_lagrangian);
    let priced = Instant::now();
    let mut skyline_time = Duration::ZERO;
    let n = f.menus.len();
    let seed = Row {
        sums: f.seed.clone(),
        code: Code::Digit(0),
        peaks: Rc::new(zeros(2 * req.placement.fixed.len())),
        choice: 0,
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
                    let mut peaks = old.peaks.clone();
                    for (j, v) in req.blocks[i][k].peaks.iter().enumerate() {
                        if v > &peaks[j] {
                            Rc::make_mut(&mut peaks)[j] = v.clone();
                        }
                    }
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
                        code: old.code.clone(),
                        choice: k,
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
            let compare = |x: &Row, y: &Row| {
                x.sums
                    .cmp(&y.sums)
                    .then_with(|| {
                        if x.choice == y.choice {
                            return x.code.cmp(&y.code);
                        }
                        let (a, b) = (&menu[x.choice].code, &menu[y.choice].code);
                        if f.ordered {
                            x.code.cmp(&y.code).then_with(|| a.cmp(b))
                        } else {
                            x.code.compare(&y.code, 0, f.words(), a, b)
                        }
                    })
                    .then_with(|| x.peaks.cmp(&y.peaks))
            };
            let mut rows = skyline(rows, axes, b, i, Some(kept), compare)?;
            for r in &mut rows {
                r.code = f.extend(&r.code, i, r.choice);
            }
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
                    peaks: Rc::default(),
                    choice: 0,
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
        skyline(terminal, axes, b, n, None, Row::cmp)?
    };
    let mut points = Vec::new();
    for r in winners {
        let p = f.price(&f.indices(&r.code));
        ensure!(
            p.vector == r.sums,
            "folded terminal disagrees with original signed prices"
        );
        points.push(p);
    }
    if std::env::var_os("PACT_SOLVE_RS_PROFILE").is_some() {
        eprintln!(
            "pact-solve-rs fold={:?} bounds_incumbent={:?} search={:?} skyline_within_search={:?} \
             relaxation={:?} dual_tables={:?} seed_repair={:?} pair_repair={:?}",
            folded - start,
            priced - folded,
            priced.elapsed(),
            skyline_time,
            bounds.phases[0],
            bounds.phases[1],
            bounds.phases[2],
            bounds.phases[3]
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

// Every request version shares the frame limit and the signed price checks.
fn read_request(input: impl Read) -> Result<(Request, Vec<Case>)> {
    let mut frame = Vec::new();
    input.take(MAX_REQUEST_BYTES + 1).read_to_end(&mut frame)?;
    ensure!(frame.len() as u64 <= MAX_REQUEST_BYTES, RequestTooLarge);
    let mut req: Request = serde_json::from_slice(&frame)?;
    drop(frame);
    let cases = req.cases()?;
    req.validate()?;
    for case in &cases {
        case.validate(&req)?;
    }
    Ok((req, cases))
}

// A batch case runs the same search as a single request, so its reply is the same bytes.
fn solve(req: &Request, case: &Case) -> Result<Reply> {
    let mut budget = Budget::new(&case.limits, req.tuple_extensions.clone());
    let (status, first_refusal, points) = match search(req, case, &mut budget) {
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
    Ok(Reply {
        schema: "prismaquant.pact_solve.result.v1",
        status,
        first_refusal,
        counters: budget.stats,
        points,
    })
}

// The request, then PACT_SOLVE_THREADS, then RAYON_NUM_THREADS (0 there means automatic), then the host.
// At most four workers for each host CPU and 256 in total, and never more workers than cases.
fn threads(requested: Option<usize>, cases: usize) -> Result<usize> {
    let env = |name| {
        std::env::var(name)
            .ok()
            .map(|v| v.parse::<usize>().map_err(|_| name))
    };
    let n = match (
        requested,
        env("PACT_SOLVE_THREADS"),
        env("RAYON_NUM_THREADS"),
    ) {
        (Some(n), _, _) | (None, Some(Ok(n @ 1..)), _) | (None, None, Some(Ok(n @ 1..))) => n,
        (None, Some(_), _) => anyhow::bail!("PACT_SOLVE_THREADS must be a positive integer"),
        (None, None, Some(Err(name))) => anyhow::bail!("{name} must be an integer"),
        (None, None, _) => host_threads(),
    };
    Ok(n.min(host_threads().saturating_mul(4).clamp(1, 256))
        .min(cases))
}

fn host_threads() -> usize {
    std::thread::available_parallelism().map_or(1, NonZero::get)
}

// Workers claim cases in order and file each reply under its case index.
fn solve_all(req: &Request, cases: &[Case], threads: usize) -> Result<Vec<Indexed>> {
    let next = &AtomicUsize::new(0);
    let mut slots: Vec<Option<Result<Indexed>>> = cases.iter().map(|_| None).collect();
    std::thread::scope(|scope| -> Result<()> {
        let workers = (0..threads)
            .map(|_| {
                std::thread::Builder::new()
                    .stack_size(8 << 20)
                    .spawn_scoped(scope, move || {
                        let mut done = Vec::new();
                        loop {
                            let i = next.fetch_add(1, Ordering::Relaxed);
                            let Some(case) = cases.get(i) else {
                                return done;
                            };
                            let reply = solve(req, case).map(|reply| Indexed {
                                case_index: i,
                                reply,
                            });
                            done.push((i, reply));
                        }
                    })
            })
            .collect::<io::Result<Vec<_>>>()?;
        for worker in workers {
            for (i, reply) in worker
                .join()
                .map_err(|_| anyhow::anyhow!("solver thread panicked"))?
            {
                slots[i] = Some(reply);
            }
        }
        Ok(())
    })?;
    slots.into_iter().map(Option::unwrap).collect()
}

fn run() -> Result<()> {
    ensure!(
        std::env::args_os().len() == 1,
        "expected one JSON request on stdin"
    );
    let (req, cases) = read_request(io::stdin().lock())?;
    let out = io::stdout().lock();
    if req.schema == BATCH {
        let results = solve_all(&req, &cases, threads(req.threads, cases.len())?)?;
        let schema = "prismaquant.pact_solve.batch_result.v1";
        serde_json::to_writer(out, &Batch { schema, results })?;
    } else {
        serde_json::to_writer(out, &solve(&req, &cases[0])?)?;
    }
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

#[cfg(test)]
mod tests {
    #[test]
    fn explicit_worker_counts_stay_within_the_host_bound() {
        let bound = super::host_threads().saturating_mul(4).clamp(1, 256);
        assert_eq!(super::threads(Some(999_999), 1_000_000).unwrap(), bound);
        assert_eq!(super::threads(Some(999_999), 3).unwrap(), bound.min(3));
        assert_eq!(super::threads(Some(1), 1_000_000).unwrap(), 1);
    }
}
