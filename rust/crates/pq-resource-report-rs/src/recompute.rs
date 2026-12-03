//! The independent recomputation: `consume_full_engine_resource_report`
//! after the reader. Nothing here reads a number out of `derived` and uses it.
use crate::check::{
    self, Alloc, Checked, Claims, LScope, Read, Row, Sch, Steps, DOMAINS, OWNER_CLASSES, PER_UNIT,
    TERMS,
};
use crate::json::{defer, opt_int, py_eq, refuse, repr, repr_str, repr_strs, J, R};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

const PLACEMENT_OBLIGATION: &str = "max(scalar_budget_bytes, non_step_transient_peak_bytes)";
const CHECKABLE: [&str; 4] = [
    "worker_startup",
    "history_join",
    "external_closure",
    "cache_capacity",
];
const OWED: [&str; 4] = [
    "observer_qualification",
    "owner_views",
    "runtime_provenance_relation",
    "timing_captures",
];
const NON_STEP_DOMAINS: [&str; 2] = ["history_join", "external_closure"];

pub struct Verdict {
    pub schema: String,
    pub fixture: Option<String>,
    pub terms: Vec<J>,
    pub budget: Option<i64>,
    pub non_step: Option<i64>,
    pub obligation: Option<i64>,
    pub open_domains: Vec<String>,
    pub unclassified: Vec<String>,
    pub disagreements: Vec<String>,
    pub blocking: Vec<String>,
}

type Closed = [bool; 6];
fn dom(name: &str) -> usize {
    DOMAINS.iter().position(|d| *d == name).unwrap_or(0)
}
fn add(a: i128, b: i128) -> R<i128> {
    a.checked_add(b)
        .map_or_else(|| defer("integer overflow"), Ok)
}
fn sub(a: i128, b: i128) -> R<i128> {
    a.checked_sub(b)
        .map_or_else(|| defer("integer overflow"), Ok)
}
fn to64(v: i128) -> R<i64> {
    i64::try_from(v).or_else(|_| defer("integer outside i64"))
}
fn opt64(v: Option<i128>) -> R<Option<i64>> {
    v.map(to64).transpose()
}
fn sum(mut it: impl Iterator<Item = i64>) -> R<i128> {
    it.try_fold(0_i128, |a, b| add(a, i128::from(b)))
}
fn req<'a>(v: &'a J, k: &str) -> R<&'a J> {
    v.get(k).map_or_else(|| defer(format!("missing {k}")), Ok)
}
fn ival(v: &J, k: &str) -> R<i64> {
    req(v, k)?
        .int()
        .map_or_else(|| defer(format!("not an int {k}")), Ok)
}

/// Maximum simultaneous sum; frees settle before allocations at one index.
fn peak(items: impl Iterator<Item = (i64, Option<i64>, i64)>) -> R<i128> {
    let mut events: Vec<(i64, u8, i128)> = Vec::new();
    for (alloc, free, bytes) in items {
        events.push((alloc, 1, i128::from(bytes)));
        if let Some(f) = free {
            events.push((f, 0, i128::from(bytes).wrapping_neg()));
        }
    }
    events.sort_by_key(|e| (e.0, e.1));
    let (mut live, mut best) = (0_i128, 0_i128);
    for e in events {
        live = add(live, e.2)?;
        best = best.max(live);
    }
    Ok(best)
}
fn peak_allocs(a: &[Alloc]) -> R<i128> {
    peak(a.iter().map(|x| (x.allocate, x.free, x.bytes)))
}
fn peak_rows(a: &[Row]) -> R<i128> {
    peak(a.iter().map(|x| (x.allocate, x.free, x.bytes)))
}

fn declared_steps(ck: &Checked) -> Option<Vec<(i64, i64)>> {
    if ck.coverage != "complete" {
        return None;
    }
    ck.intervals
        .as_ref()
        .map(|s| s.iter().map(|(b, e, _)| (*b, *e)).collect())
}

enum Cls {
    Row(Option<String>, &'static str, Option<String>),
    Unclassified(String),
}

fn classify(a: &Alloc, steps: Option<&[(i64, i64)]>) -> Cls {
    let (owner, reason) = if a.cats.iter().any(|c| c == "shared" || c == "unknown") {
        (
            None,
            "shared or unknown ownership supplies neither classification nor invariance",
        )
    } else if a.cats.len() != 1
        || !a
            .cats
            .first()
            .is_some_and(|c| OWNER_CLASSES.contains(&c.as_str()))
    {
        (None, "no single supported owner category")
    } else {
        (a.cats.first().cloned(), "")
    };
    let lifetime = match (a.free, a.scope) {
        (None, _) => "resident",
        (Some(_), LScope::Inside) => "scratch",
        (Some(_), LScope::Escapes) => "activation",
        (Some(end), LScope::Outside) => match steps {
            None => return Cls::Unclassified("freed outside every unit interval, and no complete declared step boundary covers this capture, so charging it would assume either once per step or never again".into()),
            Some(s) => {
                let b = a.allocate;
                if s.iter().any(|(sb, se)| *sb <= b && end <= *se) {
                    "scratch"
                } else if s.iter().any(|(sb, se)| *sb < end && b < *se) {
                    "activation"
                } else {
                    "non_step"
                }
            }
        },
    };
    if lifetime != "non_step" && owner.is_none() {
        return Cls::Unclassified(reason.into());
    }
    let unit = a.stack.first().cloned();
    if let Some(inv) = &a.invocation {
        let head = inv.rsplit_once(':').map_or(inv.as_str(), |(h, _)| h);
        if head != unit.as_deref().unwrap_or("") {
            return Cls::Unclassified(
                "the scope stack and the unit invocation name different units".into(),
            );
        }
    } else if unit.is_some() {
        return Cls::Unclassified(
            "an allocation inside a unit scope names no unit invocation".into(),
        );
    }
    Cls::Row(owner, lifetime, unit)
}

type Unclassified = (String, i64, String);
type Split = (Vec<Row>, Vec<Unclassified>, Vec<Row>);

fn membership(ck: &Checked) -> Split {
    let steps = declared_steps(ck);
    let (mut member, mut un, mut non) = (Vec::new(), Vec::new(), Vec::new());
    for a in &ck.allocs {
        match classify(a, steps.as_deref()) {
            Cls::Unclassified(r) => un.push((a.id.clone(), a.bytes, r)),
            Cls::Row(owner, lifetime, unit) => {
                let row = Row {
                    id: a.id.clone(),
                    bytes: a.bytes,
                    allocate: a.allocate,
                    free: a.free,
                    owner,
                    lifetime: lifetime.into(),
                    unit,
                };
                if lifetime == "non_step" {
                    non.push(row)
                } else {
                    member.push(row)
                }
            }
        }
    }
    (member, un, non)
}

fn charged(r: &Row) -> bool {
    let o = r.owner.as_deref();
    (o == Some("kv") && r.lifetime == "resident")
        || o == Some("fixed")
        || (o == Some("candidate") && r.unit.is_some())
}

fn worker_startup(obs: &J, run: &J) -> R<bool> {
    let records = req(obs, "worker_startup_records")?.arr();
    let [r] = records else { return Ok(false) };
    if let Some(rank) = run.get("rank") {
        if ival(r, "rank")? != rank.int().unwrap_or(-1) {
            return Ok(false);
        }
    }
    if !matches!(req(r, "workspace_locked")?, J::Bool(true)) {
        return Ok(false);
    }
    let (alloc, receipt) = (
        ival(r, "memory_allocated_bytes")?,
        ival(r, "receipt_resident_bytes")?,
    );
    if i128::from(alloc)
        < add(
            i128::from(receipt),
            i128::from(ival(r, "workspace_resident_bytes")?),
        )?
    {
        return Ok(false);
    }
    Ok(ledger(obs, "fixed")? == i128::from(receipt))
}

fn ledger(obs: &J, cat: &str) -> R<i128> {
    sum(req(obs, "torch_allocations")?
        .arr()
        .iter()
        .filter(|a| {
            a.get("free_completed_index").is_some_and(J::is_null)
                && a.get("observed_categories")
                    .is_some_and(|c| matches!(c.arr(), [J::Str(s)] if s == cat))
        })
        .map(|a| a.get("bytes").and_then(J::int).unwrap_or(0)))
}

fn cache_capacity(obs: &J) -> R<bool> {
    let records = req(obs, "kv_observations")?.arr();
    let [r] = records else { return Ok(false) };
    if !matches!(req(r, "runtime_admission")?, J::Bool(true)) {
        return Ok(false);
    }
    let lim = req(r, "resolved_limits")?;
    if ival(lim, "max_num_batched_tokens")? < 1 || ival(lim, "max_num_seqs")? < 1 {
        return Ok(false);
    }
    let pages = req(r, "group_page_size_bytes")?.arr();
    if pages.is_empty() || pages.iter().any(|p| p.int().is_some_and(|p| p < 1)) {
        return Ok(false);
    }
    let blocks = ival(r, "num_blocks")?;
    let set = req(r, "storage")?;
    let storages = req(set, "storages")?.arr();
    if storages.is_empty() == (blocks != 0) {
        return Ok(false);
    }
    let mut spans: Vec<(String, i64, i64, i128)> = Vec::new();
    for s in storages {
        let (address, bytes) = (ival(s, "address")?, ival(s, "bytes")?);
        let dt = req(s, "device_type")?.str().unwrap_or("");
        if dt != "cuda" || address < 1 || bytes < 1 || req(s, "owners")?.arr().is_empty() {
            return Ok(false);
        }
        spans.push((
            dt.into(),
            ival(s, "device_id")?,
            address,
            add(i128::from(address), i128::from(bytes))?,
        ));
    }
    spans.sort();
    for p in spans.windows(2) {
        if let [a, b] = p {
            if (&a.0, a.1) == (&b.0, b.1) && a.3 > i128::from(b.2) {
                return Ok(false);
            }
        }
    }
    let total = sum(storages
        .iter()
        .map(|s| s.get("bytes").and_then(J::int).unwrap_or(0)))?;
    if ival(set, "unique_physical_storage_bytes")? as i128 != total {
        return Ok(false);
    }
    Ok(ledger(obs, "kv")? == total)
}

fn domains_closed(obs: &J, run: &J) -> R<Closed> {
    let blocked = req(obs, "issues")?.truthy();
    let mut out = [false; 6];
    for (slot, name) in out.iter_mut().zip(DOMAINS) {
        *slot = !blocked
            && match name {
                "history_join" => !req(obs, "unattributed_external_records")?.truthy(),
                "external_closure" => !req(obs, "external_native_peak_bytes")?.is_null(),
                "worker_startup" => worker_startup(obs, run)?,
                "cache_capacity" => cache_capacity(obs)?,
                _ => false,
            };
    }
    Ok(out)
}

fn is_closed(c: &Closed, name: &str) -> bool {
    c.get(dom(name)).copied().unwrap_or(false)
}

fn deps(term: &str) -> &'static [&'static str] {
    match term {
        "fixed_resident" | "candidate_resident" => {
            &["worker_startup", "history_join", "external_closure"]
        }
        "fixed_activation" | "candidate_activation" => &["worker_startup", "history_join"],
        "fixed_scratch" | "candidate_scratch" => &["history_join", "external_closure"],
        _ => &["cache_capacity"],
    }
}

fn charge(lifetime: &str, rows: &[&Row]) -> R<i128> {
    if lifetime == "resident" {
        sum(rows.iter().map(|r| r.bytes))
    } else {
        peak(rows.iter().map(|r| (r.allocate, r.free, r.bytes)))
    }
}

fn recompute_terms(
    member: &[Row],
    closed: &Closed,
    unclassified: usize,
    uncharged: usize,
) -> R<Vec<J>> {
    let mut out = vec![J::Null; TERMS.len()];
    if unclassified > 0 || uncharged > 0 {
        return Ok(out);
    }
    let units: BTreeSet<&str> = member.iter().filter_map(|r| r.unit.as_deref()).collect();
    for (slot, term) in out.iter_mut().zip(TERMS) {
        if !deps(term).iter().all(|d| is_closed(closed, d)) {
            continue;
        }
        let (owner, lifetime) = if term == "fixed_kv" {
            ("kv", "resident")
        } else {
            term.split_once('_').unwrap_or((term, ""))
        };
        let rows: Vec<&Row> = member
            .iter()
            .filter(|r| r.owner.as_deref() == Some(owner) && r.lifetime == lifetime)
            .collect();
        *slot = if PER_UNIT.contains(&term) {
            let mut by: HashMap<&str, Vec<&Row>> = HashMap::new();
            for r in &rows {
                if let Some(u) = r.unit.as_deref() {
                    by.entry(u).or_default().push(r);
                }
            }
            let mut o = Vec::new();
            for u in &units {
                o.push((
                    u.to_string(),
                    J::Int(to64(charge(
                        lifetime,
                        by.get(u).map_or(&[][..], Vec::as_slice),
                    )?)?),
                ));
            }
            J::Obj(o)
        } else {
            J::Int(to64(charge(lifetime, &rows)?)?)
        };
    }
    Ok(out)
}

fn compose(terms: &[J]) -> R<Option<i128>> {
    if terms.iter().any(J::is_null) {
        return Ok(None);
    }
    let get = |n: &str| terms.get(TERMS.iter().position(|t| *t == n).unwrap_or(0));
    let scalar = |n: &str| i128::from(get(n).and_then(J::int).unwrap_or(0));
    let vals = |n: &str| -> Vec<i128> {
        match get(n) {
            Some(J::Obj(o)) => o
                .iter()
                .map(|(_, v)| i128::from(v.int().unwrap_or(0)))
                .collect(),
            _ => Vec::new(),
        }
    };
    let mut t = scalar("fixed_resident");
    t = add(t, vals("candidate_resident").into_iter().try_fold(0, add)?)?;
    t = add(t, scalar("fixed_activation"))?;
    t = add(
        t,
        vals("candidate_activation").into_iter().max().unwrap_or(0),
    )?;
    t = add(t, scalar("fixed_scratch"))?;
    t = add(t, vals("candidate_scratch").into_iter().max().unwrap_or(0))?;
    Ok(Some(add(t, scalar("fixed_kv"))?))
}

fn term_disagreements(name: &str, claimed: &J, recomputed: &J) -> R<Vec<String>> {
    let same = claimed.pytype() == recomputed.pytype();
    let msg = || -> R<String> {
        Ok(format!(
            "derived term {name} is {} where this consumer recomputes {}",
            repr(claimed)?,
            repr(recomputed)?
        ))
    };
    if claimed.is_null() || recomputed.is_null() || !same {
        return Ok(if !(same && py_eq(claimed, recomputed)) {
            vec![msg()?]
        } else {
            vec![]
        });
    }
    if !PER_UNIT.contains(&name) {
        return Ok(if py_eq(claimed, recomputed) {
            vec![]
        } else {
            vec![msg()?]
        });
    }
    let (J::Obj(c), J::Obj(r)) = (claimed, recomputed) else {
        return Ok(vec![]);
    };
    let units: BTreeSet<&str> = c.iter().chain(r.iter()).map(|(k, _)| k.as_str()).collect();
    let mut out = Vec::new();
    for u in units {
        match (claimed.get(u), recomputed.get(u)) {
            (None, Some(rv)) => out.push(format!(
                "derived term {name} charges no unit {}, which this consumer charges {}",
                repr_str(u)?,
                repr(rv)?
            )),
            (Some(cv), None) => out.push(format!(
                "derived term {name} charges unit {} {}, which is not a unit this consumer charges",
                repr_str(u)?,
                repr(cv)?
            )),
            (Some(cv), Some(rv)) if !py_eq(cv, rv) => out.push(format!(
                "derived term {name} charges unit {} {} where this consumer recomputes {}",
                repr_str(u)?,
                repr(cv)?,
                repr(rv)?
            )),
            _ => {}
        }
    }
    Ok(out)
}

fn whole_off_step_peak(obs: &J, ck: &Checked) -> R<Option<i128>> {
    if ck.coverage != "complete" {
        return Ok(None);
    }
    let owner = req(obs, "owner_views")?;
    if !owner.is_obj()
        || owner.get("schema").and_then(J::str)
            != Some("tessera.full_engine_ownership_observation.v1")
    {
        return Ok(None);
    }
    let none = J::Null;
    let block = check::fields(
        owner.get("views").unwrap_or(&none),
        "whole off-step owner views",
        &["views"],
        &[],
    )?;
    let mut views: HashMap<&str, Option<&str>> = HashMap::new();
    for v in check::list(req(block, "views")?, "whole off-step owner views")? {
        let v = check::fields(
            v,
            "whole off-step owner view",
            &["allocation_id", "class"],
            &[],
        )?;
        let id = check::string(req(v, "allocation_id")?, "whole off-step allocation id")?;
        let class = check::opt_string(req(v, "class")?, "whole off-step owner class")?;
        if views.insert(id, class).is_some() {
            return refuse("whole off-step owner views repeat an allocation");
        }
    }
    let ids: HashSet<&str> = ck.allocs.iter().map(|a| a.id.as_str()).collect();
    if views.keys().any(|k| !ids.contains(k)) {
        return refuse("whole off-step owner view names an unobserved allocation");
    }
    if views.is_empty() || ids.iter().any(|i| !views.contains_key(i)) {
        return Ok(None);
    }
    let steps: Steps =
        match check::step_intervals(req(obs, "step_intervals")?, "whole off-step intervals")? {
            Some(s) if !s.is_empty() => s,
            _ => return Ok(None),
        };
    let cuts: BTreeSet<i64> = steps.iter().flat_map(|(b, e, _)| [*b, *e]).collect();
    let endpoints = ck
        .allocs
        .iter()
        .flat_map(|a| [Some(a.allocate), a.free])
        .flatten();
    let terminal = endpoints
        .chain(cuts.iter().copied())
        .max()
        .unwrap_or(0)
        .checked_add(1)
        .map_or_else(|| defer("overflow"), Ok)?;
    let mut deltas: BTreeMap<i64, i128> = BTreeMap::new();
    for a in &ck.allocs {
        if views.get(a.id.as_str()).copied().flatten() == Some("observer") {
            continue;
        }
        let end = a.free.unwrap_or(terminal);
        let d = deltas.entry(a.allocate).or_insert(0);
        *d = add(*d, i128::from(a.bytes))?;
        let d = deltas.entry(end).or_insert(0);
        *d = sub(*d, i128::from(a.bytes))?;
    }
    let mut points: BTreeSet<i64> = cuts;
    points.extend(deltas.keys().copied());
    points.insert(terminal);
    let points: Vec<i64> = points.into_iter().collect();
    let (mut live, mut best, mut step) = (0_i128, 0_i128, 0_usize);
    for p in points.windows(2) {
        let [index, following] = p else { continue };
        live = add(live, deltas.get(index).copied().unwrap_or(0))?;
        while steps.get(step).is_some_and(|s| s.1 <= *index) {
            step = step.saturating_add(1);
        }
        let inside = steps
            .get(step)
            .is_some_and(|s| s.0 <= *index && *index < s.1);
        if following > index && !inside {
            best = best.max(live);
        }
    }
    Ok(Some(best))
}

fn row_differs(a: &Row, b: &Row) -> bool {
    a != b
}

pub fn consume(report: &J, rd: &Read, expected: Option<&J>) -> R<Verdict> {
    let Read {
        checked: ck,
        claims,
    } = rd;
    let schema = ck.schema;
    let schema_name = report.get("schema").and_then(J::str).unwrap_or("");
    let (identity, obs) = (req(report, "identity")?, req(report, "observations")?);
    let (partition, derived) = (req(report, "partition")?, req(report, "derived")?);
    let run = req(identity, "run")?;
    let mut disagreements: Vec<String> = Vec::new();
    let mut blocks: Vec<String> = Vec::new();
    let mut disagree = |m: String| disagreements.push(m);
    let mut block = |m: String| blocks.push(m);

    let cap = req(identity, "capture_sha256")?;
    for (member, d) in [
        ("observations", req(obs, "capture_sha256")?),
        ("partition", req(partition, "capture_sha256")?),
    ] {
        if !py_eq(d, cap) {
            disagree(format!(
                "{member} names a different capture than the report identity"
            ));
        }
    }
    let understood = |r: &J| -> J {
        let names = [
            "assignment_sha256",
            "canonical_units_sha256",
            "configuration_sha256",
            "device_id",
            "device_uuid",
            "model_sha256",
            "rank",
            "runtime_manifest_sha256",
            "schema",
            "workload_sha256",
            "world_size",
            "host",
        ];
        J::Obj(
            names
                .iter()
                .filter_map(|n| r.get(n).map(|v| (n.to_string(), v.clone())))
                .collect(),
        )
    };
    if !py_eq(&understood(req(partition, "identity")?), &understood(run)) {
        disagree("the partition's run identity differs from the report identity".into());
    }
    if let Some(J::Obj(pairs)) = expected {
        for (key, want) in pairs {
            match run.get(key) {
                None => disagree(format!("the report identity declares no {key}")),
                Some(have) if !py_eq(have, want) => disagree(format!(
                    "stale {key}: the report was measured on other bytes"
                )),
                _ => {}
            }
        }
    }
    let fixture = req(identity, "fixture_provenance")?.str().map(String::from);
    if let Some(f) = &fixture {
        block(format!(
            "the report carries fixture provenance {} and is not a measurement",
            repr_str(f)?
        ));
    }
    let (workload, reference) = (req(report, "workload")?, req(report, "reference")?);
    if req(workload, "calibration")?.is_null() || req(workload, "prompt_ids")?.arr().is_empty() {
        block("the workload carries no calibration identity or prompt roster, so its digest is not recomputable".into());
    }
    if req(reference, "canonical_census")?.is_null()
        || req(reference, "selected_rows")?.arr().is_empty()
    {
        block("the reference carries no canonical census or selected rows, so it partitions no model roster".into());
    }

    let device = ival(run, "device_id")?.to_string();
    let mut owners_seen: HashMap<&str, &str> = HashMap::new();
    for a in &ck.allocs {
        if !a.id.starts_with(&format!("{device}:")) {
            disagree(format!("allocation {} is on a foreign device", a.id));
        }
        if a.blocks.iter().max().is_some_and(|m| *m < a.bytes) {
            disagree(format!(
                "allocation {} has no observed parent segment large enough to back it",
                a.id
            ));
        }
        for owner in &a.owners {
            if *owners_seen.entry(owner).or_insert(&a.id) != a.id {
                disagree(format!(
                    "owner {} is a duplicate alias claimed by two backings",
                    repr_str(owner)?
                ));
            }
        }
        let mut cats: Vec<&str> = a
            .cats
            .iter()
            .map(String::as_str)
            .filter(|c| OWNER_CLASSES.contains(c))
            .collect();
        cats.sort_unstable();
        if cats.len() > 1 {
            disagree(format!(
                "allocation {} is claimed by two owner classes ({})",
                a.id,
                cats.join(", ")
            ));
        }
    }
    let by_alloc: HashMap<&str, &Alloc> = ck.allocs.iter().map(|a| (a.id.as_str(), a)).collect();
    for c in &ck.checkpoints {
        let live: Vec<&Alloc> = ck
            .allocs
            .iter()
            .filter(|a| {
                a.allocate <= c.trace && a.free.is_none_or(|f| c.trace < f) && !a.owners.is_empty()
            })
            .collect();
        let label = repr_str(&c.label)?;
        let claimed: HashSet<&str> = c.storages.iter().map(|s| s.0.as_str()).collect();
        let live_ids: HashSet<&str> = live.iter().map(|a| a.id.as_str()).collect();
        if claimed != live_ids {
            disagree(format!(
                "checkpoint {label} does not list the owned storages live at its index"
            ));
        }
        if i128::from(c.owned_bytes) != sum(live.iter().map(|a| a.bytes))? {
            disagree(format!(
                "checkpoint {label} claims other owned storage bytes than its live extents"
            ));
        }
        let owners: HashSet<&str> = live
            .iter()
            .flat_map(|a| a.owners.iter().map(String::as_str))
            .collect();
        if usize::try_from(c.owner_count).ok() != Some(owners.len()) {
            disagree(format!(
                "checkpoint {label} claims another owner count than its live owners"
            ));
        }
        for (id, bytes, address) in &c.storages {
            match by_alloc.get(id.as_str()) {
                None => disagree(format!("checkpoint {label} names an unobserved storage")),
                Some(a) if *bytes != a.bytes || *address != a.address => {
                    disagree(format!("checkpoint {label} restates a storage extent"))
                }
                _ => {}
            }
        }
        if c.unmatched {
            disagree(format!(
                "checkpoint {label} leaves storage observations unmatched"
            ));
        }
    }
    if i128::from(ival(obs, "torch_observed_live_peak_bytes")?) != peak_allocs(&ck.allocs)? {
        disagree("the observed live peak is not the maximum simultaneous sum of the observed allocations".into());
    }
    let ad = req(obs, "cuda_argument_domains")?;
    if ad.is_null() {
        block("CUDA allocation argument domains were not observed".into());
    }
    if req(obs, "issues")?.truthy() || (!ad.is_null() && req(ad, "issues")?.truthy()) {
        disagree("the ledger carries unresolved issues".into());
    }
    if !ad.is_null()
        && req(ad, "status")?.str() == Some("unavailable")
        && req(ad, "handled_api_keys")?.truthy()
    {
        disagree(
            "allocation APIs are handled by an argument domain that declares itself unavailable"
                .into(),
        );
    }
    if let Some(steps) = declared_steps(ck) {
        for a in &ck.allocs {
            let Some(end) = a.free else { continue };
            if a.scope != LScope::Inside {
                continue;
            }
            let b = a.allocate;
            if steps.iter().any(|(sb, se)| *sb < end && b < *se)
                && !steps.iter().any(|(sb, se)| *sb <= b && end <= *se)
            {
                disagree(format!("allocation {} ran inside a unit invocation that spans a declared step boundary, which no capture may declare", a.id));
            }
        }
    }

    let (member, unclassified, non_step) = membership(ck);
    let Claims {
        membership: cm,
        unclassified: cu,
        non_step: cn,
        uncharged: cc,
        units,
    } = claims;
    let claimed_m: HashMap<&str, &Row> = cm.iter().map(|r| (r.id.as_str(), r)).collect();
    let ids_differ = member.len() != claimed_m.len()
        || member
            .iter()
            .any(|r| !claimed_m.contains_key(r.id.as_str()));
    if ids_differ {
        disagree(
            "the partition's classified allocations are not the ones this consumer classifies"
                .into(),
        );
    }
    let mut row_gap = false;
    for r in &member {
        if claimed_m
            .get(r.id.as_str())
            .is_some_and(|c| row_differs(c, r))
        {
            row_gap = true;
            disagree(format!(
                "allocation {} is partitioned differently than it recomputes",
                r.id
            ));
        }
    }
    let owner_views_gap =
        schema.ext() && !req(obs, "owner_views")?.is_null() && (ids_differ || row_gap);
    if owner_views_gap {
        let views = req(obs, "owner_views")?.get("views");
        let rules = match views.filter(|v| v.is_obj()) {
            None => "[]".to_string(),
            Some(v) => rules_repr(v.get("rules"))?,
        };
        block(format!("the partition classifies on owner_views (rules {rules}), which this consumer recomputes no membership from at {schema_name}, so its membership disagreements are this consumer's gap rather than the producer's contradiction"));
    }
    let claimed_u: HashMap<&str, i64> = cu.iter().map(|(i, b)| (i.as_str(), *b)).collect();
    if unclassified.len() != claimed_u.len()
        || unclassified
            .iter()
            .any(|u| !claimed_u.contains_key(u.0.as_str()))
    {
        disagree("the partition's unclassified allocations are not the ones this consumer cannot classify".into());
    }
    for (id, bytes, _) in &unclassified {
        if claimed_u.get(id.as_str()).is_some_and(|b| b != bytes) {
            disagree(format!("unclassified allocation {id} restates its extent"));
        }
    }
    let claimed_n: HashMap<&str, &Row> = cn.iter().map(|r| (r.id.as_str(), r)).collect();
    if non_step.len() != claimed_n.len()
        || non_step
            .iter()
            .any(|r| !claimed_n.contains_key(r.id.as_str()))
    {
        disagree("the partition's off-step allocations are not the ones this consumer finds live during no declared engine step".into());
    }
    for r in &non_step {
        if claimed_n
            .get(r.id.as_str())
            .is_some_and(|c| row_differs(c, r))
        {
            disagree(format!(
                "off-step allocation {} is partitioned differently than it recomputes",
                r.id
            ));
        }
    }
    let unit_set: BTreeSet<&str> = member.iter().filter_map(|r| r.unit.as_deref()).collect();
    if unit_set != units.iter().map(String::as_str).collect::<BTreeSet<_>>() {
        disagree("the partition's units are not the units this consumer recomputes".into());
    }
    let uncharged: Vec<&Row> = member.iter().filter(|r| !charged(r)).collect();
    for r in &uncharged {
        block(format!(
            "allocation {} is classified ({}, {}) but no term charges it",
            r.id,
            r.owner.as_deref().unwrap_or("None"),
            r.lifetime
        ));
    }
    let claimed_c: HashMap<&str, &Row> = cc.iter().map(|r| (r.id.as_str(), r)).collect();
    if uncharged.len() != claimed_c.len()
        || uncharged
            .iter()
            .any(|r| !claimed_c.contains_key(r.id.as_str()))
    {
        disagree("the partition's uncharged allocations are not the ones this consumer finds no term charges".into());
    }
    for r in &uncharged {
        if claimed_c
            .get(r.id.as_str())
            .is_some_and(|c| c.owner != r.owner || c.lifetime != r.lifetime || c.unit != r.unit)
        {
            disagree(format!(
                "uncharged allocation {} is placed in another cell than it recomputes",
                r.id
            ));
        }
    }

    let closed = domains_closed(obs, run)?;
    let pdomains = req(partition, "domains")?;
    for (i, name) in DOMAINS.iter().enumerate() {
        let claim = req(pdomains, name)?;
        let state = req(claim, "state")?.str().unwrap_or("");
        if (state == "closed") == closed.get(i).copied().unwrap_or(false) {
            continue;
        }
        let carried: Vec<&str> = req(claim, "evidence")?
            .arr()
            .iter()
            .filter_map(J::str)
            .filter(|e| OWED.contains(e) && obs.get(e).is_some_and(|v| !v.is_null()))
            .collect();
        if state == "closed" && !CHECKABLE.contains(name) && !carried.is_empty() {
            block(format!("domain {name} is closed by the producer on {}, which this consumer recomputes nothing from at {schema_name}, so it stays not closed here", repr_strs(&carried)?));
            continue;
        }
        disagree(format!("the partition block calls domain {name} {state} where this consumer recomputes it as {}", if closed.get(i).copied().unwrap_or(false) { "closed" } else { "not closed" }));
    }
    let open_domains: Vec<String> = DOMAINS
        .iter()
        .zip(closed)
        .filter(|(_, c)| !c)
        .map(|(d, _)| d.to_string())
        .collect();
    for n in &open_domains {
        block(format!(
            "domain {n} is not closed, so every term depending on it stays null"
        ));
    }
    for (id, _, reason) in &unclassified {
        block(format!(
            "allocation {id} is unclassified ({reason}), which nulls every term"
        ));
    }

    let terms = recompute_terms(&member, &closed, unclassified.len(), uncharged.len())?;
    let dterms = req(derived, "terms")?;
    for (name, rt) in TERMS.iter().zip(&terms) {
        for m in term_disagreements(name, req(dterms, name)?, rt)? {
            disagree(m);
        }
    }
    let budget = compose(&terms)?;
    let claimed_budget = req(derived, "scalar_budget_bytes")?;
    if !py_eq(claimed_budget, &opt_int(opt64(budget)?)) {
        disagree(format!(
            "derived scalar budget is {} where this consumer recomputes {}",
            repr(claimed_budget)?,
            budget.map_or("None".into(), |b| b.to_string())
        ));
    }
    let non_step_peak = if !unclassified.is_empty()
        || !uncharged.is_empty()
        || !NON_STEP_DOMAINS.iter().all(|d| is_closed(&closed, d))
    {
        None
    } else {
        Some(peak_rows(&non_step)?)
    };
    let nsp = opt_int(opt64(non_step_peak)?);
    for (member_name, claimed) in [
        ("derived", req(derived, "non_step_transient_peak_bytes")?),
        (
            "partition",
            req(partition, "non_step_transient_peak_bytes")?,
        ),
    ] {
        if !py_eq(claimed, &nsp) {
            disagree(format!("{member_name} non_step_transient_peak_bytes is {} where this consumer recomputes {}", repr(claimed)?, repr(&nsp)?));
        }
    }
    if req(derived, "non_step_transient_peak_scope")?.str()
        != req(partition, "non_step_transient_peak_scope")?.str()
    {
        disagree("the derived and partition off-step peak scopes are two different claims".into());
    }
    if schema != Sch::V3 {
        let po = req(derived, "placement_obligation")?;
        if po.str() != Some(PLACEMENT_OBLIGATION) {
            disagree(format!(
                "derived placement_obligation is {} where this consumer applies {}",
                repr(po)?,
                repr_str(PLACEMENT_OBLIGATION)?
            ));
        }
    }
    if schema.ext() {
        let adm = req(derived, "admission")?;
        let expressible = closed.iter().all(|c| *c) && terms.iter().all(|t| !t.is_null());
        let mut gaps = Vec::new();
        let cd = req(adm, "domains")?;
        for (i, name) in DOMAINS.iter().enumerate() {
            let state = req(cd, name)?.str().unwrap_or("");
            let is_closed = closed.get(i).copied().unwrap_or(false);
            if CHECKABLE.contains(name) {
                if is_closed && state != "closed" {
                    disagree(format!("derived admission calls domain {name} {} where this consumer recomputes it closed", repr_str(state)?));
                } else if !is_closed && state == "closed" {
                    disagree(format!("derived admission calls domain {name} closed where this consumer recomputes it not closed"));
                }
            } else if state == "closed" {
                gaps.push(format!("domain {name} is closed by the producer, which this consumer recomputes nothing from at {schema_name}, so it stays not closed here"));
            }
        }
        for (key, mine) in [
            ("unclassified_allocation_count", unclassified.len()),
            ("uncharged_allocation_count", uncharged.len()),
        ] {
            let claimed = ival(adm, key)?;
            if i64::try_from(mine).ok() == Some(claimed) {
                continue;
            }
            let message = format!(
                "derived admission claims {key} {claimed} where this consumer recomputes {mine}"
            );
            if owner_views_gap {
                gaps.push(format!("{message}; the admission counts ride the owner_views classification, so this is the same consumer gap as the membership disagreements, not a second contradiction"));
            } else {
                disagree(message);
            }
        }
        if !matches!(req(adm, "expressible")?, J::Bool(b) if *b == expressible) {
            disagree(format!(
                "derived admission claims expressible {} where this consumer recomputes {}",
                repr(req(adm, "expressible")?)?,
                if expressible { "True" } else { "False" }
            ));
        }
        for g in gaps {
            block(g);
        }
    }

    let mut unavailable: Vec<&str> = TERMS
        .iter()
        .zip(&terms)
        .filter(|(_, t)| t.is_null())
        .map(|(n, _)| *n)
        .collect();
    unavailable.sort_unstable();
    let coverage_state = ck.coverage.as_str();
    for (who, scope) in [
        ("derived", req(derived, "scope")?),
        ("partition", req(partition, "scope")?),
    ] {
        let mut claimed: Vec<&str> = req(scope, "unavailable_terms")?
            .arr()
            .iter()
            .filter_map(J::str)
            .collect();
        claimed.sort_unstable();
        if claimed != unavailable {
            disagree(format!(
                "the {who} scope names other unavailable terms than this consumer recomputes"
            ));
        }
        if !matches!(req(scope, "expressible")?, J::Bool(b) if *b == unavailable.is_empty()) {
            disagree(format!(
                "the {who} scope claims a different expressibility than its terms support"
            ));
        }
        for (key, mine, what) in [
            (
                "unclassified_allocation_count",
                unclassified.len(),
                "unclassified",
            ),
            ("uncharged_allocation_count", uncharged.len(), "uncharged"),
            ("non_step_allocation_count", non_step.len(), "off-step"),
        ] {
            if i64::try_from(mine).ok() != Some(ival(scope, key)?) {
                disagree(format!(
                    "the {who} scope claims another {what} allocation count"
                ));
            }
        }
        if req(scope, "step_coverage")?.str() != Some(coverage_state) {
            disagree(format!(
                "the {who} scope claims step coverage {} where the observations declare {}",
                repr(req(scope, "step_coverage")?)?,
                repr_str(coverage_state)?
            ));
        }
    }
    if budget.is_none() {
        block("no scalar device budget is expressible from this report".into());
    }
    if coverage_state != "complete" {
        block(format!("step coverage is {}, so an allocation live during no declared engine step may still be live during an undeclared one and the off-step classification is not licensed", repr_str(coverage_state)?));
    }
    let mut obligation = match (budget, non_step_peak) {
        (Some(b), Some(p)) => Some(b.max(p)),
        _ => None,
    };
    if schema == Sch::V3 {
        let whole = opt_int(opt64(whole_off_step_peak(obs, ck)?)?);
        if !py_eq(req(derived, "off_step_torch_live_peak_bytes")?, &whole) {
            disagree("derived off_step_torch_live_peak_bytes disagrees with this rank's non-observer allocation lifetimes and declared steps".into());
        }
        obligation = None;
        block("v3 is per-rank observation only and does not certify placement".into());
    }
    if obligation.is_none() {
        block("no placement obligation is recomputable from this report".into());
    }
    Ok(Verdict {
        schema: schema_name.into(),
        fixture,
        terms,
        budget: opt64(budget)?,
        non_step: opt64(non_step_peak)?,
        obligation: opt64(obligation)?,
        open_domains,
        unclassified: unclassified.into_iter().map(|u| u.0).collect(),
        disagreements,
        blocking: blocks,
    })
}

fn rules_repr(rules: Option<&J>) -> R<String> {
    let Some(r) = rules.filter(|r| r.truthy()) else {
        return Ok("[]".into());
    };
    let J::Arr(items) = r else {
        return defer("sorted of a non-list");
    };
    let mut shown: Vec<(&J, String)> = items
        .iter()
        .map(|i| Ok((i, repr(i)?)))
        .collect::<R<Vec<_>>>()?;
    if items.len() > 1 {
        if items.iter().all(|i| matches!(i, J::Str(_))) {
            shown.sort_by(|a, b| a.0.str().cmp(&b.0.str()));
        } else if items.iter().all(|i| matches!(i, J::Int(_))) {
            shown.sort_by_key(|a| a.0.int());
        } else {
            return defer("sorted of mixed rules");
        }
    }
    Ok(format!(
        "[{}]",
        shown
            .into_iter()
            .map(|s| s.1)
            .collect::<Vec<_>>()
            .join(", ")
    ))
}
