//! The strict reader: every refusal `read_full_engine_resource_report` raises,
//! in the same order and with the same text.
use crate::json::{defer, py_equal_strict, py_space, refuse, repr, repr_str, repr_strs, J, R};
use std::collections::HashSet;
use std::fmt::{self, Display};

pub const V1: &str = "pqx.full_engine_resource_report.v1";
pub const V2: &str = "pqx.full_engine_resource_report.v2";
pub const V3: &str = "pqx.full_engine_resource_report.v3";
pub const DOMAINS: [&str; 6] = [
    "worker_startup",
    "history_join",
    "external_closure",
    "provenance_admission",
    "cache_capacity",
    "timing_partition",
];
pub const TERMS: [&str; 7] = [
    "fixed_resident",
    "candidate_resident",
    "fixed_activation",
    "candidate_activation",
    "fixed_scratch",
    "candidate_scratch",
    "fixed_kv",
];
pub const PER_UNIT: [&str; 3] = [
    "candidate_resident",
    "candidate_activation",
    "candidate_scratch",
];
pub const OWNER_CLASSES: [&str; 3] = ["fixed", "candidate", "kv"];
const DOMAIN_STATES: [&str; 3] = ["closed", "open", "refused"];
const LIFETIME_SCOPES: [&str; 3] = ["outside_units", "inside_unit", "escapes_unit"];
const LIFETIME_CLASSES: [&str; 4] = ["resident", "activation", "scratch", "non_step"];
const COVERAGE: [&str; 3] = ["complete", "partial", "unobserved"];
pub const ENVELOPE: [&str; 7] = [
    "identity",
    "reference",
    "workload",
    "execution",
    "observations",
    "partition",
    "derived",
];
const OWED: [&str; 4] = [
    "observer_qualification",
    "owner_views",
    "runtime_provenance_relation",
    "timing_captures",
];
const RESERVATION: [&str; 3] = [
    "reserved_peak_bytes",
    "reservation_slack_peak_bytes",
    "reservation_witness",
];
const IDENTITY_SCHEMA: &str = "pqx.full_engine_resource_identity.v1";
const PARTITION_SCHEMA: &str = "pqx.full_engine_resource_partition.v1";
pub const OWNERSHIP_SCHEMA: &str = "pqx.full_engine_ownership_observation.v1";
const DENSE_STARTUP_SCHEMA: &str = "pqx.full_engine_dense_startup_check.v1";
const RANK_WORLD_SCHEMA: &str = "pqx.full_engine_rank_world.v1";
const RUN_DIGESTS: [&str; 6] = [
    "assignment_sha256",
    "canonical_units_sha256",
    "configuration_sha256",
    "model_sha256",
    "runtime_manifest_sha256",
    "workload_sha256",
];
const RUN_BASE: [&str; 9] = [
    "assignment_sha256",
    "canonical_units_sha256",
    "configuration_sha256",
    "device_id",
    "device_uuid",
    "model_sha256",
    "runtime_manifest_sha256",
    "schema",
    "workload_sha256",
];
const RUN_RANK: [&str; 2] = ["rank", "world_size"];
const MEMBERSHIP: [&str; 7] = [
    "allocate_index",
    "allocation_id",
    "bytes",
    "free_completed_index",
    "lifetime_class",
    "owner_class",
    "unit",
];
const SCOPE_V1: [&str; 9] = [
    "allocation_scope",
    "expressible",
    "invariance",
    "non_step_allocation_count",
    "step_coverage",
    "topology",
    "unavailable_terms",
    "uncharged_allocation_count",
    "unclassified_allocation_count",
];
const SCOPE_V2: [&str; 10] = [
    "allocation_scope",
    "expressible",
    "invariance",
    "non_step_allocation_count",
    "step_coverage",
    "topology",
    "unavailable_terms",
    "uncharged_allocation_count",
    "unclassified_allocation_count",
    "observer_allocation_count",
];
const PARTITION_V1: [&str; 14] = [
    "capture_sha256",
    "domains",
    "domains_source",
    "identity",
    "membership",
    "non_step_allocations",
    "non_step_transient_peak_bytes",
    "non_step_transient_peak_scope",
    "schema",
    "scope",
    "terms",
    "uncharged_allocations",
    "unclassified_allocations",
    "units",
];
const DERIVED_V1: [&str; 6] = [
    "non_step_transient_peak_bytes",
    "non_step_transient_peak_scope",
    "placement_obligation",
    "scalar_budget_bytes",
    "scope",
    "terms",
];
const OBSERVATION_REQUIRED: [&str; 18] = [
    "artifacts",
    "capture_sha256",
    "checkpoints",
    "cuda_argument_domains",
    "external_native_peak_bytes",
    "issues",
    "kv_observations",
    "observer_qualification",
    "owner_views",
    "runtime_provenance_relation",
    "timing_captures",
    "torch_allocations",
    "step_coverage",
    "step_intervals",
    "torch_observed_live_peak_bytes",
    "torch_observed_live_peak_scope",
    "unattributed_external_records",
    "worker_startup_records",
];

/// A message location, joined only when a refusal is written.
pub struct W<'a>(pub &'a str, pub &'a str);
impl Display for W<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}{}", self.0, self.1)
    }
}

pub fn fields<'a>(v: &'a J, w: impl Display, required: &[&str], optional: &[&str]) -> R<&'a J> {
    if !v.is_obj() {
        return refuse(format!("{w}: expected a JSON object, got {}", v.pytype()));
    }
    let mut missing: Vec<&str> = required.iter().copied().filter(|k| !v.has(k)).collect();
    missing.sort_unstable();
    if !missing.is_empty() {
        return refuse(format!("{w}: missing field(s) {}", repr_strs(&missing)?));
    }
    if let Some(marked) = v.get("must_understand") {
        let names: Option<Vec<&str>> = match marked {
            J::Arr(a) => a
                .iter()
                .map(|n| n.str().filter(|s| !s.is_empty()))
                .collect(),
            _ => None,
        };
        let ok = names
            .as_ref()
            .is_some_and(|n| n.iter().collect::<HashSet<_>>().len() == n.len());
        let Some(names) = names.filter(|_| ok) else {
            return refuse(format!(
                "{w}.must_understand must be a JSON array of unique, non-empty field names, got {}",
                repr(marked)?
            ));
        };
        let mut unknown: Vec<&str> = names
            .into_iter()
            .filter(|n| !required.contains(n) && !optional.contains(n))
            .collect();
        unknown.sort_unstable();
        if !unknown.is_empty() {
            return refuse(format!("{w}: the producer marks {} must-understand, and this reader does not understand them. The producer added a field an old reader may not skip; teach the reader the field before reading this record.", repr_strs(&unknown)?));
        }
    }
    Ok(v)
}

pub fn object_exact<'a>(v: &'a J, names: &[&str], w: impl Display) -> R<&'a J> {
    let mut sorted: Vec<&str> = names.to_vec();
    sorted.sort_unstable();
    let mut have = v.keys();
    have.sort_unstable();
    if !v.is_obj() || have != sorted {
        return refuse(format!(
            "{w}: expected exactly fields {}",
            repr_strs(&sorted)?
        ));
    }
    Ok(v)
}

pub fn list(v: &J, w: impl Display) -> R<&[J]> {
    match v {
        J::Arr(a) => Ok(a),
        _ => refuse(format!("{w}: expected a list")),
    }
}
pub fn boolean(v: &J, w: impl Display) -> R<bool> {
    match v {
        J::Bool(b) => Ok(*b),
        _ => refuse(format!("{w}: expected a boolean")),
    }
}
pub fn integer(v: &J, w: impl Display, min: i64) -> R<i64> {
    match v {
        J::Int(i) if *i >= min => Ok(*i),
        _ => refuse(format!("{w}: expected integer >= {min}")),
    }
}
pub fn index(v: &J, w: impl Display) -> R<i64> {
    integer(v, w, 0)
}
pub fn opt_index(v: &J, w: impl Display) -> R<Option<i64>> {
    if v.is_null() {
        Ok(None)
    } else {
        index(v, w).map(Some)
    }
}
pub fn string(v: &J, w: impl Display) -> R<&str> {
    match v {
        J::Str(s)
            if !s.chars().all(py_space) && !s.starts_with(py_space) && !s.ends_with(py_space) =>
        {
            Ok(s)
        }
        _ => refuse(format!("{w}: expected a nonempty trimmed string")),
    }
}
pub fn opt_string(v: &J, w: impl Display) -> R<Option<&str>> {
    if v.is_null() {
        Ok(None)
    } else {
        string(v, w).map(Some)
    }
}
pub fn sha(v: &J, w: impl Display) -> R<&str> {
    match v {
        J::Str(s) if s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) => {
            Ok(s)
        }
        _ => refuse(format!("{w}: expected lowercase SHA-256")),
    }
}
pub fn string_list(v: &J, w: impl Display, unique: bool) -> R<Vec<&str>> {
    let items = list(v, &w)?
        .iter()
        .map(|x| string(x, format_args!("{w} entry")))
        .collect::<R<Vec<_>>>()?;
    if unique && items.iter().collect::<HashSet<_>>().len() != items.len() {
        return refuse(format!("{w}: duplicate entry"));
    }
    Ok(items)
}
pub fn enum_<'a>(v: &'a J, allowed: &[&str], w: impl Display) -> R<&'a str> {
    let t = string(v, format_args!("{w}"))?;
    if !allowed.contains(&t) {
        return refuse(format!("{w}: unknown value {}", repr_str(t)?));
    }
    Ok(t)
}
/// `runtime_provenance._equal(actual, "<literal>")` for a string literal.
fn equal_str(actual: &J, expected: &str, w: impl Display) -> R<()> {
    if actual.str() == Some(expected) {
        Ok(())
    } else {
        refuse(format!("{w}: evidence mismatch"))
    }
}
fn equal_int(actual: i64, expected: i64, w: impl Display) -> R<()> {
    if actual == expected {
        Ok(())
    } else {
        refuse(format!("{w}: evidence mismatch"))
    }
}
fn req<'a>(v: &'a J, k: &str) -> R<&'a J> {
    v.get(k).map_or_else(|| defer(format!("missing {k}")), Ok)
}

// ------------------------------------------------------------ typed rows

#[derive(Clone, Copy, PartialEq)]
pub enum Sch {
    V1,
    V2,
    V3,
}
impl Sch {
    pub fn ext(self) -> bool {
        self != Sch::V1
    }
}
#[derive(Clone, Copy, PartialEq)]
pub enum LScope {
    Outside,
    Inside,
    Escapes,
}
pub struct Alloc {
    pub id: String,
    pub address: i64,
    pub bytes: i64,
    pub allocate: i64,
    pub free: Option<i64>,
    pub scope: LScope,
    pub cats: Vec<String>,
    pub owners: Vec<String>,
    pub stack: Vec<String>,
    pub invocation: Option<String>,
    pub blocks: Vec<i64>,
}
pub struct Checkpoint {
    pub label: String,
    pub trace: i64,
    pub owner_count: i64,
    pub owned_bytes: i64,
    pub storages: Vec<(String, i64, i64)>,
    pub unmatched: bool,
}
pub type Steps = Vec<(i64, i64, String)>;
pub struct Checked {
    pub schema: Sch,
    pub allocs: Vec<Alloc>,
    pub checkpoints: Vec<Checkpoint>,
    pub intervals: Option<Steps>,
    pub coverage: String,
}

fn strings(v: Vec<&str>) -> Vec<String> {
    v.into_iter().map(String::from).collect()
}

fn allocation(v: &J, w: &str) -> R<Alloc> {
    let names = [
        "address",
        "allocate_index",
        "allocation_id",
        "allocator_block_bytes_observed",
        "bytes",
        "free_completed_index",
        "free_requested_index",
        "generation",
        "lifetime_scope",
        "observed_categories",
        "observed_owners",
        "scope_stack",
        "unit_invocation",
    ];
    let row = fields(v, w, &names, &[])?;
    let g = |k: &str| req(row, k);
    let address = index(g("address")?, W(w, " address"))?;
    let generation = integer(g("generation")?, W(w, " generation"), 1)?;
    let id = string(g("allocation_id")?, W(w, " allocation id"))?;
    let bytes = index(g("bytes")?, W(w, " bytes"))?;
    let allocate = index(g("allocate_index")?, W(w, " allocate index"))?;
    let requested = opt_index(g("free_requested_index")?, W(w, " free requested index"))?;
    let completed = opt_index(g("free_completed_index")?, W(w, " free completed index"))?;
    let scope = match enum_(
        g("lifetime_scope")?,
        &LIFETIME_SCOPES,
        W(w, " lifetime scope"),
    )? {
        "outside_units" => LScope::Outside,
        "inside_unit" => LScope::Inside,
        _ => LScope::Escapes,
    };
    let cats = string_list(
        g("observed_categories")?,
        W(w, " observed categories"),
        true,
    )?;
    let owners = string_list(g("observed_owners")?, W(w, " observed owners"), true)?;
    let stack = string_list(g("scope_stack")?, W(w, " scope stack"), false)?;
    let invocation = opt_string(g("unit_invocation")?, W(w, " unit invocation"))?;
    let blocks = list(
        g("allocator_block_bytes_observed")?,
        W(w, " allocator blocks"),
    )?
    .iter()
    .map(|b| index(b, W(w, " allocator block bytes")))
    .collect::<R<Vec<_>>>()?;
    let (device, rest) = id.split_once(':').unwrap_or((id, ""));
    if rest != format!("{address}:{generation}") {
        return refuse(format!(
            "{w}: allocation id {} does not name its device, address and generation",
            repr_str(id)?
        ));
    }
    if !device.is_ascii() {
        return defer("non-ascii device digits");
    }
    if device.is_empty() || !device.bytes().all(|b| b.is_ascii_digit()) {
        return refuse(format!(
            "{w}: allocation id {} does not name its device, address and generation",
            repr_str(id)?
        ));
    }
    if completed.is_none() != requested.is_none() {
        return refuse(format!(
            "{w}: a completed free needs its requested free, and the reverse"
        ));
    }
    if let (Some(r), Some(c)) = (requested, completed) {
        if !(allocate < r && r <= c) {
            return refuse(format!(
                "{w}: free indices must follow the allocation and settle in order"
            ));
        }
    }
    Ok(Alloc {
        id: id.into(),
        address,
        bytes,
        allocate,
        free: completed,
        scope,
        cats: strings(cats),
        owners: strings(owners),
        stack: strings(stack),
        invocation: invocation.map(String::from),
        blocks,
    })
}

fn checkpoint(v: &J, w: &str) -> R<Checkpoint> {
    let names = [
        "label",
        "owner_count",
        "pinned_host_storages",
        "storages",
        "trace_index",
        "unique_owned_storage_bytes",
        "unique_pinned_host_backing_bytes",
        "unmatched_storage_observations",
    ];
    let row = fields(v, w, &names, &[])?;
    let g = |k: &str| req(row, k);
    let label = string(g("label")?, W(w, " label"))?;
    let trace = index(g("trace_index")?, W(w, " trace index"))?;
    let owner_count = index(g("owner_count")?, W(w, " owner count"))?;
    let owned_bytes = index(
        g("unique_owned_storage_bytes")?,
        W(w, " owned storage bytes"),
    )?;
    index(
        g("unique_pinned_host_backing_bytes")?,
        W(w, " pinned host backing bytes"),
    )?;
    list(g("pinned_host_storages")?, W(w, " pinned host storages"))?;
    let unmatched = !list(
        g("unmatched_storage_observations")?,
        W(w, " unmatched storage observations"),
    )?
    .is_empty();
    let mut storages = Vec::new();
    for item in list(g("storages")?, W(w, " storages"))? {
        let sw = W(w, " storage");
        let s = fields(
            item,
            &sw,
            &[
                "address",
                "allocation_id",
                "bytes",
                "category",
                "owner_categories",
                "owners",
            ],
            &[],
        )?;
        let address = index(req(s, "address")?, W(w, " storage address"))?;
        let bytes = index(req(s, "bytes")?, W(w, " storage bytes"))?;
        let id = string(req(s, "allocation_id")?, W(w, " storage allocation id"))?;
        string(req(s, "category")?, W(w, " storage category"))?;
        let owners = string_list(req(s, "owners")?, W(w, " storage owners"), true)?;
        let cats = object_exact(
            req(s, "owner_categories")?,
            &owners,
            W(w, " storage owner categories"),
        )?;
        for o in &owners {
            string(req(cats, o)?, W(w, " storage owner category"))?;
        }
        storages.push((id.to_string(), bytes, address));
    }
    if storages
        .iter()
        .map(|s| s.0.as_str())
        .collect::<HashSet<_>>()
        .len()
        != storages.len()
    {
        return refuse(format!("{w}: duplicate storage identity"));
    }
    Ok(Checkpoint {
        label: label.into(),
        trace,
        owner_count,
        owned_bytes,
        storages,
        unmatched,
    })
}

fn reservation_slack(v: &J, w: &str) -> R<()> {
    let r = fields(
        v,
        w,
        &["allocated_bytes", "reserved_bytes", "sampled_at", "scope"],
        &[],
    )?;
    let a = index(req(r, "allocated_bytes")?, W(w, " allocated bytes"))?;
    let b = index(req(r, "reserved_bytes")?, W(w, " reserved bytes"))?;
    if b < a {
        return refuse(format!("{w}: reserved bytes {b} are below allocated bytes {a}; every allocated block lives inside a reserved segment"));
    }
    string(req(r, "sampled_at")?, W(w, " sampled at"))?;
    string(req(r, "scope")?, W(w, " scope"))?;
    Ok(())
}

pub fn step_intervals(v: &J, w: &str) -> R<Option<Steps>> {
    if v.is_null() {
        return Ok(None);
    }
    let mut rows: Steps = Vec::new();
    let mut seen = HashSet::new();
    for item in list(v, w)? {
        let row = fields(
            item,
            W(w, " row"),
            &["begin_index", "end_index", "step_id"],
            &[],
        )?;
        let id = string(req(row, "step_id")?, W(w, " step id"))?;
        let b = index(req(row, "begin_index")?, W(w, " begin index"))?;
        let e = index(req(row, "end_index")?, W(w, " end index"))?;
        if !seen.insert(id.to_string()) {
            return refuse(format!("{w}: duplicate step {}", repr_str(id)?));
        }
        if b >= e {
            return refuse(format!(
                "{w}: step {} is reversed or unclosed",
                repr_str(id)?
            ));
        }
        rows.push((b, e, id.into()));
    }
    for pair in rows.windows(2) {
        if let [(fb, fe, fid), (sb, _, sid)] = pair {
            if sb < fb {
                return refuse(format!(
                    "{w}: step {} is declared out of order",
                    repr_str(sid)?
                ));
            }
            if sb < fe {
                return refuse(format!("{w}: step {} spans the extent of step {}, so an allocation live in one is live in the other and neither bounds it", repr_str(fid)?, repr_str(sid)?));
            }
        }
    }
    Ok(Some(rows))
}

fn step_coverage<'a>(v: &'a J, w: &str) -> R<(&'a str, Option<i64>, Option<i64>)> {
    if !v.is_obj() || !v.has("state") {
        return refuse(format!(
            "{w}: expected a step coverage claim naming its state"
        ));
    }
    let state = enum_(req(v, "state")?, &COVERAGE, W(w, " state"))?;
    let names: &[&str] = if state == "unobserved" {
        &["declared", "executed", "reason", "state"]
    } else {
        &["declared", "executed", "reason", "scope", "state"]
    };
    let c = fields(v, w, names, &[])?;
    let declared = opt_index(req(c, "declared")?, W(w, " declared"))?;
    let executed = opt_index(req(c, "executed")?, W(w, " executed"))?;
    let reason = opt_string(req(c, "reason")?, W(w, " reason"))?;
    if state != "unobserved" {
        string(req(c, "scope")?, W(w, " scope"))?;
    } else if declared.is_some() || executed.is_some() {
        return refuse(format!(
            "{w}: an unobserved coverage claim counts declared or executed steps"
        ));
    }
    if reason.is_none() != (state == "complete") {
        return refuse(format!(
            "{w}: a reason is required exactly when step coverage is not 'complete'"
        ));
    }
    Ok((state, declared, executed))
}

fn observations(v: &J, w: &str, schema: Sch) -> R<Checked> {
    let mut optional = vec!["reservation_slack", "allocator_config"];
    if schema == Sch::V3 {
        optional.push("rank_world");
    }
    optional.extend(OBSERVATION_REQUIRED);
    optional.sort_unstable();
    let o = fields(v, w, &OBSERVATION_REQUIRED, &optional)?;
    let g = |k: &str| req(o, k);
    if let Some(c) = o.get("allocator_config") {
        opt_string(c, W(w, " allocator config"))?;
    }
    if let Some(s) = o.get("reservation_slack").filter(|s| !s.is_null()) {
        reservation_slack(s, &format!("{w} reservation slack"))?;
    }
    sha(g("capture_sha256")?, W(w, " capture digest"))?;
    list(g("artifacts")?, W(w, " artifacts"))?;
    list(g("issues")?, W(w, " issues"))?;
    list(
        g("unattributed_external_records")?,
        W(w, " unattributed external records"),
    )?;
    opt_index(
        g("external_native_peak_bytes")?,
        W(w, " external native peak bytes"),
    )?;
    index(
        g("torch_observed_live_peak_bytes")?,
        W(w, " observed live peak bytes"),
    )?;
    string(
        g("torch_observed_live_peak_scope")?,
        W(w, " observed live peak scope"),
    )?;
    let domains = g("cuda_argument_domains")?;
    if !domains.is_null() || schema != Sch::V3 {
        let dw = format!("{w} argument domains");
        let d = fields(
            domains,
            &dw,
            &[
                "handled_api_keys",
                "host_allocations",
                "host_mappings",
                "issues",
                "null_device_frees",
                "scope",
                "status",
            ],
            &[],
        )?;
        enum_(
            req(d, "status")?,
            &["unavailable", "observed"],
            format!("{w} argument domain status"),
        )?;
        string(req(d, "scope")?, format!("{w} argument domain scope"))?;
        string_list(
            req(d, "handled_api_keys")?,
            format!("{w} handled API keys"),
            true,
        )?;
        for k in [
            "host_allocations",
            "host_mappings",
            "issues",
            "null_device_frees",
        ] {
            list(req(d, k)?, format!("{w} argument domain {k}"))?;
        }
    }
    let aw = format!("{w} allocation");
    let allocs = list(g("torch_allocations")?, W(w, " allocations"))?
        .iter()
        .map(|a| allocation(a, &aw))
        .collect::<R<Vec<_>>>()?;
    if allocs
        .iter()
        .map(|a| a.id.as_str())
        .collect::<HashSet<_>>()
        .len()
        != allocs.len()
    {
        return refuse(format!(
            "{w}: a pointer generation is reused by two allocations"
        ));
    }
    let cw = format!("{w} checkpoint");
    let checkpoints = list(g("checkpoints")?, W(w, " checkpoints"))?
        .iter()
        .map(|c| checkpoint(c, &cw))
        .collect::<R<Vec<_>>>()?;
    let (state, declared, executed) =
        step_coverage(g("step_coverage")?, &format!("{w} step coverage"))?;
    let intervals = step_intervals(g("step_intervals")?, &format!("{w} step intervals"))?;
    if intervals.is_none() != (state == "unobserved") {
        return refuse(format!(
            "{w}: step intervals are carried exactly when the coverage state is not 'unobserved'"
        ));
    }
    if let Some(iv) = &intervals {
        let n = i64::try_from(iv.len()).or_else(|_| defer("length"))?;
        if declared != Some(n) {
            return refuse(format!(
                "{w}: step coverage declares {} steps where the report carries {n}",
                declared.map_or("None".into(), |d| d.to_string())
            ));
        }
        let recomputed = if !iv.is_empty() && executed == Some(n) {
            "complete"
        } else {
            "partial"
        };
        if state != recomputed {
            return refuse(format!("{w}: step coverage claims {} where its own declared and executed counts support {}", repr_str(state)?, repr_str(recomputed)?));
        }
    }
    for name in OWED {
        let rec = g(name)?;
        if rec.is_null() {
            continue;
        }
        if !schema.ext() {
            return refuse(format!("{w}: {name} is not null, but this schema version defines no shape for it, so nothing here can recompute a term or close a domain from it"));
        }
        if !rec.is_obj() || rec.get("schema").and_then(J::str).is_none() {
            return refuse(format!(
                "{w}: {name} is carried but names no schema, so it cannot be identified"
            ));
        }
    }
    if let Some(records) = Some(g("worker_startup_records")?).filter(|r| !r.is_null()) {
        for item in list(records, W(w, " worker startup records"))? {
            let r = fields(
                item,
                W(w, " worker startup record"),
                &[
                    "memory_allocated_bytes",
                    "rank",
                    "receipt_resident_bytes",
                    "scope",
                    "workspace_locked",
                    "workspace_resident_bytes",
                ],
                &["memory_reserved_bytes"],
            )?;
            index(req(r, "rank")?, W(w, " worker startup rank"))?;
            index(
                req(r, "memory_allocated_bytes")?,
                W(w, " worker startup allocated bytes"),
            )?;
            if let Some(x) = r.get("memory_reserved_bytes") {
                index(x, W(w, " worker startup reserved bytes"))?;
            }
            index(
                req(r, "receipt_resident_bytes")?,
                W(w, " worker startup receipt resident bytes"),
            )?;
            index(
                req(r, "workspace_resident_bytes")?,
                W(w, " worker startup workspace resident bytes"),
            )?;
            boolean(
                req(r, "workspace_locked")?,
                W(w, " worker startup workspace locked"),
            )?;
            string(req(r, "scope")?, W(w, " worker startup scope"))?;
        }
    }
    if let Some(kv) = Some(g("kv_observations")?).filter(|r| !r.is_null()) {
        for item in list(kv, W(w, " kv observations"))? {
            let r = fields(
                item,
                W(w, " kv observation"),
                &[
                    "group_page_size_bytes",
                    "num_blocks",
                    "resolved_limits",
                    "runtime_admission",
                    "scope",
                    "storage",
                ],
                &[],
            )?;
            index(req(r, "num_blocks")?, W(w, " kv blocks"))?;
            boolean(req(r, "runtime_admission")?, W(w, " kv runtime admission"))?;
            string(req(r, "scope")?, W(w, " kv scope"))?;
            for p in list(
                req(r, "group_page_size_bytes")?,
                W(w, " kv group page sizes"),
            )? {
                index(p, W(w, " kv group page size"))?;
            }
            let lim = fields(
                req(r, "resolved_limits")?,
                W(w, " kv resolved limits"),
                &["max_num_batched_tokens", "max_num_seqs"],
                &[],
            )?;
            index(
                req(lim, "max_num_batched_tokens")?,
                W(w, " kv batched tokens"),
            )?;
            index(req(lim, "max_num_seqs")?, W(w, " kv sequences"))?;
            let set = fields(
                req(r, "storage")?,
                W(w, " kv storage observation"),
                &["storages", "unique_physical_storage_bytes"],
                &[],
            )?;
            index(
                req(set, "unique_physical_storage_bytes")?,
                W(w, " kv unique physical storage bytes"),
            )?;
            for s in list(req(set, "storages")?, W(w, " kv storages"))? {
                let row = fields(
                    s,
                    W(w, " kv storage"),
                    &["address", "bytes", "device_id", "device_type", "owners"],
                    &[],
                )?;
                string(req(row, "device_type")?, W(w, " kv storage device type"))?;
                index(req(row, "device_id")?, W(w, " kv storage device id"))?;
                index(req(row, "address")?, W(w, " kv storage address"))?;
                index(req(row, "bytes")?, W(w, " kv storage bytes"))?;
                string_list(req(row, "owners")?, W(w, " kv storage owners"), true)?;
            }
        }
    }
    Ok(Checked {
        schema,
        allocs,
        checkpoints,
        intervals,
        coverage: state.into(),
    })
}

fn domain_record(v: &J, w: &str) -> R<()> {
    let r = fields(v, w, &["evidence", "reason", "state"], &[])?;
    let state = enum_(req(r, "state")?, &DOMAIN_STATES, W(w, " state"))?;
    let evidence = string_list(req(r, "evidence")?, W(w, " evidence"), true)?;
    let reason = opt_string(req(r, "reason")?, W(w, " reason"))?;
    if !evidence.is_empty() != (state == "closed") {
        return refuse(format!(
            "{w}: evidence must be present exactly when the domain is closed"
        ));
    }
    if reason.is_none() != (state == "closed") {
        return refuse(format!(
            "{w}: a reason is required exactly when the domain is not closed"
        ));
    }
    Ok(())
}

fn domains(v: &J, w: &str) -> R<()> {
    let t = object_exact(v, &DOMAINS, w)?;
    for n in DOMAINS {
        domain_record(req(t, n)?, &format!("{w} {n}"))?;
    }
    Ok(())
}

fn terms(v: &J, w: &str) -> R<()> {
    let t = object_exact(v, &TERMS, w)?;
    for n in TERMS {
        let x = req(t, n)?;
        let tw = format!("{w} {n}");
        if PER_UNIT.contains(&n) {
            match x {
                J::Null => {}
                J::Obj(p) => {
                    for (unit, charge) in p {
                        string(&J::Str(unit.clone()), format!("{tw} unit"))?;
                        index(charge, format!("{tw} {unit}"))?;
                    }
                }
                _ => return refuse(format!("{tw}: expected a per-unit charge table")),
            }
        } else {
            opt_index(x, &tw)?;
        }
    }
    Ok(())
}

fn scope(v: &J, w: &str, schema: Sch) -> R<()> {
    let s = fields(v, w, if schema.ext() { &SCOPE_V2 } else { &SCOPE_V1 }, &[])?;
    if schema.ext() {
        index(
            req(s, "observer_allocation_count")?,
            W(w, " observer allocation count"),
        )?;
    }
    let topology = if schema == Sch::V3 {
        "tp2_per_rank_resident_eager"
    } else {
        "tp1_single_device_resident_eager"
    };
    for (key, want) in [
        ("allocation_scope", "gpu_allocations_only"),
        ("topology", topology),
        ("invariance", "one complete assignment, one row per unit"),
    ] {
        let got = string(req(s, key)?, format!("{w} {key}"))?;
        if got != want {
            return refuse(format!(
                "{w}: unsupported {key} {}; this consumer covers only {}",
                repr_str(got)?,
                repr_str(want)?
            ));
        }
    }
    boolean(req(s, "expressible")?, W(w, " expressible"))?;
    index(
        req(s, "unclassified_allocation_count")?,
        W(w, " unclassified allocation count"),
    )?;
    index(
        req(s, "uncharged_allocation_count")?,
        W(w, " uncharged allocation count"),
    )?;
    index(
        req(s, "non_step_allocation_count")?,
        W(w, " non-step allocation count"),
    )?;
    enum_(req(s, "step_coverage")?, &COVERAGE, W(w, " step coverage"))?;
    for n in string_list(
        req(s, "unavailable_terms")?,
        W(w, " unavailable terms"),
        true,
    )? {
        if !TERMS.contains(&n) {
            return refuse(format!("{w}: unknown term {}", repr_str(n)?));
        }
    }
    Ok(())
}

fn host_identity(v: &J, w: &str) -> R<()> {
    let h = fields(v, w, &["ip"], &[])?;
    string(req(h, "ip")?, W(w, " IP"))?;
    Ok(())
}

fn run_identity(v: &J, w: &str, schema: Sch) -> R<()> {
    if !v.is_obj() {
        return refuse(format!("{w}: expected an object"));
    }
    let scoped: Vec<&str> = RUN_BASE.iter().chain(RUN_RANK.iter()).copied().collect();
    let run = if schema == Sch::V3 {
        let mut names = scoped.clone();
        names.push("host");
        let r = fields(v, w, &names, &[])?;
        if index(req(r, "world_size")?, W(w, " world size"))? != 2 {
            return refuse(format!("{w}: v3 requires world size 2"));
        }
        if !matches!(index(req(r, "rank")?, W(w, " rank"))?, 0 | 1) {
            return refuse(format!("{w}: v3 rank must be 0 or 1"));
        }
        host_identity(req(r, "host")?, &format!("{w} host"))?;
        r
    } else if RUN_RANK.iter().any(|n| v.has(n)) {
        let r = fields(v, w, &scoped, &[])?;
        let world = index(req(r, "world_size")?, W(w, " world size"))?;
        let rank = index(req(r, "rank")?, W(w, " rank"))?;
        if world < 1 || rank >= world {
            return refuse(format!("{w}: rank {rank} is not inside a world of {world}"));
        }
        r
    } else {
        fields(v, w, &RUN_BASE, &[])?
    };
    equal_str(req(run, "schema")?, IDENTITY_SCHEMA, W(w, " schema"))?;
    for k in RUN_DIGESTS {
        sha(req(run, k)?, format!("{w} {k}"))?;
    }
    index(req(run, "device_id")?, W(w, " device id"))?;
    string(req(run, "device_uuid")?, W(w, " device uuid"))?;
    Ok(())
}

pub struct Claims {
    pub membership: Vec<Row>,
    pub unclassified: Vec<(String, i64)>,
    pub non_step: Vec<Row>,
    pub uncharged: Vec<Row>,
    pub units: Vec<String>,
}
#[derive(Clone, PartialEq)]
pub struct Row {
    pub id: String,
    pub bytes: i64,
    pub allocate: i64,
    pub free: Option<i64>,
    pub owner: Option<String>,
    pub lifetime: String,
    pub unit: Option<String>,
}

fn row(item: &J, w: &str, label: &str, kind: u8) -> R<Row> {
    let names: &[&str] = if kind == 2 {
        &[
            "allocation_id",
            "bytes",
            "lifetime_class",
            "owner_class",
            "reason",
            "unit",
        ]
    } else {
        &MEMBERSHIP
    };
    let r = fields(item, W(w, &format!(" {label} row")), names, &[])?;
    let l = |s: &str| format!("{w} {label} {s}");
    let id = string(req(r, "allocation_id")?, l("allocation id"))?;
    let bytes = index(req(r, "bytes")?, l("bytes"))?;
    let (allocate, free) = if kind == 2 {
        (0, None)
    } else {
        (
            index(req(r, "allocate_index")?, l("allocate index"))?,
            opt_index(req(r, "free_completed_index")?, l("free completed index"))?,
        )
    };
    let oc = req(r, "owner_class")?;
    let owner = if kind == 1 && oc.is_null() {
        None
    } else {
        Some(enum_(oc, &OWNER_CLASSES, l("owner class"))?.to_string())
    };
    let lc = req(r, "lifetime_class")?;
    let lifetime = if kind == 1 {
        equal_str(lc, "non_step", l("lifetime class"))?;
        "non_step".to_string()
    } else {
        enum_(lc, &LIFETIME_CLASSES, l("lifetime class"))?.to_string()
    };
    let unit = opt_string(req(r, "unit")?, l("unit"))?.map(String::from);
    if kind == 2 {
        string(req(r, "reason")?, l("reason"))?;
    }
    Ok(Row {
        id: id.into(),
        bytes,
        allocate,
        free,
        owner,
        lifetime,
        unit,
    })
}

fn partition(v: &J, w: &str, schema: Sch) -> R<Claims> {
    let mut names: Vec<&str> = PARTITION_V1.to_vec();
    if schema.ext() {
        names.push("observer_allocations");
    }
    let p = fields(v, w, &names, &[])?;
    let g = |k: &str| req(p, k);
    scope(g("scope")?, &format!("{w} scope"), schema)?;
    if schema.ext() {
        let observer = list(g("observer_allocations")?, W(w, " observer allocations"))?;
        if !observer.is_empty() && schema == Sch::V2 {
            return refuse(format!("{w}: carries {} observer allocations, and this consumer defines no shape for one, so it cannot tell them from the classes it recomputes", observer.len()));
        }
        for item in observer {
            let r = fields(
                item,
                W(w, " observer row"),
                &[
                    "allocation_id",
                    "bytes",
                    "allocate_index",
                    "free_completed_index",
                    "site",
                ],
                &[],
            )?;
            string(req(r, "allocation_id")?, W(w, " observer allocation id"))?;
            index(req(r, "bytes")?, W(w, " observer bytes"))?;
            index(req(r, "allocate_index")?, W(w, " observer allocate index"))?;
            opt_index(
                req(r, "free_completed_index")?,
                W(w, " observer free index"),
            )?;
            if !req(r, "site")?.is_obj() {
                return refuse(format!("{w}: observer site must be an object"));
            }
        }
        let count = g("scope")?.get("observer_allocation_count");
        if count.and_then(J::int) != i64::try_from(observer.len()).ok() || count.is_none() {
            return refuse(format!(
                "{w}: scope claims another observer allocation count than the partition carries"
            ));
        }
    }
    let name = g("schema")?;
    if name.str() != Some(PARTITION_SCHEMA) {
        return refuse(format!("{w} schema: unsupported partition schema {}; this consumer reads only {PARTITION_SCHEMA}", repr(name)?));
    }
    sha(g("capture_sha256")?, W(w, " capture digest"))?;
    run_identity(g("identity")?, &format!("{w} identity"), schema)?;
    domains(g("domains")?, &format!("{w} domains"))?;
    let source = enum_(
        g("domains_source")?,
        &["derived", "supplied"],
        W(w, " domains source"),
    )?;
    if source != "derived" {
        return refuse(format!("{w}: domains_source is {}; this consumer reads only a partition whose domains are 'derived', because supplied domains close on a caller's word rather than on evidence", repr_str(source)?));
    }
    terms(g("terms")?, &format!("{w} terms"))?;
    let units = strings(string_list(g("units")?, W(w, " units"), true)?);
    let membership = list(g("membership")?, W(w, " membership"))?
        .iter()
        .map(|i| row(i, w, "membership", 0))
        .collect::<R<Vec<_>>>()?;
    let mut unclassified = Vec::new();
    for item in list(
        g("unclassified_allocations")?,
        W(w, " unclassified allocations"),
    )? {
        let r = fields(
            item,
            W(w, " unclassified row"),
            &[
                "allocation_id",
                "bytes",
                "lifetime_scope",
                "observed_categories",
                "reason",
            ],
            &[],
        )?;
        let id = string(
            req(r, "allocation_id")?,
            W(w, " unclassified allocation id"),
        )?;
        let bytes = index(req(r, "bytes")?, W(w, " unclassified bytes"))?;
        enum_(
            req(r, "lifetime_scope")?,
            &LIFETIME_SCOPES,
            W(w, " unclassified lifetime scope"),
        )?;
        string_list(
            req(r, "observed_categories")?,
            W(w, " unclassified observed categories"),
            true,
        )?;
        string(req(r, "reason")?, W(w, " unclassified reason"))?;
        unclassified.push((id.to_string(), bytes));
    }
    let non_step = list(g("non_step_allocations")?, W(w, " non-step allocations"))?
        .iter()
        .map(|i| row(i, w, "non-step", 1))
        .collect::<R<Vec<_>>>()?;
    opt_index(
        g("non_step_transient_peak_bytes")?,
        W(w, " non-step transient peak bytes"),
    )?;
    string(
        g("non_step_transient_peak_scope")?,
        W(w, " non-step transient peak scope"),
    )?;
    let all: Vec<&str> = membership
        .iter()
        .map(|r| r.id.as_str())
        .chain(unclassified.iter().map(|u| u.0.as_str()))
        .chain(non_step.iter().map(|r| r.id.as_str()))
        .collect();
    if all.iter().collect::<HashSet<_>>().len() != all.len() {
        return refuse(format!("{w}: an allocation is partitioned more than once"));
    }
    let uncharged = list(g("uncharged_allocations")?, W(w, " uncharged allocations"))?
        .iter()
        .map(|i| row(i, w, "uncharged", 2))
        .collect::<R<Vec<_>>>()?;
    if uncharged
        .iter()
        .map(|r| r.id.as_str())
        .collect::<HashSet<_>>()
        .len()
        != uncharged.len()
    {
        return refuse(format!(
            "{w}: an allocation is named uncharged more than once"
        ));
    }
    let known: HashSet<&str> = membership.iter().map(|r| r.id.as_str()).collect();
    let mut orphans: Vec<&str> = uncharged
        .iter()
        .map(|r| r.id.as_str())
        .filter(|i| !known.contains(i))
        .collect();
    orphans.sort_unstable();
    if let Some(o) = orphans.first() {
        return refuse(format!(
            "{w}: uncharged allocation {} is not a classified membership row",
            repr_str(o)?
        ));
    }
    Ok(Claims {
        membership,
        unclassified,
        non_step,
        uncharged,
        units,
    })
}

fn rank_world(v: Option<&J>, run: &J) -> R<()> {
    let w = "report rank_world";
    let none = J::Null;
    let world = fields(
        v.unwrap_or(&none),
        w,
        &[
            "schema",
            "world_size",
            "run_identity",
            "ranks",
            "raw_plan",
            "raw_run",
            "scope",
        ],
        &[],
    )?;
    equal_str(req(world, "schema")?, RANK_WORLD_SCHEMA, W(w, " schema"))?;
    equal_int(
        index(req(world, "world_size")?, W(w, " world size"))?,
        2,
        W(w, " world size"),
    )?;
    string(req(world, "scope")?, W(w, " scope"))?;
    let identity = fields(
        req(world, "run_identity")?,
        W(w, " run identity"),
        &RUN_DIGESTS,
        &[],
    )?;
    for k in RUN_DIGESTS {
        let a = sha(req(identity, k)?, format!("{w} {k}"))?;
        if run.get(k).and_then(J::str) != Some(a) {
            return refuse(format!("{w} {k}: evidence mismatch"));
        }
    }
    let raw_ref = |r: &J, label: String| -> R<()> {
        let x = fields(r, &label, &["path", "sha256"], &[])?;
        string(req(x, "path")?, format!("{label} path"))?;
        sha(req(x, "sha256")?, format!("{label} digest"))?;
        Ok(())
    };
    for n in ["raw_plan", "raw_run"] {
        raw_ref(req(world, n)?, format!("{w} {n}"))?;
    }
    let rows = list(req(world, "ranks")?, W(w, " ranks"))?;
    if rows.len() != 2 {
        return refuse(format!("{w}: exactly two rank captures are required"));
    }
    let (mut devices, mut hosts, mut captures) = (HashSet::new(), HashSet::new(), HashSet::new());
    for (rank, item) in (0_i64..).zip(rows) {
        let label = format!("{w} rank {rank}");
        let r = fields(
            item,
            &label,
            &[
                "rank",
                "world_size",
                "host",
                "process_id",
                "device_id",
                "device_uuid",
                "capture",
                "runtime_evidence",
            ],
            &[],
        )?;
        equal_int(
            index(req(r, "rank")?, format!("{label} rank"))?,
            rank,
            format!("{label} rank"),
        )?;
        equal_int(
            index(req(r, "world_size")?, format!("{label} world size"))?,
            2,
            format!("{label} world size"),
        )?;
        if index(req(r, "process_id")?, format!("{label} process id"))? == 0 {
            return refuse(format!("{label}: process id must be positive"));
        }
        index(req(r, "device_id")?, format!("{label} device id"))?;
        let uuid = string(req(r, "device_uuid")?, format!("{label} device UUID"))?;
        let host = req(r, "host")?;
        host_identity(host, &format!("{label} host"))?;
        for n in ["capture", "runtime_evidence"] {
            raw_ref(req(r, n)?, format!("{label} {n}"))?;
        }
        let capture = req(req(r, "capture")?, "sha256")?.str().unwrap_or("");
        let ip = req(host, "ip")?.str().unwrap_or("");
        if !devices.insert(uuid) | !hosts.insert(ip) | !captures.insert(capture) {
            return refuse(format!(
                "{label}: rank devices, hosts and captures must be distinct"
            ));
        }
        if Some(rank) == run.get("rank").and_then(J::int) {
            for n in ["world_size", "device_id", "device_uuid", "host"] {
                if let Some(at) =
                    py_equal_strict(req(r, n)?, req(run, n)?, &format!("{label} own {n}"))
                {
                    return refuse(format!("{at}: evidence mismatch"));
                }
            }
        }
    }
    Ok(())
}

fn reservation_witness(o: &J, derived: &J) -> R<()> {
    let carried: Vec<&str> = RESERVATION
        .iter()
        .copied()
        .filter(|k| derived.has(k))
        .collect();
    if carried.is_empty() {
        return Ok(());
    }
    if carried.len() != RESERVATION.len() {
        return refuse("report reservation witness: all three derived fields are required");
    }
    let mut records: Vec<&J> = req(o, "worker_startup_records")?.arr().iter().collect();
    let owner = req(o, "owner_views")?;
    if owner.is_obj() && owner.get("schema").and_then(J::str) == Some(OWNERSHIP_SCHEMA) {
        if let Some(d) = owner.get("dense_startup_check") {
            if d.is_obj()
                && d.get("schema").and_then(J::str) == Some(DENSE_STARTUP_SCHEMA)
                && d.get("memory_reserved_bytes").is_some_and(|m| !m.is_null())
            {
                records.push(d);
            }
        }
    }
    let none = J::Null;
    let samples: Vec<&J> = records
        .into_iter()
        .filter(|r| r.has("memory_reserved_bytes"))
        .collect();
    let mut best: Option<(i64, i64, i64)> = None;
    for r in &samples {
        let a = index(
            r.get("memory_allocated_bytes").unwrap_or(&none),
            "reservation witness allocated bytes",
        )?;
        let b = index(
            r.get("memory_reserved_bytes").unwrap_or(&none),
            "reservation witness reserved bytes",
        )?;
        let rank = index(r.get("rank").unwrap_or(&none), "reservation witness rank")?;
        if b < a {
            return refuse("reservation witness reserved bytes are below allocated bytes");
        }
        if best.is_none_or(|(_, m, _)| b > m) {
            best = Some((rank, b, a));
        }
    }
    let expected = if best.is_some() {
        string(
            o.get("allocator_config").unwrap_or(&none),
            "reservation witness allocator config",
        )?;
        best.map(|(_, b, a)| (b, b.saturating_sub(a)))
    } else {
        None
    };
    for (k, want) in [
        (RESERVATION[0], expected.map(|e| e.0)),
        (RESERVATION[1], expected.map(|e| e.1)),
    ] {
        let got = opt_index(req(derived, k)?, format!("report derived {k}"))?;
        if got != want {
            return refuse(format!(
                "report derived {k} disagrees with startup observations"
            ));
        }
    }
    let witness = req(derived, "reservation_witness")?;
    match best {
        None if !witness.is_null() => {
            return refuse("report reservation witness has no startup observation")
        }
        None => {}
        Some((rank, _, alloc)) => {
            let r = fields(
                witness,
                "report reservation witness",
                &["rank", "memory_allocated_bytes", "scope"],
                &[],
            )?;
            string(req(r, "scope")?, "report reservation witness scope")?;
            for (k, want) in [("rank", rank), ("memory_allocated_bytes", alloc)] {
                if index(req(r, k)?, format!("report reservation witness {k}"))? != want {
                    return refuse(format!(
                        "report reservation witness {k} disagrees with startup observations"
                    ));
                }
            }
        }
    }
    Ok(())
}

fn derived_admission(v: &J, w: &str) -> R<()> {
    let c = fields(
        v,
        w,
        &[
            "closed",
            "domains",
            "expressible",
            "open",
            "reason",
            "refused",
            "scope",
            "uncharged_allocation_count",
            "unclassified_allocation_count",
            "verdict",
        ],
        &[],
    )?;
    let d = object_exact(req(c, "domains")?, &DOMAINS, W(w, " domains"))?;
    // Python walks the claimed table in member order, so the first bad state named is the first written.
    if let J::Obj(states) = d {
        for (n, state) in states {
            enum_(state, &DOMAIN_STATES, format!("{w} domains {n}"))?;
        }
    }
    for k in ["closed", "open", "refused"] {
        for n in string_list(req(c, k)?, format!("{w} {k}"), true)? {
            if !DOMAINS.contains(&n) {
                return refuse(format!("{w} {k}: unknown domain {}", repr_str(n)?));
            }
        }
    }
    if !matches!(req(c, "expressible")?, J::Bool(_)) {
        return refuse(format!("{w}: expressible is not a boolean"));
    }
    index(
        req(c, "unclassified_allocation_count")?,
        W(w, " unclassified allocation count"),
    )?;
    index(
        req(c, "uncharged_allocation_count")?,
        W(w, " uncharged allocation count"),
    )?;
    string(req(c, "verdict")?, W(w, " verdict"))?;
    Ok(())
}

pub struct Read {
    pub checked: Checked,
    pub claims: Claims,
}

/// `read_full_engine_resource_report` over a parsed document.
pub fn read(report: &J) -> R<Read> {
    if !report.is_obj() {
        return refuse("full-engine resource report: expected an object");
    }
    let schema_j = report.get("schema");
    let schema = match schema_j.and_then(J::str) {
        Some(V1) => Sch::V1,
        Some(V2) => Sch::V2,
        Some(V3) => Sch::V3,
        _ => {
            let shown = schema_j.map_or_else(|| Ok("None".to_string()), repr)?;
            return refuse(format!("full-engine resource report: unsupported schema {shown}; this consumer reads only {V1}, {V2}, {V3}"));
        }
    };
    let mut missing: Vec<&str> = ENVELOPE
        .iter()
        .copied()
        .filter(|n| !report.has(n))
        .collect();
    missing.sort_unstable();
    if !missing.is_empty() {
        return refuse(format!(
            "full-engine resource report: missing envelope member {}",
            missing.join(", ")
        ));
    }
    let mut top: Vec<&str> = ENVELOPE.to_vec();
    top.push("schema");
    fields(report, "full-engine resource report", &top, &[])?;
    let g = |k: &str| req(report, k);
    let identity = fields(
        g("identity")?,
        "report identity",
        &["capture_sha256", "fixture_provenance", "run"],
        &[],
    )?;
    sha(
        req(identity, "capture_sha256")?,
        "report identity capture digest",
    )?;
    opt_string(
        req(identity, "fixture_provenance")?,
        "report fixture provenance",
    )?;
    let run = req(identity, "run")?;
    run_identity(run, "report identity run", schema)?;
    let exec = fields(
        g("execution")?,
        "report execution",
        &["graph_mode", "residency", "topology"],
        &[],
    )?;
    let topology = if schema == Sch::V3 { "tp2" } else { "tp1" };
    for (k, want) in [
        ("graph_mode", "eager"),
        ("residency", "resident"),
        ("topology", topology),
    ] {
        let got = string(req(exec, k)?, format!("report execution {k}"))?;
        if got != want {
            return refuse(format!(
                "report execution: unsupported {k} {}; the scalar device budget covers only {}",
                repr_str(got)?,
                repr_str(want)?
            ));
        }
    }
    let reference = fields(
        g("reference")?,
        "report reference",
        &["canonical_census", "runtime_binding", "selected_rows"],
        &["transient_charge_boundary"],
    )?;
    list(
        req(reference, "selected_rows")?,
        "report reference selected rows",
    )?;
    if let Some(b) = reference.get("transient_charge_boundary") {
        opt_string(b, "report reference transient charge boundary")?;
    }
    let workload = fields(
        g("workload")?,
        "report workload",
        &["calibration", "prompt_ids", "sampling"],
        &[],
    )?;
    list(req(workload, "prompt_ids")?, "report workload prompt ids")?;
    let obs = g("observations")?;
    let checked = observations(obs, "report observations", schema)?;
    if schema == Sch::V3 {
        rank_world(obs.get("rank_world"), run)?;
    }
    let claims = partition(g("partition")?, "report partition", schema)?;
    for n in DOMAINS {
        let rec = req(req(req(g("partition")?, "domains")?, n)?, "evidence")?;
        for item in rec.arr() {
            let key = item.str().unwrap_or("");
            if !obs.has(key) {
                return refuse(format!("report partition domain {n}: evidence {} names no observation this report carries", repr_str(key)?));
            }
        }
    }
    let derived = derived_block(g("derived")?, schema)?;
    reservation_witness(obs, derived)?;
    if schema.ext() {
        derived_admission(req(derived, "admission")?, "report derived admission")?;
        if !req(derived, "fixed_resources")?.is_obj() {
            return refuse("report derived fixed_resources: expected an object");
        }
        let t = req(derived, "timing_terms")?;
        if !t.is_null() && !t.is_obj() {
            return refuse("report derived timing_terms: expected an object or null");
        }
    }
    terms(req(derived, "terms")?, "report derived terms")?;
    scope(req(derived, "scope")?, "report derived scope", schema)?;
    opt_index(
        req(derived, "scalar_budget_bytes")?,
        "report derived scalar budget bytes",
    )?;
    opt_index(
        req(derived, "non_step_transient_peak_bytes")?,
        "report derived non-step transient peak bytes",
    )?;
    string(
        req(derived, "non_step_transient_peak_scope")?,
        "report derived non-step transient peak scope",
    )?;
    if schema == Sch::V3 {
        if !req(derived, "placement_obligation")?.is_null() {
            return refuse("v3 placement obligation must be null");
        }
        if !matches!(
            derived.get("certifies_placement"),
            None | Some(J::Bool(false))
        ) {
            return refuse("v3 certifies_placement must be false");
        }
        opt_index(
            req(derived, "off_step_torch_live_peak_bytes")?,
            "v3 whole off-step peak",
        )?;
        string(
            req(derived, "off_step_torch_live_peak_scope")?,
            "v3 whole off-step peak scope",
        )?;
        string(
            req(derived, "proposal_placement_rule")?,
            "v3 proposal placement rule",
        )?;
    } else {
        string(
            req(derived, "placement_obligation")?,
            "report derived placement obligation",
        )?;
    }
    Ok(Read { checked, claims })
}

fn derived_block(v: &J, schema: Sch) -> R<&J> {
    if !schema.ext() {
        return fields(v, "report derived", &DERIVED_V1, &[]);
    }
    let mut required: Vec<&str> = DERIVED_V1.to_vec();
    required.extend(["admission", "fixed_resources", "timing_terms"]);
    let mut allowed: Vec<&str> = vec!["admission", "fixed_resources", "timing_terms"];
    allowed.extend(RESERVATION);
    if schema == Sch::V3 {
        let v3 = [
            "off_step_torch_live_peak_bytes",
            "off_step_torch_live_peak_scope",
            "proposal_placement_rule",
        ];
        required.extend(v3);
        allowed.extend(v3);
        allowed.push("certifies_placement");
    }
    fields(v, "report derived", &required, &allowed)
}
