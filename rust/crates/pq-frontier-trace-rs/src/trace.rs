//! One rank's Tessera route trace: `parse_route_trace_document`, `trace_identity`, `served_histogram`
//! and (for an exact trace) `exact_served_modules` from `tessera_route_trace_gate`, on the success path.
//!
//! Every condition on which Python raises is a decline, so the Python reference reruns the trace and
//! raises with its own wording and exception type; this engine never words a refusal.
use crate::Refusal;
use crate::json::{Value, parse};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write;
use std::hash::{BuildHasherDefault, Hasher};

const SCHEMA: &str = "tessera.route_trace/1";
const RANK_SOURCE: &str = "torch.distributed";
const HEADER_FIELDS: [&str; 6] = [
    "rank",
    "world_size",
    "rank_source",
    "rank_conflict",
    "platform",
    "identity_version",
];
const ENTRY_STRINGS: [&str; 6] = ["policy", "shape", "symbol", "decoder", "contract", "kind"];
const IDENTITY_FIELDS: [&str; 3] = [
    "module_names",
    "unnamed_modules",
    "dispatches_without_prefix",
];
const DECLINE: Refusal = Refusal::Decline("not a trace this engine reproduces; Python answers");

/// FxHash: module names are trusted local data, and the maps hold millions of them.
#[derive(Default)]
struct Fx(u64);

impl Hasher for Fx {
    fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(8) {
            let mut word = [0u8; 8];
            word.iter_mut().zip(chunk).for_each(|(w, b)| *w = *b);
            self.0 = (self.0.rotate_left(5) ^ u64::from_le_bytes(word))
                .wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }
    fn finish(&self) -> u64 {
        self.0
    }
}

type FxMap<K, V> = HashMap<K, V, BuildHasherDefault<Fx>>;

struct Entry<'a> {
    residency: &'a str,
    m: u64,
    symbol: &'a str,
    decoder: &'a str,
    key: String,
    modules: i64,
    names: Option<Vec<&'a str>>,
    unnamed: i64,
    prefixless: i64,
}

fn non_negative_int(value: &Value<'_>) -> Option<i64> {
    match value {
        Value::Int(n) if *n >= 0 => Some(*n),
        _ => None,
    }
}

fn positive_int(value: Option<&Value<'_>>) -> Option<i64> {
    non_negative_int(value?).filter(|n| *n > 0)
}

fn text<'a>(entry: &'a Value<'_>, field: &str) -> Option<&'a str> {
    match entry.get(field)? {
        Value::Str(s) if !s.is_empty() => Some(s.as_ref()),
        _ => None,
    }
}

/// `M<tokens>:N<rows>:K<cols>` without the trailing-newline leniency of Python's `$`: the token count.
/// Each of the three numbers must be one Python converts under the caller's digit limit.
fn shape_tokens(shape: &str, max_digits: usize) -> Option<u64> {
    let rest = shape.strip_prefix('M')?;
    let (m, rest) = rest.split_once(":N")?;
    let (n, k) = rest.split_once(":K")?;
    // Python's `int(text)` refuses more than `sys.get_int_max_str_digits()` digits (0 disables the limit).
    let digits = |s: &str| {
        !s.is_empty()
            && s.bytes().all(|b| b.is_ascii_digit())
            && (max_digits == 0 || s.len() <= max_digits)
    };
    (digits(m) && digits(n) && digits(k)).then_some(())?;
    m.parse().ok()
}

fn identity_fields<'a>(entry: &'a Value<'_>) -> Option<(Option<Vec<&'a str>>, i64, i64)> {
    let present = IDENTITY_FIELDS
        .iter()
        .filter(|f| entry.get(f).is_some())
        .count();
    if present == 0 {
        return Some((None, 0, 0));
    }
    if present != IDENTITY_FIELDS.len() {
        return None;
    }
    let Value::Arr(items) = entry.get("module_names")? else {
        return None;
    };
    let mut names = Vec::with_capacity(items.len());
    for item in items {
        match item {
            Value::Str(s) if !s.is_empty() => names.push(s.as_ref()),
            _ => return None,
        }
    }
    names.sort_unstable();
    if names.windows(2).any(|pair| pair.first() == pair.get(1)) {
        return None;
    }
    let unnamed = non_negative_int(entry.get("unnamed_modules")?)?;
    let prefixless = non_negative_int(entry.get("dispatches_without_prefix")?)?;
    let modules = positive_int(entry.get("modules"))?;
    (i64::try_from(names.len()).ok()?.checked_add(unnamed)? == modules).then_some((
        Some(names),
        unnamed,
        prefixless,
    ))
}

fn parse_entries<'a>(document: &'a Value<'_>, max_digits: usize) -> Option<Vec<Entry<'a>>> {
    let Value::Arr(items) = document.get("entries")? else {
        return None;
    };
    let mut seen = BTreeSet::new();
    let mut entries = Vec::with_capacity(items.len());
    for item in items {
        let Value::Obj(_) = item else { return None };
        let fields: Vec<&str> = ENTRY_STRINGS
            .iter()
            .map(|f| text(item, f))
            .collect::<Option<_>>()?;
        let [policy, shape, symbol, decoder, contract, kind] = fields[..] else {
            return None;
        };
        positive_int(item.get("launches"))?;
        let modules = positive_int(item.get("modules"))?;
        let (family, residency) = policy.split_once(':')?;
        if family.is_empty() || residency.is_empty() || !matches!(kind, "dense" | "moe") {
            return None;
        }
        let m = shape_tokens(shape, max_digits)?;
        if !seen.insert(fields) {
            return None;
        }
        let (names, unnamed, prefixless) = identity_fields(item)?;
        entries.push(Entry {
            residency,
            m,
            symbol,
            decoder,
            key: format!("{family}/{kind}/{contract}"),
            modules,
            names,
            unnamed,
            prefixless,
        });
    }
    (!entries.is_empty()).then_some(entries)
}

/// The header checks of `parse_trace_header` and `trace_identity`; `true` when the trace is exact.
fn grade(document: &Value<'_>, entries: &[Entry<'_>]) -> Option<bool> {
    let (rank, world) = (document.get("rank"), document.get("world_size"));
    let rank = rank
        .map(non_negative_int)
        .map(|r| r.ok_or(()))
        .transpose()
        .ok()?;
    let world = world
        .map(non_negative_int)
        .map(|w| w.ok_or(()))
        .transpose()
        .ok()?;
    if let (Some(rank), Some(world)) = (rank, world)
        && (world < 1 || rank >= world)
    {
        return None;
    }
    let platform = document.get("platform");
    if platform.is_some_and(|p| !matches!(p, Value::Str(_))) {
        return None;
    }
    let version = match document.get("identity_version") {
        None => None,
        Some(Value::Int(v)) => Some(*v),
        Some(_) => return None,
    };
    let named = entries.iter().filter(|e| e.names.is_some()).count();
    match version {
        None if named == 0 => return Some(false),
        Some(1) if named == entries.len() => {}
        _ => return None,
    }
    rank?;
    world?;
    let source_ok = matches!(document.get("rank_source"), Some(Value::Str(s)) if s == RANK_SOURCE);
    let conflict_clear = document
        .member("rank_conflict")
        .is_some_and(|m| matches!(m.value, Value::Null));
    let platform_known = matches!(platform, Some(Value::Str(s)) if !s.is_empty());
    let unnamed = entries
        .iter()
        .try_fold(0i64, |sum, e| sum.checked_add(e.unnamed))?;
    let prefixless = entries
        .iter()
        .try_fold(0i64, |sum, e| sum.checked_add(e.prefixless))?;
    (source_ok && conflict_clear && platform_known && unnamed == 0 && prefixless == 0)
        .then_some(true)
}

fn served_histogram<'a>(entries: &'a [Entry]) -> Option<(BTreeMap<&'a str, i64>, Vec<u64>)> {
    let mut by_m: BTreeMap<u64, BTreeMap<&str, i64>> = BTreeMap::new();
    for entry in entries {
        let slot = by_m
            .entry(entry.m)
            .or_default()
            .entry(&entry.key)
            .or_insert(0);
        *slot = slot.checked_add(entry.modules)?;
    }
    let reference = by_m.values().next()?;
    by_m.values()
        .all(|other| other == reference)
        .then(|| (reference.clone(), by_m.keys().copied().collect()))
}

fn exact_served_modules<'a>(entries: &'a [Entry]) -> Option<Vec<(&'a str, &'a str)>> {
    let mut by_m: BTreeMap<u64, FxMap<&str, &str>> = BTreeMap::new();
    for entry in entries {
        let named = by_m.entry(entry.m).or_default();
        for name in entry.names.as_ref()? {
            if named.insert(name, &entry.key).is_some() {
                return None;
            }
        }
    }
    let reference = by_m.values().next()?;
    by_m.values()
        .all(|other| other == reference)
        .then_some(())?;
    let mut sorted: Vec<_> = reference.iter().map(|(name, key)| (*name, *key)).collect();
    sorted.sort_unstable();
    Some(sorted)
}

fn distinct<'a>(entries: &'a [Entry<'a>], field: fn(&Entry<'a>) -> &'a str) -> BTreeSet<&'a str> {
    entries.iter().map(field).collect()
}

fn quoted(out: &mut String, text: &str) {
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn string_list<'a>(out: &mut String, items: impl IntoIterator<Item = &'a str>) {
    out.push('[');
    for (i, item) in items.into_iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        quoted(out, item);
    }
    out.push(']');
}

fn render<'a>(
    source: &str,
    document: &Value<'_>,
    exact: bool,
    entries: &'a [Entry<'a>],
) -> Option<String> {
    let (histogram, token_counts) = served_histogram(entries)?;
    let mut out = String::from("{\"schema\":\"prismaquant.frontier_trace_rs.trace.v1\",");
    let _ = write!(
        out,
        "\"grade\":\"{}\",\"header\":{{",
        if exact { "exact" } else { "histogram" }
    );
    for field in HEADER_FIELDS {
        quoted(&mut out, field);
        out.push(':');
        match document.member(field) {
            Some(member) => out.push_str(source.get(member.span.0..member.span.1)?),
            None => out.push_str("null"),
        }
        out.push(',');
    }
    out.push_str("\"present\":");
    string_list(
        &mut out,
        HEADER_FIELDS
            .iter()
            .filter(|f| document.member(f).is_some())
            .copied()
            .collect::<BTreeSet<_>>(),
    );
    out.push_str("},\"histogram\":{");
    for (i, (key, count)) in histogram.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        quoted(&mut out, key);
        let _ = write!(out, ":{count}");
    }
    out.push_str("},\"token_counts\":[");
    out.push_str(
        &token_counts
            .iter()
            .map(u64::to_string)
            .collect::<Vec<_>>()
            .join(","),
    );
    out.push_str("],\"symbols\":");
    string_list(&mut out, distinct(entries, |e| e.symbol));
    out.push_str(",\"decoders\":");
    string_list(&mut out, distinct(entries, |e| e.decoder));
    out.push_str(",\"residencies\":");
    string_list(&mut out, distinct(entries, |e| e.residency));
    out.push_str(",\"modules\":");
    if exact {
        out.push('{');
        for (i, (name, key)) in exact_served_modules(entries)?.into_iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            quoted(&mut out, name);
            out.push(':');
            quoted(&mut out, key);
        }
        out.push('}');
    } else {
        out.push_str("null");
    }
    out.push('}');
    Some(out)
}

fn analyse(input: &[u8], max_digits: usize) -> Option<String> {
    let source = std::str::from_utf8(input).ok()?;
    let document = parse(source)?;
    if !matches!(document.get("schema"), Some(Value::Str(s)) if s == SCHEMA) {
        return None;
    }
    let entries = parse_entries(&document, max_digits)?;
    let exact = grade(&document, &entries)?;
    render(source, &document, exact, &entries)
}

pub fn run(input: &[u8], max_digits: usize) -> Result<Vec<u8>, Refusal> {
    analyse(input, max_digits)
        .map(String::into_bytes)
        .ok_or(DECLINE)
}
