use crate::integer::{Values, Z, ZERO, minus, plus, zeros};
use crate::skyline::Code;
use anyhow::{Result, ensure};
use num::{BigUint, One, ToPrimitive, Zero};
use serde::{Deserialize, Deserializer, Serialize, de};
use smallvec::SmallVec;
use std::collections::{BTreeMap, BTreeSet, HashMap};

pub type Mask = BigUint;

#[derive(Deserialize)]
#[serde(remote = "Self", deny_unknown_fields)]
struct AssignmentTable {
    members: Vec<Vec<String>>,
    formats: Vec<String>,
}

#[derive(Deserialize, Eq, PartialEq, Ord, PartialOrd)]
#[serde(untagged)]
enum Assignment {
    Indexed(Vec<u32>),
    Expanded(Vec<(String, String)>),
}

impl Assignment {
    // Indices have lexical order because the format table must be strictly sorted.
    fn cmp_span(&self, other: &Self, span: std::ops::Range<usize>) -> std::cmp::Ordering {
        match (self, other) {
            (Self::Indexed(a), Self::Indexed(b)) => a[span.clone()].cmp(&b[span]),
            (Self::Expanded(a), Self::Expanded(b)) => a[span.clone()].cmp(&b[span]),
            _ => unreachable!("validated assignments use one schema"),
        }
    }
}

// Serde's derived struct visitor also accepts sequences. The wire names every field.
macro_rules! named_objects {
    ($($name:ty),+) => {$(
        impl<'de> Deserialize<'de> for $name {
            fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                struct Object;
                impl<'de> de::Visitor<'de> for Object {
                    type Value = $name;
                    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                        f.write_str("a JSON object with named fields")
                    }
                    fn visit_map<A: de::MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
                        <$name>::deserialize(de::value::MapAccessDeserializer::new(map))
                    }
                }
                d.deserialize_map(Object)
            }
        }
    )+};
}
named_objects!(
    Request,
    Case,
    Limits,
    Caps,
    Placement,
    Raw,
    Edge,
    AssignmentTable
);
pub fn bits(mask: &Mask) -> impl Iterator<Item = usize> + '_ {
    mask.iter_u64_digits()
        .enumerate()
        .flat_map(|(i, mut word)| {
            std::iter::from_fn(move || {
                if word == 0 {
                    return None;
                }
                let bit = word.trailing_zeros() as usize;
                word &= word - 1;
                Some(i * 64 + bit)
            })
        })
}
pub fn mask(ids: &[usize]) -> Mask {
    let mut m = Mask::zero();
    for &i in ids {
        m.set_bit(i as u64, true);
    }
    m
}

#[derive(Deserialize, PartialEq, Eq)]
#[serde(variant_identifier, rename_all = "lowercase")]
pub enum Goal {
    Optimum,
    Frontier,
}
#[derive(Deserialize)]
#[serde(remote = "Self", deny_unknown_fields)]
pub struct Limits {
    #[serde(deserialize_with = "crate::integer::positive_size")]
    pub max_states: usize,
    pub max_transitions: Z,
    #[serde(deserialize_with = "crate::integer::positive_size")]
    pub max_dominance_checks: usize,
    pub use_lagrangian: bool,
}
#[derive(Debug)]
pub enum Refusal {
    Limit(String),
    Coverage(String),
}
impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Limit(s) | Self::Coverage(s) => f.write_str(s),
        }
    }
}
impl std::error::Error for Refusal {}
#[derive(Default, Serialize)]
pub struct Counters {
    pub transitions: usize,
    pub coverage_transitions: usize,
    pub peak_states: usize,
    pub dominance_checks: usize,
    pub pruned_by_bound: usize,
    pub tuple_extensions: Z,
}
pub struct Budget<'a> {
    pub limits: &'a Limits,
    pub stats: Counters,
    remaining: usize,
}
impl<'a> Budget<'a> {
    pub fn new(limits: &'a Limits, spent: Z) -> Self {
        let remaining = (&limits.max_transitions - &spent)
            .max(ZERO)
            .big()
            .to_usize()
            .unwrap_or(usize::MAX);
        Self {
            limits,
            remaining,
            stats: Counters {
                tuple_extensions: spent,
                ..Default::default()
            },
        }
    }
    pub fn extend(&mut self, i: usize, coverage: bool) -> Result<()> {
        let s = &mut self.stats;
        ensure!(
            s.transitions + s.coverage_transitions < self.remaining,
            Refusal::Limit(format!("max_transitions at block {i}"))
        );
        if coverage {
            s.coverage_transitions += 1
        } else {
            s.transitions += 1
        }
        Ok(())
    }
    pub fn compare(&mut self, i: usize) -> Result<()> {
        ensure!(
            self.stats.dominance_checks < self.limits.max_dominance_checks,
            Refusal::Limit(format!("max_dominance_checks at block {i}"))
        );
        self.stats.dominance_checks += 1;
        Ok(())
    }
    pub fn retain(&mut self, n: usize, i: usize) -> Result<()> {
        self.stats.peak_states = self.stats.peak_states.max(n);
        ensure!(
            n <= self.limits.max_states,
            Refusal::Limit(format!("max_states at block {i}"))
        );
        Ok(())
    }
}

#[derive(Deserialize)]
#[serde(remote = "Self", deny_unknown_fields)]
pub struct Raw {
    assignment: Assignment,
    amounts: Values,
    phases: Values,
    peaks: Values,
    needs: Vec<usize>,
    entry: Vec<usize>,
    exit: Vec<usize>,
}
#[derive(Deserialize, Copy, Clone)]
#[serde(rename_all = "lowercase")]
enum End {
    Block(usize),
    Stock(usize),
}
#[derive(Deserialize)]
#[serde(remote = "Self", deny_unknown_fields)]
struct Edge {
    phase: usize,
    left: End,
    right: End,
    ticks: Vec<(usize, usize, Z)>,
    multiplicity: Z,
}
impl Edge {
    fn depth(&self, n: usize) -> usize {
        match (self.left, self.right) {
            (_, End::Block(i)) => i,
            (End::Block(i), _) if i + 1 < n => i,
            _ => n,
        }
    }
}
#[derive(Deserialize)]
#[serde(remote = "Self", deny_unknown_fields)]
pub struct Caps {
    pub wire: Z,
    pub latency: Z,
    #[serde(deserialize_with = "Option::deserialize")]
    pub resident: Option<Values>,
    #[serde(deserialize_with = "Option::deserialize")]
    pub placement: Option<Values>,
}
#[derive(Deserialize)]
#[serde(remote = "Self", deny_unknown_fields)]
pub struct Placement {
    pub fixed: Values,
    pub charge_activation: bool,
    #[serde(deserialize_with = "Option::deserialize")]
    pub non_step_peak: Option<Values>,
}
impl Placement {
    pub fn at(&self, r: usize, resident: &Z, peaks: &[Z]) -> Z {
        let mut step = resident + &self.fixed[r];
        if !peaks.is_empty() {
            step = &step + &peaks[r];
            if self.charge_activation {
                step = &step + &peaks[self.fixed.len() + r];
            }
        }
        if let Some(other) = &self.non_step_peak {
            step = step.max(other[r].clone());
        }
        step
    }
}

pub const BATCH: &str = "prismaquant.pact_solve.batch_request.v1";

/// What one search asks of the shared plan.
#[derive(Deserialize)]
#[serde(remote = "Self", deny_unknown_fields)]
pub struct Case {
    pub goal: Goal,
    pub limits: Limits,
    pub caps: Caps,
    #[serde(deserialize_with = "Option::deserialize")]
    pub baseline: Option<Vec<usize>>,
}

/// The plan. A request.v1 or v2 carries one case inline; a batch request lists its cases.
#[derive(Deserialize)]
#[serde(remote = "Self", deny_unknown_fields)]
pub struct Request {
    pub schema: String,
    #[serde(default, deserialize_with = "present")]
    assignment_table: Option<AssignmentTable>,
    pub placement: Placement,
    pub blocks: Vec<Vec<Raw>>,
    edges: Vec<Edge>,
    pub families: Vec<String>,
    prices: Vec<Values>,
    fixed_ids: Vec<usize>,
    fixed: Values,
    weights: Vec<(Z, Z)>,
    checkpoints: Vec<(Vec<usize>, Values)>,
    pub tuple_extensions: Z,
    #[serde(default, deserialize_with = "present")]
    goal: Option<Goal>,
    #[serde(default, deserialize_with = "present")]
    limits: Option<Limits>,
    #[serde(default, deserialize_with = "present")]
    caps: Option<Caps>,
    #[serde(default, deserialize_with = "present")]
    baseline: Option<Option<Vec<usize>>>,
    #[serde(default, deserialize_with = "positive")]
    pub threads: Option<usize>,
    #[serde(default, deserialize_with = "present")]
    cases: Option<Vec<Case>>,
}

// Distinguish an absent optional field from a present one, which must be valid.
fn present<'de, D: Deserializer<'de>, T: Deserialize<'de>>(d: D) -> Result<Option<T>, D::Error> {
    T::deserialize(d).map(Some)
}
fn positive<'de, D: Deserializer<'de>>(d: D) -> Result<Option<usize>, D::Error> {
    crate::integer::positive_size(d).map(Some)
}

impl Request {
    fn members(&self, block: usize) -> Vec<&String> {
        match &self.assignment_table {
            Some(table) => table.members[block].iter().collect(),
            None => match &self.blocks[block][0].assignment {
                Assignment::Expanded(pairs) => pairs.iter().map(|(k, _)| k).collect(),
                Assignment::Indexed(_) => vec![],
            },
        }
    }

    /// Take the inline case of a request.v1 or v2, or the listed cases of a batch.
    pub fn cases(&mut self) -> Result<Vec<Case>> {
        let inline = (
            self.goal.take(),
            self.limits.take(),
            self.caps.take(),
            self.baseline.take(),
        );
        let batch = self.schema == BATCH;
        Ok(match (inline, self.cases.take()) {
            ((Some(goal), Some(limits), Some(caps), Some(baseline)), None)
                if !batch && self.threads.is_none() =>
            {
                vec![Case {
                    goal,
                    limits,
                    caps,
                    baseline,
                }]
            }
            ((None, None, None, None), Some(cases)) if batch && !cases.is_empty() => cases,
            _ => anyhow::bail!("request fields differ from its schema"),
        })
    }

    pub fn validate(&self) -> Result<()> {
        match (&*self.schema, &self.assignment_table) {
            ("prismaquant.pact_solve.request.v1", None) | (BATCH, None) => (),
            ("prismaquant.pact_solve.request.v2" | BATCH, Some(table)) => ensure!(
                table.members.len() == self.blocks.len()
                    && table.formats.iter().all(|s| !s.is_empty())
                    && table.formats.windows(2).all(|w| w[0] < w[1]),
                "invalid assignment table"
            ),
            _ => anyhow::bail!("unknown request schema or mismatched assignment table"),
        }
        let r = self.placement.fixed.len();
        let p = self.weights.len();
        ensure!(
            r > 0 && p > 0 && self.fixed.len() == r + 1 && self.families.len() <= self.prices.len(),
            "invalid plan dimensions"
        );
        ensure!(self.tuple_extensions >= ZERO, "invalid limits");
        ensure!(
            self.weights.iter().all(|(n, d)| n > &ZERO && d > &ZERO),
            "invalid phase weights"
        );
        ensure!(
            self.families.iter().all(|s| !s.is_empty())
                && self.families.windows(2).all(|w| w[0] < w[1]),
            "invalid family names"
        );
        let valid_ticks = |ts: &[Z]| {
            ts.len() == p
                && ts
                    .iter()
                    .zip(&self.weights)
                    .all(|(t, (_, d))| t.multiple_of(d))
        };
        let valid_ids = |ids: &[usize], end: usize| {
            ids.iter().all(|&x| x < end) && ids.windows(2).all(|w| w[0] < w[1])
        };
        ensure!(
            self.prices
                .iter()
                .all(|x| x.len() == r + 1 && x.iter().all(|v| v >= &ZERO))
                && valid_ids(&self.fixed_ids, self.prices.len()),
            "invalid first-use charges"
        );
        self.ranks(&self.placement.non_step_peak)?;
        ensure!(
            self.fixed
                .iter()
                .chain(&self.placement.fixed)
                .all(|v| v >= &ZERO),
            "invalid fixed price or wire cap"
        );
        ensure!(
            self.checkpoints
                .iter()
                .all(|(k, t)| valid_ids(k, self.families.len()) && valid_ticks(t)),
            "invalid checkpoint"
        );
        let mut members = BTreeSet::new();
        for (i, menu) in self.blocks.iter().enumerate() {
            ensure!(!menu.is_empty(), "empty menu");
            let names = self.members(i);
            ensure!(
                !names.is_empty()
                    && names.windows(2).all(|w| w[0] < w[1])
                    && names.iter().all(|k| !k.is_empty() && members.insert(*k)),
                "invalid block ownership"
            );
            let mut assigned = BTreeSet::new();
            for o in menu {
                let valid = match (&self.assignment_table, &o.assignment) {
                    (Some(table), Assignment::Indexed(ids)) => {
                        ids.len() == names.len()
                            && ids.iter().all(|&id| (id as usize) < table.formats.len())
                    }
                    (None, Assignment::Expanded(pairs)) => {
                        pairs.iter().map(|(k, _)| k).eq(names.iter().copied())
                            && pairs.iter().all(|(_, format)| !format.is_empty())
                    }
                    _ => false,
                };
                ensure!(
                    valid && assigned.insert(&o.assignment),
                    "invalid assignment"
                );
                ensure!(
                    o.amounts.len() == 2 + r
                        && valid_ticks(&o.phases)
                        && o.peaks.len() == 2 * r
                        && o.peaks.iter().all(|v| v >= &ZERO),
                    "invalid option prices"
                );
                ensure!(
                    valid_ids(&o.needs, self.prices.len())
                        && o.entry.len() == p
                        && o.exit.len() == p,
                    "invalid option binding"
                );
            }
        }
        for e in &self.edges {
            for end in [e.left, e.right] {
                if let End::Block(i) = end {
                    ensure!(i < self.blocks.len(), "invalid edge block");
                }
            }
            ensure!(e.phase < p && e.multiplicity > ZERO, "invalid edge");
            if let (End::Block(l), End::Block(r)) = (e.left, e.right) {
                ensure!(l + 1 == r, "non-adjacent edge");
            }
        }
        Ok(())
    }
    fn ranks(&self, cap: &Option<Values>) -> Result<()> {
        ensure!(
            cap.iter()
                .all(|c| c.len() == self.placement.fixed.len() && c.iter().all(|v| v >= &ZERO)),
            "invalid rank boundary"
        );
        Ok(())
    }
    fn weighted(&self, v: &[Z]) -> Z {
        v.iter()
            .zip(&self.weights)
            .fold(ZERO, |sum, (t, (n, d))| &sum + &(&(t / d) * n))
    }
    fn charge(&self, ids: &Mask) -> Values {
        let mut v = zeros(self.fixed.len());
        for id in bits(ids) {
            v = plus(&v, &self.prices[id]);
        }
        v
    }
}

impl Case {
    pub fn validate(&self, req: &Request) -> Result<()> {
        ensure!(self.limits.max_transitions > ZERO, "invalid limits");
        req.ranks(&self.caps.resident)?;
        req.ranks(&self.caps.placement)?;
        ensure!(self.caps.wire >= ZERO, "invalid fixed price or wire cap");
        if let Some(b) = &self.baseline {
            ensure!(
                b.len() == req.blocks.len() && b.iter().zip(&req.blocks).all(|(k, m)| *k < m.len()),
                "invalid baseline"
            );
        }
        Ok(())
    }
}

pub type Digits = SmallVec<[(usize, usize); 1]>;
pub struct OptionRow {
    pub sums: Values,
    pub peaks: Values,
    // Every first-use identity of the option, and the ones other blocks also use.
    ids: Mask,
    pub needs: Mask,
    pub exit: usize,
    pub code: Digits,
}
pub struct Fold<'a> {
    pub req: &'a Request,
    pub case: &'a Case,
    pub menus: Vec<Vec<OptionRow>>,
    pub offset: Values,
    pub seed: Values,
    pub fixed: Mask,
    families: Mask,
    checkpoints: BTreeMap<Mask, Values>,
    phase_floor: Values,
    // [depth][live incoming exit signature][option]. The final depth has one column.
    pub edge_work: Vec<Vec<Vec<Z>>>,
    pub edge_ceiling: Vec<Z>,
    pub checkpoint_ceiling: Z,
    runs: usize,
    incident: Vec<Vec<usize>>,
    // Per edge: (left, right) lane to signed ticks times multiplicity.
    edge_prices: Vec<HashMap<(usize, usize), Z>>,
}
fn extrema<'a>(rows: impl Iterator<Item = &'a Values>, mut f: impl FnMut(&Z, &Z) -> Z) -> Values {
    rows.fold(None, |row: Option<Values>, v| {
        Some(match row {
            None => v.clone(),
            Some(a) => a.iter().zip(v).map(|(x, y)| f(x, y)).collect(),
        })
    })
    .unwrap_or_default()
}
pub fn minima<'a>(v: impl Iterator<Item = &'a Values>) -> Values {
    extrema(v, |a, b| a.min(b).clone())
}
pub fn maxima<'a>(v: impl Iterator<Item = &'a Values>) -> Values {
    extrema(v, |a, b| a.max(b).clone())
}

fn reachable(req: &Request, budget: &mut Budget) -> Result<BTreeSet<Mask>> {
    let families = (Mask::one() << req.families.len()) - 1u32;
    let menus: Vec<BTreeSet<Mask>> = req
        .blocks
        .iter()
        .map(|m| m.iter().map(|o| mask(&o.needs) & &families).collect())
        .collect();
    let mut mandatory = mask(&req.fixed_ids) & families;
    for m in &menus {
        mandatory |= m.iter().cloned().reduce(|a, b| a & b).unwrap();
    }
    let mut sets = BTreeSet::from([mandatory.clone()]);
    for (i, m) in menus.iter().enumerate() {
        let choices: BTreeSet<_> = m.iter().map(|s| s - (s & &mandatory)).collect();
        if choices.len() == 1 && choices.first().unwrap().is_zero() {
            continue;
        }
        let lexical = |s: &BTreeSet<Mask>| {
            let mut v: Vec<_> = s.iter().cloned().collect();
            v.sort_by(|a, b| bits(a).cmp(bits(b)));
            v
        };
        let choices = lexical(&choices);
        let mut after = BTreeSet::new();
        for s in lexical(&sets) {
            for c in &choices {
                budget.extend(i, true)?;
                after.insert(&s | c);
                budget.retain(after.len(), i)?;
            }
        }
        sets = after;
    }
    Ok(sets)
}

const MAX_FOLD_CELLS: usize = 1 << 20;

fn reserve_fold_table(
    exits: usize,
    width: usize,
    phases: usize,
    remaining: &mut usize,
    depth: usize,
) -> Result<()> {
    let cells = exits
        .checked_mul(width)
        .and_then(|pairs| pairs.checked_mul(phases));
    let Some(n) = cells.filter(|&n| n <= *remaining) else {
        return Err(Refusal::Limit(format!(
            "folding tables exceed {MAX_FOLD_CELLS} cells at block {depth}"
        ))
        .into());
    };
    *remaining -= n;
    Ok(())
}

impl<'a> Fold<'a> {
    pub fn new(req: &'a Request, case: &'a Case, budget: &mut Budget) -> Result<Self> {
        let n = req.blocks.len();
        let p = req.weights.len();
        let ranks = req.placement.fixed.len();
        let mut cp = BTreeMap::new();
        for (ids, t) in &req.checkpoints {
            ensure!(
                cp.insert(mask(ids), t.clone()).is_none(),
                "duplicate checkpoint"
            );
        }
        let used = reachable(req, budget)?;
        if let Some(m) = used
            .iter()
            .filter(|s| !cp.contains_key(s))
            .min_by(|a, b| bits(a).cmp(bits(b)))
        {
            let names: Vec<_> = bits(m)
                .map(|i| format!("('family', None, '{}')", req.families[i]))
                .collect();
            return Err(Refusal::Coverage(format!(
                "missing checkpoint price for [{}]",
                names.join(", ")
            ))
            .into());
        }
        cp.retain(|k, _| used.contains(k));
        let phase_floor = minima(cp.values());
        let checkpoint_ceiling = cp
            .values()
            .map(|v| req.weighted(&minus(v, &phase_floor)))
            .max()
            .unwrap();
        let mut offset = zeros(3 + ranks);
        offset[2] = req.weighted(&phase_floor);
        let fixed = mask(&req.fixed_ids);

        let mut seen = Mask::zero();
        let mut shared = fixed.clone();
        for menu in &req.blocks {
            let mut block_ids = Mask::zero();
            for o in menu {
                block_ids |= mask(&o.needs);
            }
            shared |= &seen & &block_ids;
            seen |= block_ids;
        }
        let families = (Mask::one() << req.families.len()) - 1u32;
        shared |= &families;
        let local = &seen - (&seen & &shared);

        let mut units: Vec<(&str, usize, usize)> = Vec::new();
        for block_idx in 0..req.blocks.len() {
            for (pos, name) in req.members(block_idx).into_iter().enumerate() {
                units.push((name.as_str(), block_idx, pos));
            }
        }
        units.sort_unstable_by(|a, b| a.0.cmp(b.0));
        let mut codes: Vec<Vec<Digits>> = req
            .blocks
            .iter()
            .map(|m| vec![Digits::new(); m.len()])
            .collect();
        let mut runs = 0;
        for run in units.chunk_by(|a, b| a.1 == b.1) {
            let (_, block, start) = run[0];
            let menu = &req.blocks[block];
            let cmp = |&a: &usize, &b: &usize| {
                menu[a]
                    .assignment
                    .cmp_span(&menu[b].assignment, start..start + run.len())
            };
            let mut order: Vec<_> = (0..menu.len()).collect();
            order.sort_unstable_by(cmp);
            if cmp(&order[0], order.last().unwrap()).is_eq() {
                continue;
            }
            for (rank, equal) in order.chunk_by(|a, b| cmp(a, b).is_eq()).enumerate() {
                for &k in equal {
                    codes[block][k].push((runs, rank));
                }
            }
            runs += 1;
        }
        let mut menus = Vec::new();
        for (menu, block_codes) in req.blocks.iter().zip(codes) {
            let mut m = Vec::new();
            for (o, code) in menu.iter().zip(block_codes) {
                let ids = mask(&o.needs);
                let extra = req.charge(&(&ids & &local));
                let mut sums = o.amounts.clone();
                for (v, e) in sums[1..].iter_mut().zip(extra) {
                    *v = &*v + &e;
                }
                sums.insert(2, req.weighted(&o.phases));
                m.push(OptionRow {
                    sums,
                    peaks: o.peaks.clone(),
                    needs: &ids & &shared,
                    ids,
                    exit: 0,
                    code,
                });
            }
            let mut floor = minima(m.iter().map(|o| &o.sums));
            floor[2] = req.weighted(&minima(menu.iter().map(|o| &o.phases)));
            offset = plus(&offset, &floor);
            for o in &mut m {
                o.sums = minus(&o.sums, &floor);
            }
            menus.push(m);
        }
        let mut fold_room = MAX_FOLD_CELLS;
        let mut edge_work = Vec::new();
        let mut edge_ceiling = Vec::new();
        let mut by_depth = vec![Vec::new(); n + 1];
        let mut incident = vec![Vec::new(); n];
        for (j, e) in req.edges.iter().enumerate() {
            by_depth[e.depth(n)].push(e);
            for end in [e.left, e.right] {
                if let End::Block(i) = end {
                    incident[i].push(j);
                }
            }
        }
        for (i, due) in by_depth.into_iter().enumerate() {
            let mut phases: Vec<_> = due
                .iter()
                .filter_map(|e| match e.left {
                    End::Block(l) if l < i => Some(e.phase),
                    _ => None,
                })
                .collect();
            phases.sort_unstable();
            phases.dedup();
            let mut representatives = vec![0];
            if i > 0 {
                let mut keys = BTreeMap::new();
                representatives.clear();
                for (k, o) in req.blocks[i - 1].iter().enumerate() {
                    let sig: Vec<_> = phases.iter().map(|&p| o.exit[p]).collect();
                    menus[i - 1][k].exit = *keys.entry(sig).or_insert_with(|| {
                        representatives.push(k);
                        representatives.len() - 1
                    });
                }
            }
            let width = req.blocks.get(i).map_or(1, Vec::len);
            reserve_fold_table(
                representatives.len(),
                width,
                if due.is_empty() { 1 } else { p },
                &mut fold_room,
                i,
            )?;
            if due.is_empty() {
                edge_work.push(vec![vec![ZERO; width]]);
                edge_ceiling.push(ZERO);
                continue;
            }
            let mut table = vec![vec![zeros(p); width]; representatives.len()];
            for e in due {
                let mut charges = BTreeMap::new();
                for (l, r, t) in &e.ticks {
                    let value = t * &e.multiplicity;
                    ensure!(
                        value.multiple_of(&req.weights[e.phase].1),
                        "nonintegral edge ticks"
                    );
                    ensure!(
                        charges.insert((*l, *r), value).is_none(),
                        "duplicate edge price"
                    );
                }
                let mut low = None;
                for (&prev, row) in representatives.iter().zip(&mut table) {
                    for (k, v) in row.iter_mut().enumerate() {
                        let left = match e.left {
                            End::Stock(s) => s,
                            End::Block(l) => {
                                req.blocks[l][if l == i { k } else { prev }].exit[e.phase]
                            }
                        };
                        let right = match e.right {
                            End::Stock(s) => s,
                            End::Block(r) => req.blocks[r][k].entry[e.phase],
                        };
                        let cost = charges
                            .get(&(left, right))
                            .ok_or_else(|| Refusal::Coverage("missing directed price".into()))?;
                        v[e.phase] = &v[e.phase] + cost;
                        low = Some(low.map_or(cost, |x: &Z| x.min(cost)));
                    }
                }
                let low = low.unwrap();
                let mut floors = zeros(p);
                floors[e.phase] = low.clone();
                offset[2] = &offset[2] + &req.weighted(&floors);
                for v in table.iter_mut().flatten() {
                    v[e.phase] = &v[e.phase] - low;
                }
            }
            let work: Vec<Vec<_>> = table
                .iter()
                .map(|row| row.iter().map(|v| req.weighted(v)).collect())
                .collect();
            edge_ceiling.push(work.iter().flatten().max().unwrap().clone());
            edge_work.push(work);
        }
        let edge_prices = req
            .edges
            .iter()
            .map(|e| {
                e.ticks
                    .iter()
                    .map(|(l, r, t)| ((*l, *r), t * &e.multiplicity))
                    .collect()
            })
            .collect();
        let mut seed = plus(&req.fixed, &req.charge(&fixed));
        seed.insert(0, ZERO);
        seed.insert(2, ZERO);
        Ok(Self {
            req,
            case,
            menus,
            offset,
            seed,
            fixed,
            families,
            checkpoints: cp,
            phase_floor,
            edge_work,
            edge_ceiling,
            checkpoint_ceiling,
            runs,
            incident,
            edge_prices,
        })
    }
    pub fn first_use(&self, ids: &Mask) -> Values {
        self.req.charge(ids)
    }
    pub fn sums(&self, ids: &Mask, i: usize, exit: usize, k: usize) -> Values {
        let o = &self.menus[i][k];
        let mut sums = o.sums.clone();
        let added = &o.needs - (&o.needs & ids);
        if !added.is_zero() {
            let extra = self.first_use(&added);
            sums[1] = &sums[1] + &extra[0];
            for (s, v) in sums[3..].iter_mut().zip(&extra[1..]) {
                *s = &*s + v;
            }
        }
        sums[2] = &sums[2] + &self.edge_work[i][exit][k];
        sums
    }
    pub fn terminal(&self, sums: &[Z], peaks: &[Z], ids: &Mask, exit: usize) -> Values {
        let mut v = plus(sums, &self.offset);
        let end = &self.edge_work[self.menus.len()][exit][0]
            + &self.req.weighted(&minus(
                &self.checkpoints[&(ids & &self.families)],
                &self.phase_floor,
            ));
        v[2] = &v[2] + &end;
        let placed: Vec<_> = v[3..]
            .iter()
            .enumerate()
            .map(|(r, z)| self.req.placement.at(r, z, peaks))
            .collect();
        v.extend(placed);
        v
    }
    pub fn gaps(&self, v: &[Z]) -> Values {
        let caps = &self.case.caps;
        let mut gaps = Values::from_iter([&v[1] - &caps.wire, &v[2] - &caps.latency]);
        for r in 0..self.req.placement.fixed.len() {
            let a = caps.resident.as_ref().map(|c| &v[3 + r] - &c[r]);
            let b = caps.placement.as_ref().map(|c| &v[3 + c.len() + r] - &c[r]);
            gaps.extend(a.max(b));
        }
        gaps
    }
    pub fn extend(&self, old: &Code, i: usize, k: usize) -> Code {
        let mut code = old.clone();
        for &(pos, rank) in &self.menus[i][k].code {
            code.set(self.runs, pos, rank);
        }
        code
    }
    pub fn indices(&self, code: &Code) -> Vec<usize> {
        let mut digits = vec![0; self.runs];
        code.digits(&mut digits);
        self.menus
            .iter()
            .map(|m| {
                m.iter()
                    .position(|o| o.code.iter().all(|&(pos, rank)| digits[pos] == rank))
                    .unwrap()
            })
            .collect()
    }
    fn ticks(&self, j: usize, chosen: &[usize]) -> &Z {
        let e = &self.req.edges[j];
        let left = match e.left {
            End::Block(l) => self.req.blocks[l][chosen[l]].exit[e.phase],
            End::Stock(s) => s,
        };
        let right = match e.right {
            End::Block(r) => self.req.blocks[r][chosen[r]].entry[e.phase],
            End::Stock(s) => s,
        };
        &self.edge_prices[j][&(left, right)]
    }
    pub fn price(&self, chosen: &[usize]) -> Point {
        let p = self.req;
        let mut ids = self.fixed.clone();
        let mut sums = zeros(3 + p.placement.fixed.len());
        let mut phases = zeros(p.weights.len());
        let mut peaks = zeros(2 * p.placement.fixed.len());
        for ((menu, folded), &i) in p.blocks.iter().zip(&self.menus).zip(chosen) {
            let o = &menu[i];
            ids |= &folded[i].ids;
            sums[0] = &sums[0] + &o.amounts[0];
            sums[1] = &sums[1] + &o.amounts[1];
            for (v, z) in sums[3..].iter_mut().zip(&o.amounts[2..]) {
                *v = &*v + z;
            }
            for (v, z) in peaks.iter_mut().zip(&o.peaks) {
                if z > v {
                    *v = z.clone();
                }
            }
            phases = plus(&phases, &o.phases);
        }
        for (j, e) in p.edges.iter().enumerate() {
            phases[e.phase] = &phases[e.phase] + self.ticks(j, chosen);
        }
        phases = plus(&phases, &self.checkpoints[&(&ids & &self.families)]);
        sums[2] = p.weighted(&phases);
        let fixed = plus(&p.fixed, &p.charge(&ids));
        sums[1] = &sums[1] + &fixed[0];
        for (v, z) in sums[3..].iter_mut().zip(&fixed[1..]) {
            *v = &*v + z;
        }
        for r in 0..p.placement.fixed.len() {
            sums.push(p.placement.at(r, &sums[3 + r], &peaks));
        }
        Point {
            choices: chosen.to_vec(),
            vector: sums,
            peaks,
            phases,
            identities: bits(&ids).collect(),
        }
    }
}

// Keep the signed price of a repair seed. Only incident edges, first/last
// uses and peak multiplicities can change outside the selected menu.
pub struct Pricing {
    pub chosen: Vec<usize>,
    pub vector: Values,
    phases: Values,
    counts: Vec<usize>,
    families: Mask,
    peaks: Vec<BTreeMap<Z, usize>>,
}
impl Pricing {
    pub fn new(f: &Fold, chosen: &[usize]) -> Self {
        let p = f.price(chosen);
        let mut counts = vec![0; f.req.prices.len()];
        let mut peaks = vec![BTreeMap::new(); p.peaks.len()];
        for &id in &f.req.fixed_ids {
            counts[id] += 1;
        }
        for (m, &a) in f.req.blocks.iter().zip(chosen) {
            for &id in &m[a].needs {
                counts[id] += 1;
            }
            for (column, z) in peaks.iter_mut().zip(&m[a].peaks) {
                *column.entry(z.clone()).or_default() += 1;
            }
        }
        Self {
            chosen: p.choices,
            vector: p.vector,
            phases: p.phases,
            counts,
            families: mask(&p.identities) & &f.families,
            peaks,
        }
    }

    pub fn change(&mut self, f: &Fold, i: usize, a: usize) {
        let p = f.req;
        let menu = &p.blocks[i];
        let old = &menu[self.chosen[i]];
        let new = &menu[a];
        for (j, (before, after)) in old.amounts.iter().zip(&new.amounts).enumerate() {
            let slot = &mut self.vector[j + usize::from(j >= 2)];
            *slot = &*slot + &(after - before);
        }
        for (column, (before, after)) in self.peaks.iter_mut().zip(old.peaks.iter().zip(&new.peaks))
        {
            if before != after {
                let count = column.get_mut(before).unwrap();
                *count -= 1;
                if *count == 0 {
                    column.remove(before);
                }
                *column.entry(after.clone()).or_default() += 1;
            }
        }
        let prior = &f.checkpoints[&self.families];
        for (option, add) in [(old, false), (new, true)] {
            if add {
                self.chosen[i] = a;
            }
            let adjust = |z: &mut Z, t: &Z| *z = if add { &*z + t } else { &*z - t };
            for &j in &f.incident[i] {
                adjust(&mut self.phases[p.edges[j].phase], f.ticks(j, &self.chosen));
            }
            for &id in &option.needs {
                let count = &mut self.counts[id];
                *count = if add { *count + 1 } else { *count - 1 };
                if *count == usize::from(add) {
                    if id < p.families.len() {
                        self.families.set_bit(id as u64, add);
                    }
                    for (j, z) in p.prices[id].iter().enumerate() {
                        adjust(&mut self.vector[j + 1 + usize::from(j > 0)], z);
                    }
                }
            }
            for (phase, t) in self.phases.iter_mut().zip(&option.phases) {
                adjust(phase, t);
            }
        }
        for ((phase, before), after) in self
            .phases
            .iter_mut()
            .zip(prior)
            .zip(&f.checkpoints[&self.families])
        {
            *phase = &*phase + &(after - before);
        }
        self.vector[2] = p.weighted(&self.phases);
        let peaks: Values = self
            .peaks
            .iter()
            .map(|m| m.last_key_value().unwrap().0.clone())
            .collect();
        let ranks = p.placement.fixed.len();
        for r in 0..ranks {
            self.vector[3 + ranks + r] = p.placement.at(r, &self.vector[3 + r], &peaks);
        }
    }
}

#[derive(Serialize)]
pub struct Point {
    pub choices: Vec<usize>,
    pub vector: Values,
    peaks: Values,
    phases: Values,
    identities: Vec<usize>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fold_table_checks_products_and_total_before_reservation() {
        let mut room = MAX_FOLD_CELLS;
        for (exits, width, phases) in [(usize::MAX, 2, 1), (1, usize::MAX, 2), (1025, 1024, 1)] {
            assert!(reserve_fold_table(exits, width, phases, &mut room, 0).is_err());
            assert_eq!(room, MAX_FOLD_CELLS);
        }
        reserve_fold_table(512, 1024, 2, &mut room, 0).unwrap();
        assert_eq!(room, 0);
        assert!(reserve_fold_table(1, 1, 1, &mut room, 1).is_err());
    }

    fn make_raw(assignment: Vec<(String, String)>) -> Raw {
        Raw {
            assignment: Assignment::Expanded(assignment),
            amounts: zeros(3),
            phases: zeros(1),
            peaks: zeros(2),
            needs: vec![],
            entry: vec![0],
            exit: vec![0],
        }
    }

    fn make_case() -> Case {
        Case {
            goal: Goal::Optimum,
            limits: Limits {
                max_states: 100_000,
                max_transitions: Z::Small(8_000_000),
                max_dominance_checks: 8_000_000,
                use_lagrangian: true,
            },
            caps: Caps {
                wire: Z::Small(100_000_000_000),
                latency: Z::Small(100_000_000_000),
                resident: None,
                placement: None,
            },
            baseline: None,
        }
    }

    fn make_request(blocks: Vec<Vec<Raw>>, fixed_resident: i128) -> Request {
        Request {
            schema: "prismaquant.pact_solve.request.v1".into(),
            assignment_table: None,
            goal: None,
            limits: None,
            caps: None,
            baseline: None,
            threads: None,
            cases: None,
            placement: Placement {
                fixed: zeros(1),
                charge_activation: true,
                non_step_peak: None,
            },
            blocks,
            edges: vec![],
            families: vec![],
            prices: vec![],
            fixed_ids: vec![],
            fixed: Values::from_iter([ZERO, Z::Small(fixed_resident)]),
            weights: vec![(Z::Small(1), Z::Small(1))],
            checkpoints: vec![(vec![], zeros(1))],
            tuple_extensions: ZERO,
        }
    }

    #[test]
    fn run_collapsed_codes_match_global_lexicographic_order_with_interleaved_and_constant_runs() {
        let block0 = vec![
            make_raw(vec![
                ("a".into(), "X".into()),
                ("b".into(), "Y".into()),
                ("e".into(), "Z".into()),
                ("h".into(), "K".into()),
            ]),
            make_raw(vec![
                ("a".into(), "X".into()),
                ("b".into(), "X".into()),
                ("e".into(), "A".into()),
                ("h".into(), "K".into()),
            ]),
            make_raw(vec![
                ("a".into(), "X".into()),
                ("b".into(), "Y".into()),
                ("e".into(), "A".into()),
                ("h".into(), "K".into()),
            ]),
        ];
        let block1 = vec![
            make_raw(vec![
                ("c".into(), "M".into()),
                ("d".into(), "N".into()),
                ("f".into(), "Q".into()),
                ("g".into(), "R".into()),
            ]),
            make_raw(vec![
                ("c".into(), "M".into()),
                ("d".into(), "N".into()),
                ("f".into(), "P".into()),
                ("g".into(), "S".into()),
            ]),
        ];
        let block2 = vec![make_raw(vec![
            ("i".into(), "C0".into()),
            ("j".into(), "C1".into()),
        ])];
        let req = make_request(vec![block0, block1, block2], 0);
        let case = make_case();
        req.validate().unwrap();
        let mut budget = Budget::new(&case.limits, ZERO);
        let fold = Fold::new(&req, &case, &mut budget).unwrap();

        // Non-constant runs: (a,b) in b0, (e) in b0, (f,g) in b1.
        // Constant runs (c,d), (h), (i,j) contribute 0 bits.
        assert_eq!(fold.runs, 3);

        let mut all = Vec::new();
        for i0 in 0..req.blocks[0].len() {
            for i1 in 0..req.blocks[1].len() {
                let code = fold.extend(&fold.extend(&Code::default(), 0, i0), 1, i1);
                assert_eq!(fold.indices(&code), vec![i0, i1, 0]);
                let mut full = Vec::new();
                for (menu, index) in req.blocks.iter().zip([i0, i1, 0]) {
                    let Assignment::Expanded(pairs) = &menu[index].assignment else {
                        unreachable!()
                    };
                    full.extend(pairs.iter().cloned());
                }
                full.sort();
                all.push((full, code));
            }
        }
        all.sort_by(|a, b| a.0.cmp(&b.0));
        for pair in all.windows(2) {
            assert!(pair[0].1 < pair[1].1);
        }
    }

    #[test]
    fn qwen4_scale_fold_uses_block_count_runs_and_compact_codes() {
        let formats = [
            "URTQ1_E2M1_K1_R896",
            "URTQ1_E4M3_K1_R832",
            "URTQ1_E4M3_K1_R1024",
            "URTQ1_BF16_K1_R832",
            "URTQ1_BF16_K1_R1024",
        ];
        let mut blocks = Vec::with_capacity(80);
        for layer in 0..40 {
            let dense_names = [
                format!("model.layers.{layer:02}.self_attn.k_proj"),
                format!("model.layers.{layer:02}.self_attn.o_proj"),
                format!("model.layers.{layer:02}.self_attn.q_proj"),
            ];
            let dense_menu: Vec<Raw> = formats
                .iter()
                .map(|fmt| {
                    make_raw(
                        dense_names
                            .iter()
                            .map(|n| (n.clone(), (*fmt).into()))
                            .collect(),
                    )
                })
                .collect();
            blocks.push(dense_menu);

            let mut expert_names = Vec::with_capacity(256 * 3);
            for expert in 0..256 {
                for proj in ["down_proj", "gate_proj", "up_proj"] {
                    expert_names.push(format!(
                        "model.layers.{layer:02}.mlp.experts.{expert:03}.{proj}"
                    ));
                }
            }
            let moe_menu: Vec<Raw> = formats
                .iter()
                .map(|fmt| {
                    make_raw(
                        expert_names
                            .iter()
                            .map(|n| (n.clone(), (*fmt).into()))
                            .collect(),
                    )
                })
                .collect();
            blocks.push(moe_menu);
        }
        let req = make_request(blocks, 43_750_000_000);
        assert_eq!(
            (0..req.blocks.len())
                .map(|i| req.members(i).len())
                .sum::<usize>(),
            30_840
        );
        let case = make_case();
        req.validate().unwrap();
        let mut budget = Budget::new(&case.limits, ZERO);
        let fold = Fold::new(&req, &case, &mut budget).unwrap();

        assert_eq!(fold.runs, 80);
        let chosen: Vec<usize> = (0..80).map(|i| i % formats.len()).collect();
        let code = chosen
            .iter()
            .enumerate()
            .fold(Code::default(), |c, (i, &k)| fold.extend(&c, i, k));
        assert!(fold.menus.iter().flatten().all(|o| !o.code.spilled()));
        assert_eq!(fold.indices(&code), chosen);
    }

    #[test]
    fn random_interleaved_digits_match_a_mixed_radix_integer() {
        // Two interleaved ternary digits per block. The menu order differs
        // from the lexical order. Partial paths share runs and tie prefixes.
        let n = 64;
        let blocks = (0..n)
            .map(|i| {
                (0..9)
                    .rev()
                    .map(|a| {
                        make_raw(vec![
                            (format!("a{i:02}"), (a / 3).to_string()),
                            (format!("z{i:02}"), (a % 3).to_string()),
                        ])
                    })
                    .collect()
            })
            .collect();
        let req = make_request(blocks, 0);
        let case = make_case();
        let f = Fold::new(&req, &case, &mut Budget::new(&case.limits, ZERO)).unwrap();
        let mut seed = 7u64;
        let mut paths = Vec::new();
        for _ in 0..100 {
            let chosen: Vec<_> = (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    ((seed >> 32) % 9) as usize
                })
                .collect();
            let reference = chosen
                .iter()
                .map(|i| (8 - i) / 3)
                .chain(chosen.iter().map(|i| (8 - i) % 3))
                .fold(BigUint::zero(), |v, d| v * 3u32 + d);
            let code = chosen
                .iter()
                .enumerate()
                .fold(Code::default(), |c, (i, &a)| f.extend(&c, i, a));
            assert_eq!(f.indices(&code), chosen);
            paths.push((reference, code));
        }
        paths.sort_by(|a, b| a.0.cmp(&b.0));
        for w in paths.windows(2) {
            assert_eq!(w[0].0.cmp(&w[1].0), w[0].1.cmp(&w[1].1));
        }
    }

    #[test]
    fn incremental_charges_match_full_signed_prices() {
        let mut req = make_request(
            (0..4)
                .map(|i| {
                    (0..3)
                        .map(|k| {
                            let mut o = make_raw(vec![(format!("m{i}"), k.to_string())]);
                            o.amounts = Values::from_iter([
                                Z::Small(k - i),
                                Z::Small(i128::MAX - k),
                                Z::Small(k * 11),
                            ]);
                            o.peaks = Values::from_iter([Z::Small(k * 5), Z::Small(i + 2)]);
                            o.needs = match k {
                                0 => vec![],
                                1 => vec![0, 1],
                                _ => vec![1, 2],
                            };
                            o.phases[0] = Z::Small(2 * (k - i));
                            o.entry[0] = k as usize;
                            o.exit[0] = k as usize;
                            o
                        })
                        .collect()
                })
                .collect(),
            3,
        );
        req.weights = vec![(Z::Small(3), Z::Small(2))];
        req.families = vec!["shared".into()];
        req.fixed_ids = vec![2];
        req.prices = vec![Values::from_iter([Z::Small(7), Z::Small(11)]); 3];
        req.checkpoints
            .push((vec![0], Values::from_iter([Z::Small(-18)])));
        req.edges = (0..3)
            .map(|i| Edge {
                phase: 0,
                left: End::Block(i),
                right: End::Block(i + 1),
                ticks: (0..3)
                    .flat_map(|a| (0..3).map(move |b| (a, b, Z::Small(3 * a as i128 - b as i128))))
                    .collect(),
                multiplicity: Z::Small(2),
            })
            .collect();
        req.validate().unwrap();
        let case = make_case();
        let f = Fold::new(&req, &case, &mut Budget::new(&case.limits, ZERO)).unwrap();
        let mut price = Pricing::new(&f, &[0; 4]);
        for mut k in 0..81 {
            for i in 0..4 {
                price.change(&f, i, k % 3);
                k /= 3;
                let reference = f.price(&price.chosen);
                assert_eq!(price.vector, reference.vector);
                assert_eq!(price.phases, reference.phases);
            }
        }
    }

    #[test]
    fn deepseek_scale_grouped_and_individual_budgets() {
        const N: usize = 46_681;
        const UNITS: i128 = 550_720_000_000 / 800;
        let rates = [120, 140, 180, 225, 270, 320];
        for n in [122, N] {
            for (ranks, target, wire) in [(1, 1, 96_376_000_000), (2, 4, 185_868_000_000)] {
                let mut req = make_request(vec![], 0);
                req.schema = BATCH.into();
                req.placement.fixed = smallvec::smallvec![Z::Small(1_000_000_000);ranks];
                req.fixed = zeros(ranks + 1);
                let mut members = Vec::new();
                for i in 0..n {
                    let span = i * N / n..(i + 1) * N / n;
                    let units = UNITS / n as i128 + i128::from((i as i128) < UNITS % n as i128);
                    let width = if n == N && i < 124 { 5 } else { 6 };
                    let mut menu = Vec::new();
                    for (a, &rate) in rates.iter().take(width).enumerate() {
                        let bytes = rate * units;
                        let mut o = make_raw(vec![]);
                        o.assignment = Assignment::Indexed(vec![a as u32; span.len()]);
                        o.amounts = Values::from_iter([
                            Z::Small(units * (360i128 - rate).pow(2)),
                            Z::Small(bytes),
                        ]);
                        o.amounts
                            .extend(std::iter::repeat_n(Z::Small(bytes / ranks as i128), ranks));
                        o.peaks = smallvec::smallvec![Z::Small(8_000_000);2*ranks];
                        o.phases[0] = Z::Small(units * (100 + a as i128));
                        menu.push(o);
                    }
                    members.push(span.map(|j| format!("leaf{j:05}")).collect());
                    req.blocks.push(menu);
                }
                req.assignment_table = Some(AssignmentTable {
                    members,
                    formats: rates.iter().map(|r| format!("URTQ1_{r}")).collect(),
                });
                req.validate().unwrap();
                let cases = [110_000_000_000, 112_000_000_000].map(|cap| {
                    let mut c = make_case();
                    c.caps.wire = Z::Small(wire);
                    c.caps.resident = Some(smallvec::smallvec![Z::Small(cap);ranks]);
                    c.caps.placement = Some(smallvec::smallvec![Z::Small(115_000_000_000);ranks]);
                    c
                });
                // Strict convexity makes the uniform target the unique optimum.
                for result in crate::solve_all(&req, &cases, 2).unwrap() {
                    assert_eq!(result.reply.status, "complete");
                    let point = &result.reply.points[0];
                    assert_eq!(point.choices, vec![target; n]);
                    assert_eq!(point.vector[1], Z::Small(wire));
                    assert_eq!(
                        point.vector[0],
                        Z::Small(UNITS * (360 - rates[target]).pow(2))
                    );
                }
            }
        }
    }
}
