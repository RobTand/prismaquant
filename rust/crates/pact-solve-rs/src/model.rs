use crate::integer::{Values, Z, ZERO, minus, plus, zeros};
use anyhow::{Result, ensure};
use num::{BigUint, Integer, One, ToPrimitive, Zero};
use serde::{Deserialize, Deserializer, Serialize, de};
use std::collections::{BTreeMap, BTreeSet};

pub type Mask = BigUint;
pub type Assignment = Vec<(String, String)>;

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
named_objects!(Request, Limits, Caps, Placement, Raw, Edge);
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
#[serde(rename_all = "lowercase")]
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

#[derive(Deserialize)]
#[serde(remote = "Self", deny_unknown_fields)]
pub struct Request {
    pub schema: String,
    pub goal: Goal,
    pub limits: Limits,
    pub caps: Caps,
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
    #[serde(deserialize_with = "Option::deserialize")]
    pub baseline: Option<Vec<usize>>,
}
impl Request {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.schema == "prismaquant.pact_solve.request.v1",
            "unknown request schema"
        );
        let r = self.placement.fixed.len();
        let p = self.weights.len();
        ensure!(
            r > 0 && p > 0 && self.fixed.len() == r + 1 && self.families.len() <= self.prices.len(),
            "invalid plan dimensions"
        );
        ensure!(
            self.limits.max_transitions > ZERO
                && self.tuple_extensions >= ZERO
                && self.limits.max_states > 0
                && self.limits.max_dominance_checks > 0,
            "invalid limits"
        );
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
                    .all(|(t, (_, d))| t.big().is_multiple_of(&d.big()))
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
        for cap in [
            &self.caps.resident,
            &self.caps.placement,
            &self.placement.non_step_peak,
        ]
        .into_iter()
        .flatten()
        {
            ensure!(
                cap.len() == r && cap.iter().all(|v| v >= &ZERO),
                "invalid rank boundary"
            );
        }
        ensure!(
            self.fixed
                .iter()
                .chain(&self.placement.fixed)
                .all(|v| v >= &ZERO)
                && self.caps.wire >= ZERO,
            "invalid fixed price or wire cap"
        );
        ensure!(
            self.checkpoints
                .iter()
                .all(|(k, t)| valid_ids(k, self.families.len()) && valid_ticks(t)),
            "invalid checkpoint"
        );
        let mut members = BTreeSet::new();
        for menu in &self.blocks {
            ensure!(!menu.is_empty(), "empty menu");
            let names: Vec<_> = menu[0].assignment.iter().map(|(k, _)| k).collect();
            ensure!(
                !names.is_empty()
                    && names.windows(2).all(|w| w[0] < w[1])
                    && names.iter().all(|k| members.insert(*k)),
                "invalid block ownership"
            );
            let mut assigned = BTreeSet::new();
            for o in menu {
                ensure!(
                    o.assignment
                        .iter()
                        .map(|(k, _)| k)
                        .eq(names.iter().copied())
                        && o.assignment
                            .iter()
                            .all(|(name, format)| !name.is_empty() && !format.is_empty())
                        && assigned.insert(&o.assignment),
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
        if let Some(b) = &self.baseline {
            ensure!(
                b.len() == self.blocks.len()
                    && b.iter().zip(&self.blocks).all(|(k, m)| *k < m.len()),
                "invalid baseline"
            );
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
    fn weighted(&self, v: &[Z]) -> Z {
        Z::from(
            v.iter()
                .zip(&self.weights)
                .map(|(t, (n, d))| t.big() / d.big() * n.big())
                .sum::<num::BigInt>(),
        )
    }
    fn charge(&self, ids: &Mask) -> Values {
        let mut v = zeros(self.fixed.len());
        for id in bits(ids) {
            v = plus(&v, &self.prices[id]);
        }
        v
    }
}

pub struct OptionRow {
    pub sums: Values,
    pub peaks: Values,
    pub needs: Mask,
    pub exit: usize,
    pub code: BigUint,
}
pub struct Fold<'a> {
    pub req: &'a Request,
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
    digits: Vec<(String, Vec<String>)>,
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
    transition_room: usize,
    remaining: &mut usize,
    depth: usize,
) -> Result<()> {
    let cells = exits
        .checked_mul(width)
        .and_then(|pairs| pairs.checked_mul(phases));
    let Some(n) = cells.filter(|&n| n <= *remaining && n <= transition_room) else {
        return Err(Refusal::Limit(format!(
            "folding table exceeds max_transitions or {MAX_FOLD_CELLS} cells at block {depth}"
        ))
        .into());
    };
    *remaining -= n;
    Ok(())
}

impl<'a> Fold<'a> {
    pub fn new(req: &'a Request, budget: &mut Budget) -> Result<Self> {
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
        let mut formats: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        let fixed = mask(&req.fixed_ids);

        let mut seen = Mask::zero();
        let mut shared = fixed.clone();
        for menu in &req.blocks {
            let mut block_ids = Mask::zero();
            for o in menu {
                block_ids |= mask(&o.needs);
                for (k, v) in &o.assignment {
                    formats.entry(k.clone()).or_default().insert(v.clone());
                }
            }
            shared |= &seen & &block_ids;
            seen |= block_ids;
        }
        let families = (Mask::one() << req.families.len()) - 1u32;
        shared |= &families;
        let local = &seen - (&seen & &shared);
        let digits: Vec<_> = formats
            .into_iter()
            .rev()
            .map(|(k, fs)| (k, Vec::from_iter(fs)))
            .collect();
        let mut digit = BTreeMap::new();
        let mut stride = BigUint::one();
        for (k, fs) in &digits {
            for (i, f) in fs.iter().enumerate() {
                digit.insert((k, f), &stride * i);
            }
            stride *= fs.len();
        }
        let mut menus = Vec::new();
        for menu in &req.blocks {
            let mut m = Vec::new();
            for o in menu {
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
                    needs: ids & &shared,
                    exit: 0,
                    code: o.assignment.iter().map(|(k, v)| &digit[&(k, v)]).sum(),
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
        // Fixed-only plans evaluate stock prices without spending a search transition.
        let transition_room = if n == 0 {
            MAX_FOLD_CELLS
        } else {
            budget.remaining - budget.stats.coverage_transitions
        };
        let mut edge_work = Vec::new();
        let mut edge_ceiling = Vec::new();
        for i in 0..=n {
            let due: Vec<_> = req.edges.iter().filter(|e| e.depth(n) == i).collect();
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
                transition_room,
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
                        value.big().is_multiple_of(&req.weights[e.phase].1.big()),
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
        let mut seed = plus(&req.fixed, &req.charge(&fixed));
        seed.insert(0, ZERO);
        seed.insert(2, ZERO);
        Ok(Self {
            req,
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
            digits,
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
        let caps = &self.req.caps;
        let mut gaps = Values::from_iter([&v[1] - &caps.wire, &v[2] - &caps.latency]);
        for r in 0..self.req.placement.fixed.len() {
            let a = caps.resident.as_ref().map(|c| &v[3 + r] - &c[r]);
            let b = caps.placement.as_ref().map(|c| &v[3 + c.len() + r] - &c[r]);
            gaps.extend(a.max(b));
        }
        gaps
    }
    pub fn indices(&self, mut code: BigUint) -> Vec<usize> {
        let mut assigned = BTreeMap::new();
        for (name, fs) in &self.digits {
            let (q, r) = code.div_rem(&BigUint::from(fs.len()));
            code = q;
            assigned.insert(name, &fs[r.to_usize().unwrap()]);
        }
        self.req
            .blocks
            .iter()
            .map(|m| {
                m.iter()
                    .position(|o| o.assignment.iter().all(|(k, v)| assigned[k] == v))
                    .unwrap()
            })
            .collect()
    }
    pub fn price(&self, chosen: &[usize]) -> Point {
        let p = self.req;
        let mut ids = self.fixed.clone();
        let mut sums = zeros(3 + p.placement.fixed.len());
        let mut phases = zeros(p.weights.len());
        let mut peaks = zeros(2 * p.placement.fixed.len());
        for (menu, &i) in p.blocks.iter().zip(chosen) {
            let o = &menu[i];
            ids |= mask(&o.needs);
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
        for e in &p.edges {
            let left = match e.left {
                End::Block(l) => p.blocks[l][chosen[l]].exit[e.phase],
                End::Stock(s) => s,
            };
            let right = match e.right {
                End::Block(r) => p.blocks[r][chosen[r]].entry[e.phase],
                End::Stock(s) => s,
            };
            let (_, _, t) = e
                .ticks
                .iter()
                .find(|(l, r, _)| (*l, *r) == (left, right))
                .unwrap();
            phases[e.phase] = &phases[e.phase] + &(t * &e.multiplicity);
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
        let limit = usize::MAX;
        let mut room = MAX_FOLD_CELLS;
        for (exits, width, phases) in [(usize::MAX, 2, 1), (1, usize::MAX, 2), (1025, 1024, 1)] {
            assert!(reserve_fold_table(exits, width, phases, limit, &mut room, 0).is_err());
            assert_eq!(room, MAX_FOLD_CELLS);
        }
        reserve_fold_table(512, 1024, 2, limit, &mut room, 0).unwrap();
        assert_eq!(room, 0);
        assert!(reserve_fold_table(1, 1, 1, limit, &mut room, 1).is_err());
    }
}
