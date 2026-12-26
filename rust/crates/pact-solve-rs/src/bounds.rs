//! Exact prices for the continuous menu relaxation and conditional suffix bounds.
use crate::{
    integer::{Values, Z, ZERO, plus, zeros},
    model::{Digits, Fold, Mask, Pricing, maxima, minima},
};
use indexmap::{IndexMap, IndexSet};
use num::{BigInt as I, BigRational as Q, Integer, One, Signed, Zero};
use std::{
    cmp::{Ordering, Reverse},
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    hash::{DefaultHasher, Hash, Hasher},
};

type Weights = Vec<Q>;
fn dot(a: &[Q], b: &[Q]) -> Q {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn units(v: impl Iterator<Item = I>) -> Vec<I> {
    let v: Vec<_> = v.map(|x| x.abs().max(I::one())).collect();
    let scale = v.iter().fold(I::one(), |a, u| a.lcm(u));
    v.iter().map(|u| &scale / u).collect()
}
fn coefficients(weights: &[Q]) -> (I, Vec<I>) {
    let den = weights.iter().fold(I::one(), |a, w| a.lcm(w.denom()));
    let nums = weights
        .iter()
        .map(|w| w.numer() * (&den / w.denom()))
        .collect();
    (den, nums)
}
fn limited(value: Q) -> Q {
    let limit = I::from(1_000_000_000);
    if value.denom() <= &limit {
        return value;
    }
    let (mut n, mut d) = (value.numer().clone(), value.denom().clone());
    let (mut p0, mut q0, mut p1, mut q1) = (I::zero(), I::one(), I::one(), I::zero());
    loop {
        let (a, r) = n.div_rem(&d);
        let q = &q0 + &a * &q1;
        if q > limit {
            break;
        }
        (p0, p1) = (p1.clone(), p0 + a * &p1);
        (q0, q1) = (q1, q);
        (n, d) = (d, r);
    }
    let k = (&limit - &q0) / &q1;
    let a = Q::new(p0 + &k * &p1, q0 + k * &q1);
    let b = Q::new(p1, q1);
    if (&b - &value).abs() <= (&a - value).abs() {
        b
    } else {
        a
    }
}

// Hull slopes strictly decrease. Repair considers only positive cuts.
// Keep these positive-denominator ratios unreduced until a price is selected.
#[derive(Clone, Debug)]
struct Fraction(Z, Z);
impl Fraction {
    fn zero() -> Self {
        Self(ZERO, Z::Small(1))
    }
}
impl Ord for Fraction {
    fn cmp(&self, other: &Self) -> Ordering {
        (&self.0 * &other.1).cmp(&(&other.0 * &self.1))
    }
}
impl PartialOrd for Fraction {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl PartialEq for Fraction {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}
impl Eq for Fraction {}

struct Relaxation<'a> {
    axes: &'a [usize],
    fold: &'a Fold<'a>,
    capacities: Values,
    active: Vec<usize>,
    records: IndexMap<Weights, (Q, Vec<usize>)>,
    seeds: IndexSet<Vec<usize>>,
}
impl Relaxation<'_> {
    fn evaluate(&mut self, w: &Weights) -> Vec<usize> {
        if let Some((_, c)) = self.records.get(w) {
            return c.clone();
        }
        let linear = Dual::linear(self.axes, &self.capacities, w);
        let mut value = &ZERO - &linear.cap;
        let mut chosen = Vec::with_capacity(self.fold.menus.len());
        for menu in &self.fold.menus {
            let (v, _, a) = menu
                .iter()
                .enumerate()
                .map(|(a, o)| (linear.value(&o.sums), &o.code, a))
                .min()
                .unwrap();
            value = &value + &v;
            chosen.push(a);
        }
        self.seeds.insert(chosen.clone());
        self.records.insert(
            w.clone(),
            (Q::new(value.big(), linear.den.big()), chosen.clone()),
        );
        chosen
    }
    fn axis_price(&mut self, weights: &Weights, j: usize) -> Weights {
        let mut w = weights.clone();
        w[j] = Q::zero();
        let linear = Dual::linear(self.axes, &self.capacities, &w);
        let mut changes = Vec::new();
        let mut used = ZERO;
        let mut lines = Vec::new();
        let mut hull: Vec<(&Z, Z, Fraction)> = Vec::new();
        for m in &self.fold.menus {
            lines.extend(
                m.iter()
                    .map(|o| (Reverse(&o.sums[self.axes[j]]), linear.value(&o.sums))),
            );
            lines.sort_unstable();
            hull.clear();
            for (Reverse(slope), base) in lines.drain(..) {
                if hull.last().is_some_and(|l| l.0 == slope) {
                    continue;
                }
                let mut start = Fraction::zero();
                while let Some((old, prev, at)) = hull.last() {
                    start = Fraction(&base - prev, &linear.den * &(*old - slope));
                    if &start > at {
                        break;
                    }
                    hull.pop();
                }
                if hull.is_empty() {
                    start = Fraction::zero();
                }
                hull.push((slope, base, start));
            }
            used = &used + hull[0].0;
            changes.extend(hull.windows(2).map(|p| (p[1].2.clone(), p[1].0 - p[0].0)));
        }
        changes.sort_unstable();
        let mut price = Fraction::zero();
        for (at, delta) in changes {
            if used <= self.capacities[j] {
                break;
            }
            price = at;
            used = &used + &delta;
        }
        let price = Q::new(price.0.big(), price.1.big());
        w[j] = if linear.terms.is_empty() {
            price
        } else {
            limited(price)
        };
        self.evaluate(&w);
        w
    }
    fn joint(&mut self, max_loss: I) {
        let n = self.active.len() + 1;
        let mut inv: Vec<Vec<_>> = (0..n)
            .map(|i| (0..n).map(|j| Q::from_integer(I::from(i == j))).collect())
            .collect();
        let mut costs = vec![Q::zero(); n];
        costs[0] = Q::from_integer(max_loss + 1);
        for _ in 0..32 {
            let shadow: Vec<Q> = (0..n)
                .map(|j| costs.iter().zip(&inv).map(|(c, r)| c * &r[j]).sum())
                .collect();
            let slack = (1..n).min_by(|&a, &b| shadow[b].cmp(&shadow[a])).unwrap();
            let (col, cost) = if shadow[slack] > Q::zero() {
                (
                    inv.iter()
                        .enumerate()
                        .map(|(i, _)| Q::from_integer(I::from(i == slack)))
                        .collect::<Vec<_>>(),
                    Q::zero(),
                )
            } else {
                let mut w = vec![Q::zero(); self.capacities.len()];
                for (&a, s) in self.active.iter().zip(&shadow[1..]) {
                    w[a] = -s;
                }
                let selected = self.evaluate(&w);
                let sum = |j: usize| {
                    self.fold
                        .menus
                        .iter()
                        .zip(&selected)
                        .fold(ZERO, |total, (m, k)| &total + &m[*k].sums[j])
                        .big()
                };
                let mut col = vec![Q::one()];
                col.extend(
                    self.active
                        .iter()
                        .map(|&a| Q::from_integer(sum(self.axes[a]) - self.capacities[a].big())),
                );
                let cost = Q::from_integer(sum(0));
                if cost >= dot(&col, &shadow) {
                    break;
                }
                (col, cost)
            };
            let dir: Vec<_> = inv.iter().map(|r| dot(r, &col)).collect();
            let Some((pivot, leaving)) = inv
                .iter()
                .zip(&dir)
                .enumerate()
                .filter(|(_, (_, d))| d.is_positive())
                .map(|(i, (r, d))| (r.iter().map(|x| x / d).collect::<Vec<_>>(), i))
                .min()
            else {
                break;
            };
            costs[leaving] = cost;
            for (i, row) in inv.iter_mut().enumerate() {
                if i == leaving {
                    row.clone_from(&pivot);
                } else {
                    for (x, y) in row.iter_mut().zip(&pivot) {
                        *x -= &dir[i] * y;
                    }
                }
            }
        }
    }
    fn prices(&mut self, low: &[Z], max_loss: &Z) -> Vec<Weights> {
        let zero = vec![Q::zero(); self.capacities.len()];
        let active = self.active.clone();
        if !active.is_empty() {
            let factors = units(
                active
                    .iter()
                    .map(|&j| (&self.capacities[j] - &low[j]).big()),
            );
            let terms: Vec<_> = active
                .iter()
                .map(|&j| self.axes[j])
                .zip(factors.into_iter().map(Z::from))
                .collect();
            for selected in terms
                .iter()
                .map(std::slice::from_ref)
                .chain(std::iter::once(terms.as_slice()))
            {
                let seed = self
                    .fold
                    .menus
                    .iter()
                    .map(|m| {
                        m.iter()
                            .enumerate()
                            .map(|(a, o)| {
                                (
                                    selected
                                        .iter()
                                        .fold(ZERO, |v, (j, k)| &v + &(k * &o.sums[*j])),
                                    &o.sums[0],
                                    &o.code,
                                    a,
                                )
                            })
                            .min()
                            .unwrap()
                            .3
                    })
                    .collect();
                self.seeds.insert(seed);
            }
        }
        self.evaluate(&zero);
        let mut singles: Vec<_> = active.iter().map(|&j| self.axis_price(&zero, j)).collect();
        let mut joint = zero.clone();
        for (&j, s) in active.iter().zip(&singles) {
            joint[j] = s[j].clone();
        }
        self.evaluate(&joint);
        let best = |r: &IndexMap<Weights, (Q, Vec<usize>)>| {
            r.iter()
                .min_by(|(_, a), (_, b)| b.0.cmp(&a.0))
                .unwrap()
                .0
                .clone()
        };
        if (2..=3).contains(&active.len()) {
            self.joint(max_loss.big());
        } else if active.len() > 3 {
            let mut w = best(&self.records);
            for _ in 0..6 {
                let prev = w.clone();
                for &j in &active {
                    let v = self.axis_price(&w, j);
                    if self.records[&v].0 >= self.records[&w].0 {
                        w = v;
                    }
                }
                if w == prev {
                    break;
                }
            }
        }
        let w = best(&self.records);
        for n in [15, 17] {
            self.evaluate(&w.iter().map(|v| v * Q::new(n.into(), 16.into())).collect());
        }
        let order = |a: &Weights, b: &Weights| self.records[b].0.cmp(&self.records[a].0);
        singles.sort_by(order);
        let mut sorted: Vec<_> = self.records.keys().cloned().collect();
        sorted.sort_by(order);
        let mut seen = HashSet::new();
        let mut chosen: Vec<_> = std::iter::once(zero)
            .chain(singles.into_iter().take(4))
            .chain(sorted)
            .filter(|w| seen.insert(w.clone()))
            .take(10)
            .collect();
        chosen.sort_by(order);
        chosen
    }
}

// A tournament over menus. Each subtree bounds the size of any move on
// each axis. Outside those bounds the cut is constant, even as gaps move.
type Rank<'a> = (Fraction, Reverse<Z>, usize, &'a Digits, usize);
// Equal resource menus share the cut for each (old, new) pair.
type Moves = BTreeMap<(usize, usize), BTreeSet<(Z, usize)>>;
struct Repair<'a> {
    chosen: Vec<usize>,
    group: Vec<usize>,
    leaves: Vec<(usize, Option<Moves>)>,
    fold: &'a Fold<'a>,
    axes: &'a [usize],
    factors: Values,
    spread: Vec<Values>,
    winner: Vec<Option<Rank<'a>>>,
    gaps: Values,
}
impl<'a> Repair<'a> {
    fn new(fold: &'a Fold<'a>, axes: &'a [usize], room: &[Z]) -> Self {
        let mut classes = BTreeMap::new();
        let mut group = Vec::new();
        let mut leaves = Vec::new();
        for (i, m) in fold.menus.iter().enumerate() {
            let key: Vec<_> = m.iter().map(|o| &o.sums[1..]).collect();
            let id = *classes.entry(key).or_insert(leaves.len());
            if id == leaves.len() {
                leaves.push((i, None));
            } else {
                leaves[id].1 = Some(Moves::new());
            }
            group.push(id);
        }
        let n = leaves.len().next_power_of_two();
        let mut spread = vec![zeros(axes.len()); 2 * n];
        // Folded prices are nonnegative. A minimum bound of one also
        // detects a change of feasibility when an axis has zero spread.
        for (s, &(i, _)) in spread[n..].iter_mut().zip(&leaves) {
            let high = maxima(fold.menus[i].iter().map(|o| &o.sums));
            *s = axes
                .iter()
                .map(|&j| high[j].clone().max(Z::Small(1)))
                .collect();
        }
        for i in (1..n).rev() {
            spread[i] = maxima(spread[2 * i..2 * i + 2].iter());
        }
        Self {
            fold,
            group,
            leaves,
            chosen: vec![],
            axes,
            spread,
            gaps: Values::new(),
            winner: vec![None; 2 * n],
            factors: units(room.iter().map(Z::big))
                .into_iter()
                .map(Z::from)
                .collect(),
        }
    }

    fn update(&mut self, i: usize, old: usize, add: bool) {
        let Some(moves) = &mut self.leaves[self.group[i]].1 else {
            return;
        };
        let menu = &self.fold.menus[i];
        for (a, o) in menu.iter().enumerate().filter(|(a, _)| *a != old) {
            let key = (&o.sums[0] - &menu[old].sums[0], i);
            let set = moves.entry((old, a)).or_default();
            if add {
                set.insert(key);
            } else {
                set.remove(&key);
                if set.is_empty() {
                    moves.remove(&(old, a));
                }
            }
        }
    }

    fn best(&self, id: usize, gaps: &[Z]) -> Option<Rank<'a>> {
        let feasible = gaps.iter().all(|g| g <= &ZERO);
        let rank = |i: usize, a: usize| {
            let menu = &self.fold.menus[i];
            if a == self.chosen[i] {
                return None;
            }
            let base = &menu[self.chosen[i]].sums;
            let o = &menu[a];
            let loss = &o.sums[0] - &base[0];
            let after = |g: &Z, j: usize| g + &(&o.sums[j] - &base[j]);
            let cut = if feasible {
                if loss >= ZERO || gaps.iter().zip(self.axes).any(|(g, &j)| after(g, j) > ZERO) {
                    return None;
                }
                Z::Small(1)
            } else {
                gaps.iter()
                    .zip(self.axes)
                    .zip(&self.factors)
                    .fold(ZERO, |v, ((g, &j), k)| {
                        let d = g.max(&ZERO) - &after(g, j).max(ZERO);
                        if d == ZERO { v } else { &v + &(&d * k) }
                    })
            };
            (cut > ZERO).then(|| (Fraction(loss, cut.clone()), Reverse(cut), i, &o.code, a))
        };
        let (i, moves) = &self.leaves[id];
        if let Some(moves) = moves {
            moves
                .iter()
                .filter_map(|(&(_, a), set)| rank(set.first()?.1, a))
                .min()
        } else {
            (0..self.fold.menus[*i].len())
                .filter_map(|a| rank(*i, a))
                .min()
        }
    }

    fn refresh(&mut self, node: usize, lo: usize, hi: usize, dirty: usize, gaps: &[Z]) {
        if lo >= self.leaves.len() {
            return;
        }
        if !(lo..hi).contains(&dirty)
            && !self.gaps.is_empty()
            && self
                .gaps
                .iter()
                .zip(gaps)
                .zip(&self.spread[node])
                .all(|((a, b), s)| a == b || a.min(b) >= s || a.max(b) <= &(&ZERO - s))
        {
            return;
        }
        self.winner[node] = if hi == lo + 1 {
            self.best(lo, gaps)
        } else {
            let mid = (lo + hi) / 2;
            self.refresh(node * 2, lo, mid, dirty, gaps);
            self.refresh(node * 2 + 1, mid, hi, dirty, gaps);
            let children = &self.winner[2 * node..2 * node + 2];
            children.iter().flatten().min().cloned()
        };
    }

    fn fast(&mut self, gaps: &[Z], chosen: &[usize], dirty: usize) -> Option<(usize, usize)> {
        if self.gaps.is_empty() {
            self.leaves
                .iter_mut()
                .filter_map(|l| l.1.as_mut())
                .for_each(Moves::clear);
            for (i, &a) in chosen.iter().enumerate() {
                self.update(i, a, true);
            }
            self.chosen = chosen.to_vec();
        } else if self.chosen[dirty] != chosen[dirty] {
            self.update(dirty, self.chosen[dirty], false);
            self.update(dirty, chosen[dirty], true);
            self.chosen[dirty] = chosen[dirty];
        }
        self.refresh(1, 0, self.winner.len() / 2, self.group[dirty], gaps);
        self.gaps = Values::from_iter(gaps.iter().cloned());
        self.winner[1].as_ref().map(|&(_, _, i, _, a)| (i, a))
    }

    #[cfg(test)]
    fn exact(&self, gaps: &[Z], chosen: &[usize]) -> Option<(usize, usize)> {
        let f = self.fold;
        let excess: I = gaps
            .iter()
            .zip(&self.factors)
            .map(|(g, k)| g.max(&ZERO).big() * k.big())
            .sum();
        let mut best = None;
        for (i, (menu, &old)) in f.menus.iter().zip(chosen).enumerate() {
            let base = &menu[old].sums;
            for (a, o) in menu.iter().enumerate() {
                let after: I = gaps
                    .iter()
                    .zip(self.axes)
                    .zip(&self.factors)
                    .map(|((g, &j), k)| (&(g + &o.sums[j]) - &base[j]).max(ZERO).big() * k.big())
                    .sum();
                let loss = (&o.sums[0] - &base[0]).big();
                let merit = if after < excess {
                    Q::new(loss, &excess - &after)
                } else if after.is_zero() && excess.is_zero() && loss.is_negative() {
                    Q::from_integer(loss)
                } else {
                    continue;
                };
                let key = (merit, after, i, &o.code, a);
                if best.as_ref().is_none_or(|b| &key < b) {
                    best = Some(key);
                }
            }
        }
        best.map(|(_, _, i, _, a)| (i, a))
    }
}

struct Dual {
    den: Z,
    terms: Vec<(usize, Z)>,
    cap: Z,
    suffix: Vec<Vec<Z>>,
}
impl Dual {
    fn value(&self, s: &[Z]) -> Z {
        self.terms
            .iter()
            .fold(&self.den * &s[0], |v, (j, k)| &v + &(k * &s[*j]))
    }
    fn linear(axes: &[usize], room: &[Z], w: &Weights) -> Self {
        let (den, k) = coefficients(w);
        let cap: Z = k
            .iter()
            .zip(room)
            .map(|(k, r)| k * r.big())
            .sum::<I>()
            .into();
        let terms: Vec<_> = axes
            .iter()
            .zip(&k)
            .filter(|(_, k)| !k.is_zero())
            .map(|(&j, k)| (j, Z::from(k.clone())))
            .collect();
        Self {
            den: den.into(),
            terms,
            cap,
            suffix: vec![],
        }
    }
    fn new(f: &Fold, axes: &[usize], room: &[Z], w: &Weights) -> Self {
        let mut d = Self::linear(axes, room, w);
        d.suffix = vec![vec![]; f.menus.len() + 1];
        let time = d
            .terms
            .iter()
            .find(|t| t.0 == 2)
            .map_or(ZERO, |t| t.1.clone());
        let n = f.menus.len();
        d.suffix[n] = f.edge_work[n].iter().map(|r| &time * &r[0]).collect();
        for i in (0..n).rev() {
            let next = &d.suffix[i + 1];
            let costs: Vec<_> = f.menus[i]
                .iter()
                .map(|o| &d.value(&o.sums) + &next[o.exit])
                .collect();
            d.suffix[i] = f.edge_work[i]
                .iter()
                .map(|row| {
                    costs
                        .iter()
                        .zip(row)
                        .map(|(c, t)| c + &(&time * t))
                        .min()
                        .unwrap()
                })
                .collect();
        }
        d
    }
}

pub struct Bounds<'a> {
    fold: &'a Fold<'a>,
    pub axes: Vec<usize>,
    room: Values,
    low: Vec<Values>,
    high: Vec<Values>,
    unpaid: Vec<Mask>,
    peaks: Values,
    duals: Vec<Dual>,
    pub incumbent: Option<Z>,
    // Relaxation, dual tables, seed repair and pair repair, for PACT_SOLVE_RS_PROFILE.
    pub phases: [std::time::Duration; 4],
}
impl<'a> Bounds<'a> {
    pub fn new(f: &'a Fold<'a>, lagrangian: bool) -> Self {
        let (caps, place) = (&f.case.caps, &f.req.placement);
        let mut axes = vec![1, 2];
        let mut room = Values::from_iter([&caps.wire - &f.offset[1], &caps.latency - &f.offset[2]]);
        for (r, fixed) in place.fixed.iter().enumerate() {
            let a = caps.resident.as_ref().map(|c| c[r].clone());
            let b = caps.placement.as_ref().map(|c| &c[r] - fixed);
            if let Some(v) = a.into_iter().chain(b).min() {
                axes.push(3 + r);
                room.push(&v - &f.offset[3 + r]);
            }
        }
        let n = f.menus.len();
        let mut low = vec![zeros(f.offset.len()); n + 1];
        let mut high = low.clone();
        high[n][2] = &f.checkpoint_ceiling + &f.edge_ceiling[n];
        let mut unpaid = vec![Mask::zero(); n + 1];
        for i in (0..n).rev() {
            low[i] = plus(&low[i + 1], &minima(f.menus[i].iter().map(|o| &o.sums)));
            high[i] = plus(&high[i + 1], &maxima(f.menus[i].iter().map(|o| &o.sums)));
            high[i][2] = &high[i][2] + &f.edge_ceiling[i];
            unpaid[i] = f.menus[i]
                .iter()
                .fold(unpaid[i + 1].clone(), |s, o| s | &o.needs);
        }
        let peaks = maxima(f.req.blocks.iter().flatten().map(|o| &o.peaks));
        let mut s = Self {
            fold: f,
            axes,
            room,
            low,
            high,
            unpaid,
            peaks,
            duals: vec![],
            incumbent: None,
            phases: Default::default(),
        };
        if let Some(b) = &f.case.baseline {
            s.admit(&f.price(b).vector);
        }
        if lagrangian {
            s.refine();
        }
        s
    }
    fn admit(&mut self, vector: &[Z]) {
        if self.incumbent.as_ref().is_none_or(|v| &vector[0] < v)
            && self.fold.gaps(vector).iter().all(|g| g <= &ZERO)
        {
            self.incumbent = Some(vector[0].clone());
        }
    }
    fn refine(&mut self) {
        let f = self.fold;
        let caps: Values = self
            .axes
            .iter()
            .zip(&self.room)
            .map(|(&j, r)| r - &f.seed[j])
            .collect();
        let active = self
            .axes
            .iter()
            .enumerate()
            .filter_map(|(i, &j)| (self.high[0][j] > caps[i]).then_some(i))
            .collect();
        let mut lp = Relaxation {
            axes: &self.axes,
            fold: f,
            capacities: caps,
            active,
            records: IndexMap::new(),
            seeds: IndexSet::new(),
        };
        let low: Values = self.axes.iter().map(|&j| self.low[0][j].clone()).collect();
        let mut clock = std::time::Instant::now();
        let mut lap = |phase: &mut std::time::Duration| {
            *phase = clock.elapsed();
            clock = std::time::Instant::now();
        };
        let weights = lp.prices(&low, &self.high[0][0]);
        drop(lp.records);
        lap(&mut self.phases[0]);
        self.duals = weights
            .iter()
            .map(|w| Dual::new(f, &self.axes, &self.room, w))
            .collect();
        lap(&mut self.phases[1]);
        let inactive = lp.active.is_empty();
        let pairs = f.menus.len() > 1 && lp.active.len() >= 2;
        // A fingerprint only selects candidates. Replay the recorded moves
        // before declaring a cycle, including matches between different seeds.
        let fingerprint = |i: usize, a: usize| {
            let mut h = DefaultHasher::new();
            (i, a).hash(&mut h);
            h.finish()
        };
        let mut seen = HashMap::<u64, smallvec::SmallVec<[(usize, usize); 1]>>::new();
        let mut edits = vec![Vec::<(usize, usize)>::new(); lp.seeds.len()];
        let replay = |s: usize, steps: usize, edits: &[Vec<(usize, usize)>]| {
            let mut v = lp.seeds[s].clone();
            for &(i, a) in &edits[s][..steps] {
                v[i] = a;
            }
            v
        };
        let mut best_seed = None;
        let mut repair = Repair::new(f, &self.axes, &self.room);
        for (s, seed) in lp.seeds.iter().enumerate() {
            let mut price = Pricing::new(f, seed);
            if inactive && f.gaps(&price.vector).iter().all(|g| g <= &ZERO) {
                // The only seed already attains the unconstrained minimum.
                self.admit(&price.vector);
                lap(&mut self.phases[2]);
                return;
            }
            let mut hash = seed
                .iter()
                .enumerate()
                .fold(0, |h, (i, &a)| h ^ fingerprint(i, a));
            repair.gaps.clear();
            let mut dirty = 0;
            for step in 0..=2 * f.menus.len() {
                let candidates = seen.entry(hash).or_default();
                if candidates
                    .iter()
                    .any(|&(t, n)| replay(t, n, &edits) == price.chosen)
                {
                    break;
                }
                candidates.push((s, step));
                let gaps = f.gaps(&price.vector);
                if gaps.iter().all(|g| g <= &ZERO)
                    && self.incumbent.as_ref().is_none_or(|v| &price.vector[0] < v)
                {
                    self.incumbent = Some(price.vector[0].clone());
                    best_seed = Some((s, step));
                }
                if step == 2 * f.menus.len() {
                    break;
                }
                let Some((i, a)) = repair.fast(&gaps, &price.chosen, dirty) else {
                    break;
                };
                let old = price.chosen[i];
                dirty = i;
                price.change(f, i, a);
                hash ^= fingerprint(i, old) ^ fingerprint(i, a);
                edits[s].push((i, a));
            }
        }
        let chosen = best_seed
            .map(|(s, n)| replay(s, n, &edits))
            .or_else(|| f.case.baseline.clone());
        lap(&mut self.phases[2]);
        if let Some(mut seed) = chosen {
            if pairs {
                seed = self.repair_pairs(seed);
            }
            self.incumbent = None;
            self.admit(&f.price(&seed).vector);
        }
        lap(&mut self.phases[3]);
    }

    // Updating only the two changed menus preserves the loss, block, option
    // order and the exact sequence of charges to the pair probe budget.
    fn repair_pairs(&mut self, chosen: Vec<usize>) -> Vec<usize> {
        let f = self.fold;
        let mut price = Pricing::new(f, &chosen);
        let mut moves = BTreeSet::new();
        let keys = |i: usize, a: usize| {
            let m = &f.menus[i];
            m.iter()
                .enumerate()
                .filter(move |(k, _)| *k != a)
                .map(move |(k, o)| (&o.sums[0] - &m[a].sums[0], i, k))
        };
        for (i, &a) in chosen.iter().enumerate() {
            moves.extend(keys(i, a));
        }
        let mut probes_left = 1_000_000usize;
        for _ in 0..f.menus.len() {
            if self.incumbent.as_ref() != Some(&price.vector[0]) {
                break;
            }
            let gaps = f.gaps(&price.vector);
            let delta = |i: usize, k: usize, j: usize| {
                &f.menus[i][k].sums[j] - &f.menus[i][price.chosen[i]].sums[j]
            };
            let mut best = ZERO;
            let mut pair = None;
            let mut rows = moves.iter();
            'pairs: while let Some((loss, i, k)) = rows.next() {
                if loss >= &ZERO {
                    break;
                }
                for (other, block, option) in rows.clone() {
                    if probes_left == 0 {
                        break 'pairs;
                    }
                    probes_left -= 1;
                    let cost = loss + other;
                    if cost >= best {
                        break;
                    }
                    if i != block
                        && gaps.iter().zip(&self.axes).all(|(g, &j)| {
                            &(g + &delta(*i, *k, j)) + &delta(*block, *option, j) <= ZERO
                        })
                    {
                        best = cost;
                        pair = Some([(*i, *k), (*block, *option)]);
                    }
                }
            }
            let Some(changes) = pair else {
                break;
            };
            let prior = changes.map(|(i, _)| (i, price.chosen[i]));
            for (i, a) in changes {
                for key in keys(i, price.chosen[i]) {
                    moves.remove(&key);
                }
                moves.extend(keys(i, a));
                price.change(f, i, a);
            }
            let previous = self.incumbent.clone();
            self.admit(&price.vector);
            if self.incumbent == previous {
                for (i, a) in prior {
                    price.chosen[i] = a;
                }
                break;
            }
        }
        price.chosen
    }
    pub fn active(&self, mut upper: Values, ids: &Mask, i: usize) -> Vec<usize> {
        let f = self.fold;
        let extra = f.first_use(&(&self.unpaid[i] - (&self.unpaid[i] & ids)));
        upper = plus(&upper, &self.high[i]);
        upper[1] = &upper[1] + &extra[0];
        for (u, e) in upper[3..].iter_mut().zip(&extra[1..]) {
            *u = &*u + e;
        }
        self.axes
            .iter()
            .zip(&self.room)
            .filter_map(|(&j, r)| {
                let placement = j >= 3
                    && f.case.caps.placement.as_ref().is_some_and(|c| {
                        f.req
                            .placement
                            .at(j - 3, &(&upper[j] + &f.offset[j]), &self.peaks)
                            > c[j - 3]
                    });
                (upper[j] > *r || placement).then_some(j)
            })
            .collect()
    }
    pub fn fits(&self, s: &[Z], peaks: &[Z], i: usize) -> bool {
        let low = &self.low[i];
        self.axes
            .iter()
            .zip(&self.room)
            .all(|(&j, r)| &s[j] + &low[j] <= *r)
            && self.fold.case.caps.placement.as_ref().is_none_or(|c| {
                c.iter().enumerate().all(|(r, cap)| {
                    self.fold.req.placement.at(
                        r,
                        &(&(&s[r + 3] + &low[r + 3]) + &self.fold.offset[r + 3]),
                        peaks,
                    ) <= *cap
                })
            })
    }
    pub fn loses(&self, s: &[Z], i: usize, exit: usize) -> bool {
        let Some(best) = &self.incumbent else {
            return false;
        };
        let gap = &(&s[0] + &self.fold.offset[0]) - best;
        self.duals.iter().any(|d| {
            let initial = &(&d.den * &gap) + &d.suffix[i][exit];
            d.terms.iter().fold(initial, |v, (j, k)| &v + &(k * &s[*j])) > d.cap
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Budget, Request};
    use serde_json::json;

    // A small deterministic generator, so a failure names its seed.
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self, n: u64) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 33) % n
        }
        fn signed(&mut self, n: i128) -> i128 {
            self.next(2 * n as u64 + 1) as i128 - n
        }
    }

    fn request(rng: &mut Lcg, ranks: usize, scale: i128, count: u64) -> String {
        let blocks: Vec<_> = (0..count)
            .map(|i| {
                (0..2 + rng.next(4))
                    .map(|k| {
                        let mut amounts = vec![json!(rng.signed(4) * scale)];
                        amounts.extend((0..1 + ranks).map(|_| json!(rng.signed(5) * scale)));
                        json!({"assignment": [[format!("m{i}"), format!("f{k}")]], "amounts": amounts,
                               "phases": [rng.signed(6) * scale], "peaks": vec![0; 2 * ranks],
                               "needs": [], "entry": [0], "exit": [0]})
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        let caps: Vec<_> = (0..ranks)
            .map(|_| json!(rng.next(6) as i128 * scale))
            .collect();
        json!({
            "schema": "prismaquant.pact_solve.request.v1", "goal": "optimum",
            "limits": {"max_states": 100, "max_transitions": 100000, "max_dominance_checks": 100000, "use_lagrangian": true},
            "caps": {"wire": rng.next(8) as i128 * scale, "latency": rng.signed(8) * scale, "resident": caps, "placement": null},
            "placement": {"fixed": vec![0; ranks], "charge_activation": true, "non_step_peak": null},
            "blocks": blocks, "edges": [], "families": [], "prices": [], "fixed_ids": [], "fixed": vec![0; 1 + ranks],
            "weights": [[1, 1]], "checkpoints": [[[], [0]]], "tuple_extensions": 0, "baseline": null
        })
        .to_string()
    }

    #[test]
    fn unequal_menus_cross_clipping_and_feasibility_boundaries() {
        let mut req: Request = serde_json::from_str(&request(&mut Lcg(7), 1, 1, 5)).unwrap();
        let cases = req.cases().unwrap();
        let case = &cases[0];
        let mut f = Fold::new(&req, case, &mut Budget::new(&case.limits, ZERO)).unwrap();
        for (i, menu) in f.menus.iter_mut().enumerate() {
            menu.truncate(2);
            let size = if i == 0 { 1000 } else { 1 };
            for (k, o) in menu.iter_mut().enumerate() {
                let k = k as i128;
                o.sums = [k * (i as i128 + 1), size * k, size * (1 - k), 0]
                    .map(Z::Small)
                    .into();
            }
        }
        let mut chosen = vec![1; f.menus.len()];
        let mut repair = Repair::new(&f, &[1, 2], &zeros(2));
        assert_eq!(repair.leaves.len(), 2);
        let limits = [
            1100, 1000, 999, 40, 2, 1, 0, -1, -2, -40, -999, -1000, -1100,
        ];
        for wire in limits {
            for time in limits {
                let g = [wire, time].map(Z::Small);
                assert_eq!(repair.fast(&g, &chosen, 1), repair.exact(&g, &chosen));
                chosen[1] ^= 1;
            }
        }
    }

    #[test]
    fn fast_repair_picks_the_exact_move() {
        for seed in 0..400u64 {
            let mut rng = Lcg(seed);
            let ranks = 1 + rng.next(3) as usize;
            let scale = [1, 1, 3, 1 << 40, 1 << 100][rng.next(5) as usize];
            let count = 2 + rng.next(4);
            let mut req: Request =
                serde_json::from_str(&request(&mut rng, ranks, scale, count)).unwrap();
            let cases = req.cases().unwrap();
            req.validate().unwrap();
            let mut budget = Budget::new(&cases[0].limits, ZERO);
            let f = Fold::new(&req, &cases[0], &mut budget).unwrap();
            let bounds = Bounds::new(&f, false);
            let mut chosen = vec![0; f.menus.len()];
            let mut repair = Repair::new(&f, &bounds.axes, &bounds.room);
            for _ in 0..40 {
                let i = rng.next(chosen.len() as u64) as usize;
                chosen[i] = rng.next(f.menus[i].len() as u64) as usize;
                let mut gaps = f.gaps(&f.price(&chosen).vector);
                for g in &mut gaps {
                    // Mix true gaps with ties at zero, small offsets and values beyond i128.
                    *g = match rng.next(6) {
                        0 => ZERO,
                        1 => Z::Small(rng.signed(3) * scale),
                        2 if rng.next(8) == 0 => Z::from(I::from(i128::MAX) * 4),
                        _ => g.clone(),
                    };
                }
                let previous = repair.gaps.clone();
                for g in [&previous, &gaps].into_iter().filter(|v| !v.is_empty()) {
                    let expected = repair.exact(g, &chosen);
                    assert_eq!(repair.fast(g, &chosen, i), expected, "seed {seed}");
                }
            }
        }
    }
}
