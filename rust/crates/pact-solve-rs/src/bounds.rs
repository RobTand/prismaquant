//! Exact prices for the continuous menu relaxation and conditional suffix bounds.
use crate::{
    integer::{Values, Z, ZERO, plus, zeros},
    model::{Fold, Mask, maxima, minima},
};
use indexmap::{IndexMap, IndexSet};
use num::{BigInt as I, BigRational as Q, Integer, One, Signed, ToPrimitive, Zero};
use std::collections::HashSet;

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

struct Relaxation<'a> {
    // Integer columns are [loss, capped resources in axis order].
    menus: Vec<Vec<Vec<I>>>,
    fold: &'a Fold<'a>,
    capacities: Vec<I>,
    active: Vec<usize>,
    records: IndexMap<Weights, (Q, Vec<usize>)>,
    seeds: IndexSet<Vec<usize>>,
}
impl Relaxation<'_> {
    fn evaluate(&mut self, w: &Weights) -> Vec<usize> {
        if let Some((_, c)) = self.records.get(w) {
            return c.clone();
        }
        let (den, k) = coefficients(w);
        let mut value = I::zero();
        let mut chosen = Vec::new();
        for (i, menu) in self.menus.iter().enumerate() {
            let (v, _, a) = menu
                .iter()
                .enumerate()
                .map(|(a, o)| {
                    (
                        &den * &o[0] + k.iter().zip(&o[1..]).map(|(k, z)| k * z).sum::<I>(),
                        &self.fold.menus[i][a].code,
                        a,
                    )
                })
                .min()
                .unwrap();
            value += v;
            chosen.push(a);
        }
        value -= k
            .iter()
            .zip(&self.capacities)
            .map(|(w, c)| w * c)
            .sum::<I>();
        self.seeds.insert(chosen.clone());
        self.records
            .insert(w.clone(), (Q::new(value, den), chosen.clone()));
        chosen
    }
    fn axis_price(&mut self, weights: &Weights, j: usize) -> Weights {
        let mut w = weights.clone();
        w[j] = Q::zero();
        let (den, k) = coefficients(&w);
        let mut changes = Vec::new();
        let mut used = I::zero();
        for m in &self.menus {
            let mut lines: Vec<_> = m
                .iter()
                .map(|o| {
                    (
                        -&o[j + 1],
                        &den * &o[0] + k.iter().zip(&o[1..]).map(|(k, v)| k * v).sum::<I>(),
                    )
                })
                .collect();
            lines.sort();
            let mut hull: Vec<(I, I, Q)> = Vec::new();
            for (neg, base) in lines {
                let slope = -neg;
                if hull.last().is_some_and(|l| l.0 == slope) {
                    continue;
                }
                let mut start = Q::zero();
                while let Some((old, prev, at)) = hull.last() {
                    start = Q::new(&base - prev, &den * (old - &slope));
                    if &start > at {
                        break;
                    }
                    hull.pop();
                }
                if hull.is_empty() {
                    start = Q::zero();
                }
                hull.push((slope, base, start));
            }
            used += &hull[0].0;
            changes.extend(hull.windows(2).map(|p| (p[1].2.clone(), &p[1].0 - &p[0].0)));
        }
        changes.sort();
        let mut price = Q::zero();
        for (at, delta) in changes {
            if used <= self.capacities[j] {
                break;
            }
            price = at;
            used += delta;
        }
        w[j] = if k.iter().any(|z| !z.is_zero()) {
            limited(price)
        } else {
            price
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
                    self.menus
                        .iter()
                        .zip(&selected)
                        .map(|(m, k)| &m[*k][j])
                        .sum::<I>()
                };
                let mut col = vec![Q::one()];
                col.extend(
                    self.active
                        .iter()
                        .map(|&a| Q::from_integer(sum(a + 1) - &self.capacities[a])),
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
            let factors = units(active.iter().map(|&j| &self.capacities[j] - low[j].big()));
            let terms: Vec<_> = active.iter().copied().zip(factors).collect();
            for selected in terms
                .iter()
                .map(std::slice::from_ref)
                .chain(std::iter::once(terms.as_slice()))
            {
                let seed = self
                    .menus
                    .iter()
                    .enumerate()
                    .map(|(i, m)| {
                        m.iter()
                            .enumerate()
                            .map(|(a, o)| {
                                (
                                    selected.iter().map(|(j, k)| k * &o[j + 1]).sum::<I>(),
                                    &o[0],
                                    &self.fold.menus[i][a].code,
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

// One greedy step cuts the capped excess at the least loss per unit, ties to (after, block, code,
// option). `exact` states that rule in rationals. `fast` ranks the same candidates in i128 and f64,
// then decides in rationals every candidate the floats cannot separate, so both pick the same move.
struct Repair<'a> {
    fold: &'a Fold<'a>,
    axes: Vec<usize>,
    factors: Vec<I>,
    table: Option<Table>,
    scale: Option<Vec<f64>>,
}

// Option losses and capped axis sums in option order, all within BOUND. Block i owns
// options start[i]..start[i + 1]. A sum of three such values cannot leave i128.
struct Table {
    start: Vec<usize>,
    loss: Vec<i128>,
    sums: Vec<i128>,
    width: usize,
    // Per axis: the largest sum minus the smallest, the most any move can add.
    spread: Vec<i128>,
}
const BOUND: u128 = 1 << 124;

// A float sum of k <= 1000 rounded products of `float` values is within (k + 8) * 2^-53 < 1e-12
// of its terms' size.
const SLACK: f64 = 1e-12;

// Within 6 * 2^-53 of x. A plain i128 cast calls a slow software routine.
fn float(x: i128) -> f64 {
    match i64::try_from(x) {
        Ok(v) => v as f64,
        Err(_) => (x >> 64) as i64 as f64 * 18_446_744_073_709_551_616.0 + x as u64 as f64,
    }
}

fn small(z: &Z) -> Option<i128> {
    match z {
        Z::Small(n) if n.unsigned_abs() <= BOUND => Some(*n),
        _ => None,
    }
}

impl Table {
    fn new(fold: &Fold, axes: &[usize]) -> Option<Self> {
        let mut t = Table {
            start: vec![0],
            loss: vec![],
            sums: vec![],
            width: axes.len(),
            spread: vec![],
        };
        for menu in &fold.menus {
            for o in menu {
                t.loss.push(small(&o.sums[0])?);
                for &j in axes {
                    t.sums.push(small(&o.sums[j])?);
                }
            }
            t.start.push(t.loss.len());
        }
        t.spread = (0..t.width)
            .map(|j| {
                let column = || t.sums.iter().skip(j).step_by(t.width);
                column().max().unwrap_or(&0) - column().min().unwrap_or(&0)
            })
            .collect();
        (axes.len() <= 1000).then_some(t)
    }
    fn row(&self, o: usize) -> &[i128] {
        &self.sums[o * self.width..(o + 1) * self.width]
    }
}

impl<'a> Repair<'a> {
    fn new(fold: &'a Fold<'a>, axes: &[usize], room: &[Z]) -> Self {
        let factors = units(room.iter().map(Z::big));
        let scale = factors
            .iter()
            .map(|k| k.to_f64().filter(|x| x.is_finite() && *x > 0.0))
            .collect();
        Self {
            fold,
            axes: axes.to_vec(),
            factors,
            table: Table::new(fold, axes),
            scale,
        }
    }

    // The excess the move from `base` to `sums` removes: sum of factor * (max(g, 0) - max(g + sums - base, 0)).
    fn cut(&self, gaps: &[i128], sums: &[i128], base: &[i128]) -> I {
        let pos = |v: I| v.max(I::zero());
        (gaps.iter().zip(sums).zip(base).zip(&self.factors))
            .map(|(((&g, &s), &b), k)| (pos(I::from(g)) - pos(I::from(g) + s - b)) * k)
            .sum()
    }

    fn exact(&self, gaps: &[Z], chosen: &[usize]) -> Option<(usize, usize)> {
        let f = self.fold;
        let excess: I = gaps
            .iter()
            .zip(&self.factors)
            .map(|(g, k)| g.max(&ZERO).big() * k)
            .sum();
        let mut best = None;
        for (i, (menu, &old)) in f.menus.iter().zip(chosen).enumerate() {
            let base = &menu[old].sums;
            for (a, o) in menu.iter().enumerate() {
                let after: I = gaps
                    .iter()
                    .zip(&self.axes)
                    .zip(&self.factors)
                    .map(|((g, &j), k)| (&(g + &o.sums[j]) - &base[j]).max(ZERO).big() * k)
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

    // None asks for the exact rule: a price outside BOUND or a factor outside f64.
    fn fast(&self, gaps: &[Z], chosen: &[usize]) -> Option<Option<(usize, usize)>> {
        let t = self.table.as_ref()?;
        let g: Vec<i128> = gaps.iter().map(small).collect::<Option<_>>()?;
        let code = |i: usize, a: usize| &self.fold.menus[i][a].code;
        // An axis that no move can take over its cap has no excess and cuts none.
        let live: Vec<usize> = (0..t.width).filter(|&j| g[j] + t.spread[j] > 0).collect();
        let blocks =
            || (0..chosen.len()).map(|i| (i, t.start[i], t.start[i + 1], t.start[i] + chosen[i]));
        if g.iter().all(|&x| x <= 0) {
            // Feasible: only a move that stays within every cap and lowers the loss qualifies.
            let mut best: Option<(i128, usize, usize)> = None;
            for (i, first, end, old) in blocks() {
                let base = t.row(old);
                for o in first..end {
                    let (loss, a) = (t.loss[o] - t.loss[old], o - first);
                    let fits = || live.iter().all(|&j| g[j] + t.row(o)[j] - base[j] <= 0);
                    let wins = |(l, bi, ba): (i128, usize, usize)| {
                        (loss, i)
                            .cmp(&(l, bi))
                            .then_with(|| code(i, a).cmp(code(bi, ba)))
                            .then(a.cmp(&ba))
                            .is_lt()
                    };
                    if loss < 0 && fits() && best.is_none_or(wins) {
                        best = Some((loss, i, a));
                    }
                }
            }
            return Some(best.map(|(_, i, a)| (i, a)));
        }
        let scale = self.scale.as_ref()?;
        let over: Vec<i128> = g.iter().map(|&x| x.max(0)).collect();
        let mut band = Vec::new();
        let mut ceiling = f64::INFINITY;
        for (i, first, end, old) in blocks() {
            let base = t.row(old);
            for o in first..end {
                let (mut cut, mut size) = (0f64, 0f64);
                let row = t.row(o);
                for &j in &live {
                    let r = over[j] - (g[j] + row[j] - base[j]).max(0);
                    if r != 0 {
                        let term = scale[j] * float(r);
                        cut += term;
                        size += term.abs();
                    }
                }
                // No axis moves, so after == excess.
                if size == 0.0 {
                    continue;
                }
                let err = size * SLACK;
                if !err.is_finite() {
                    return None;
                }
                let (exact, cut, rel) = if cut.abs() > err * 1e6 {
                    if cut < 0.0 {
                        continue;
                    }
                    (None, cut, err / cut)
                } else {
                    let x = self.cut(&g, t.row(o), base);
                    if !x.is_positive() {
                        continue;
                    }
                    let v = x.to_f64().filter(|v| v.is_finite())?;
                    (Some(x), v, SLACK)
                };
                let loss = t.loss[o] - t.loss[old];
                let merit = float(loss) / cut;
                let width = merit.abs() * (2.0 * rel + SLACK);
                if !(merit + width).is_finite() {
                    return None;
                }
                // The ceiling only falls, so a candidate above it now stays above it.
                if merit - width <= ceiling {
                    ceiling = ceiling.min(merit + width);
                    band.push((merit - width, i, o, loss, exact));
                }
            }
        }
        let excess: I = g
            .iter()
            .zip(&self.factors)
            .map(|(&g, k)| I::from(g.max(0)) * k)
            .sum();
        Some(
            band.into_iter()
                .filter(|c| c.0 <= ceiling)
                .map(|(_, i, o, loss, exact)| {
                    let cut = exact
                        .unwrap_or_else(|| self.cut(&g, t.row(o), t.row(t.start[i] + chosen[i])));
                    let after = &excess - &cut;
                    let a = o - t.start[i];
                    (Q::new(I::from(loss), cut), after, i, code(i, a), a)
                })
                .min()
                .map(|(.., i, _, a)| (i, a)),
        )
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
    fn new(f: &Fold, axes: &[usize], room: &[Z], w: &Weights) -> Self {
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
        let mut d = Self {
            den: den.into(),
            terms,
            cap,
            suffix: vec![vec![]; f.menus.len() + 1],
        };
        let time: Z = k[1].clone().into();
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
        let peaks = maxima(f.menus.iter().flatten().map(|o| &o.peaks));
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
        let caps: Vec<_> = self
            .axes
            .iter()
            .zip(&self.room)
            .map(|(&j, r)| (r - &f.seed[j]).big())
            .collect();
        let active = self
            .axes
            .iter()
            .enumerate()
            .filter_map(|(i, &j)| (self.high[0][j].big() > caps[i]).then_some(i))
            .collect();
        let menus = f
            .menus
            .iter()
            .map(|m| {
                m.iter()
                    .map(|o| {
                        std::iter::once(o.sums[0].big())
                            .chain(self.axes.iter().map(|&j| o.sums[j].big()))
                            .collect()
                    })
                    .collect()
            })
            .collect();
        let mut lp = Relaxation {
            menus,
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
        lap(&mut self.phases[0]);
        self.duals = weights
            .iter()
            .map(|w| Dual::new(f, &self.axes, &self.room, w))
            .collect();
        lap(&mut self.phases[1]);
        let repair = Repair::new(f, &self.axes, &self.room);
        let mut seen = HashSet::new();
        let mut best_seed = f.case.baseline.clone();
        for mut chosen in lp.seeds {
            for step in 0..=2 * f.menus.len() {
                if !seen.insert(chosen.clone()) {
                    break;
                }
                let vector = f.price(&chosen).vector;
                let previous = self.incumbent.clone();
                self.admit(&vector);
                if self.incumbent != previous {
                    best_seed = Some(chosen.clone());
                }
                if step == 2 * f.menus.len() {
                    break;
                }
                let gaps = f.gaps(&vector);
                let next = repair.fast(&gaps, &chosen);
                match next.unwrap_or_else(|| repair.exact(&gaps, &chosen)) {
                    Some((i, a)) => chosen[i] = a,
                    None => break,
                }
            }
        }
        lap(&mut self.phases[2]);
        if f.menus.len() > 1
            && lp.active.len() >= 2
            && let Some(chosen) = best_seed
        {
            self.repair_pairs(chosen);
        }
        lap(&mut self.phases[3]);
    }

    // A pair can exchange scarce resources even when neither single change fits.
    // Only a feasible signed reprice can lower the incumbent used by the proof.
    fn repair_pairs(&mut self, mut chosen: Vec<usize>) {
        let f = self.fold;
        let mut probes_left = 1_000_000usize;
        for _ in 0..f.menus.len() {
            let vector = f.price(&chosen).vector;
            if self.incumbent.as_ref() != Some(&vector[0]) {
                break;
            }
            let gaps = f.gaps(&vector);
            let mut moves = Vec::new();
            for (i, (m, &a)) in f.menus.iter().zip(&chosen).enumerate() {
                for (k, o) in m.iter().enumerate().filter(|(k, _)| *k != a) {
                    moves.push((
                        &o.sums[0] - &m[a].sums[0],
                        i,
                        k,
                        self.axes
                            .iter()
                            .map(|&j| &o.sums[j] - &m[a].sums[j])
                            .collect::<Values>(),
                    ));
                }
            }
            moves.sort_unstable();
            let mut best = ZERO;
            let mut pair = None;
            'pairs: for (j, (loss, i, k, delta)) in moves.iter().enumerate() {
                if loss >= &ZERO {
                    break;
                }
                for (other, block, option, change) in &moves[j + 1..] {
                    if probes_left == 0 {
                        break 'pairs;
                    }
                    probes_left -= 1;
                    let cost = loss + other;
                    if cost >= best {
                        break;
                    }
                    if i != block
                        && gaps
                            .iter()
                            .zip(delta)
                            .zip(change)
                            .all(|((g, d), c)| &(g + d) + c <= ZERO)
                    {
                        best = cost;
                        pair = Some((*i, *k, *block, *option));
                    }
                }
            }
            let Some((i, k, j, a)) = pair else {
                break;
            };
            chosen[i] = k;
            chosen[j] = a;
            let verified = f.price(&chosen).vector;
            let previous = self.incumbent.clone();
            self.admit(&verified);
            if self.incumbent == previous {
                break;
            }
        }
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

    fn request(rng: &mut Lcg, ranks: usize, scale: i128) -> String {
        let blocks: Vec<_> = (0..2 + rng.next(4))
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
    fn fast_repair_picks_the_exact_move() {
        let (mut compared, mut fallback) = (0, 0);
        for seed in 0..400u64 {
            let mut rng = Lcg(seed);
            let ranks = 1 + rng.next(3) as usize;
            let scale = [1, 1, 3, 1 << 40, 1 << 100][rng.next(5) as usize];
            let mut req: Request = serde_json::from_str(&request(&mut rng, ranks, scale)).unwrap();
            let cases = req.cases().unwrap();
            req.validate().unwrap();
            let mut budget = Budget::new(&cases[0].limits, ZERO);
            let f = Fold::new(&req, &cases[0], &mut budget).unwrap();
            let bounds = Bounds::new(&f, false);
            let repair = Repair::new(&f, &bounds.axes, &bounds.room);
            for _ in 0..40 {
                let chosen: Vec<_> = f
                    .menus
                    .iter()
                    .map(|m| rng.next(m.len() as u64) as usize)
                    .collect();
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
                match repair.fast(&gaps, &chosen) {
                    Some(fast) => {
                        assert_eq!(fast, repair.exact(&gaps, &chosen), "seed {seed}");
                        compared += 1;
                    }
                    None => fallback += 1,
                }
            }
        }
        assert!(compared > 10_000 && fallback > 0, "{compared} {fallback}");
    }
}
