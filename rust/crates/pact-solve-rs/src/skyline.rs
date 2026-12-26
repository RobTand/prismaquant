//! Sweep the canonical loss order. Prefix minima include ties.
use crate::{
    integer::{Values, Z},
    model::Budget,
};
use anyhow::Result;
use std::{cmp::Ordering, rc::Rc};

// Each run owns disjoint bits in a word, from most to least significant.
// Rows at one depth have the same tree shape, even for zero digits.
#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub enum Code {
    Digit(usize),
    Split(Rc<[Code; 2]>),
}
type Words = [(usize, usize)];
impl Code {
    pub fn set_many(&self, lo: usize, hi: usize, words: &Words) -> Self {
        if words.is_empty() {
            return self.clone();
        }
        let [left, right] = match self {
            Self::Digit(v) if hi == lo + 1 => return Self::Digit(v | words[0].1),
            Self::Digit(_) => &[Self::Digit(0), Self::Digit(0)],
            Self::Split(pair) => pair.as_ref(),
        };
        let mid = (lo + hi) / 2;
        let (a, b) = words.split_at(words.partition_point(|w| w.0 < mid));
        Self::Split(Rc::new([
            left.set_many(lo, mid, a),
            right.set_many(mid, hi, b),
        ]))
    }
    pub fn compare(&self, other: &Self, lo: usize, hi: usize, a: &Words, b: &Words) -> Ordering {
        if a.is_empty() {
            return self.cmp(other);
        }
        match (self, other) {
            (Self::Digit(x), Self::Digit(y)) if hi == lo + 1 => (x | a[0].1).cmp(&(y | b[0].1)),
            (Self::Split(x), Self::Split(y)) if !Rc::ptr_eq(x, y) => {
                let mid = (lo + hi) / 2;
                let n = a.partition_point(|w| w.0 < mid);
                x[0].compare(&y[0], lo, mid, &a[..n], &b[..n])
                    .then_with(|| x[1].compare(&y[1], mid, hi, &a[n..], &b[n..]))
            }
            _ => a.cmp(b),
        }
    }
    pub fn digits(&self, out: &mut [usize]) {
        match self {
            Self::Digit(v) => out.fill(*v),
            Self::Split(pair) => {
                let (left, right) = out.split_at_mut(out.len() / 2);
                pair[0].digits(left);
                pair[1].digits(right);
            }
        }
    }
}

#[derive(Eq, PartialEq, Ord, PartialOrd)]
pub struct Row {
    pub sums: Values,
    pub code: Code,
    pub peaks: Rc<Values>,
    pub choice: usize,
}
impl Row {
    fn coord(&self, j: usize) -> &Z {
        self.sums
            .get(j)
            .unwrap_or_else(|| &self.peaks[j - self.sums.len()])
    }
}
fn lowbit(i: usize) -> usize {
    i & i.wrapping_neg()
}
// One inclusive (y, z) prefix minimum. Only touched cells need to be reset between CDQ cuts.
struct Sweep {
    coordinates: Vec<[usize; 3]>,
    minima: Vec<usize>,
    touched: Vec<usize>,
    dropped: Vec<bool>,
}
impl Sweep {
    fn new(rows: &[Row], axes: &[usize]) -> Self {
        let mut coordinates = vec![[0; 3]; rows.len()];
        for (column, &j) in (3 - axes.len()..3).zip(axes) {
            let mut sorted: Vec<_> = rows.iter().map(|r| r.coord(j)).zip(0usize..).collect();
            sorted.sort_unstable_by_key(|x| x.0);
            for (rank, ties) in sorted.chunk_by(|a, b| a.0 == b.0).enumerate() {
                for &(_, i) in ties {
                    coordinates[i][column] = rank + 1;
                }
            }
        }
        let height = coordinates.iter().map(|c| c[1]).max().unwrap();
        Self {
            coordinates,
            minima: vec![usize::MAX; height + 1],
            touched: Vec::new(),
            dropped: vec![false; rows.len()],
        }
    }
    fn admits(&self, row: usize) -> bool {
        let [_, mut y, z] = self.coordinates[row];
        while y > 0 {
            if self.minima[y] <= z {
                return true;
            }
            y -= lowbit(y);
        }
        false
    }
    fn insert(&mut self, row: usize) {
        let [_, mut y, z] = self.coordinates[row];
        while y < self.minima.len() {
            if self.minima[y] == usize::MAX {
                self.touched.push(y);
            }
            self.minima[y] = self.minima[y].min(z);
            y += lowbit(y);
        }
    }
    // Split the same canonical survivors as the reference. Each right row queries a nonempty left half.
    fn cdq(
        &mut self,
        mut ids: Vec<usize>,
        budget: &mut Budget,
        depth: usize,
    ) -> Result<Vec<usize>> {
        if ids.len() < 2 {
            return Ok(ids);
        }
        let mut right = ids.split_off(ids.len() / 2);
        let mut left = self.cdq(ids, budget, depth)?;
        let mut by_x = left.clone();
        by_x.sort_unstable_by_key(|&r| self.coordinates[r][0]);
        let mut queries = right.clone();
        queries.sort_unstable_by_key(|&r| self.coordinates[r][0]);
        let mut pos = 0;
        for r in queries {
            while pos < by_x.len() && self.coordinates[by_x[pos]][0] <= self.coordinates[r][0] {
                self.insert(by_x[pos]);
                pos += 1;
            }
            budget.compare(depth)?;
            self.dropped[r] = self.admits(r);
        }
        for cell in self.touched.drain(..) {
            self.minima[cell] = usize::MAX;
        }
        right.retain(|&r| !self.dropped[r]);
        left.extend(self.cdq(right, budget, depth)?);
        Ok(left)
    }
}

// Each bit identifies one retained predecessor. An inclusive prefix on each axis
// leaves exactly the bits whose rows dominate the query on that axis.
const WIDTH: usize = u64::BITS as usize;
struct Batch(Vec<Vec<(usize, u64)>>);

impl Batch {
    fn new(rows: &[Row], axes: &[usize]) -> Self {
        let mut columns = Vec::with_capacity(axes.len());
        for &j in axes {
            let mut column: Vec<_> = (0..WIDTH).map(|i| (i, 1u64 << i)).collect();
            column.sort_unstable_by_key(|&(i, _)| rows[i].coord(j));
            let mut prefix = 0;
            for (_, bits) in &mut column {
                prefix |= *bits;
                *bits = prefix;
            }
            columns.push(column);
        }
        Self(columns)
    }

    fn dominates(&self, rows: &[Row], axes: &[usize], row: &Row) -> bool {
        let mut possible = u64::MAX;
        for (&j, column) in axes.iter().zip(&self.0) {
            let end = column.partition_point(|&(i, _)| rows[i].coord(j) <= row.coord(j));
            if end == 0 {
                return false;
            }
            possible &= column[end - 1].1;
            if possible == 0 {
                return false;
            }
        }
        true
    }
}

fn dominated(
    row: &Row,
    kept: &[Row],
    axes: &[usize],
    batches: &mut Vec<Batch>,
    budget: &mut Budget,
    depth: usize,
) -> Result<bool> {
    // Charge each indexed query and each unindexed pair to the same global budget.
    let (chunks, tail) = kept.as_chunks::<WIDTH>();
    for (i, rows) in chunks.iter().enumerate() {
        budget.compare(depth)?;
        if i == batches.len() {
            batches.push(Batch::new(rows, axes));
        }
        if batches[i].dominates(rows, axes, row) {
            return Ok(true);
        }
    }
    for old in tail {
        budget.compare(depth)?;
        if axes.iter().all(|&j| old.coord(j) <= row.coord(j)) {
            return Ok(true);
        }
    }
    Ok(false)
}

pub fn skyline(
    mut rows: Vec<Row>,
    mut axes: Vec<usize>,
    budget: &mut Budget,
    depth: usize,
    prior: Option<usize>,
    compare: impl Fn(&Row, &Row) -> Ordering,
) -> Result<Vec<Row>> {
    rows.sort_unstable_by(compare);
    let Some(first) = rows.first() else {
        return Ok(rows);
    };
    let common_peaks = rows.iter().all(|r| r.peaks == first.peaks);
    if !common_peaks {
        axes.extend(first.sums.len()..first.sums.len() + first.peaks.len());
    }
    axes.retain(|&j| rows.iter().any(|r| r.coord(j) != first.coord(j)));
    let mut sweep =
        (common_peaks && (2..=3).contains(&axes.len())).then(|| Sweep::new(&rows, &axes));
    if axes.len() == 3
        && let Some(tree) = &mut sweep
    {
        tree.cdq((0..rows.len()).collect(), budget, depth)?;
    }
    let mut kept: Vec<Row> = Vec::new();
    let mut batches = Vec::new();
    for (i, row) in rows.into_iter().enumerate() {
        let dominated = match axes.as_slice() {
            [] => !kept.is_empty(),
            [j] if common_peaks => kept.last().is_some_and(|p| p.coord(*j) <= row.coord(*j)),
            [_, _] if common_peaks => {
                let tree = sweep.as_mut().unwrap();
                let dominated = tree.admits(i);
                if !dominated {
                    tree.insert(i);
                }
                dominated
            }
            [_, _, _] if common_peaks => sweep.as_ref().unwrap().dropped[i],
            _ => dominated(&row, &kept, &axes, &mut batches, budget, depth)?,
        };
        if !dominated {
            if let Some(base) = prior {
                budget.retain(base + kept.len() + 1, depth)?;
            }
            kept.push(row);
        }
    }
    Ok(kept)
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Limits;

    #[test]
    fn large_fallback_matches_all_pairs_in_canonical_order() {
        let limits = Limits {
            max_states: 100_000,
            max_transitions: Z::Small(8_000_000),
            max_dominance_checks: 8_000_000,
            use_lagrangian: false,
        };
        // Each trade has a different minimum on the last two axes.
        let mut points: Vec<_> = (0..4001i128)
            .map(|i| ([i % 41, i % 13, i % 7, i, 4000 - i], i as usize))
            .collect();
        points.extend([(points[0].0, 4001), ([42, 13, 7, 1234, 2766], 4002)]);
        points.sort_unstable();
        let expected: Vec<_> = points
            .iter()
            .enumerate()
            .filter(|&(i, (p, _))| {
                !points[..i]
                    .iter()
                    .any(|(q, _)| (1..5).all(|j| q[j] <= p[j]))
            })
            .map(|(_, (_, code))| Code::Digit(*code))
            .collect();
        assert_eq!(expected.len(), 4001);
        let rows = points
            .into_iter()
            .rev()
            .map(|(p, code)| Row {
                sums: p[..3].iter().copied().map(Z::Small).collect(),
                peaks: Rc::new(p[3..].iter().copied().map(Z::Small).collect()),
                choice: 0,
                code: Code::Digit(code),
            })
            .collect();
        let mut budget = Budget::new(&limits, Z::Small(0));
        let kept = skyline(rows, vec![1, 2], &mut budget, 0, Some(0), Row::cmp).unwrap();
        assert_eq!(
            kept.into_iter().map(|r| r.code).collect::<Vec<_>>(),
            expected
        );
    }

    #[test]
    fn inclusive_prefix_keeps_crossing_points_and_first_witness() {
        let limits = Limits {
            max_states: 10,
            max_transitions: Z::Small(100),
            max_dominance_checks: 8,
            use_lagrangian: false,
        };
        let mut budget = Budget::new(&limits, Z::Small(0));
        let rows = [
            [0, 3, 0, 2],
            [0, 0, 3, 1],
            [1, 3, 3, 2],
            [1, 0, 0, 3],
            [1, 0, 0, 3],
        ]
        .into_iter()
        .enumerate()
        .map(|(i, v)| Row {
            sums: v.into_iter().map(Z::Small).collect(),
            code: Code::Digit(i),
            peaks: Rc::default(),
            choice: 0,
        })
        .collect();
        let codes: Vec<_> = skyline(rows, vec![1, 2, 3], &mut budget, 0, Some(0), Row::cmp)
            .unwrap()
            .into_iter()
            .map(|r| r.code)
            .collect();
        assert_eq!(codes, [1, 0, 3].map(Code::Digit));
        assert_eq!(budget.stats.dominance_checks, 5);
    }
}
