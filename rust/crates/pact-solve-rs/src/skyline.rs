//! Sweep the canonical loss order. Prefix minima include ties.
use crate::{
    integer::{Values, Z},
    model::Budget,
};
use anyhow::Result;
use num::BigUint;

#[derive(Eq, PartialEq, Ord, PartialOrd)]
pub struct Row {
    pub sums: Values,
    pub code: BigUint,
    pub peaks: Values,
}
impl Row {
    fn coord(&self, j: usize) -> &Z {
        if j < self.sums.len() {
            &self.sums[j]
        } else {
            &self.peaks[j - self.sums.len()]
        }
    }
}
fn lowbit(i: usize) -> usize {
    i & i.wrapping_neg()
}
fn compress(rows: &[Row], j: usize) -> Vec<&Z> {
    let mut v: Vec<_> = rows.iter().map(|r| r.coord(j)).collect();
    v.sort_unstable();
    v.dedup();
    v
}
struct Prefix {
    keys: Vec<usize>,
    minima: Vec<usize>,
}
impl Prefix {
    fn new(mut keys: Vec<usize>) -> Self {
        keys.sort_unstable();
        keys.dedup();
        let minima = vec![usize::MAX; keys.len() + 1];
        Self { keys, minima }
    }
    fn admits(&self, y: usize, z: usize) -> bool {
        let mut i = self.keys.partition_point(|v| *v <= y);
        while i > 0 {
            if self.minima[i] <= z {
                return true;
            }
            i -= lowbit(i);
        }
        false
    }
    fn insert(&mut self, y: usize, z: usize) {
        let mut i = self.keys.binary_search(&y).unwrap() + 1;
        while i < self.minima.len() {
            self.minima[i] = self.minima[i].min(z);
            i += lowbit(i);
        }
    }
}
// Store compressed integer coordinates and minima in contiguous buffers per Fenwick node.
fn prefix_sweep(
    rows: &[Row],
    axes: &[usize],
    budget: &mut Budget,
    depth: usize,
) -> Result<Vec<bool>> {
    let ranks: Vec<Vec<_>> = axes
        .iter()
        .map(|&j| {
            let sorted = compress(rows, j);
            rows.iter()
                .map(|r| sorted.binary_search(&r.coord(j)).unwrap() + 1)
                .collect()
        })
        .collect();
    let (y, z) = (&ranks[axes.len() - 2], &ranks[axes.len() - 1]);
    let x = if axes.len() == 3 {
        &ranks[0]
    } else {
        &vec![1; rows.len()]
    };
    let nx = *x.iter().max().unwrap();
    let mut keys = vec![Vec::new(); nx + 1];
    for (&mut_x, &v) in x.iter().zip(y) {
        let mut j = mut_x;
        while j <= nx {
            keys[j].push(v);
            j += lowbit(j);
        }
    }
    let mut tree: Vec<_> = keys.into_iter().map(Prefix::new).collect();
    let mut keep = Vec::with_capacity(rows.len());
    for ((&x, &y), &z) in x.iter().zip(y).zip(z) {
        if axes.len() == 3 {
            budget.compare(depth)?;
        }
        let mut j = x;
        let mut dominated = false;
        while j > 0 {
            if tree[j].admits(y, z) {
                dominated = true;
                break;
            }
            j -= lowbit(j);
        }
        keep.push(!dominated);
        if !dominated {
            j = x;
            while j <= nx {
                tree[j].insert(y, z);
                j += lowbit(j);
            }
        }
    }
    Ok(keep)
}
pub fn skyline(
    mut rows: Vec<Row>,
    mut axes: Vec<usize>,
    budget: &mut Budget,
    depth: usize,
) -> Result<Vec<Row>> {
    rows.sort_unstable();
    if rows.len() < 2 {
        return Ok(rows);
    }
    let first = &rows[0];
    axes.extend(first.sums.len()..first.sums.len() + first.peaks.len());
    axes.retain(|&j| rows.iter().any(|r| r.coord(j) != first.coord(j)));
    match axes.as_slice() {
        [] => {
            rows.truncate(1);
        }
        [j] => {
            let mut best = None;
            rows.retain(|r| {
                let v = r.coord(*j);
                if best.as_ref().is_none_or(|b| v < b) {
                    best = Some(v.clone());
                    true
                } else {
                    false
                }
            });
        }
        [_, _] | [_, _, _] => {
            let mut keep = prefix_sweep(&rows, &axes, budget, depth)?.into_iter();
            rows.retain(|_| keep.next().unwrap());
        }
        _ => {
            let mut kept: Vec<Row> = Vec::new();
            'candidate: for row in rows {
                for old in &kept {
                    budget.compare(depth)?;
                    if axes.iter().all(|&j| old.coord(j) <= row.coord(j)) {
                        continue 'candidate;
                    }
                }
                kept.push(row);
            }
            return Ok(kept);
        }
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Counters, Limits};
    #[test]
    fn inclusive_prefix_keeps_crossing_points_and_first_witness() {
        let limits = Limits {
            max_states: 10,
            max_transitions: 100,
            max_dominance_checks: 8,
            use_lagrangian: false,
        };
        let mut budget = Budget {
            limits: &limits,
            stats: Counters::default(),
        };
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
            code: i.into(),
            peaks: Values::new(),
        })
        .collect();
        let codes: Vec<_> = skyline(rows, vec![1, 2, 3], &mut budget, 0)
            .unwrap()
            .into_iter()
            .map(|r| r.code)
            .collect();
        assert_eq!(codes, vec![1u32.into(), 0u32.into(), 3u32.into()]);
        assert_eq!(budget.stats.dominance_checks, 5);
    }
}
