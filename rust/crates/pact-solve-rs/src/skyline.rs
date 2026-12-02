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
// Compress before the sweep so each Fenwick node stores only reachable coordinates.
struct Grid {
    coordinates: Vec<[usize; 3]>,
    tree: Vec<Prefix>,
}
impl Grid {
    fn new(rows: &[Row], axes: &[usize]) -> Self {
        let mut coordinates = vec![[1; 3]; rows.len()];
        for (column, &j) in (3 - axes.len()..3).zip(axes) {
            let sorted = compress(rows, j);
            for (r, c) in rows.iter().zip(&mut coordinates) {
                c[column] = sorted.binary_search(&r.coord(j)).unwrap() + 1;
            }
        }
        let nx = coordinates.iter().map(|c| c[0]).max().unwrap();
        let mut keys = vec![Vec::new(); nx + 1];
        for &[mut x, y, _] in &coordinates {
            while x <= nx {
                keys[x].push(y);
                x += lowbit(x);
            }
        }
        Self {
            coordinates,
            tree: keys.into_iter().map(Prefix::new).collect(),
        }
    }
    fn dominated(&mut self, i: usize) -> bool {
        let [x, y, z] = self.coordinates[i];
        let mut j = x;
        while j > 0 {
            if self.tree[j].admits(y, z) {
                return true;
            }
            j -= lowbit(j);
        }
        j = x;
        while j < self.tree.len() {
            self.tree[j].insert(y, z);
            j += lowbit(j);
        }
        false
    }
}
pub fn skyline(
    mut rows: Vec<Row>,
    mut axes: Vec<usize>,
    budget: &mut Budget,
    depth: usize,
    prior: Option<usize>,
) -> Result<Vec<Row>> {
    rows.sort_unstable();
    let Some(first) = rows.first() else {
        return Ok(rows);
    };
    axes.extend(first.sums.len()..first.sums.len() + first.peaks.len());
    axes.retain(|&j| rows.iter().any(|r| r.coord(j) != first.coord(j)));
    let mut grid = (2..=3)
        .contains(&axes.len())
        .then(|| Grid::new(&rows, &axes));
    let mut kept: Vec<Row> = Vec::new();
    for (i, row) in rows.into_iter().enumerate() {
        let dominated = match axes.as_slice() {
            [] => !kept.is_empty(),
            [j] => kept.last().is_some_and(|p| p.coord(*j) <= row.coord(*j)),
            [_, _] | [_, _, _] => {
                if axes.len() == 3 {
                    budget.compare(depth)?;
                }
                grid.as_mut().unwrap().dominated(i)
            }
            _ => {
                let mut found = false;
                for old in &kept {
                    budget.compare(depth)?;
                    if axes.iter().all(|&j| old.coord(j) <= row.coord(j)) {
                        found = true;
                        break;
                    }
                }
                found
            }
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
            code: i.into(),
            peaks: Values::new(),
        })
        .collect();
        let codes: Vec<_> = skyline(rows, vec![1, 2, 3], &mut budget, 0, Some(0))
            .unwrap()
            .into_iter()
            .map(|r| r.code)
            .collect();
        assert_eq!(codes, vec![1u32.into(), 0u32.into(), 3u32.into()]);
        assert_eq!(budget.stats.dominance_checks, 5);
    }
}
