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
            let sorted = compress(rows, j);
            for (r, c) in rows.iter().zip(&mut coordinates) {
                c[column] = sorted.binary_search(&r.coord(j)).unwrap() + 1;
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
        mut group: Vec<usize>,
        budget: &mut Budget,
        depth: usize,
    ) -> Result<Vec<usize>> {
        if group.len() < 2 {
            return Ok(group);
        }
        let mut right = group.split_off(group.len() / 2);
        let mut left = self.cdq(group, budget, depth)?;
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
    let common_peaks = rows.iter().all(|r| r.peaks == first.peaks);
    axes.extend(first.sums.len()..first.sums.len() + first.peaks.len());
    axes.retain(|&j| rows.iter().any(|r| r.coord(j) != first.coord(j)));
    let mut sweep =
        (common_peaks && (2..=3).contains(&axes.len())).then(|| Sweep::new(&rows, &axes));
    if axes.len() == 3
        && let Some(tree) = &mut sweep
    {
        tree.cdq((0..rows.len()).collect(), budget, depth)?;
    }
    let mut kept: Vec<Row> = Vec::new();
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
            .filter_map(|(i, (p, code))| {
                (!points[..i]
                    .iter()
                    .any(|(q, _)| (1..5).all(|j| q[j] <= p[j])))
                .then(|| BigUint::from(*code))
            })
            .collect();
        assert_eq!(expected.len(), 4001);
        let rows = points
            .into_iter()
            .rev()
            .map(|(p, code)| Row {
                sums: p[..3].iter().copied().map(Z::Small).collect(),
                peaks: p[3..].iter().copied().map(Z::Small).collect(),
                code: code.into(),
            })
            .collect();
        let mut budget = Budget::new(&limits, Z::Small(0));
        let kept = skyline(rows, vec![1, 2], &mut budget, 0, Some(0)).unwrap();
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
