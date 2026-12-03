//! Exact-byte Pareto frontier and lower convex hull of one tensor's measured menu.
use crate::exact::{Fault, Ratio, Res, domain, marginal, nonnegative_finite};
use serde::Deserialize;
use std::cmp::Ordering;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Point {
    pub bytes: u64,
    pub objective: u64,
    pub mean: u64,
}

/// A point plus the ordering identity Python sorts by after bytes and losses.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Candidate {
    pub bytes: u64,
    pub objective: u64,
    pub mean: u64,
    pub key: String,
    pub recipe: String,
}

/// Objective and mean marginal loss per byte of one segment.
pub struct Segment {
    pub objective: Ratio,
    pub mean: Ratio,
}

pub struct Chosen {
    pub indices: Vec<usize>,
    pub segments: Vec<Segment>,
}

struct Losses {
    bytes: u64,
    objective: f64,
    mean: f64,
}

fn losses(bytes: u64, objective: u64, mean: u64) -> Res<Losses> {
    Ok(Losses {
        bytes,
        objective: nonnegative_finite(objective)?,
        mean: nonnegative_finite(mean)?,
    })
}

fn segment(cheaper: &Losses, dearer: &Losses) -> Res<Segment> {
    let delta = dearer
        .bytes
        .checked_sub(cheaper.bytes)
        .ok_or_else(|| Fault::Domain("bytes decrease".into()))?;
    Ok(Segment {
        objective: marginal(cheaper.objective, dearer.objective, delta)?,
        mean: marginal(cheaper.mean, dearer.mean, delta)?,
    })
}

fn float_order(left: f64, right: f64) -> Ordering {
    left.partial_cmp(&right).unwrap_or(Ordering::Equal)
}

/// Sort by the Python order key, keep strict objective improvements, price consecutive segments.
pub fn frontier(candidates: &[Candidate]) -> Res<Chosen> {
    let all: Vec<Losses> = candidates
        .iter()
        .map(|c| losses(c.bytes, c.objective, c.mean))
        .collect::<Res<_>>()?;
    let order = |a: &usize, b: &usize| {
        let (x, y) = (&all[*a], &all[*b]);
        x.bytes
            .cmp(&y.bytes)
            .then(float_order(x.objective, y.objective))
            .then(float_order(x.mean, y.mean))
            .then_with(|| candidates[*a].key.cmp(&candidates[*b].key))
            .then_with(|| candidates[*a].recipe.cmp(&candidates[*b].recipe))
    };
    let mut sorted: Vec<usize> = (0..candidates.len()).collect();
    sorted.sort_by(order);
    if sorted
        .windows(2)
        .any(|pair| order(&pair[0], &pair[1]) == Ordering::Equal)
    {
        return domain("order key tie needs the Python identity digest");
    }
    let mut best = f64::INFINITY;
    let mut indices = Vec::new();
    for index in sorted {
        if all[index].objective < best {
            best = all[index].objective;
            indices.push(index);
        }
    }
    let segments = indices
        .windows(2)
        .map(|p| segment(&all[p[0]], &all[p[1]]))
        .collect::<Res<_>>()?;
    Ok(Chosen { indices, segments })
}

/// Lower convex hull of an already-ordered frontier by exact slope comparison.
pub fn hull(points: &[Point]) -> Res<Chosen> {
    let all: Vec<Losses> = points
        .iter()
        .map(|p| losses(p.bytes, p.objective, p.mean))
        .collect::<Res<_>>()?;
    let benefit = |cheaper: usize, dearer: usize| {
        let delta = all[dearer]
            .bytes
            .checked_sub(all[cheaper].bytes)
            .ok_or_else(|| Fault::Domain("bytes decrease".into()))?;
        marginal(all[cheaper].objective, all[dearer].objective, delta)
    };
    let mut indices: Vec<usize> = Vec::new();
    for candidate in 0..all.len() {
        while let [.., earlier, previous] = indices[..] {
            if benefit(earlier, previous)?.cmp_value(&benefit(previous, candidate)?)
                == Ordering::Greater
            {
                break;
            }
            indices.pop();
        }
        indices.push(candidate);
    }
    let segments = indices
        .windows(2)
        .map(|p| segment(&all[p[0]], &all[p[1]]))
        .collect::<Res<_>>()?;
    Ok(Chosen { indices, segments })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn point(bytes: u64, loss: f64) -> Point {
        Point {
            bytes,
            objective: loss.to_bits(),
            mean: loss.to_bits(),
        }
    }

    fn candidate(bytes: u64, loss: f64, key: &str) -> Candidate {
        Candidate {
            bytes,
            objective: loss.to_bits(),
            mean: loss.to_bits(),
            key: key.into(),
            recipe: "r".into(),
        }
    }

    #[test]
    fn frontier_keeps_strict_improvements_in_byte_order() {
        let menu = [
            candidate(30, 1.0, "c"),
            candidate(10, 8.0, "a"),
            candidate(20, 9.0, "b"),
            candidate(40, 1.0, "d"),
        ];
        assert_eq!(frontier(&menu).unwrap().indices, vec![1, 0]);
    }

    #[test]
    fn frontier_refuses_an_unorderable_tie_and_ignores_a_worse_equal_byte_point() {
        let tie = [candidate(10, 1.0, "a"), candidate(10, 1.0, "a")];
        assert!(frontier(&tie).is_err());
        let equal_bytes = [candidate(10, 2.0, "a"), candidate(10, 1.0, "b")];
        assert_eq!(frontier(&equal_bytes).unwrap().indices, vec![1]);
    }

    #[test]
    fn hull_drops_a_point_above_the_chord() {
        let menu = [point(0, 10.0), point(10, 9.5), point(20, 0.0)];
        assert_eq!(hull(&menu).unwrap().indices, vec![0, 2]);
        let convex = [point(0, 10.0), point(10, 5.0), point(20, 4.0)];
        assert_eq!(hull(&convex).unwrap().indices, vec![0, 1, 2]);
    }

    #[test]
    fn hull_is_idempotent_on_a_collinear_run() {
        let menu = [point(0, 4.0), point(1, 3.0), point(2, 2.0), point(3, 1.0)];
        assert_eq!(hull(&menu).unwrap().indices, vec![0, 3]);
    }
}
