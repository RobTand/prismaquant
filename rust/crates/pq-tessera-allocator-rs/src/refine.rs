//! Deterministic bracket refinement: the heap and bisection half of
//! `adaptive_trellis_rate_surface`.
//!
//! Python orders work by a priority tuple that mixes booleans, binary64 distances, exact rationals,
//! integers and digest strings. Each static component is replaced here by its dense rank over all
//! segments, so a heap entry is six integers that compare exactly as the Python tuple does.
use crate::exact::{Ratio, Res, distance_from_binary64, nonnegative_finite};
use num_bigint::BigUint;
use serde::Deserialize;
use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeSet, BinaryHeap};
use std::str::FromStr;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Segment {
    pub q_lo: i64,
    pub q_hi: i64,
    /// Alpha mode only: the interval is not known to contain alpha.
    pub not_bracketed: Option<bool>,
    pub interval_distance: Option<u64>,
    /// Binary64 bits of `uncertainty_high - uncertainty_low`.
    pub width: u64,
    /// Alpha mode only: exact objective marginal as decimal strings.
    pub marginal_num: Option<String>,
    pub marginal_den: Option<String>,
    pub cheaper: String,
    pub dearer: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub schema: String,
    /// Alpha as binary64 bits, or null for the width-ranked mode.
    pub alpha: Option<u64>,
    pub max_new_points: u64,
    pub minimum_q256_gap: i64,
    pub observed: Vec<i64>,
    pub segments: Vec<Segment>,
}

/// One bracket: segment index, interval and subdivision depth.
pub type Row = (usize, i64, i64, u32);

pub struct Refined {
    pub selected: Vec<Row>,
    pub pending: Vec<Row>,
}

type Key = (i64, i64, i64, i64, i64, i64);

fn dense_ranks<T>(items: &[T], compare: impl Fn(&T, &T) -> Ordering) -> Vec<i64> {
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.sort_by(|a, b| compare(&items[*a], &items[*b]));
    let mut ranks = vec![0i64; items.len()];
    let mut rank = 0;
    for (position, &index) in order.iter().enumerate() {
        if position > 0 && compare(&items[order[position - 1]], &items[index]) != Ordering::Equal {
            rank += 1;
        }
        ranks[index] = rank;
    }
    ranks
}

fn float_order(left: f64, right: f64) -> Ordering {
    left.partial_cmp(&right).unwrap_or(Ordering::Equal)
}

fn parse_ratio(num: &Option<String>, den: &Option<String>) -> Res<Ratio> {
    let parse = |text: &Option<String>| {
        let text = text
            .as_deref()
            .ok_or("alpha mode needs an exact marginal")?;
        if text.is_empty() || !text.bytes().all(|b| b.is_ascii_digit()) {
            return Err("exact marginal must be decimal digits".to_string());
        }
        BigUint::from_str(text).map_err(|e| e.to_string())
    };
    Ratio::reduced(parse(num)?, parse(den)?)
}

fn midpoint(lo: i64, hi: i64) -> Res<i64> {
    Ok(lo.checked_add(hi).ok_or("q256 overflow")?.div_euclid(2))
}

pub fn refine(request: &Request) -> Res<Refined> {
    let segments = &request.segments;
    let alpha = request.alpha.map(nonnegative_finite).transpose()?;
    if request.minimum_q256_gap < 2 {
        return Err("minimum_q256_gap must be at least 2".into());
    }
    if request.observed.windows(2).any(|p| p[0] >= p[1]) {
        return Err("observed rates must increase strictly".into());
    }
    if segments.iter().any(|s| s.q_lo >= s.q_hi) {
        return Err("segment rates must increase".into());
    }
    let width: Vec<f64> = segments
        .iter()
        .map(|s| nonnegative_finite(s.width))
        .collect::<Res<_>>()?;
    let ids = dense_ranks(segments, |a, b| {
        (&a.cheaper, &a.dearer).cmp(&(&b.cheaper, &b.dearer))
    });
    let rates = dense_ranks(segments, |a, b| (a.q_lo, a.q_hi).cmp(&(b.q_lo, b.q_hi)));
    // The first two key slots depend on the mode; `lead` holds their static part.
    let lead: Vec<i64> = match alpha {
        None => {
            if segments.iter().any(|s| {
                s.not_bracketed.is_some()
                    || s.interval_distance.is_some()
                    || s.marginal_num.is_some()
                    || s.marginal_den.is_some()
            }) {
                return Err("alpha fields without alpha".into());
            }
            dense_ranks(&width, |a, b| float_order(*b, *a))
        }
        Some(alpha) => {
            let mut prefixes = Vec::with_capacity(segments.len());
            for segment in segments {
                let distance = nonnegative_finite(
                    segment
                        .interval_distance
                        .ok_or("missing interval distance")?,
                )?;
                let exact = parse_ratio(&segment.marginal_num, &segment.marginal_den)?;
                if exact.is_zero() {
                    return Err("zero objective marginal".into());
                }
                prefixes.push((
                    segment.not_bracketed.ok_or("missing bracket flag")?,
                    distance,
                    distance_from_binary64(&exact, alpha)?,
                ));
            }
            dense_ranks(&prefixes, |a, b| {
                a.0.cmp(&b.0)
                    .then(float_order(a.1, b.1))
                    .then_with(|| a.2.cmp_value(&b.2))
            })
        }
    };
    let key = |segment: usize, lo: i64, hi: i64| -> Key {
        let gap = lo - hi; // -(hi - lo)
        if alpha.is_some() {
            (lead[segment], gap, rates[segment], lo, hi, ids[segment])
        } else {
            (gap, lead[segment], rates[segment], lo, hi, ids[segment])
        }
    };

    let mut heap: BinaryHeap<Reverse<(Key, usize, u32)>> = BinaryHeap::new();
    for (index, segment) in segments.iter().enumerate() {
        let start = request.observed.partition_point(|&q| q <= segment.q_lo);
        let end = request.observed.partition_point(|&q| q < segment.q_hi);
        let interior = if start < end {
            &request.observed[start..end]
        } else {
            &[]
        };
        let bounds: Vec<i64> = std::iter::once(segment.q_lo)
            .chain(interior.iter().copied())
            .chain(std::iter::once(segment.q_hi))
            .collect();
        for pair in bounds.windows(2) {
            if pair[1] - pair[0] >= request.minimum_q256_gap {
                heap.push(Reverse((key(index, pair[0], pair[1]), index, 0)));
            }
        }
    }
    let mut used: BTreeSet<i64> = request.observed.iter().copied().collect();
    let mut selected = Vec::new();
    while (selected.len() as u64) < request.max_new_points {
        let Some(Reverse((entry, index, depth))) = heap.pop() else {
            break;
        };
        let (lo, hi) = (entry.3, entry.4);
        let middle = midpoint(lo, hi)?;
        if !used.insert(middle) {
            return Err("adaptive subdivision proposed a used q256".into());
        }
        selected.push((index, lo, hi, depth));
        if (selected.len() as u64) < request.max_new_points {
            for (child_lo, child_hi) in [(lo, middle), (middle, hi)] {
                if child_hi - child_lo >= request.minimum_q256_gap {
                    heap.push(Reverse((key(index, child_lo, child_hi), index, depth + 1)));
                }
            }
        }
    }
    let mut rest: Vec<_> = heap.into_iter().map(|Reverse(item)| item).collect();
    rest.sort();
    let pending = rest
        .into_iter()
        .map(|(entry, index, depth)| (index, entry.3, entry.4, depth))
        .collect();
    Ok(Refined { selected, pending })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn segment(q_lo: i64, q_hi: i64, width: f64, cheaper: &str) -> Segment {
        Segment {
            q_lo,
            q_hi,
            not_bracketed: None,
            interval_distance: None,
            width: width.to_bits(),
            marginal_num: None,
            marginal_den: None,
            cheaper: cheaper.into(),
            dearer: "z".into(),
        }
    }

    fn request(observed: Vec<i64>, segments: Vec<Segment>, max_new_points: u64) -> Request {
        Request {
            schema: String::new(),
            alpha: None,
            max_new_points,
            minimum_q256_gap: 2,
            observed,
            segments,
        }
    }

    #[test]
    fn widest_gap_is_bisected_first_then_its_children() {
        let r = refine(&request(
            vec![0, 8, 12],
            vec![segment(0, 8, 1.0, "a"), segment(8, 12, 1.0, "b")],
            3,
        ))
        .unwrap();
        assert_eq!(r.selected, vec![(0, 0, 8, 0), (0, 0, 4, 1), (0, 4, 8, 1)]);
        assert_eq!(r.pending.first(), Some(&(1, 8, 12, 0)));
    }

    #[test]
    fn interior_observed_rates_split_a_parent_segment() {
        let r = refine(&request(vec![0, 4, 10], vec![segment(0, 10, 1.0, "a")], 0)).unwrap();
        assert_eq!(r.pending, vec![(0, 4, 10, 0), (0, 0, 4, 0)]);
    }

    #[test]
    fn refuses_a_gap_below_the_floor_and_unordered_observations() {
        let mut bad = request(vec![0, 8], vec![segment(0, 8, 1.0, "a")], 1);
        bad.minimum_q256_gap = 1;
        assert!(refine(&bad).is_err());
        assert!(refine(&request(vec![8, 0], vec![segment(0, 8, 1.0, "a")], 1)).is_err());
    }
}
