//! Numeric kernels behind `prismaquant/allocator_core_rs.py`.
//!
//! Each kernel reproduces one Python reference bit for bit on the inputs the
//! bridge hands it. The bridge keeps every Python-only operation (`round`,
//! `sum`, int division, dict order) on its side and passes integers and doubles.
mod ffi;

/// Why a kernel did not answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// The input is outside the kernel's domain; the caller runs the reference.
    Decline = 2,
    /// The arguments break the call contract; the caller raises.
    Args = 3,
}

/// The DP's sentinel for an unreached bin (`allocator_solver.solve_allocation`).
const INF_NEG: f64 = -1e30;

/// One unit's DP options: `(bins, gain, candidate index)` in the reference's order.
pub struct Unit<'a> {
    pub dbins: &'a [i64],
    pub gain: &'a [f64],
    pub idx: &'a [i64],
    /// Charged bins of candidate 0, used when the backtrack meets an unreached bin.
    pub fallback_dbins: i64,
}

fn bin(value: i64, n_bins: usize) -> Result<usize, Refusal> {
    usize::try_from(value)
        .ok()
        .filter(|&b| b < n_bins)
        .ok_or(Refusal::Args)
}

/// The multi-choice knapsack sweep, argmax and backtrack of `solve_allocation`.
///
/// Returns the chosen candidate index per unit, or `None` where the reference
/// returns `None` (no finite bin, or every bin unreached).
pub fn dp(units: &[Unit], n_bins: usize) -> Result<Option<Vec<i64>>, Refusal> {
    if n_bins == 0 {
        return Err(Refusal::Decline);
    }
    let mut cells: Vec<i32> = Vec::new();
    let total = units.len().checked_mul(n_bins).ok_or(Refusal::Decline)?;
    cells
        .try_reserve_exact(total)
        .map_err(|_| Refusal::Decline)?;
    let mut dp: Vec<f64> = Vec::new();
    let mut next: Vec<f64> = Vec::new();
    dp.try_reserve_exact(n_bins).map_err(|_| Refusal::Decline)?;
    next.try_reserve_exact(n_bins)
        .map_err(|_| Refusal::Decline)?;
    dp.resize(n_bins, INF_NEG);
    next.resize(n_bins, INF_NEG);
    *dp.first_mut().ok_or(Refusal::Args)? = 0.0;
    for unit in units {
        let n = unit.dbins.len();
        if n == 0 || unit.gain.len() != n || unit.idx.len() != n || i32::try_from(n).is_err() {
            return Err(Refusal::Args);
        }
        next.fill(INF_NEG);
        let start = cells.len();
        cells.resize(start + n_bins, -1);
        let row = cells.get_mut(start..).ok_or(Refusal::Args)?;
        for (k, (&db, &dg)) in (0_i32..).zip(unit.dbins.iter().zip(unit.gain)) {
            let db = bin(db, n_bins)?;
            let targets = next.get_mut(db..).ok_or(Refusal::Args)?;
            let picks = row.get_mut(db..).ok_or(Refusal::Args)?;
            for ((slot, pick), &prior) in targets.iter_mut().zip(picks.iter_mut()).zip(dp.iter()) {
                let value = prior + dg;
                if value > *slot {
                    *slot = value;
                    *pick = k;
                }
            }
        }
        std::mem::swap(&mut dp, &mut next);
    }
    if !dp.iter().any(|v| v.is_finite()) {
        return Ok(None);
    }
    // numpy's argmax: the first index holding the maximum (dp holds no NaN).
    let mut best = 0_usize;
    let mut top = INF_NEG;
    for (b, &v) in dp.iter().enumerate() {
        if b == 0 || v > top {
            best = b;
            top = v;
        }
    }
    if top == INF_NEG {
        return Ok(None);
    }
    let mut chosen = vec![0_i64; units.len()];
    let mut cur = best;
    for ((unit, row), out) in units
        .iter()
        .zip(cells.chunks_exact(n_bins))
        .zip(chosen.iter_mut())
        .rev()
    {
        let pick = *row.get(cur).ok_or(Refusal::Args)?;
        let (idx, db) = match usize::try_from(pick) {
            Ok(k) => (
                *unit.idx.get(k).ok_or(Refusal::Args)?,
                *unit.dbins.get(k).ok_or(Refusal::Args)?,
            ),
            Err(_) => (0, unit.fallback_dbins),
        };
        *out = idx;
        let db = usize::try_from(db).map_err(|_| Refusal::Args)?;
        cur = cur.saturating_sub(db);
    }
    Ok(Some(chosen))
}

/// Python's `min`/`max` over floats: replace only on a strict comparison.
fn py_extreme(values: &[f64], better: impl Fn(f64, f64) -> bool) -> Option<(usize, f64)> {
    let mut iter = values.iter().copied().enumerate();
    let first = iter.next()?;
    Some(iter.fold(
        first,
        |cur, item| if better(item.1, cur.1) { item } else { cur },
    ))
}

/// `allocator._kneedle_convex_decreasing` for equal-length float inputs.
pub fn kneedle(x: &[f64], y: &[f64]) -> Result<usize, Refusal> {
    if x.len() != y.len() {
        return Err(Refusal::Args);
    }
    if x.len() < 3 {
        return Ok(0);
    }
    let lt = |a: f64, b: f64| a < b;
    let gt = |a: f64, b: f64| a > b;
    let ((_, xmin), (_, xmax)) = (
        py_extreme(x, lt).ok_or(Refusal::Args)?,
        py_extreme(x, gt).ok_or(Refusal::Args)?,
    );
    let ((_, ymin), (_, ymax)) = (
        py_extreme(y, lt).ok_or(Refusal::Args)?,
        py_extreme(y, gt).ok_or(Refusal::Args)?,
    );
    if xmax == xmin || ymax == ymin {
        return Ok(0);
    }
    let diffs: Vec<f64> = x
        .iter()
        .zip(y)
        .map(|(&xi, &yi)| (yi - ymin) / (ymax - ymin) - (1.0 - (xi - xmin) / (xmax - xmin)))
        .collect();
    Ok(py_extreme(&diffs, lt).ok_or(Refusal::Args)?.0)
}

/// `allocator_solver.prune_dominated`: indices of the kept rows, NaN-free costs only.
pub fn prune_dominated(bytes: &[i64], cost: &[f64]) -> Result<Vec<usize>, Refusal> {
    if bytes.len() != cost.len() {
        return Err(Refusal::Args);
    }
    if cost.iter().any(|c| c.is_nan()) {
        return Err(Refusal::Decline);
    }
    let mut order: Vec<usize> = (0..bytes.len()).collect();
    let key = |i: usize| {
        (
            bytes.get(i).copied().unwrap_or(0),
            cost.get(i).copied().unwrap_or(0.0),
        )
    };
    order.sort_by(|&a, &b| {
        key(a)
            .partial_cmp(&key(b))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut best = f64::INFINITY;
    Ok(order
        .into_iter()
        .filter(|&i| {
            let c = key(i).1;
            let keep = c < best;
            if keep {
                best = c;
            }
            keep
        })
        .collect())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests {
    use super::*;

    fn unit<'a>(dbins: &'a [i64], gain: &'a [f64], idx: &'a [i64]) -> Unit<'a> {
        Unit {
            dbins,
            gain,
            idx,
            fallback_dbins: dbins[0],
        }
    }

    #[test]
    fn picks_the_best_gain_inside_the_budget() {
        let a = unit(&[0, 2, 4], &[0.0, 5.0, 6.0], &[0, 1, 2]);
        let b = unit(&[0, 2, 4], &[0.0, 4.0, 10.0], &[0, 1, 2]);
        assert_eq!(dp(&[a, b], 5).unwrap(), Some(vec![0, 2]));
    }

    #[test]
    fn first_option_wins_a_tie() {
        let a = unit(&[1, 1], &[3.0, 3.0], &[4, 7]);
        assert_eq!(dp(&[a], 3).unwrap(), Some(vec![4]));
    }

    #[test]
    fn all_infinite_bins_are_infeasible() {
        let a = unit(&[0], &[f64::INFINITY], &[0]);
        assert_eq!(dp(&[a], 2).unwrap(), None);
    }

    #[test]
    fn unreached_bin_falls_back_to_candidate_zero() {
        // A gain above 1e30 lifts a path through the unreached bin 0 to the top.
        let b = unit(&[1], &[0.0], &[5]);
        let a = unit(&[2], &[3e30], &[1]);
        assert_eq!(dp(&[b, a], 3).unwrap(), Some(vec![0, 1]));
    }

    #[test]
    fn kneedle_matches_the_reference_curve() {
        let x = [4.501, 4.550, 4.600, 4.650, 4.700, 4.751, 4.851, 5.001];
        let y = [487.33, 84.30, 28.74, 12.45, 5.24, 1.73, 0.0977, 0.0614];
        assert_eq!(kneedle(&x, &y).unwrap(), 2);
        assert_eq!(kneedle(&x[..2], &y[..2]).unwrap(), 0);
    }

    #[test]
    fn prune_keeps_the_first_of_equal_rows() {
        assert_eq!(
            prune_dominated(&[4, 2, 2, 8], &[1.0, 3.0, 3.0, 0.5]).unwrap(),
            vec![1, 0, 3]
        );
        assert_eq!(prune_dominated(&[1], &[f64::NAN]), Err(Refusal::Decline));
    }

    #[test]
    fn contract_breaks_are_refused() {
        let a = unit(&[5], &[1.0], &[0]);
        assert_eq!(dp(&[a], 3), Err(Refusal::Args));
        assert_eq!(dp(&[], 0), Err(Refusal::Decline));
    }
}
