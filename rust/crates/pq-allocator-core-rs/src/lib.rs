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
/// A finite + finite add that rounds to infinity: numpy's `over` event.
pub const OVERFLOW: u32 = 1;
/// An add of non-NaN operands that gives NaN (`inf - inf`): numpy's `invalid` event.
pub const INVALID: u32 = 2;

/// A signaling NaN: an add with one raises `invalid`, as `inf - inf` does.
fn is_snan(x: f64) -> bool {
    x.is_nan() && x.to_bits() & (1 << 51) == 0
}

/// The numpy floating-point event `prior + gain = value` raises, if any.
fn event(prior: f64, gain: f64, value: f64) -> u32 {
    if value.is_finite() {
        0
    } else if value.is_nan() {
        if is_snan(prior) || is_snan(gain) || !(prior.is_nan() || gain.is_nan()) {
            INVALID
        } else {
            0
        }
    } else if prior.is_finite() && gain.is_finite() {
        OVERFLOW
    } else {
        0
    }
}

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

/// Whether any `prior + gain` over `span` raises an event in `traps`. Rarely called, so kept
/// out of line: inlined, it changed the hot loop's code and cost 1.4x to 1.6x (pq-5660-ab-1).
#[cold]
#[inline(never)]
fn trapped(span: &[f64], gain: f64, traps: u32) -> bool {
    span.iter()
        .fold(0, |acc, &prior| acc | event(prior, gain, prior + gain))
        & traps
        != 0
}

/// One option's relaxation: `next[b] = max(next[b], prior[b - db] + gain)`, keeping the first
/// option on ties. Its own function so that its code does not depend on the code around it.
#[inline(never)]
fn relax(next: &mut [f64], picks: &mut [i32], prior: &[f64], gain: f64, k: i32) {
    for ((slot, pick), &p) in next.iter_mut().zip(picks.iter_mut()).zip(prior) {
        let value = p + gain;
        if value > *slot {
            *slot = value;
            *pick = k;
        }
    }
}

/// The multi-choice knapsack sweep, argmax and backtrack of `solve_allocation`.
///
/// Returns the chosen candidate index per unit, or `None` where the reference
/// returns `None` (no finite bin, or every bin unreached). Declines when an add
/// raises an event in `traps`, so that the reference reports it as numpy does.
pub fn dp(units: &[Unit], n_bins: usize, traps: u32) -> Result<Option<Vec<i64>>, Refusal> {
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
    // Upper bound on |finite dp values| (the sentinel included), and whether dp may hold +inf.
    let (mut bound, mut inf_seen) = (-INF_NEG, false);
    for unit in units {
        let mut unit_bound = 0.0_f64;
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
            // An event needs a finite sum past f64::MAX, `inf + -inf` or a signaling NaN. The bound rules both out
            // in O(1) for ordinary gains, so the exact scan runs only when one is possible.
            let overflow_possible = dg.is_finite() && bound + dg.abs() >= f64::MAX / 2.0;
            // dp never holds a NaN, so only the gain can be a signaling NaN.
            if traps != 0
                && ((dg == f64::NEG_INFINITY && inf_seen) || overflow_possible || is_snan(dg))
            {
                if trapped(dp.get(..n_bins - db).ok_or(Refusal::Args)?, dg, traps) {
                    return Err(Refusal::Decline);
                }
                inf_seen = true; // an untrapped overflow may have stored +inf
            }
            inf_seen |= dg == f64::INFINITY;
            unit_bound = unit_bound.max(if dg.is_finite() { dg.abs() } else { 0.0 });
            relax(targets, picks, &dp, dg, k);
        }
        bound += unit_bound;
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
        assert_eq!(dp(&[a, b], 5, 0).unwrap(), Some(vec![0, 2]));
    }

    #[test]
    fn first_option_wins_a_tie() {
        let a = unit(&[1, 1], &[3.0, 3.0], &[4, 7]);
        assert_eq!(dp(&[a], 3, 0).unwrap(), Some(vec![4]));
    }

    #[test]
    fn all_infinite_bins_are_infeasible() {
        let a = unit(&[0], &[f64::INFINITY], &[0]);
        assert_eq!(dp(&[a], 2, 0).unwrap(), None);
    }

    #[test]
    fn unreached_bin_falls_back_to_candidate_zero() {
        // A gain above 1e30 lifts a path through the unreached bin 0 to the top.
        let b = unit(&[1], &[0.0], &[5]);
        let a = unit(&[2], &[3e30], &[1]);
        assert_eq!(dp(&[b, a], 3, 0).unwrap(), Some(vec![0, 1]));
    }

    #[test]
    fn a_signaling_nan_gain_is_an_invalid_event() {
        let snan = [f64::from_bits(0x7ff0_0000_0000_0001)];
        let a = unit(&[0], &snan, &[0]);
        assert_eq!(
            dp(std::slice::from_ref(&a), 2, INVALID),
            Err(Refusal::Decline)
        );
        assert_eq!(dp(std::slice::from_ref(&a), 2, OVERFLOW).unwrap(), None);
        let quiet = unit(&[0], &[f64::NAN], &[0]);
        assert_eq!(dp(&[quiet], 2, INVALID).unwrap(), None);
    }

    #[test]
    fn contract_breaks_are_refused() {
        let a = unit(&[5], &[1.0], &[0]);
        assert_eq!(dp(&[a], 3, 0), Err(Refusal::Args));
        assert_eq!(dp(&[], 0, 0), Err(Refusal::Decline));
    }
}
