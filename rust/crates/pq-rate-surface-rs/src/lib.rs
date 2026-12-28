//! Implement `ChordRateSurface` and `SecondMomentRateSurface` from `prismaquant/rate_surface.py`.
//! Evaluate log2 chords and allocate bytes.
//!
//! Match Python's operation order, CPython's `fsum` and the same libm `log2` and `pow`.
//! Avoid fused multiply-add. Return `Err` for invalid or non-finite inputs.
#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use serde::Deserialize;
use serde_json::json;
use std::hint::black_box;

type R<T> = Result<T, String>;

fn refuse<T>(why: &str) -> R<T> {
    Err(why.to_string())
}

fn at<T>(values: &[T], index: usize) -> R<&T> {
    values
        .get(index)
        .ok_or_else(|| "index out of range".to_string())
}

/// `x ** y` as CPython evaluates it: the libm `pow`, never folded into `x * x` or `exp2`.
fn pow(x: f64, y: f64) -> f64 {
    black_box(x).powf(black_box(y))
}

fn finite_positive(x: f64) -> bool {
    x.is_finite() && x > 0.0
}

/// CPython's `math.fsum`: the exactly rounded sum (Shewchuk partials, half-even fix-up).
pub fn fsum(values: &[f64]) -> R<f64> {
    let mut partials: Vec<f64> = Vec::new();
    for &value in values {
        if !value.is_finite() {
            return refuse("fsum of a non-finite value");
        }
        let mut x = value;
        let mut kept = 0;
        for index in 0..partials.len() {
            let mut y = *at(&partials, index)?;
            if x.abs() < y.abs() {
                std::mem::swap(&mut x, &mut y);
            }
            let high = x + y;
            let low = y - (high - x);
            if low != 0.0 {
                *partials.get_mut(kept).ok_or("index out of range")? = low;
                kept += 1;
            }
            x = high;
        }
        partials.truncate(kept);
        if x != 0.0 {
            if !x.is_finite() {
                return refuse("intermediate overflow in fsum");
            }
            partials.push(x);
        }
    }
    let Some(mut n) = partials.len().checked_sub(1) else {
        return Ok(0.0);
    };
    let mut high = *at(&partials, n)?;
    let mut low = 0.0;
    while n > 0 {
        let x = high;
        n -= 1;
        let y = *at(&partials, n)?;
        high = x + y;
        low = y - (high - x);
        if low != 0.0 {
            break;
        }
    }
    if let Some(below) = n.checked_sub(1) {
        let next = *at(&partials, below)?;
        if (low < 0.0 && next < 0.0) || (low > 0.0 && next > 0.0) {
            let y = low * 2.0;
            let x = high + y;
            if y == x - high {
                high = x;
            }
        }
    }
    Ok(high)
}

// ---------------------------------------------------------------------------------------
// Greedy marginal allocation (`_greedy_allocate`)
// ---------------------------------------------------------------------------------------

/// One unit's menu: ascending rungs with their score and exact byte cost.
#[derive(Deserialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct Unit {
    rates: Vec<i64>,
    score: Vec<f64>,
    bytes: Vec<i64>,
}

fn check_unit(unit: &Unit) -> R<()> {
    let n = unit.rates.len();
    if n == 0 || unit.score.len() != n || unit.bytes.len() != n {
        return refuse("a unit needs one score and one byte cost per rung");
    }
    if unit.rates.windows(2).any(|w| w.first() >= w.get(1)) {
        return refuse("rungs must be strictly increasing");
    }
    if unit.score.iter().any(|s| !s.is_finite()) {
        return refuse("scores must be finite");
    }
    Ok(())
}

/// Returns each unit's chosen rung as an index into its menu.
pub fn greedy(units: &[Unit], budget: i64) -> R<Vec<usize>> {
    units.iter().try_for_each(check_unit)?;
    let mut chosen = vec![0_usize; units.len()];
    let mut spent: i128 = 0;
    for unit in units {
        spent += i128::from(*at(&unit.bytes, 0)?);
    }
    let budget = i128::from(budget);
    if spent > budget {
        return refuse("the cheapest assignment is over budget");
    }
    loop {
        let mut best: Option<(usize, usize)> = None;
        let mut best_gain = 0.0_f64;
        for (u, unit) in units.iter().enumerate() {
            let position = *at(&chosen, u)?;
            let current_bytes = i128::from(*at(&unit.bytes, position)?);
            let current_score = *at(&unit.score, position)?;
            for candidate in position + 1..unit.rates.len() {
                let delta_bytes = i128::from(*at(&unit.bytes, candidate)?) - current_bytes;
                if delta_bytes <= 0 || spent + delta_bytes > budget {
                    continue;
                }
                let gain = (current_score - *at(&unit.score, candidate)?) / delta_bytes as f64;
                if gain > best_gain {
                    best_gain = gain;
                    best = Some((u, candidate));
                }
            }
        }
        let Some((u, candidate)) = best else {
            return Ok(chosen);
        };
        let unit = at(units, u)?;
        spent += i128::from(*at(&unit.bytes, candidate)?)
            - i128::from(*at(&unit.bytes, *at(&chosen, u)?)?);
        *chosen.get_mut(u).ok_or("index out of range")? = candidate;
    }
}

/// Interpolate between measured anchors with a log2 chord or second moments.
#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Surface {
    Chord {
        q: Vec<i64>,
        d: Vec<f64>,
    },
    Moment {
        q: Vec<i64>,
        energy: Vec<f64>,
        cross: Vec<f64>,
        angular: Option<Vec<f64>>,
        activation: f64,
        probes: i64,
    },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Query {
    surface: Surface,
    rungs: Vec<i64>,
}

/// Integers up to 2**53 convert to f64 exactly, so f64 division equals Python's int / int.
const EXACT: i128 = 1 << 53;

/// `_anchor_bracket`: endpoint indices and the fraction across their interval.
fn bracket(q: &[i64], rung: i64) -> R<(usize, usize, f64)> {
    let (first, last) = (*at(q, 0)?, *at(q, q.len().saturating_sub(1))?);
    if q.len() < 2 || q.windows(2).any(|w| w.first() >= w.get(1)) {
        return refuse("anchor rungs must be at least two and strictly increasing");
    }
    if rung < first || rung > last {
        return refuse("rung outside the measured envelope");
    }
    let upper = q.partition_point(|&r| r < rung);
    if *at(q, upper)? == rung {
        return Ok((upper, upper, 0.0));
    }
    let lower = upper.checked_sub(1).ok_or("no lower anchor")?;
    let span = i128::from(*at(q, upper)?) - i128::from(*at(q, lower)?);
    if span > EXACT {
        // The quotient of two integers above 2**53 is rounded once in Python and twice here.
        return refuse("anchor span above 2**53");
    }
    let across = i128::from(rung) - i128::from(*at(q, lower)?);
    Ok((lower, upper, across as f64 / span as f64))
}

fn log2_chord(low: f64, high: f64, weight: f64) -> R<f64> {
    if !finite_positive(low) || !finite_positive(high) {
        return refuse("a log2 chord needs finite positive endpoints");
    }
    let log_low = low.log2();
    let value = pow(2.0, log_low + weight * (high.log2() - log_low));
    if value.is_finite() {
        Ok(value)
    } else {
        refuse("chord overflow")
    }
}

fn chord(q: &[i64], d: &[f64], rung: i64) -> R<f64> {
    if d.len() != q.len() || !d.iter().all(|&x| finite_positive(x)) {
        return refuse("anchor losses must be finite, positive and one per rung");
    }
    let (lower, upper, weight) = bracket(q, rung)?;
    if lower == upper {
        return Ok(*at(d, lower)?);
    }
    log2_chord(*at(d, lower)?, *at(d, upper)?, weight)
}

/// `SecondMomentRateSurface`: anchors keep their moments; energy and cosine interpolate between them.
struct Moment<'a> {
    q: &'a [i64],
    energy: &'a [f64],
    cross: &'a [f64],
    angular: Option<&'a [f64]>,
    activation: f64,
    probes: f64,
}

impl Moment<'_> {
    fn bound(&self, energy: f64) -> f64 {
        black_box(self.activation).sqrt() * black_box(energy).sqrt()
    }

    fn cosine(&self, index: usize) -> R<f64> {
        if self.activation == 0.0 {
            return Ok(0.0);
        }
        let bound = self.bound(*at(self.energy, index)?);
        if bound == 0.0 {
            return refuse("zero Cauchy-Schwarz bound");
        }
        let ratio = *at(self.cross, index)? / bound;
        if ratio.is_nan() {
            return refuse("cosine is not a number");
        }
        Ok(ratio.clamp(-1.0, 1.0))
    }

    fn loss(&self, energy: f64, cross: f64) -> R<f64> {
        let loss = fsum(&[self.activation, cross, cross, energy])? / (2.0 * self.probes);
        if !loss.is_finite() {
            return refuse("second-moment loss exceeds the finite range");
        }
        Ok(if loss > 0.0 { loss } else { 0.0 })
    }

    fn predict(&self, rung: i64) -> R<f64> {
        let (n, q) = (self.q.len(), self.q);
        if self.energy.len() != n
            || self.cross.len() != n
            || !self.energy.iter().all(|&e| finite_positive(e))
            || !self.cross.iter().all(|c| c.is_finite())
            || !self.activation.is_finite()
            || self.activation < 0.0
        {
            return refuse("malformed second-moment anchors");
        }
        let (lo, hi, weight) = bracket(q, rung)?;
        let low = *at(self.energy, lo)?;
        if lo == hi {
            return self.loss(low, *at(self.cross, lo)?);
        }
        let high = *at(self.energy, hi)?;
        let energy = log2_chord(low, high, weight)?;
        let a = self.activation;
        let norm = a.sqrt();
        let delta = if a > 0.0 && (low - a).abs() < 0.5 * a && (high - a).abs() < 0.5 * a {
            let log_ratio =
                (1.0 - weight) * ((low - a) / a).ln_1p() + weight * ((high - a) / a).ln_1p();
            norm * (0.5 * log_ratio).exp_m1()
        } else {
            energy.sqrt() - norm
        };
        let angular = |i| match self.angular {
            Some(values) if values.len() == n && values.iter().all(|v| (0.0..=2.0).contains(v)) => {
                at(values, i).copied()
            }
            Some(_) => refuse("invalid angular observations"),
            None => Ok(1.0 + self.cosine(i)?),
        };
        let offset = (1.0 - weight) * angular(lo)? + weight * angular(hi)?;
        let loss = delta / (2.0 * self.probes) * delta + self.bound(energy) / self.probes * offset;
        if loss.is_finite() {
            Ok(loss)
        } else {
            refuse("second-moment loss exceeds the finite range")
        }
    }
}

fn predict(query: &Query) -> R<Vec<f64>> {
    match &query.surface {
        Surface::Chord { q, d } => query.rungs.iter().map(|&r| chord(q, d, r)).collect(),
        Surface::Moment {
            q,
            energy,
            cross,
            angular,
            activation,
            probes,
        } => {
            if *probes < 1 || i128::from(*probes) > EXACT / 2 {
                return refuse("probe_count must be positive and below 2**52");
            }
            let moment = Moment {
                q,
                energy,
                cross,
                angular: angular.as_deref(),
                activation: *activation,
                probes: *probes as f64,
            };
            query.rungs.iter().map(|&r| moment.predict(r)).collect()
        }
    }
}

// ---------------------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
enum Request {
    Greedy { units: Vec<Unit>, budget: i64 },
    Predict { queries: Vec<Query> },
}

/// Why a request produced no result: a refusal is the engine declining input outside its domain
/// (the caller runs its reference); an internal failure is a defect and must not be papered over.
#[derive(Debug, PartialEq)]
pub enum Fail {
    Refused(String),
    Internal(String),
}

impl From<String> for Fail {
    fn from(reason: String) -> Self {
        Fail::Refused(reason)
    }
}

impl From<&str> for Fail {
    fn from(reason: &str) -> Self {
        Fail::Refused(reason.to_string())
    }
}

pub fn run(text: &str) -> Result<String, Fail> {
    let request: Request = serde_json::from_str(text).map_err(|e| {
        if e.is_data() {
            Fail::Refused(e.to_string())
        } else {
            Fail::Internal(e.to_string())
        }
    })?;
    let out = match request {
        Request::Greedy { units, budget } => json!({ "chosen": greedy(&units, budget)? }),
        Request::Predict { queries } => {
            json!({ "predicted": queries.iter().map(predict).collect::<R<Vec<_>>>()? })
        }
    };
    serde_json::to_string(&out).map_err(|e| Fail::Internal(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fsum_is_exact() {
        assert_eq!(fsum(&[1e100, 1.0, -1e100]), Ok(1.0));
        assert_eq!(fsum(&[0.1; 10]), Ok(1.0));
        assert_eq!(fsum(&[]), Ok(0.0));
        assert!(fsum(&[1e308, 1e308, -1e308]).is_err());
        assert!(fsum(&[f64::NAN]).is_err());
    }

    fn unit(score: &[f64], bytes: &[i64]) -> Unit {
        Unit {
            rates: (0..score.len() as i64).collect(),
            score: score.to_vec(),
            bytes: bytes.to_vec(),
        }
    }

    #[test]
    fn greedy_takes_the_best_gain_and_respects_the_budget() {
        let units = [
            unit(&[10.0, 4.0, 3.0], &[1, 2, 4]),
            unit(&[5.0, 1.0], &[1, 3]),
        ];
        assert_eq!(greedy(&units, 4), Ok(vec![1, 0]));
        assert_eq!(greedy(&units, 5), Ok(vec![1, 1]));
        assert_eq!(greedy(&units, 2), Ok(vec![0, 0]));
        assert!(greedy(&units, 1).is_err());
    }

    #[test]
    fn greedy_ties_go_to_the_first_unit() {
        let units = [unit(&[2.0, 1.0], &[1, 2]), unit(&[2.0, 1.0], &[1, 2])];
        assert_eq!(greedy(&units, 3), Ok(vec![1, 0]));
    }

    #[test]
    fn chord_reads_anchors_and_interpolates_in_log2() {
        let (q, d) = ([0, 4, 8], [8.0, 2.0, 1.0]);
        assert_eq!(chord(&q, &d, 4), Ok(2.0));
        assert_eq!(chord(&q, &d, 2), Ok(4.0));
        assert!(chord(&q, &d, 9).is_err());
        assert!(chord(&q, &[8.0, -1.0, 1.0], 2).is_err());
    }

    #[test]
    fn a_span_above_two_pow_53_is_refused_and_extremes_do_not_panic() {
        let big = (1_i64 << 54) + 2;
        assert_eq!(
            bracket(&[0, big], (1 << 53) + 1),
            Err("anchor span above 2**53".to_string())
        );
        assert_eq!(
            bracket(&[0, 1 << 53], (1 << 52) + 1).map(|b| b.2),
            Ok(0.5 + 0.5_f64.powi(53))
        );
        assert!(bracket(&[i64::MIN, i64::MAX], 0).is_err());
        assert_eq!(
            bracket(&[i64::MIN, i64::MIN + 2], i64::MIN + 1),
            Ok((0, 1, 0.5))
        );
        assert!(chord(&[i64::MIN, i64::MIN + 4], &[2.0, 1.0], i64::MIN + 1).is_ok());
    }

    #[test]
    fn moment_surface_keeps_anchors_and_floors_at_zero() {
        let m = Moment {
            q: &[0, 4],
            energy: &[4.0, 1.0],
            cross: &[0.0, -1.0],
            angular: None,
            activation: 1.0,
            probes: 1.0,
        };
        assert_eq!(m.predict(0), Ok(2.5));
        assert_eq!(m.predict(4), Ok(0.0));
        assert!(m.predict(5).is_err());
    }

    #[test]
    fn nearly_opposite_probes_retain_interior_loss() {
        let m = Moment {
            q: &[512, 768],
            energy: &[2.00000004e16, 1.99999996e16],
            cross: &[-2.00000002e16, -1.99999998e16],
            angular: Some(&[0., 0.]),
            activation: 2e16,
            probes: 2.,
        };
        assert!(m.predict(576).is_ok_and(|loss| (loss - 0.125).abs() < 1e-8));
    }

    #[test]
    fn refusals_and_internal_failures_are_distinct() {
        assert!(matches!(run("{"), Err(Fail::Internal(_))));
        assert!(matches!(
            run(r#"{"op":"greedy","units":[],"budget":1.5}"#),
            Err(Fail::Refused(_))
        ));
        assert!(matches!(
            run(r#"{"op":"greedy","units":[],"budget":1,"extra":1}"#),
            Err(Fail::Refused(_))
        ));
        assert_eq!(
            run(r#"{"op":"greedy","units":[],"budget":1}"#),
            Ok(r#"{"chosen":[]}"#.to_string())
        );
        let min = format!(
            r#"{{"op":"predict","queries":[{{"surface":{{"kind":"chord","q":[{},{}],"d":[2.0,1.0]}},"rungs":[{}]}}]}}"#,
            i64::MIN,
            i64::MIN + 4,
            i64::MIN + 2
        );
        assert!(run(&min).is_ok());
    }
}
