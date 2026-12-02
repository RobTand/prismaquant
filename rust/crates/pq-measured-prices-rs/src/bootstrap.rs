//! `measured_runtime_prices.bootstrap_sum`: the draw loop and nothing else.
//!
//! Each row is resampled with replacement from its own samples, reduced by the
//! median, and the rows are added the way CPython 3.12+ adds floats in `sum()`
//! (Neumaier compensation, starting from the integer 0). The caller resolves
//! percentile indices and validates arguments; this declines what it cannot
//! reproduce bit for bit.
use crate::mt::Mt;
use serde::Deserialize;

const EXACT: f64 = 9_007_199_254_740_992.0; // 2^53

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub schema: String,
    #[serde(rename = "op")]
    _op: String,
    pub draws: usize,
    pub seed_key: Vec<u32>,
    pub offset_ms: f64,
    pub indices: [usize; 3],
    pub rows: Vec<Vec<f64>>,
    pub multiplicities: Option<Vec<u64>>,
}

fn median(sorted: &[f64]) -> Option<f64> {
    let n = sorted.len();
    if n % 2 == 1 {
        sorted.get(n / 2).copied()
    } else {
        Some((sorted.get(n / 2 - 1)? + sorted.get(n / 2)?) / 2.0)
    }
}

/// CPython's float `sum()` over a generator, first term added to int 0.
struct PySum {
    total: Option<f64>,
    comp: f64,
}

impl PySum {
    fn add(&mut self, x: f64) {
        let Some(f) = self.total else {
            self.total = Some(0.0 + x);
            return;
        };
        let t = f + x;
        self.comp += if f.abs() >= x.abs() {
            (f - t) + x
        } else {
            (x - t) + f
        };
        self.total = Some(t);
    }

    fn finish(self) -> f64 {
        let f = self.total.unwrap_or(0.0);
        if self.comp != 0.0 && self.comp.is_finite() {
            f + self.comp
        } else {
            f
        }
    }
}

/// The three requested order statistics, or why the input is declined.
pub fn run(req: &Request) -> Result<[f64; 3], String> {
    let sizes_ok = req
        .rows
        .iter()
        .all(|r| !r.is_empty() && r.iter().all(|v| v.is_finite()));
    if req.draws < 1 || req.rows.is_empty() || !sizes_ok || !req.offset_ms.is_finite() {
        return Err("bootstrap input outside the exact subset".into());
    }
    if req.indices.iter().any(|&i| i >= req.draws) {
        return Err("percentile index outside the draws".into());
    }
    let counts: Option<Vec<f64>> = match &req.multiplicities {
        None => None,
        Some(m) if m.len() == req.rows.len() && m.iter().all(|&c| c >= 1 && (c as f64) < EXACT) => {
            Some(m.iter().map(|&c| c as f64).collect())
        }
        Some(_) => return Err("multiplicities outside the exact subset".into()),
    };
    let mut rng = Mt::from_key(&req.seed_key);
    let mut totals = Vec::with_capacity(req.draws);
    let mut scratch: Vec<f64> = Vec::new();
    for _ in 0..req.draws {
        let mut sum = PySum {
            total: None,
            comp: 0.0,
        };
        for (r, row) in req.rows.iter().enumerate() {
            let n = row.len() as f64;
            scratch.clear();
            for _ in 0..row.len() {
                let pick = (rng.random() * n).floor() as usize;
                scratch.push(
                    row.get(pick)
                        .copied()
                        .ok_or("sample index outside the row")?,
                );
            }
            scratch.sort_unstable_by(f64::total_cmp);
            let mid = median(&scratch).ok_or("empty row")?;
            sum.add(match &counts {
                Some(c) => c.get(r).copied().ok_or("multiplicity missing")? * mid,
                None => mid,
            });
        }
        let total = req.offset_ms + sum.finish();
        if !total.is_finite() {
            return Err("a draw left the finite range".into());
        }
        totals.push(total);
    }
    totals.sort_unstable_by(f64::total_cmp);
    let pick = |i: usize| {
        totals
            .get(i)
            .copied()
            .ok_or("percentile index outside the draws")
    };
    Ok([
        pick(req.indices[0])?,
        pick(req.indices[1])?,
        pick(req.indices[2])?,
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(seed_key: Vec<u32>, offset_ms: f64, multiplicities: Option<Vec<u64>>) -> Request {
        Request {
            schema: String::new(),
            _op: String::new(),
            draws: 200,
            seed_key,
            offset_ms,
            indices: [5, 100, 195],
            rows: vec![
                vec![1.0, 2.5, 3.0],
                vec![0.5, 0.7, 0.9, 1.1],
                vec![0.1, 0.2, 0.30000000000000004, 1e-3, 7.0],
            ],
            multiplicities,
        }
    }

    // Expected values: the Python bootstrap_sum loop under CPython 3.12+.
    #[test]
    fn matches_the_python_reference_bit_for_bit() {
        let plain = run(&request(vec![237], 0.25, None)).unwrap();
        assert_eq!(
            plain.map(f64::to_bits),
            [2.05, 3.75, 10.65].map(f64::to_bits)
        );
        let counted = run(&request(vec![5, 0, 64], 0.0, Some(vec![1, 3, 2]))).unwrap();
        assert_eq!(
            counted.map(f64::to_bits),
            [3.3, 5.300000000000001, 19.2].map(f64::to_bits)
        );
    }

    #[test]
    fn declines_what_it_cannot_reproduce() {
        for bad in [
            Request {
                rows: vec![],
                ..request(vec![1], 0.0, None)
            },
            Request {
                rows: vec![vec![]],
                ..request(vec![1], 0.0, None)
            },
            Request {
                rows: vec![vec![f64::NAN]],
                ..request(vec![1], 0.0, None)
            },
            Request {
                indices: [0, 0, 200],
                ..request(vec![1], 0.0, None)
            },
            request(vec![1], 0.0, Some(vec![1, 1])),
            request(vec![1], 0.0, Some(vec![1, 0, 1])),
        ] {
            assert!(run(&bad).is_err());
        }
    }
}
