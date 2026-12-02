//! Centered log-shape fit: `anchored_shape.fit_centered_log_shape` and `rank_and_solve`,
//! `fsum`-for-`fsum` and operation-for-operation, so every bit matches the Python reference.
use crate::fsum::{fsum, FsumError};
use crate::libm::log10_c;
use std::collections::HashSet;

/// Why the fit refused. Python re-runs its reference on any refusal and raises the native error.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
#[repr(i32)]
pub enum Refusal {
    Args = 1,
    ShortUnit = 2,
    Rank = 3,
    Duplicate = 4,
    Arithmetic = 5,
    Pivot = 6,
    LogShape = 7,
    Coefficient = 8,
}

impl From<FsumError> for Refusal {
    fn from(_: FsumError) -> Self {
        Refusal::Arithmetic
    }
}

#[derive(Debug, PartialEq)]
pub struct Fit {
    pub coefficients: Vec<f64>,
    pub log_shape: Vec<f64>,
    pub rank: usize,
    pub n_units: usize,
}

fn at(a: &[Vec<f64>], row: usize, column: usize) -> f64 {
    a.get(row)
        .and_then(|r| r.get(column))
        .copied()
        .unwrap_or(f64::NAN)
}

fn column<'a>(rows: &'a [&[f64]], j: usize) -> impl Iterator<Item = f64> + 'a {
    rows.iter().filter_map(move |r| r.get(j).copied())
}

/// `rank_and_solve`: normalized normal equations, Gauss-Jordan with first-maximum pivoting.
fn rank_and_solve(x: &[&[f64]], y: &[f64], width: usize) -> Result<(usize, Vec<f64>), Refusal> {
    let mut scales = Vec::with_capacity(width);
    for j in 0..width {
        scales.push(fsum(column(x, j).map(|v| v * v))?.sqrt());
    }
    let active = scales.iter().filter(|s| **s > 0.0 && s.is_finite()).count();
    if active != width {
        return Ok((active, Vec::new()));
    }
    let normalized: Vec<Vec<f64>> = x
        .iter()
        .map(|r| r.iter().zip(&scales).map(|(v, s)| v / s).collect())
        .collect();
    let rows: Vec<&[f64]> = normalized.iter().map(Vec::as_slice).collect();
    let mut aug: Vec<Vec<f64>> = Vec::with_capacity(width);
    for i in 0..width {
        let mut line = Vec::with_capacity(width + 1);
        for j in 0..width {
            line.push(fsum(
                rows.iter().filter_map(|r| Some(r.get(i)? * r.get(j)?)),
            )?);
        }
        line.push(fsum(
            rows.iter().zip(y).filter_map(|(r, v)| Some(r.get(i)? * v)),
        )?);
        aug.push(line);
    }
    let mut maxima = aug
        .iter()
        .flat_map(|r| r.iter().take(width))
        .map(|v| v.abs());
    let mut scale = maxima.next().unwrap_or(1.0);
    for a in maxima {
        if a > scale {
            scale = a;
        }
    }
    let tolerance = scale * 1e-12;
    let mut rank = 0;
    for col in 0..width {
        let (mut pivot, mut best) = (rank, at(&aug, rank, col).abs());
        for r in rank + 1..width {
            let v = at(&aug, r, col).abs();
            if v > best {
                (pivot, best) = (r, v);
            }
        }
        if best <= tolerance {
            continue;
        }
        aug.swap(rank, pivot);
        let divisor = at(&aug, rank, col);
        if divisor == 0.0 {
            return Err(Refusal::Arithmetic);
        }
        if let Some(row) = aug.get_mut(rank) {
            row.iter_mut().for_each(|v| *v /= divisor);
        }
        let pivot_row = aug.get(rank).cloned().unwrap_or_default();
        for (r, row) in aug.iter_mut().enumerate() {
            let factor = row.get(col).copied().unwrap_or(f64::NAN);
            if r == rank || factor.abs() <= tolerance {
                continue;
            }
            for (v, pv) in row.iter_mut().zip(&pivot_row) {
                *v -= factor * *pv;
            }
        }
        rank += 1;
    }
    if rank != width {
        return Ok((rank, Vec::new()));
    }
    let mut solution = vec![0.0; width];
    for row in 0..width {
        let hits: Vec<usize> = (0..width)
            .filter(|&c| {
                (at(&aug, row, c) - 1.0).abs() <= 1e-9
                    && (0..width).all(|o| o == row || at(&aug, o, c).abs() <= 1e-9)
            })
            .collect();
        let &[c] = hits.as_slice() else {
            return Err(Refusal::Pivot);
        };
        if let Some(slot) = solution.get_mut(c) {
            *slot = at(&aug, row, width);
        }
    }
    Ok((
        rank,
        solution.iter().zip(&scales).map(|(s, c)| s / c).collect(),
    ))
}

/// `fit_centered_log_shape` over integer-coded units and keys (`features` is row-major).
/// Python sorts unit names into ids, so ascending id is the reference's `sorted(by_unit)`.
pub fn fit(
    units: &[u32],
    keys: &[u32],
    values: &[f64],
    features: &[f64],
    width: usize,
    reference: usize,
) -> Result<Fit, Refusal> {
    let n_obs = units.len();
    if width == 0
        || !features.len().is_multiple_of(width)
        || n_obs == 0
        || keys.len() != n_obs
        || values.len() != n_obs
    {
        return Err(Refusal::Args);
    }
    let table: Vec<&[f64]> = features.chunks_exact(width).collect();
    if reference >= table.len() || features.iter().any(|v| !v.is_finite()) {
        return Err(Refusal::Args);
    }
    if values.iter().any(|v| !(v.is_finite() && *v > 0.0)) {
        return Err(Refusal::Args);
    }
    let mut by_unit: Vec<Vec<(&[f64], f64)>> = vec![Vec::new(); n_obs];
    let (mut seen, mut duplicate) = (HashSet::new(), false);
    for ((&u, &k), &v) in units.iter().zip(keys).zip(values) {
        let row = table.get(k as usize).copied().ok_or(Refusal::Args)?;
        by_unit
            .get_mut(u as usize)
            .ok_or(Refusal::Args)?
            .push((row, log10_c(v)));
        duplicate |= !seen.insert((u, k));
    }
    let (mut x, mut y, mut n_units) = (Vec::new(), Vec::new(), 0);
    for rows in by_unit.iter().filter(|r| !r.is_empty()) {
        n_units += 1;
        if rows.len() < 2 {
            return Err(Refusal::ShortUnit);
        }
        let n = rows.len() as f64;
        let mut means = Vec::with_capacity(width);
        for j in 0..width {
            means.push(fsum(rows.iter().filter_map(|(r, _)| r.get(j).copied()))? / n);
        }
        let value_mean = fsum(rows.iter().map(|(_, v)| *v))? / n;
        for (r, v) in rows {
            x.push(
                r.iter()
                    .zip(&means)
                    .map(|(a, m)| a - m)
                    .collect::<Vec<f64>>(),
            );
            y.push(v - value_mean);
        }
    }
    let x_rows: Vec<&[f64]> = x.iter().map(Vec::as_slice).collect();
    let (rank, coefficients) = rank_and_solve(&x_rows, &y, width)?;
    if rank != width {
        return Err(Refusal::Rank);
    }
    if duplicate {
        return Err(Refusal::Duplicate);
    }
    let anchor = table.get(reference).copied().ok_or(Refusal::Args)?;
    let mut log_shape = Vec::with_capacity(table.len());
    for row in &table {
        let terms = coefficients
            .iter()
            .zip(row.iter().zip(anchor))
            .map(|(c, (f, a))| c * (f - a));
        log_shape.push(fsum(terms)?);
    }
    if log_shape.iter().any(|v| !v.is_finite()) {
        return Err(Refusal::LogShape);
    }
    if coefficients.iter().any(|v| !v.is_finite()) {
        return Err(Refusal::Coefficient);
    }
    Ok(Fit {
        coefficients,
        log_shape,
        rank,
        n_units,
    })
}

/// Residual diagnostic: `log10(aura/weight)` per format, its RMS and its max magnitude.
pub fn dex(aura: &[f64], weight: &[f64]) -> Result<(Vec<f64>, f64, f64), Refusal> {
    if aura.is_empty() || aura.len() != weight.len() {
        return Err(Refusal::Args);
    }
    let mut diff = Vec::with_capacity(aura.len());
    for (a, w) in aura.iter().zip(weight) {
        if *w == 0.0 {
            return Err(Refusal::Arithmetic);
        }
        let q = a / w;
        if q <= 0.0 {
            return Err(Refusal::Arithmetic);
        }
        diff.push(log10_c(q));
    }
    let rms = (fsum(diff.iter().map(|d| d * d))? / diff.len() as f64).sqrt();
    let mut worst = 0.0_f64;
    for (i, d) in diff.iter().enumerate() {
        if i == 0 || d.abs() > worst {
            worst = d.abs();
        }
    }
    Ok((diff, rms, worst))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests {
    use super::*;

    // Two units, three rungs on a log-linear law: log10(v) = level - 0.5 * feature.
    fn panel() -> (Vec<u32>, Vec<u32>, Vec<f64>, Vec<f64>) {
        let law = |level: f64, f: f64| 10f64.powf(level - 0.5 * f);
        let units = vec![0, 0, 0, 1, 1, 1];
        let keys = vec![0, 1, 2, 0, 1, 2];
        let values = vec![
            law(0.0, 0.0),
            law(0.0, 1.0),
            law(0.0, 2.0),
            law(1.0, 0.0),
            law(1.0, 1.0),
            law(1.0, 2.0),
        ];
        (units, keys, values, vec![0.0, 1.0, 2.0])
    }

    #[test]
    fn recovers_the_log_linear_law() {
        let (u, k, v, f) = panel();
        let fit = fit(&u, &k, &v, &f, 1, 0).unwrap();
        assert_eq!((fit.rank, fit.n_units), (1, 2));
        assert!(fit.coefficients.iter().all(|c| (c + 0.5).abs() < 1e-12));
        assert!(fit
            .log_shape
            .iter()
            .zip([0.0, -0.5, -1.0])
            .all(|(a, b)| (a - b).abs() < 1e-12));
    }

    #[test]
    fn refuses_like_the_reference() {
        let (u, k, v, f) = panel();
        assert_eq!(
            fit(&u[..4], &k[..4], &v[..4], &f, 1, 0),
            Err(Refusal::ShortUnit)
        );
        assert_eq!(fit(&u, &k, &v, &[1.0, 1.0, 1.0], 1, 0), Err(Refusal::Rank));
        assert_eq!(
            fit(&[0, 0, 0, 0], &[0, 1, 2, 2], &v[..4], &f, 1, 0),
            Err(Refusal::Duplicate)
        );
        assert_eq!(fit(&u, &k, &v, &f, 1, 9), Err(Refusal::Args));
        assert_eq!(
            fit(&u, &k, &[v[0], 0.0, v[2], v[3], v[4], v[5]], &f, 1, 0),
            Err(Refusal::Args)
        );
    }

    #[test]
    fn dex_refuses_zero_and_nonpositive_ratios() {
        assert_eq!(dex(&[1.0], &[0.0]), Err(Refusal::Arithmetic));
        assert_eq!(dex(&[0.0], &[1.0]), Err(Refusal::Arithmetic));
        assert_eq!(
            dex(&[100.0, 10.0], &[1.0, 1.0]).map(|(d, _, w)| (d, w)),
            Ok((vec![2.0, 1.0], 2.0))
        );
    }
}
