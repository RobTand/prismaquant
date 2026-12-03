//! Exactly rounded summation: a port of CPython's `math.fsum` (Shewchuk partials).

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum FsumError {
    /// "intermediate overflow in fsum"
    Overflow,
    /// "-inf + inf in fsum"
    InfMinusInf,
}

pub fn fsum(values: impl IntoIterator<Item = f64>) -> Result<f64, FsumError> {
    let mut partials: Vec<f64> = Vec::new();
    let (mut special, mut inf_sum) = (0.0_f64, 0.0_f64);
    for first in values {
        let (mut x, saved) = (first, first);
        let mut next = Vec::with_capacity(partials.len() + 1);
        for &old in &partials {
            let mut y = old;
            if x.abs() < y.abs() {
                std::mem::swap(&mut x, &mut y);
            }
            let hi = x + y;
            let lo = y - (hi - x);
            if lo != 0.0 {
                next.push(lo);
            }
            x = hi;
        }
        partials = next;
        if x != 0.0 {
            if x.is_finite() {
                partials.push(x);
            } else {
                if saved.is_finite() {
                    return Err(FsumError::Overflow);
                }
                if saved.is_infinite() {
                    inf_sum += saved;
                }
                special += saved;
                partials.clear();
            }
        }
    }
    if special != 0.0 {
        return if inf_sum.is_nan() {
            Err(FsumError::InfMinusInf)
        } else {
            Ok(special)
        };
    }
    let Some(mut hi) = partials.pop() else {
        return Ok(0.0);
    };
    while let Some(&y) = partials.last() {
        partials.pop();
        let x = hi;
        hi = x + y;
        let lo = y - (hi - x);
        if lo != 0.0 {
            // `y` was consumed; the next partial decides half-even rounding.
            if let Some(&below) = partials.last() {
                if (lo < 0.0 && below < 0.0) || (lo > 0.0 && below > 0.0) {
                    let y2 = lo * 2.0;
                    let x2 = hi + y2;
                    if y2 == x2 - hi {
                        hi = x2;
                    }
                }
            }
            break;
        }
    }
    Ok(hi)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_cases() {
        assert_eq!(fsum([0.1; 10]), Ok(1.0));
        assert_eq!(fsum([1e100, 1.0, -1e100]), Ok(1.0));
        assert_eq!(fsum([] as [f64; 0]), Ok(0.0));
        assert_eq!(fsum([f64::MAX, f64::MAX]), Err(FsumError::Overflow));
        assert_eq!(
            fsum([f64::INFINITY, f64::NEG_INFINITY]),
            Err(FsumError::InfMinusInf)
        );
        assert_eq!(fsum([f64::INFINITY, 1.0]), Ok(f64::INFINITY));
        assert_eq!(fsum([1e308, 1e308, -1e308]), Err(FsumError::Overflow));
    }
}
