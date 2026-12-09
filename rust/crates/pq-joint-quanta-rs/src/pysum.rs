//! The float sum CPython's reference code calls: the builtin `sum` (Neumaier compensation,
//! CPython 3.12+). It returns `None` where CPython would special-case a non-finite value;
//! the caller declines.

/// Builtin `sum` of floats: improved Kahan-Babuska (Neumaier), as CPython's `builtin_sum`.
pub fn py_sum(values: impl IntoIterator<Item = f64>) -> Option<f64> {
    let mut iter = values.into_iter();
    let Some(first) = iter.next() else {
        return Some(0.0);
    };
    if !first.is_finite() {
        return None;
    }
    let (mut total, mut comp) = (first, 0.0_f64);
    for x in iter {
        if !x.is_finite() {
            return None;
        }
        let t = total + x;
        if !t.is_finite() {
            return None;
        }
        comp += if total.abs() >= x.abs() {
            (total - t) + x
        } else {
            (x - t) + total
        };
        total = t;
    }
    if comp != 0.0 && comp.is_finite() {
        total += comp;
    }
    Some(total)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn py_sum_compensates() {
        assert_eq!(py_sum([0.1; 10]), Some(1.0));
        assert_eq!(py_sum([1e100, 1.0, -1e100]), Some(1.0));
        assert_eq!(py_sum([f64::MAX, f64::MAX]), None);
    }

    /// CPython adds the first term to int 0, so each zero sum is `+0.0`.
    #[test]
    fn py_sum_zero_is_positive() {
        let zeros: [&[f64]; 7] = [
            &[],
            &[-0.0],
            &[-0.0, -0.0],
            &[0.0, -0.0],
            &[-0.0, 0.0],
            &[1.0, -1.0],
            &[-0.0, 1.0, -1.0],
        ];
        for xs in zeros {
            let sum = py_sum(xs.iter().copied());
            assert!(
                sum.is_some_and(|s| s == 0.0 && s.is_sign_positive()),
                "{xs:?} -> {sum:?}"
            );
        }
        for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(py_sum([x]), None);
            assert_eq!(py_sum([-0.0, x]), None);
        }
    }
}
