//! Exact binary64 arithmetic for the Tessera allocator.
//!
//! Python reduces `higher - lower` to a rational with `float.as_integer_ratio`, divides it by an
//! integer byte count and compares by cross-products. These functions do the same with big integers.
//! A `Fault::Domain` refusal means a well-formed request is outside this arithmetic; the Python caller then
//! runs its reference, which raises its own error. A `Fault::Protocol` fault is a malformed request and
//! the caller must treat it as an engine failure.
use num_bigint::{BigInt, BigUint};
use num_integer::Integer;
use num_traits::Zero;
use std::cmp::Ordering;

#[derive(Debug)]
pub enum Fault {
    /// Malformed or unsupported request: protocol, schema, type, range or ordering violations.
    Protocol(String),
    /// A well-formed request whose exact arithmetic the engine declines to answer.
    Domain(String),
}

pub type Res<T> = Result<T, Fault>;

pub fn protocol<T>(message: impl Into<String>) -> Res<T> {
    Err(Fault::Protocol(message.into()))
}

pub fn domain<T>(message: impl Into<String>) -> Res<T> {
    Err(Fault::Domain(message.into()))
}

/// Largest bit-length gap that keeps a ratio inside binary64. Python refuses a ratio that rounds to
/// infinity; refusing earlier is safe because the Python reference then decides.
const MAX_BIT_GAP: i64 = 1000;

/// A finite, non-negative binary64 from its bit pattern. `-0.0` passes, as it does in Python.
pub fn nonnegative_finite(bits: u64) -> Res<f64> {
    let value = f64::from_bits(bits);
    if !value.is_finite() || value < 0.0 {
        return protocol(format!("{bits:#x} is not a finite nonnegative binary64"));
    }
    Ok(value)
}

/// `value = mantissa * 2^exponent` for a finite, non-negative binary64.
fn decompose(value: f64) -> (u64, i32) {
    let bits = value.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as i32;
    let fraction = bits & ((1 << 52) - 1);
    if exponent == 0 {
        (fraction, -1074)
    } else {
        (fraction | (1 << 52), exponent - 1075)
    }
}

/// A reduced positive-denominator rational.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ratio {
    pub num: BigUint,
    pub den: BigUint,
}

impl Ratio {
    pub fn reduced(num: BigUint, den: BigUint) -> Res<Self> {
        if den.is_zero() {
            return protocol("zero denominator");
        }
        let divisor = num.gcd(&den);
        let ratio = if divisor.is_zero() {
            Self { num, den }
        } else {
            Self {
                num: num / &divisor,
                den: den / divisor,
            }
        };
        if ratio.num.bits() as i64 - ratio.den.bits() as i64 >= MAX_BIT_GAP {
            return domain("ratio exceeds the finite binary64 diagnostic domain");
        }
        Ok(ratio)
    }

    pub fn cmp_value(&self, other: &Self) -> Ordering {
        (&self.num * &other.den).cmp(&(&other.num * &self.den))
    }

    pub fn is_zero(&self) -> bool {
        self.num.is_zero()
    }
}

/// `(higher - lower) / delta_bytes` as a reduced rational; both losses must be finite and ordered.
pub fn marginal(higher: f64, lower: f64, delta_bytes: u64) -> Res<Ratio> {
    if !(higher.is_finite() && lower.is_finite() && higher > lower) {
        return domain("marginal requires a strictly positive finite loss reduction");
    }
    if delta_bytes == 0 {
        return domain("marginal requires a positive byte increase");
    }
    let (high_mantissa, high_exponent) = decompose(higher);
    let (low_mantissa, low_exponent) = decompose(lower);
    let exponent = high_exponent.min(low_exponent);
    let difference = (BigInt::from(high_mantissa) << (high_exponent - exponent) as usize)
        - (BigInt::from(low_mantissa) << (low_exponent - exponent) as usize);
    let numerator = difference
        .to_biguint()
        .ok_or_else(|| Fault::Domain("negative loss reduction".into()))?;
    let delta = BigUint::from(delta_bytes);
    if exponent >= 0 {
        Ratio::reduced(numerator << exponent as usize, delta)
    } else {
        Ratio::reduced(numerator, delta << exponent.unsigned_abs() as usize)
    }
}

/// `|ratio - alpha|` for a finite non-negative binary64 `alpha`, reduced.
pub fn distance_from_binary64(ratio: &Ratio, alpha: f64) -> Res<Ratio> {
    let (mantissa, exponent) = decompose(alpha);
    let (alpha_num, alpha_den) = if exponent >= 0 {
        (
            BigUint::from(mantissa) << exponent as usize,
            BigUint::from(1u8),
        )
    } else {
        (
            BigUint::from(mantissa),
            BigUint::from(1u8) << exponent.unsigned_abs() as usize,
        )
    };
    let left = &ratio.num * &alpha_den;
    let right = &alpha_num * &ratio.den;
    let gap = if left >= right {
        left - right
    } else {
        right - left
    };
    Ratio::reduced(gap, &ratio.den * alpha_den)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ratio(num: u64, den: u64) -> Ratio {
        Ratio {
            num: num.into(),
            den: den.into(),
        }
    }

    #[test]
    fn marginal_reduces_like_as_integer_ratio() {
        assert_eq!(marginal(1.0, 0.5, 4).unwrap(), ratio(1, 8));
        assert_eq!(marginal(0.3, 0.1, 3).unwrap(), {
            // 0.3 - 0.1 in exact dyadics: 5404319552844595/2^54 - 3602879701896397/2^55 ... divided by 3.
            let high = 5404319552844595u128 * 2 - 3602879701896397u128;
            Ratio::reduced(BigUint::from(high), BigUint::from(3u64) << 55usize).unwrap()
        });
    }

    #[test]
    fn marginal_handles_extreme_exponents() {
        let tiny = f64::from_bits(1);
        let sub = marginal(f64::from_bits(2), tiny, 1).unwrap();
        assert_eq!(
            sub,
            Ratio::reduced(1u8.into(), BigUint::from(1u8) << 1074usize).unwrap()
        );
        assert!(
            marginal(f64::MAX, 1.0, 1).is_err(),
            "quotient above the binary64 domain"
        );
        assert!(marginal(f64::MAX, 0.0, 1 << 40).is_ok());
    }

    #[test]
    fn marginal_refuses_every_python_refusal() {
        assert!(marginal(1.0, 1.0, 1).is_err());
        assert!(marginal(1.0, 2.0, 1).is_err());
        assert!(marginal(2.0, 1.0, 0).is_err());
        assert!(marginal(f64::INFINITY, 1.0, 1).is_err());
        assert!(marginal(f64::NAN, 1.0, 1).is_err());
    }

    #[test]
    fn negative_zero_is_a_zero() {
        assert_eq!(
            nonnegative_finite((-0.0f64).to_bits()).unwrap().to_bits(),
            (-0.0f64).to_bits()
        );
        assert_eq!(marginal(1.0, -0.0, 2).unwrap(), ratio(1, 2));
        assert!(nonnegative_finite((-1.0f64).to_bits()).is_err());
        assert!(nonnegative_finite(f64::NAN.to_bits()).is_err());
        assert!(nonnegative_finite(f64::INFINITY.to_bits()).is_err());
    }

    #[test]
    fn distance_is_absolute_and_exact() {
        assert_eq!(
            distance_from_binary64(&ratio(1, 3), 0.5).unwrap(),
            ratio(1, 6)
        );
        assert_eq!(
            distance_from_binary64(&ratio(2, 1), 0.5).unwrap(),
            ratio(3, 2)
        );
        assert!(distance_from_binary64(&ratio(1, 2), 0.5).unwrap().is_zero());
    }
}
