//! Keep common tick prices inline. Overflow promotes the exact result to BigInt.
use num::{BigInt, ToPrimitive};
use serde::{Deserialize, Deserializer, Serialize, Serializer, de};
use std::{
    cmp::Ordering,
    ops::{Add, Div, Mul, Sub},
    str::FromStr,
};

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Z {
    Small(i128),
    Large(Box<BigInt>),
}

pub const ZERO: Z = Z::Small(0);
impl Default for Z {
    fn default() -> Self {
        ZERO
    }
}
pub fn positive_size<'de, D: Deserializer<'de>>(d: D) -> Result<usize, D::Error> {
    let n = Z::deserialize(d)?;
    if n <= ZERO {
        return Err(de::Error::custom("expected a positive search limit"));
    }
    Ok(n.big().to_usize().unwrap_or(usize::MAX))
}
impl Z {
    pub fn multiple_of(&self, divisor: &Z) -> bool {
        match (self, divisor) {
            (Self::Small(x), Self::Small(d)) => *d == -1 || x.checked_rem(*d) == Some(0),
            _ => self.big() % divisor.big() == BigInt::from(0),
        }
    }
    pub fn big(&self) -> BigInt {
        match self {
            Self::Small(n) => (*n).into(),
            Self::Large(n) => (**n).clone(),
        }
    }
}
impl From<BigInt> for Z {
    fn from(n: BigInt) -> Self {
        n.to_i128()
            .map(Self::Small)
            .unwrap_or_else(|| Self::Large(Box::new(n)))
    }
}
impl Ord for Z {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Self::Small(a), Self::Small(b)) => a.cmp(b),
            (Self::Large(a), Self::Large(b)) => a.cmp(b),
            (Self::Large(a), _) => a.sign().cmp(&num::bigint::Sign::NoSign),
            (_, Self::Large(_)) => other.cmp(self).reverse(),
        }
    }
}
impl PartialOrd for Z {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
macro_rules! arithmetic {
    ($trait:ident, $method:ident, $checked:ident) => {
        impl $trait for &Z {
            type Output = Z;
            fn $method(self, other: &Z) -> Z {
                if let (Z::Small(a), Z::Small(b)) = (self, other)
                    && let Some(value) = a.$checked(*b)
                {
                    return Z::Small(value);
                }
                Z::from(self.big().$method(other.big()))
            }
        }
    };
}
arithmetic!(Add, add, checked_add);
arithmetic!(Sub, sub, checked_sub);
arithmetic!(Mul, mul, checked_mul);
arithmetic!(Div, div, checked_div);

impl<'de> Deserialize<'de> for Z {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let token = Box::<serde_json::value::RawValue>::deserialize(d)?;
        if let Ok(n) = token.get().parse::<i128>() {
            return Ok(Self::Small(n));
        }
        BigInt::from_str(token.get())
            .map(Z::from)
            .map_err(de::Error::custom)
    }
}
impl Serialize for Z {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Small(n) => s.serialize_i128(*n),
            Self::Large(n) => serde_json::Number::from_str(&n.to_string())
                .unwrap()
                .serialize(s),
        }
    }
}

pub type Values = smallvec::SmallVec<[Z; 4]>;
pub fn zeros(n: usize) -> Values {
    smallvec::smallvec![ZERO; n]
}
pub fn plus(a: &[Z], b: &[Z]) -> Values {
    a.iter().zip(b).map(|(x, y)| x + y).collect()
}
pub fn minus(a: &[Z], b: &[Z]) -> Values {
    a.iter().zip(b).map(|(x, y)| x - y).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn arithmetic_crosses_both_inline_limits() {
        let high = Z::Small(i128::MAX);
        let large = &high + &Z::Small(1);
        let negative = &ZERO - &large;
        assert!(large > high);
        assert_eq!(negative, Z::Small(i128::MIN));
        assert!(&negative - &Z::Small(1) < negative);
        let square = &large * &large;
        assert_eq!(square.big(), BigInt::from(1) << 254);
        assert_eq!(
            serde_json::from_str::<Z>(&serde_json::to_string(&square).unwrap()).unwrap(),
            square
        );
    }
}
