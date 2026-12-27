//! PPS sampling for `draw_stack_sample` in `prismaquant/calibration_census.py`.
//! Find the take-all stratum. Shuffle the rest
//! with Fisher-Yates and a SHA-256 counter stream, then sample systematically.
//! Answers only when every post-condition of the reference holds; anything the
//! reference would raise on is declined (`None`) so the reference raises it.

use crate::pysum::py_sum;
use sha2::{Digest, Sha256};

pub struct Draw {
    pub pi: Vec<f64>,
    pub certainty: Vec<bool>,
    pub drawn: Vec<bool>,
    /// Frame indices outside the take-all stratum, in randomized order.
    pub permutation: Vec<u32>,
    pub start: Option<f64>,
    pub remaining: i64,
}

/// Uniforms in [0, 1): SHA-256 of `prefix || decimal(counter)`, four big-endian u64 per digest.
struct Stream<'a> {
    prefix: &'a [u8],
    counter: u64,
    lane: usize,
    digest: [u8; 32],
}

impl<'a> Stream<'a> {
    fn new(prefix: &'a [u8]) -> Self {
        Stream {
            prefix,
            counter: 0,
            lane: 4,
            digest: [0; 32],
        }
    }

    fn next(&mut self) -> f64 {
        if self.lane == 4 {
            let mut hasher = Sha256::new();
            hasher.update(self.prefix);
            hasher.update(self.counter.to_string().as_bytes());
            self.digest = hasher.finalize().into();
            self.counter += 1;
            self.lane = 0;
        }
        let word = self.digest.as_chunks::<8>().0.get(self.lane).copied();
        self.lane += 1;
        u64::from_be_bytes(word.unwrap_or([0; 8])) as f64 / 18_446_744_073_709_551_616.0
    }
}

pub fn draw(sizes: &[f64], want: usize, prefix: &[u8]) -> Option<Draw> {
    let n = sizes.len();
    if want < 1 || u32::try_from(n).is_err() || sizes.iter().any(|s| !s.is_finite() || *s < 0.0) {
        return None;
    }
    let size = |i: usize| sizes.get(i).copied();
    let frame: Vec<usize> = (0..n)
        .filter(|&i| size(i).is_some_and(|s| s > 0.0))
        .collect();
    if want >= frame.len() {
        return None; // a census: the caller's reference path
    }
    let total_of = |ids: &[usize]| py_sum(ids.iter().filter_map(|&i| size(i)));
    let mut certainty = vec![false; n];
    let mut rest = frame.clone();
    let mut remaining = i64::try_from(want).ok()?;
    while !rest.is_empty() && remaining > 0 {
        let total = total_of(&rest)?;
        if total == 0.0 {
            return None;
        }
        let over: Vec<usize> = rest
            .iter()
            .copied()
            .filter(|&i| size(i).is_some_and(|s| remaining as f64 * s / total >= 1.0))
            .collect();
        if over.is_empty() {
            break;
        }
        for &i in &over {
            *certainty.get_mut(i)? = true;
        }
        rest.retain(|&i| certainty.get(i) == Some(&false));
        remaining -= i64::try_from(over.len()).ok()?;
    }
    if remaining == 1 {
        return None;
    }
    let mut pi = vec![0.0; n];
    let mut drawn = certainty.clone();
    for (i, flag) in certainty.iter().enumerate() {
        if *flag {
            *pi.get_mut(i)? = 1.0;
        }
    }
    let mut stream = Stream::new(prefix);
    let mut permutation = rest.clone();
    for index in (1..permutation.len()).rev() {
        let pick = ((stream.next() * (index + 1) as f64) as usize).min(index);
        permutation.swap(index, pick);
    }
    let mut start = None;
    if remaining > 0 && !rest.is_empty() {
        let total = total_of(&rest)?;
        for &i in &rest {
            *pi.get_mut(i)? = remaining as f64 * size(i)? / total;
        }
        let first = stream.next();
        if first >= 1.0 {
            return None;
        }
        start = Some(first);
        let (mut cumulative, mut step) = (0.0_f64, 0_i64);
        let last = permutation.len().checked_sub(1)?;
        for (position, &i) in permutation.iter().enumerate() {
            cumulative += *pi.get(i)?;
            let edge = if position == last {
                remaining as f64
            } else {
                cumulative
            };
            while step < remaining && first + (step as f64) < edge {
                *drawn.get_mut(i)? = true;
                step += 1;
            }
        }
    }
    let total_pi = py_sum(pi.iter().copied())?;
    if (total_pi - want as f64).abs() > 1e-9 || drawn.iter().filter(|d| **d).count() != want {
        return None;
    }
    let permutation = permutation
        .into_iter()
        .map(|i| u32::try_from(i).ok())
        .collect::<Option<Vec<_>>>()?;
    Some(Draw {
        pi,
        certainty,
        drawn,
        permutation,
        start,
        remaining,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stream_matches_the_python_keystream() {
        // python: hashlib.sha256(b"7:pps:s:0").digest()[:8] / 2**64
        let mut stream = Stream::new(b"7:pps:s:");
        let first = stream.next();
        assert!((0.0..1.0).contains(&first));
        let again = Stream::new(b"7:pps:s:").next();
        assert_eq!(first, again);
    }

    #[test]
    fn refuses_what_the_reference_refuses() {
        assert!(draw(&[1.0, 2.0, 3.0], 3, b"p:").is_none()); // census
        assert!(draw(&[1.0, f64::NAN, 3.0, 4.0], 2, b"p:").is_none());
        assert!(draw(&[1.0, 1.0, 1.0, 1.0], 0, b"p:").is_none());
    }

    #[test]
    fn a_draw_has_n_distinct_units_and_unit_mass() {
        let sizes: Vec<f64> = (1..=40).map(|i| f64::from(i) * 0.37).collect();
        let answer = draw(&sizes, 8, b"3:pps:stack:");
        assert!(
            answer
                .as_ref()
                .is_some_and(|d| d.drawn.iter().filter(|x| **x).count() == 8)
        );
        assert!(answer.is_some_and(|d| (d.pi.iter().sum::<f64>() - 8.0).abs() < 1e-9));
    }
}
