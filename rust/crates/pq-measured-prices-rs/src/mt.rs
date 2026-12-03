//! MT19937 seeded the way CPython seeds `random.Random(int)`.
//!
//! CPython feeds the 32-bit words of `abs(seed)`, least significant first, to
//! `init_by_array`, and builds each float from two draws (`genrand_res53`).
//! The index arithmetic below is reduced modulo the fixed state length.
#![allow(clippy::indexing_slicing)]

const N: usize = 624;
const M: usize = 397;

pub struct Mt {
    state: [u32; N],
    index: usize,
}

impl Mt {
    /// `init_by_array`; an empty key is a caller error and reads as key `[0]`.
    pub fn from_key(key: &[u32]) -> Mt {
        let mut state = [0u32; N];
        state[0] = 19_650_218;
        for i in 1..N {
            let prev = state[i - 1];
            state[i] = 1_812_433_253u32
                .wrapping_mul(prev ^ (prev >> 30))
                .wrapping_add(i as u32);
        }
        let zero = [0u32];
        let key = if key.is_empty() { &zero[..] } else { key };
        let (mut i, mut j) = (1usize, 0usize);
        for _ in 0..N.max(key.len()) {
            let prev = state[i - 1];
            state[i] = (state[i] ^ (prev ^ (prev >> 30)).wrapping_mul(1_664_525))
                .wrapping_add(key[j])
                .wrapping_add(j as u32);
            i += 1;
            j += 1;
            if i >= N {
                state[0] = state[N - 1];
                i = 1;
            }
            if j >= key.len() {
                j = 0;
            }
        }
        for _ in 0..N - 1 {
            let prev = state[i - 1];
            state[i] = (state[i] ^ (prev ^ (prev >> 30)).wrapping_mul(1_566_083_941))
                .wrapping_sub(i as u32);
            i += 1;
            if i >= N {
                state[0] = state[N - 1];
                i = 1;
            }
        }
        state[0] = 0x8000_0000;
        Mt { state, index: N }
    }

    fn next_u32(&mut self) -> u32 {
        if self.index >= N {
            let twist = |upper: u32, lower: u32| {
                let y = (upper & 0x8000_0000) | (lower & 0x7fff_ffff);
                (y >> 1) ^ if y & 1 == 1 { 0x9908_b0df } else { 0 }
            };
            for k in 0..N - M {
                self.state[k] = self.state[k + M] ^ twist(self.state[k], self.state[k + 1]);
            }
            for k in N - M..N - 1 {
                self.state[k] = self.state[k + M - N] ^ twist(self.state[k], self.state[k + 1]);
            }
            self.state[N - 1] = self.state[M - 1] ^ twist(self.state[N - 1], self.state[0]);
            self.index = 0;
        }
        let mut y = self.state[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }

    /// `random.random()`: a 53-bit float in [0, 1).
    pub fn random(&mut self) -> f64 {
        let a = f64::from(self.next_u32() >> 5);
        let b = f64::from(self.next_u32() >> 6);
        (a * 67_108_864.0 + b) * (1.0 / 9_007_199_254_740_992.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Reference values from CPython 3.12: random.Random(seed).random().
    #[test]
    fn matches_cpython_streams() {
        let mut a = Mt::from_key(&[237]);
        assert_eq!(a.random().to_bits(), REF_237[0].to_bits());
        assert_eq!(a.random().to_bits(), REF_237[1].to_bits());
        assert_eq!(a.random().to_bits(), REF_237[2].to_bits());
        let mut b = Mt::from_key(&[0]);
        assert_eq!(b.random().to_bits(), REF_0[0].to_bits());
        let mut c = Mt::from_key(&[0xffff_ffff, 0xffff_ffff, 1]);
        assert_eq!(c.random().to_bits(), REF_BIG[0].to_bits());
    }

    const REF_237: [f64; 3] = [0.6225259266420454, 0.9050618497174403, 0.9702050629076029];
    const REF_0: [f64; 1] = [0.8444218515250481];
    const REF_BIG: [f64; 1] = [0.31055883375097393];
}
