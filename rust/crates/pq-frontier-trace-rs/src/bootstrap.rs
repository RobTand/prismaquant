//! `measured_runtime_prices.bootstrap_sum` for float samples: CPython's Mersenne Twister, `random()`,
//! `choices()`, `statistics.median` and the compensated float `sum()` of Python 3.12, bit for bit.
//!
//! Request: little-endian u64 words `draws, seed, offset_bits, rows`, then per row `len, bits...`.
//! Reply: the `p2.5`, `p50` and `p97.5` totals as three little-endian u64 bit patterns.
use crate::Refusal;
use std::cmp::Ordering;

const N: usize = 624;
const MAX_DRAWS: u64 = 10_000_000;

struct Ring([u32; N]);

impl Ring {
    fn get(&self, i: usize) -> u32 {
        self.0.get(i % N).copied().unwrap_or_default()
    }
    fn set(&mut self, i: usize, v: u32) {
        if let Some(slot) = self.0.get_mut(i % N) {
            *slot = v;
        }
    }
}

/// `random.Random(seed)` for an int seed below 2**64.
struct Mt {
    state: Ring,
    next: usize,
}

impl Mt {
    fn new(seed: u64) -> Self {
        let mut mt = Ring([0; N]);
        mt.set(0, 19_650_218);
        for i in 1..N {
            let prev = mt.get(i - 1);
            mt.set(
                i,
                1_812_433_253u32
                    .wrapping_mul(prev ^ (prev >> 30))
                    .wrapping_add(i as u32),
            );
        }
        let key: Vec<u32> = if seed >> 32 == 0 {
            vec![seed as u32]
        } else {
            vec![seed as u32, (seed >> 32) as u32]
        };
        let (mut i, mut j) = (1usize, 0usize);
        for _ in 0..N.max(key.len()) {
            let prev = mt.get(i - 1);
            let mixed = (mt.get(i) ^ (prev ^ (prev >> 30)).wrapping_mul(1_664_525))
                .wrapping_add(key.get(j).copied().unwrap_or_default())
                .wrapping_add(j as u32);
            mt.set(i, mixed);
            i += 1;
            j += 1;
            if i >= N {
                mt.set(0, mt.get(N - 1));
                i = 1;
            }
            if j >= key.len() {
                j = 0;
            }
        }
        for _ in 0..N - 1 {
            let prev = mt.get(i - 1);
            let mixed = (mt.get(i) ^ (prev ^ (prev >> 30)).wrapping_mul(1_566_083_941))
                .wrapping_sub(i as u32);
            mt.set(i, mixed);
            i += 1;
            if i >= N {
                mt.set(0, mt.get(N - 1));
                i = 1;
            }
        }
        mt.set(0, 0x8000_0000);
        Mt { state: mt, next: N }
    }

    fn word(&mut self) -> u32 {
        if self.next >= N {
            for k in 0..N {
                let y = (self.state.get(k) & 0x8000_0000) | (self.state.get(k + 1) & 0x7fff_ffff);
                let twist = if y & 1 == 1 { 0x9908_b0df } else { 0 };
                self.state
                    .set(k, self.state.get(k + 397) ^ (y >> 1) ^ twist);
            }
            self.next = 0;
        }
        let mut y = self.state.get(self.next);
        self.next += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }

    fn random(&mut self) -> f64 {
        let a = f64::from(self.word() >> 5);
        let b = f64::from(self.word() >> 6);
        (a * 67_108_864.0 + b) * (1.0 / 9_007_199_254_740_992.0)
    }
}

/// CPython 3.12 `sum()` over floats: Neumaier compensation, seeded by `0 + first`.
#[derive(Default)]
struct PySum {
    total: Option<f64>,
    carry: f64,
}

impl PySum {
    fn add(&mut self, x: f64) {
        let Some(sum) = self.total else {
            self.total = Some(0.0 + x);
            return;
        };
        let t = sum + x;
        self.carry += if sum.abs() >= x.abs() {
            (sum - t) + x
        } else {
            (x - t) + sum
        };
        self.total = Some(t);
    }
    fn finish(&self) -> f64 {
        match self.total {
            None => 0.0,
            Some(sum) if self.carry != 0.0 && self.carry.is_finite() => sum + self.carry,
            Some(sum) => sum,
        }
    }
}

struct Words<'a>(&'a [u8]);

impl Words<'_> {
    fn next(&mut self) -> Option<u64> {
        let (head, rest) = self.0.split_first_chunk::<8>()?;
        self.0 = rest;
        Some(u64::from_le_bytes(*head))
    }
}

fn ascending(a: &f64, b: &f64) -> Ordering {
    a.partial_cmp(b).unwrap_or(Ordering::Equal)
}

fn order(a: &(f64, usize), b: &(f64, usize)) -> Ordering {
    ascending(&a.0, &b.0).then(a.1.cmp(&b.1))
}

pub fn run(input: &[u8]) -> Result<Vec<u8>, Refusal> {
    let bad = Refusal::Malformed("bootstrap request is not a well-formed word stream");
    let mut words = Words(input);
    let (draws, seed, offset, nrows) = (words.next(), words.next(), words.next(), words.next());
    let (Some(draws), Some(seed), Some(offset), Some(nrows)) = (draws, seed, offset, nrows) else {
        return Err(bad);
    };
    let offset = f64::from_bits(offset);
    let mut rows: Vec<Vec<f64>> = Vec::new();
    for _ in 0..nrows {
        let Some(len) = words.next() else {
            return Err(bad);
        };
        let mut row = Vec::new();
        for _ in 0..len {
            let Some(bits) = words.next() else {
                return Err(bad);
            };
            row.push(f64::from_bits(bits));
        }
        rows.push(row);
    }
    if !words.0.is_empty() {
        return Err(bad);
    }
    if !(1..=MAX_DRAWS).contains(&draws) || !offset.is_finite() {
        return Err(Refusal::Decline("draws or offset outside the exact domain"));
    }
    if rows
        .iter()
        .any(|row| row.is_empty() || row.iter().any(|x| !x.is_finite()))
    {
        return Err(Refusal::Decline("empty or non-finite sample row"));
    }
    let mut rng = Mt::new(seed);
    let mut totals = Vec::with_capacity(draws as usize);
    let mut pick: Vec<(f64, usize)> = Vec::new();
    for _ in 0..draws {
        let mut sum = PySum::default();
        for row in &rows {
            let n = row.len() as f64;
            pick.clear();
            for _ in 0..row.len() {
                let index = (rng.random() * n).floor() as usize;
                let value = *row
                    .get(index)
                    .ok_or(Refusal::Decline("choices index out of range"))?;
                pick.push((value, pick.len()));
            }
            // The stable-sorted order, by selection: ties break on pick position, as `sorted` does.
            let mid = pick.len() / 2;
            pick.select_nth_unstable_by(mid, order);
            let Some(&(upper, _)) = pick.get(mid) else {
                return Err(Refusal::Decline("median of no samples"));
            };
            let median = if pick.len() % 2 == 1 {
                upper
            } else {
                let lower = pick
                    .get(..mid)
                    .and_then(|left| left.iter().copied().max_by(order));
                let Some((lower, _)) = lower else {
                    return Err(Refusal::Decline("median of no samples"));
                };
                (lower + upper) / 2.0
            };
            sum.add(median);
        }
        totals.push(offset + sum.finish());
    }
    if totals.iter().any(|t| t.is_nan()) {
        return Err(Refusal::Decline("a draw total is NaN"));
    }
    totals.sort_by(ascending);
    let count = totals.len();
    let at = |i: usize| {
        totals
            .get(i)
            .copied()
            .ok_or(Refusal::Decline("percentile index out of range"))
    };
    let lo = (0.025 * draws as f64) as usize;
    let hi = (count - 1).min((0.975 * draws as f64) as usize);
    let mut reply = Vec::with_capacity(24);
    for value in [at(lo)?, at(count / 2)?, at(hi)?] {
        reply.extend_from_slice(&value.to_bits().to_le_bytes());
    }
    Ok(reply)
}
