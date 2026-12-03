//! C ABI: caller-owned flat arrays in, caller-owned arrays out.
//!
//! Status: 0 answered, 1 answered "infeasible", 2 declined, 3 bad arguments,
//! 99 panic. Every entry point checks its pointers and lengths and catches unwinds.
#![allow(unsafe_code)]
use crate::{Refusal, Unit};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;

pub const ABI_VERSION: u32 = 1;
const INFEASIBLE: i32 = 1;
const PANICKED: i32 = 99;

#[no_mangle]
pub extern "C" fn pqalloc_abi_version() -> u32 {
    ABI_VERSION
}

/// # Safety
/// `ptr` must address `len` initialized elements, or be anything when `len` is 0.
unsafe fn input<'a, T>(ptr: *const T, len: usize) -> Result<&'a [T], Refusal> {
    match (ptr.is_null(), len) {
        (_, 0) => Ok(&[]),
        (true, _) => Err(Refusal::Args),
        // SAFETY: forwarded caller contract.
        (false, _) => Ok(unsafe { slice::from_raw_parts(ptr, len) }),
    }
}

/// # Safety
/// `ptr` must address `len` writable elements that no input aliases.
unsafe fn output<'a, T>(ptr: *mut T, len: usize) -> Result<&'a mut [T], Refusal> {
    if ptr.is_null() {
        return Err(Refusal::Args);
    }
    // SAFETY: forwarded caller contract.
    Ok(unsafe { slice::from_raw_parts_mut(ptr, len) })
}

/// Refuse an output that overlaps any input: the kernels read inputs after writing.
fn disjoint<T, U>(out: &[T], inputs: &[(*const U, usize)]) -> Result<(), Refusal> {
    let lo = out.as_ptr() as usize;
    let hi = lo.saturating_add(std::mem::size_of_val(out));
    let overlaps = inputs.iter().any(|&(ptr, len)| {
        let start = ptr as usize;
        let end = start.saturating_add(len.saturating_mul(std::mem::size_of::<U>()));
        len != 0 && start < hi && lo < end
    });
    if overlaps {
        Err(Refusal::Args)
    } else {
        Ok(())
    }
}

fn status(run: impl FnOnce() -> Result<i32, Refusal>) -> i32 {
    match catch_unwind(AssertUnwindSafe(run)) {
        Ok(Ok(code)) => code,
        Ok(Err(refusal)) => refusal as i32,
        Err(_) => PANICKED,
    }
}

/// The DP of `solve_allocation`. Unit `u` owns options `offsets[u]..offsets[u+1]`
/// of `dbins`/`gain`/`idx`; `out[u]` receives its chosen candidate index.
///
/// # Safety
/// Every pointer must address the stated number of elements of its type.
#[no_mangle]
pub unsafe extern "C" fn pqalloc_dp(
    n_units: usize,
    n_bins: usize,
    offsets: *const u64,
    n_options: usize,
    dbins: *const i64,
    gain: *const f64,
    idx: *const i64,
    fallback_dbins: *const i64,
    out: *mut i64,
) -> i32 {
    status(|| {
        let n_offsets = n_units.checked_add(1).ok_or(Refusal::Args)?;
        // SAFETY: forwarded caller contract.
        let (offsets, dbins, gain, idx, fallback) = unsafe {
            (
                input(offsets, n_offsets)?,
                input(dbins, n_options)?,
                input(gain, n_options)?,
                input(idx, n_options)?,
                input(fallback_dbins, n_units)?,
            )
        };
        // SAFETY: forwarded caller contract.
        let out = unsafe { output(out, n_units)? };
        disjoint(out, &[(offsets.as_ptr() as *const u8, 8 * offsets.len())])?;
        disjoint(
            out,
            &[
                (dbins.as_ptr(), dbins.len()),
                (idx.as_ptr(), idx.len()),
                (fallback.as_ptr(), fallback.len()),
            ],
        )?;
        disjoint(out, &[(gain.as_ptr(), gain.len())])?;
        if offsets.first() != Some(&0) || offsets.last().copied() != u64::try_from(n_options).ok() {
            return Err(Refusal::Args);
        }
        let units = offsets
            .windows(2)
            .zip(fallback)
            .map(|(w, &fallback_dbins)| {
                let (lo, hi) = match w {
                    [lo, hi] if lo <= hi => (usize::try_from(*lo), usize::try_from(*hi)),
                    _ => return Err(Refusal::Args),
                };
                let range = lo.map_err(|_| Refusal::Args)?..hi.map_err(|_| Refusal::Args)?;
                Ok(Unit {
                    dbins: dbins.get(range.clone()).ok_or(Refusal::Args)?,
                    gain: gain.get(range.clone()).ok_or(Refusal::Args)?,
                    idx: idx.get(range).ok_or(Refusal::Args)?,
                    fallback_dbins,
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        match crate::dp(&units, n_bins)? {
            Some(chosen) => {
                out.copy_from_slice(&chosen);
                Ok(0)
            }
            None => Ok(INFEASIBLE),
        }
    })
}

/// `_kneedle_convex_decreasing`; `out[0]` receives the knee index.
///
/// # Safety
/// `x` and `y` must address `n` doubles and `out` one `u64`.
#[no_mangle]
pub unsafe extern "C" fn pqalloc_kneedle(
    n: usize,
    x: *const f64,
    y: *const f64,
    out: *mut u64,
) -> i32 {
    status(|| {
        // SAFETY: forwarded caller contract.
        let (x, y, out) = unsafe { (input(x, n)?, input(y, n)?, output(out, 1)?) };
        disjoint(
            out,
            &[
                (x.as_ptr() as *const u8, 8 * n),
                (y.as_ptr() as *const u8, 8 * n),
            ],
        )?;
        let knee = crate::kneedle(x, y)?;
        let slot = out.first_mut().ok_or(Refusal::Args)?;
        *slot = u64::try_from(knee).map_err(|_| Refusal::Args)?;
        Ok(0)
    })
}

/// `prune_dominated`; `out` receives the kept row indices and `out_len[0]` their count.
///
/// # Safety
/// `bytes`/`cost`/`out` must address `n` elements each and `out_len` one `u64`.
#[no_mangle]
pub unsafe extern "C" fn pqalloc_prune(
    n: usize,
    bytes: *const i64,
    cost: *const f64,
    out: *mut u64,
    out_len: *mut u64,
) -> i32 {
    status(|| {
        // SAFETY: forwarded caller contract.
        let (bytes, cost, out, out_len) = unsafe {
            (
                input(bytes, n)?,
                input(cost, n)?,
                output(out, n)?,
                output(out_len, 1)?,
            )
        };
        let inputs = [
            (bytes.as_ptr() as *const u8, 8 * n),
            (cost.as_ptr() as *const u8, 8 * n),
        ];
        disjoint(out, &inputs)?;
        disjoint(out_len, &inputs)?;
        disjoint(out_len, &[(out.as_ptr() as *const u8, 8 * n)])?;
        let kept = crate::prune_dominated(bytes, cost)?;
        for (slot, &i) in out.iter_mut().zip(&kept) {
            *slot = u64::try_from(i).map_err(|_| Refusal::Args)?;
        }
        let len = out_len.first_mut().ok_or(Refusal::Args)?;
        *len = u64::try_from(kept.len()).map_err(|_| Refusal::Args)?;
        Ok(0)
    })
}
