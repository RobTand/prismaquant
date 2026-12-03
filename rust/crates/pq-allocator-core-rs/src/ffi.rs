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

/// The byte range `len` elements at `ptr` occupy.
fn span<T>(ptr: *const T, len: usize) -> (usize, usize) {
    let start = ptr as usize;
    (
        start,
        start.saturating_add(len.saturating_mul(std::mem::size_of::<T>())),
    )
}

/// Refuse an output that overlaps any non-empty input.
fn disjoint(out: (usize, usize), inputs: &[(usize, usize)]) -> Result<(), Refusal> {
    if inputs
        .iter()
        .any(|&(lo, hi)| lo < hi && lo < out.1 && out.0 < hi)
    {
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
        // Checked on the raw pointers, before any slice exists.
        let inputs = [
            span(offsets, n_offsets),
            span(dbins, n_options),
            span(gain, n_options),
            span(idx, n_options),
            span(fallback_dbins, n_units),
        ];
        disjoint(span(out, n_units), &inputs)?;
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

#[cfg(test)]
mod tests {
    use super::*;

    fn call(offsets: &[u64], dbins: &[i64], gain: &[f64], out: *mut i64) -> i32 {
        let n = dbins.len();
        // SAFETY: every pointer addresses the stated number of elements.
        unsafe {
            pqalloc_dp(
                offsets.len() - 1,
                4,
                offsets.as_ptr(),
                n,
                dbins.as_ptr(),
                gain.as_ptr(),
                dbins.as_ptr(),
                dbins.as_ptr(),
                out,
            )
        }
    }

    #[test]
    fn null_aliased_and_malformed_arguments_are_refused() {
        let (offsets, dbins, gain) = ([0_u64, 2], [0_i64, 1], [0.0, 1.0]);
        let mut out = [9_i64];
        assert_eq!(call(&offsets, &dbins, &gain, out.as_mut_ptr()), 0);
        assert_eq!(out, [1]);
        assert_eq!(call(&offsets, &dbins, &gain, std::ptr::null_mut()), 3);
        let mut aliased = dbins;
        let shared = aliased.as_mut_ptr();
        // SAFETY: the kernel must refuse before it writes through the aliased pointer.
        let status = unsafe {
            pqalloc_dp(
                1,
                4,
                offsets.as_ptr(),
                2,
                shared,
                gain.as_ptr(),
                shared,
                shared,
                shared,
            )
        };
        assert_eq!(status, 3);
        assert_eq!(call(&[1, 2], &dbins, &gain, out.as_mut_ptr()), 3);
        assert_eq!(call(&[0, 3], &dbins, &gain, out.as_mut_ptr()), 3);
    }
}
