//! C ABI: caller-owned flat arrays in, caller-owned arrays out.
//!
//! Status: 0 answered, 1 answered "infeasible", 2 declined, 3 bad arguments,
//! 99 panic. Every entry point checks its pointers and lengths and catches unwinds.
#![allow(unsafe_code)]
use crate::{Refusal, Unit};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;

pub const ABI_VERSION: u32 = 2;
const INFEASIBLE: i32 = 1;
const PANICKED: i32 = 99;

#[no_mangle]
pub extern "C" fn pqalloc_abi_version() -> u32 {
    ABI_VERSION
}

/// The byte range `len` elements at `ptr` occupy, for a non-null, aligned pointer whose
/// range fits in `isize` and does not wrap. Empty ranges are always valid.
fn span<T>(ptr: *const T, len: usize) -> Result<(usize, usize), Refusal> {
    let start = ptr as usize;
    if len == 0 {
        return Ok((start, start));
    }
    let size = std::mem::size_of::<T>().max(1);
    if ptr.is_null()
        || ptr.align_offset(std::mem::align_of::<T>()) != 0
        || len > isize::MAX as usize / size
    {
        return Err(Refusal::Args);
    }
    let end = len
        .checked_mul(size)
        .and_then(|bytes| start.checked_add(bytes))
        .ok_or(Refusal::Args)?;
    Ok((start, end))
}

/// # Safety
/// `ptr` must address `len` initialized elements; `span` has accepted `(ptr, len)`.
unsafe fn input<'a, T>(ptr: *const T, len: usize) -> &'a [T] {
    if len == 0 {
        &[]
    } else {
        // SAFETY: forwarded caller contract; `span` checked null, alignment and size.
        unsafe { slice::from_raw_parts(ptr, len) }
    }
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
/// of `dbins`/`gain`/`idx`; `out[u]` receives its chosen candidate index. `traps`
/// holds the floating-point events (`crate::OVERFLOW`, `crate::INVALID`) the caller's
/// numpy would report; the kernel declines when one of them occurs.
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
    traps: u32,
    out: *mut i64,
) -> i32 {
    status(|| {
        let n_offsets = n_units.checked_add(1).ok_or(Refusal::Args)?;
        // Checked on the raw pointers, before any slice exists.
        let inputs = [
            span(offsets, n_offsets)?,
            span(dbins, n_options)?,
            span(gain, n_options)?,
            span(idx, n_options)?,
            span(fallback_dbins, n_units)?,
        ];
        let out_span = span(out, n_units)?;
        if out.is_null() {
            return Err(Refusal::Args);
        }
        disjoint(out_span, &inputs)?;
        // SAFETY: forwarded caller contract, with every span checked above.
        let (offsets, dbins, gain, idx, fallback, out) = unsafe {
            (
                input(offsets, n_offsets),
                input(dbins, n_options),
                input(gain, n_options),
                input(idx, n_options),
                input(fallback_dbins, n_units),
                if n_units == 0 {
                    &mut []
                } else {
                    slice::from_raw_parts_mut(out, n_units)
                },
            )
        };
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
        match crate::dp(&units, n_bins, traps)? {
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

    /// # Safety
    /// The pointers must address the stated element counts, or be refused by `span`.
    unsafe fn raw(n_options: usize, dbins: *const i64, gain: *const f64, out: *mut i64) -> i32 {
        let offsets = [0_u64, 2];
        let fallback = [0_i64];
        // SAFETY: forwarded caller contract.
        unsafe {
            pqalloc_dp(
                1,
                4,
                offsets.as_ptr(),
                n_options,
                dbins,
                gain,
                dbins,
                fallback.as_ptr(),
                0,
                out,
            )
        }
    }

    fn call(offsets: &[u64], dbins: &[i64], gain: &[f64], out: *mut i64) -> i32 {
        // SAFETY: every pointer addresses the stated number of elements.
        unsafe {
            pqalloc_dp(
                offsets.len() - 1,
                4,
                offsets.as_ptr(),
                dbins.len(),
                dbins.as_ptr(),
                gain.as_ptr(),
                dbins.as_ptr(),
                dbins.as_ptr(),
                0,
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
        assert_eq!(unsafe { raw(2, shared, gain.as_ptr(), shared) }, 3);
        assert_eq!(call(&[1, 2], &dbins, &gain, out.as_mut_ptr()), 3);
        assert_eq!(call(&[0, 3], &dbins, &gain, out.as_mut_ptr()), 3);
    }

    #[test]
    fn misaligned_oversized_and_wrapping_spans_are_refused() {
        let gain = [0.0, 1.0];
        let mut out = [0_i64];
        let bytes = [0_u64; 4];
        let misaligned = (bytes.as_ptr() as *const u8).wrapping_add(1) as *const i64;
        let aligned = bytes.as_ptr() as *const i64;
        let wrapping = (usize::MAX - 7) as *const i64;
        // SAFETY: each call is refused by `span` before any pointer is read.
        unsafe {
            assert_eq!(raw(2, misaligned, gain.as_ptr(), out.as_mut_ptr()), 3);
            assert_eq!(
                raw(usize::MAX / 4, aligned, gain.as_ptr(), out.as_mut_ptr()),
                3
            );
            assert_eq!(
                raw(
                    isize::MAX as usize / 8 + 1,
                    aligned,
                    gain.as_ptr(),
                    out.as_mut_ptr()
                ),
                3
            );
            assert_eq!(raw(2, wrapping, gain.as_ptr(), out.as_mut_ptr()), 3);
        }
    }

    #[test]
    fn no_units_never_slice_a_misaligned_output() {
        let offsets = [0_u64];
        let bytes = [0_u64; 2];
        let misaligned = (bytes.as_ptr() as *mut u8).wrapping_add(1) as *mut i64;
        // SAFETY: no output element exists, so the misaligned pointer is never read or written.
        let status = unsafe {
            pqalloc_dp(
                0,
                4,
                offsets.as_ptr(),
                0,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                0,
                misaligned,
            )
        };
        assert_eq!(status, 0);
    }

    #[test]
    fn a_trapped_overflow_declines() {
        let (offsets, dbins, gain) = ([0_u64, 2, 4], [0_i64, 1, 0, 1], [0.0, 1e308, 0.0, 1e308]);
        let mut out = [0_i64; 2];
        let run = |traps: u32, out: &mut [i64; 2]| {
            // SAFETY: every pointer addresses the stated number of elements.
            unsafe {
                pqalloc_dp(
                    2,
                    4,
                    offsets.as_ptr(),
                    4,
                    dbins.as_ptr(),
                    gain.as_ptr(),
                    dbins.as_ptr(),
                    dbins.as_ptr(),
                    traps,
                    out.as_mut_ptr(),
                )
            }
        };
        assert_eq!(run(crate::OVERFLOW, &mut out), 2);
        assert_eq!(run(crate::INVALID, &mut out), 0);
        assert_eq!(out, [1, 1]);
    }
}
