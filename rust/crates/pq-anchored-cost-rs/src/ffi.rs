//! C ABI over `shape`: caller-owned flat arrays in, caller-owned arrays out.
#![allow(unsafe_code)]
use crate::shape::{self, Refusal};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;

pub const ABI_VERSION: u32 = 1;
const PANICKED: i32 = 99;

#[no_mangle]
pub extern "C" fn pqac_abi_version() -> u32 {
    ABI_VERSION
}

unsafe fn input<'a, T>(ptr: *const T, len: usize) -> Result<&'a [T], Refusal> {
    match (ptr.is_null(), len) {
        (_, 0) => Ok(&[]),
        (true, _) => Err(Refusal::Args),
        // SAFETY: the caller promises `ptr` addresses `len` initialized elements.
        (false, _) => Ok(unsafe { slice::from_raw_parts(ptr, len) }),
    }
}

unsafe fn output<'a, T>(ptr: *mut T, len: usize) -> Result<&'a mut [T], Refusal> {
    if ptr.is_null() {
        return Err(Refusal::Args);
    }
    // SAFETY: the caller promises `ptr` addresses `len` writable elements.
    Ok(unsafe { slice::from_raw_parts_mut(ptr, len) })
}

fn copy<T: Copy>(to: &mut [T], from: &[T]) -> Result<(), Refusal> {
    if to.len() != from.len() {
        return Err(Refusal::Args);
    }
    to.copy_from_slice(from);
    Ok(())
}

fn status(run: impl FnOnce() -> Result<(), Refusal>) -> i32 {
    match catch_unwind(AssertUnwindSafe(run)) {
        Ok(Ok(())) => 0,
        Ok(Err(refusal)) => refusal as i32,
        Err(_) => PANICKED,
    }
}

/// Fit the centered log shape. `features` is `n_keys * width` row-major; outputs are
/// `out_coefficients[width]`, `out_log_shape[n_keys]` and `out_info = [rank, n_units]`.
///
/// # Safety
/// Every pointer must address the stated number of elements of its type.
#[no_mangle]
pub unsafe extern "C" fn pqac_fit_shape(
    n_obs: usize,
    units: *const u32,
    keys: *const u32,
    values: *const f64,
    n_features: usize,
    width: usize,
    features: *const f64,
    reference: usize,
    out_coefficients: *mut f64,
    out_log_shape: *mut f64,
    out_info: *mut u64,
) -> i32 {
    status(|| {
        let n_keys = n_features.checked_div(width).ok_or(Refusal::Args)?;
        // SAFETY: forwarded caller contract.
        let (units, keys, values, features) = unsafe {
            (
                input(units, n_obs)?,
                input(keys, n_obs)?,
                input(values, n_obs)?,
                input(features, n_features)?,
            )
        };
        let fit = shape::fit(units, keys, values, features, width, reference)?;
        // SAFETY: forwarded caller contract.
        let (coefficients, log_shape, info) = unsafe {
            (
                output(out_coefficients, width)?,
                output(out_log_shape, n_keys)?,
                output(out_info, 2)?,
            )
        };
        copy(coefficients, &fit.coefficients)?;
        copy(log_shape, &fit.log_shape)?;
        copy(info, &[fit.rank as u64, fit.n_units as u64])
    })
}

/// Residual diagnostic over `n` formats; `out_stats = [rms, max_abs]`.
///
/// # Safety
/// Every pointer must address the stated number of elements of its type.
#[no_mangle]
pub unsafe extern "C" fn pqac_dex(
    n: usize,
    aura: *const f64,
    weight: *const f64,
    out_diff: *mut f64,
    out_stats: *mut f64,
) -> i32 {
    status(|| {
        // SAFETY: forwarded caller contract.
        let (aura, weight) = unsafe { (input(aura, n)?, input(weight, n)?) };
        let (diff, rms, worst) = shape::dex(aura, weight)?;
        // SAFETY: forwarded caller contract.
        let (out_diff, out_stats) = unsafe { (output(out_diff, n)?, output(out_stats, 2)?) };
        copy(out_diff, &diff)?;
        copy(out_stats, &[rms, worst])
    })
}

/// Price `n` candidates as `anchor * (num / den)`; the first invalid cell refuses the whole run.
///
/// # Safety
/// Every pointer must address the stated number of elements of its type.
#[no_mangle]
pub unsafe extern "C" fn pqac_extrapolate(
    n: usize,
    num: *const f64,
    den: *const f64,
    anchor: *const f64,
    out_ratio: *mut f64,
    out_value: *mut f64,
) -> i32 {
    status(|| {
        // SAFETY: forwarded caller contract.
        let (num, den, anchor) = unsafe { (input(num, n)?, input(den, n)?, input(anchor, n)?) };
        let (ratios, values) = shape::extrapolate(num, den, anchor)?;
        // SAFETY: forwarded caller contract.
        let (out_ratio, out_value) = unsafe { (output(out_ratio, n)?, output(out_value, n)?) };
        copy(out_ratio, &ratios)?;
        copy(out_value, &values)
    })
}
