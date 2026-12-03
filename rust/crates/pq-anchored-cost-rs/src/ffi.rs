//! C ABI over `shape`: caller-owned flat arrays in, caller-owned arrays out.
//!
//! # Safety contract (every exported function)
//!
//! Each pointer addresses `len` initialized elements of its type, valid for the whole call
//! (reads for inputs, writes for outputs). The functions check what they can before they build
//! any slice: a pointer must be non-null when `len > 0`, aligned for its type, and its byte size
//! must fit in `isize`. Output buffers are exclusive: no output range may overlap another output
//! or any input. A violated check returns `Refusal::Args` and touches no memory. Address validity
//! and lifetime cannot be checked here and remain the caller's duty.
#![allow(unsafe_code)]
use crate::shape::{self, Refusal};
use std::mem::{align_of, size_of};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;

pub const ABI_VERSION: u32 = 1;
const PANICKED: i32 = 99;

#[no_mangle]
pub extern "C" fn pqac_abi_version() -> u32 {
    ABI_VERSION
}

/// Half-open address range of one buffer, with whether the call writes it.
#[derive(Clone, Copy)]
struct Span {
    start: usize,
    end: usize,
    writes: bool,
}

fn span<T>(ptr: *const T, len: usize, writes: bool) -> Result<Span, Refusal> {
    if len == 0 {
        return Ok(Span {
            start: 0,
            end: 0,
            writes,
        });
    }
    let bytes = len
        .checked_mul(size_of::<T>())
        .filter(|b| *b <= isize::MAX as usize);
    let start = ptr as usize;
    match (
        ptr.is_null() || !ptr.is_aligned(),
        bytes.and_then(|b| start.checked_add(b)),
    ) {
        (false, Some(end)) => Ok(Span { start, end, writes }),
        _ => Err(Refusal::Args),
    }
}

fn exclusive(spans: &[Span]) -> Result<(), Refusal> {
    for (i, a) in spans.iter().enumerate() {
        for b in spans.iter().skip(i + 1) {
            if (a.writes || b.writes) && a.start < b.end && b.start < a.end {
                return Err(Refusal::Args);
            }
        }
    }
    Ok(())
}

// SAFETY (both views): `span` accepted the pointer and `exclusive` ruled out aliasing.
unsafe fn view<'a, T>(ptr: *const T, len: usize) -> &'a [T] {
    if len == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(ptr, len) }
    }
}

unsafe fn view_mut<'a, T>(ptr: *mut T, len: usize) -> &'a mut [T] {
    if len == 0 {
        &mut []
    } else {
        unsafe { slice::from_raw_parts_mut(ptr, len) }
    }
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
/// See the module contract: each pointer addresses the stated number of elements, and the three
/// output buffers overlap nothing.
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
        exclusive(&[
            span(units, n_obs, false)?,
            span(keys, n_obs, false)?,
            span(values, n_obs, false)?,
            span(features, n_features, false)?,
            span(out_coefficients, width, true)?,
            span(out_log_shape, n_keys, true)?,
            span(out_info, 2, true)?,
        ])?;
        // SAFETY: every range passed `span` and the exclusivity check above.
        let (units, keys, values, features) = unsafe {
            (
                view(units, n_obs),
                view(keys, n_obs),
                view(values, n_obs),
                view(features, n_features),
            )
        };
        let fit = shape::fit(units, keys, values, features, width, reference)?;
        // SAFETY: as above.
        let (coefficients, log_shape, info) = unsafe {
            (
                view_mut(out_coefficients, width),
                view_mut(out_log_shape, n_keys),
                view_mut(out_info, 2),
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
/// See the module contract: each pointer addresses the stated number of elements, and the two
/// output buffers overlap nothing.
#[no_mangle]
pub unsafe extern "C" fn pqac_dex(
    n: usize,
    aura: *const f64,
    weight: *const f64,
    out_diff: *mut f64,
    out_stats: *mut f64,
) -> i32 {
    status(|| {
        exclusive(&[
            span(aura, n, false)?,
            span(weight, n, false)?,
            span(out_diff, n, true)?,
            span(out_stats, 2, true)?,
        ])?;
        // SAFETY: every range passed `span` and the exclusivity check above.
        let (aura, weight) = unsafe { (view(aura, n), view(weight, n)) };
        let (diff, rms, worst) = shape::dex(aura, weight)?;
        // SAFETY: as above.
        let (out_diff, out_stats) = unsafe { (view_mut(out_diff, n), view_mut(out_stats, 2)) };
        copy(out_diff, &diff)?;
        copy(out_stats, &[rms, worst])
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests {
    use super::*;

    /// A valid two-unit, three-rung panel and its output buffers.
    struct Call {
        units: Vec<u32>,
        keys: Vec<u32>,
        values: Vec<f64>,
        features: Vec<f64>,
        coefficients: Vec<f64>,
        log_shape: Vec<f64>,
        info: Vec<u64>,
    }

    impl Call {
        fn new() -> Self {
            let law = |level: f64, f: f64| 10f64.powf(level - 0.5 * f);
            Call {
                units: vec![0, 0, 0, 1, 1, 1],
                keys: vec![0, 1, 2, 0, 1, 2],
                values: vec![
                    law(0.0, 0.0),
                    law(0.0, 1.0),
                    law(0.0, 2.0),
                    law(1.0, 0.0),
                    law(1.0, 1.0),
                    law(1.0, 2.0),
                ],
                features: vec![0.0, 1.0, 2.0],
                coefficients: vec![0.0; 1],
                log_shape: vec![0.0; 3],
                info: vec![0; 2],
            }
        }

        fn run(
            &mut self,
            n_obs: usize,
            values: *const f64,
            out_coefficients: *mut f64,
            out_log_shape: *mut f64,
        ) -> i32 {
            // SAFETY: the buffers are live and sized as declared; refusals are what the tests probe.
            unsafe {
                pqac_fit_shape(
                    n_obs,
                    self.units.as_ptr(),
                    self.keys.as_ptr(),
                    values,
                    self.features.len(),
                    1,
                    self.features.as_ptr(),
                    0,
                    out_coefficients,
                    out_log_shape,
                    self.info.as_mut_ptr(),
                )
            }
        }

        fn ok(&mut self) -> i32 {
            let (v, c, l) = (
                self.values.as_ptr(),
                self.coefficients.as_mut_ptr(),
                self.log_shape.as_mut_ptr(),
            );
            self.run(6, v, c, l)
        }
    }

    const ARGS: i32 = Refusal::Args as i32;

    #[test]
    fn a_valid_call_fits() {
        let mut call = Call::new();
        assert_eq!(call.ok(), 0);
        assert_eq!(call.info, vec![1, 2]);
        assert!((call.coefficients[0] + 0.5).abs() < 1e-12);
        assert_eq!(pqac_abi_version(), ABI_VERSION);
    }

    #[test]
    fn null_pointers_refuse_instead_of_crashing() {
        let mut call = Call::new();
        let (c, l) = (call.coefficients.as_mut_ptr(), call.log_shape.as_mut_ptr());
        assert_eq!(call.run(6, std::ptr::null(), c, l), ARGS);
        let v = call.values.as_ptr();
        assert_eq!(call.run(6, v, std::ptr::null_mut(), l), ARGS);
    }

    #[test]
    fn misaligned_pointers_refuse() {
        let mut call = Call::new();
        let mut bytes = vec![0u8; 6 * 8 + 8];
        let skewed = bytes.as_mut_ptr().wrapping_add(1);
        let (c, l) = (call.coefficients.as_mut_ptr(), call.log_shape.as_mut_ptr());
        assert_eq!(call.run(6, skewed as *const f64, c, l), ARGS);
        assert_eq!(
            call.run(6, call.values.as_ptr(), skewed as *mut f64, l),
            ARGS
        );
    }

    #[test]
    fn oversized_lengths_refuse() {
        let mut call = Call::new();
        let (v, c, l) = (
            call.values.as_ptr(),
            call.coefficients.as_mut_ptr(),
            call.log_shape.as_mut_ptr(),
        );
        assert_eq!(call.run(usize::MAX / 4, v, c, l), ARGS);
        assert_eq!(
            call.run(isize::MAX as usize / size_of::<f64>() + 1, v, c, l),
            ARGS
        );
    }

    #[test]
    fn overlapping_outputs_or_inputs_refuse() {
        let mut call = Call::new();
        let l = call.log_shape.as_mut_ptr();
        assert_eq!(
            call.run(6, call.values.as_ptr(), l, l),
            ARGS,
            "two outputs on one buffer"
        );
        let (v, c) = (call.values.as_ptr(), call.coefficients.as_mut_ptr());
        assert_eq!(
            call.run(6, v, c, v as *mut f64),
            ARGS,
            "an output on an input"
        );
        let mut diff = vec![0.0_f64; 3];
        let d = diff.as_mut_ptr();
        // SAFETY: live buffers; the stats output deliberately overlaps the diff output.
        assert_eq!(
            unsafe {
                pqac_dex(
                    2,
                    [1.0, 2.0].as_ptr(),
                    [1.0, 1.0].as_ptr(),
                    d,
                    d.wrapping_add(1),
                )
            },
            ARGS
        );
    }
}
