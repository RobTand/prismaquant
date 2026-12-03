//! Native kernels behind `prismaquant/joint_quanta_rs.py` (PQ #5661).
//!
//! A binary C ABI over caller-owned arrays: no JSON, no allocation across the
//! boundary. Every export returns `OK` (answered), `DECLINED` (the Python reference
//! answers, including with its own refusal) or `FAULT` (a bad pointer, a bad size or a
//! caught panic; the bridge raises, it never falls back).

mod draw;
mod pysum;

use std::mem::MaybeUninit;
use std::panic::{AssertUnwindSafe, catch_unwind};

const OK: i32 = 0;
const DECLINED: i32 = 1;
const FAULT: i32 = -1;

/// Bumped with any change to an export's signature or meaning.
pub const ABI_VERSION: u32 = 2;

#[unsafe(no_mangle)]
pub extern "C" fn pq_abi_version() -> u32 {
    ABI_VERSION
}

/// An address range a caller handed over, checked before any slice is formed.
#[derive(Clone, Copy)]
struct Span {
    start: usize,
    end: usize,
}

impl Span {
    fn overlaps(self, other: Span) -> bool {
        self.start < self.end
            && other.start < other.end
            && self.start < other.end
            && other.start < self.end
    }
}

/// Null, alignment, size and end-address wrap of `len` values of `T` at `ptr`. An empty
/// buffer is any address: no slice is ever formed over it.
fn span<T>(ptr: *const T, len: usize) -> Option<Span> {
    let bytes = len.checked_mul(size_of::<T>())?;
    if bytes > isize::MAX as usize || (len > 0 && (ptr.is_null() || !ptr.is_aligned())) {
        return None;
    }
    let start = ptr as usize;
    Some(Span {
        start,
        end: start.checked_add(bytes)?,
    })
}

/// # Safety
/// `ptr` must point at `len` readable, initialized `T` when `len > 0`.
unsafe fn input<'a, T>(ptr: *const T, len: usize) -> Option<&'a [T]> {
    span(ptr, len)?;
    if len == 0 {
        return Some(&[]);
    }
    Some(unsafe { std::slice::from_raw_parts(ptr, len) })
}

/// The caller's output buffer as possibly uninitialized slots: it is never read, only written.
///
/// # Safety
/// `ptr` must point at `len` writable `T` no other reference aliases when `len > 0`.
unsafe fn output<'a, T>(ptr: *mut T, len: usize) -> Option<&'a mut [MaybeUninit<T>]> {
    span(ptr, len)?;
    if len == 0 {
        return Some(&mut []);
    }
    Some(unsafe { std::slice::from_raw_parts_mut(ptr.cast::<MaybeUninit<T>>(), len) })
}

/// Write `values` into the first slots of an output buffer.
fn fill<T: Copy>(slots: &mut [MaybeUninit<T>], values: &[T]) -> Option<()> {
    if slots.len() < values.len() {
        return None;
    }
    for (slot, value) in slots.iter_mut().zip(values) {
        slot.write(*value);
    }
    Some(())
}

/// True when no writable span overlaps any other span, readable or writable.
fn writes_are_disjoint(readable: &[Span], writable: &[Span]) -> bool {
    writable.iter().enumerate().all(|(index, out)| {
        readable.iter().all(|other| !out.overlaps(*other))
            && writable
                .iter()
                .skip(index + 1)
                .all(|other| !out.overlaps(*other))
    })
}

fn guarded(body: impl FnOnce() -> Option<i32>) -> i32 {
    catch_unwind(AssertUnwindSafe(body))
        .ok()
        .flatten()
        .unwrap_or(FAULT)
}

/// The PPS draw. `out_pi` and `out_flags` have `n` slots (flag bit 0 = certainty,
/// bit 1 = drawn); `out_perm` has `n` slots, of which `out_meta[0]` are filled;
/// `out_meta` = `[permutation length, random draws, has start]`.
///
/// # Safety
/// Every pointer must be valid for its stated length (see [`input`], [`output`]).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pq_draw(
    sizes: *const f64,
    n: usize,
    want: usize,
    prefix: *const u8,
    prefix_len: usize,
    out_pi: *mut f64,
    out_flags: *mut u8,
    out_perm: *mut u32,
    out_meta: *mut i64,
    out_start: *mut f64,
) -> i32 {
    guarded(|| {
        let readable = [span(sizes, n)?, span(prefix, prefix_len)?];
        let writable = [
            span(out_pi, n)?,
            span(out_flags, n)?,
            span(out_perm, n)?,
            span(out_meta, 3)?,
            span(out_start, 1)?,
        ];
        if !writes_are_disjoint(&readable, &writable) {
            return None;
        }
        let (sizes, prefix) = unsafe { (input(sizes, n)?, input(prefix, prefix_len)?) };
        let (pi, flags, perm) = unsafe {
            (
                output(out_pi, n)?,
                output(out_flags, n)?,
                output(out_perm, n)?,
            )
        };
        let (meta, start) = unsafe { (output(out_meta, 3)?, output(out_start, 1)?) };
        let Some(answer) = draw::draw(sizes, want, prefix) else {
            return Some(DECLINED);
        };
        let flag_bytes: Vec<u8> = answer
            .certainty
            .iter()
            .zip(&answer.drawn)
            .map(|(c, d)| u8::from(*c) | (u8::from(*d) << 1))
            .collect();
        fill(pi, &answer.pi)?;
        fill(flags, &flag_bytes)?;
        fill(perm, &answer.permutation)?;
        fill(
            meta,
            &[
                i64::try_from(answer.permutation.len()).ok()?,
                answer.remaining,
                i64::from(answer.start.is_some()),
            ],
        )?;
        fill(start, &[answer.start.unwrap_or(0.0)])?;
        Some(OK)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_panic_is_a_fault_not_an_unwind_across_the_boundary() {
        let fault = guarded(|| std::panic::resume_unwind(Box::new("boom")));
        assert_eq!(fault, FAULT);
        assert_eq!(guarded(|| Some(OK)), OK);
        assert_eq!(guarded(|| None), FAULT);
    }

    #[test]
    fn spans_refuse_misaligned_oversized_and_wrapping_ranges() {
        let odd = std::ptr::without_provenance::<f64>(1);
        assert!(span(odd, 1).is_none(), "misaligned");
        assert!(span(std::ptr::null::<f64>(), 1).is_none(), "null");
        assert!(
            span(std::ptr::without_provenance::<u64>(8), usize::MAX / 4).is_none(),
            "oversized"
        );
        let top = std::ptr::without_provenance::<u64>(usize::MAX - 15);
        assert!(span(top, 2).is_none(), "end address wraps");
        assert!(span(top, 1).is_some_and(|s| s.end == usize::MAX - 7));
    }

    #[test]
    fn an_empty_buffer_is_any_address_and_forms_no_slice() {
        let odd = std::ptr::without_provenance::<f64>(1);
        assert!(unsafe { input(odd, 0) }.is_some_and(<[f64]>::is_empty));
        assert!(unsafe { output(std::ptr::without_provenance_mut::<u32>(3), 0) }.is_some());
        assert!(unsafe { input(odd, 1) }.is_none());
    }

    #[test]
    fn overlapping_spans_are_found_and_adjacent_ones_are_not() {
        let a = Span { start: 0, end: 8 };
        let b = Span { start: 8, end: 16 };
        let c = Span { start: 4, end: 12 };
        assert!(writes_are_disjoint(&[a], &[b]));
        assert!(!writes_are_disjoint(&[a], &[c]));
        assert!(!writes_are_disjoint(&[], &[a, c]));
        assert!(writes_are_disjoint(&[], &[a, Span { start: 4, end: 4 }]));
    }

    #[test]
    fn a_draw_with_overlapping_outputs_is_a_fault_and_writes_nothing() {
        let sizes = [1.0_f64; 4];
        let mut shared = [0.0_f64; 4];
        let mut order = [0_u32; 4];
        let mut meta = [0_i64; 3];
        let mut start = [0.0_f64];
        let pi = shared.as_mut_ptr();
        let code = unsafe {
            pq_draw(
                sizes.as_ptr(),
                4,
                2,
                b"p:".as_ptr(),
                2,
                pi,
                pi.cast::<u8>(),
                order.as_mut_ptr(),
                meta.as_mut_ptr(),
                start.as_mut_ptr(),
            )
        };
        assert_eq!(code, FAULT);
        assert!(shared.iter().all(|v| *v == 0.0));
        let mut flags = [0_u8; 4];
        let mut pi_out = [0.0_f64; 4];
        let code = unsafe {
            pq_draw(
                sizes.as_ptr(),
                4,
                2,
                b"p:".as_ptr(),
                2,
                pi_out.as_mut_ptr(),
                flags.as_mut_ptr(),
                order.as_mut_ptr(),
                meta.as_mut_ptr(),
                pi_out.as_mut_ptr().cast::<f64>(),
            )
        };
        assert_eq!(code, FAULT, "out_start inside out_pi");
    }

    #[test]
    fn a_draw_writes_only_and_never_reads_the_callers_buffers() {
        let sizes = [1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0];
        let reference = {
            let (mut pi, mut flags, mut order) = ([0.0_f64; 6], [0_u8; 6], [0_u32; 6]);
            let (mut meta, mut start) = ([0_i64; 3], [0.0_f64]);
            let code = unsafe {
                pq_draw(
                    sizes.as_ptr(),
                    6,
                    3,
                    b"s:".as_ptr(),
                    2,
                    pi.as_mut_ptr(),
                    flags.as_mut_ptr(),
                    order.as_mut_ptr(),
                    meta.as_mut_ptr(),
                    start.as_mut_ptr(),
                )
            };
            (code, pi, flags, order, meta, start)
        };
        assert_eq!(reference.0, OK);
        // The same call over spare capacity: memory nobody initialized.
        let mut pi: Vec<f64> = Vec::with_capacity(6);
        let mut flags: Vec<u8> = Vec::with_capacity(6);
        let mut order: Vec<u32> = Vec::with_capacity(6);
        let mut meta: Vec<i64> = Vec::with_capacity(3);
        let mut start: Vec<f64> = Vec::with_capacity(1);
        let code = unsafe {
            pq_draw(
                sizes.as_ptr(),
                6,
                3,
                b"s:".as_ptr(),
                2,
                pi.as_mut_ptr(),
                flags.as_mut_ptr(),
                order.as_mut_ptr(),
                meta.as_mut_ptr(),
                start.as_mut_ptr(),
            )
        };
        assert_eq!(code, OK);
        unsafe {
            pi.set_len(6);
            flags.set_len(6);
            meta.set_len(3);
            start.set_len(1);
            order.set_len(usize::try_from(meta.first().copied().unwrap_or(0)).unwrap_or(0));
        }
        assert_eq!(pi, reference.1);
        assert_eq!(flags, reference.2);
        assert_eq!(meta, reference.4);
        assert_eq!(start, reference.5);
        assert_eq!(
            order.as_slice(),
            reference.3.get(..order.len()).unwrap_or(&[])
        );
    }

    #[test]
    fn null_pointers_with_a_length_are_faults() {
        let fault = unsafe {
            pq_draw(
                std::ptr::null(),
                4,
                2,
                std::ptr::null(),
                0,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        };
        assert_eq!(fault, FAULT);
    }
}
