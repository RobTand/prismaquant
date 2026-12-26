//! The only `unsafe` in the crate: the C ABI `prismaquant.io_rs` loads through ctypes.
//!
//! Status: 0 done, 1 truncated, 2 longer than declared, 3 short write,
//! 4 bad arguments, 10..=20 a header refusal (`10 + HeaderFault`), `-errno`
//! an OS error, 99 a caught panic. Every entry point checks its pointers and
//! lengths and catches unwinds.
#![allow(unsafe_code)]

use crate::fused::{self, Sha, Span};
use crate::ring::{Op, Ring};
use crate::{Fault, header};
use rustix::fd::BorrowedFd;
use std::panic::{AssertUnwindSafe, catch_unwind};

pub const ABI_VERSION: u32 = 2;
const PANICKED: i32 = 99;

// ---------------------------------------------------------------- C ABI

fn status(result: Result<(), Fault>) -> i32 {
    result.map_or_else(Fault::status, |()| 0)
}

fn guarded(body: impl FnOnce() -> Result<(), Fault>) -> i32 {
    catch_unwind(AssertUnwindSafe(body)).map_or(PANICKED, status)
}

fn fd<'a>(raw: i32) -> Result<BorrowedFd<'a>, Fault> {
    if raw < 0 {
        return Err(Fault::Args);
    }
    // SAFETY: the caller keeps `raw` open for the call (for a ring, until close).
    Ok(unsafe { BorrowedFd::borrow_raw(raw) })
}

fn size(len: u64) -> Result<usize, Fault> {
    usize::try_from(len)
        .ok()
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or(Fault::Args)
}

/// The byte range `[start, end)` of `len` elements at `ptr`: null only when
/// empty, aligned, and not wrapping.
fn span<T>(ptr: *const T, len: usize) -> Result<(usize, usize), Fault> {
    let start = ptr as usize;
    let end = len
        .checked_mul(size_of::<T>())
        .filter(|&b| b <= isize::MAX as usize)
        .and_then(|b| start.checked_add(b))
        .ok_or(Fault::Args)?;
    if len > 0 && (ptr.is_null() || !ptr.is_aligned()) {
        return Err(Fault::Args);
    }
    Ok((start, end))
}

/// Refuse when an output range overlaps another output or any input. Run it
/// before any slice exists: a `&mut [T]` aliasing another reference is undefined
/// behavior even unused. Empty ranges overlap nothing.
fn disjoint(outputs: &[(usize, usize)], inputs: &[(usize, usize)]) -> Result<(), Fault> {
    if outputs.len() <= 2 {
        for (i, &(start, end)) in outputs.iter().enumerate() {
            if start < end
                && outputs
                    .iter()
                    .skip(i + 1)
                    .chain(inputs)
                    .any(|&(a, b)| a < b && start < b && a < end)
            {
                return Err(Fault::Args);
            }
        }
        return Ok(());
    }
    let mut ranges: Vec<_> = outputs.iter().copied().filter(|(a, b)| a < b).collect();
    check_ranges(&mut ranges, inputs)
}

// Nonempty outputs sorted by start also have increasing ends once disjoint.
// Inputs may overlap one another.
fn check_ranges(outputs: &mut [(usize, usize)], inputs: &[(usize, usize)]) -> Result<(), Fault> {
    outputs.sort_unstable();
    if outputs.windows(2).any(|p| matches!(p, [a, b] if a.1 > b.0))
        || inputs.iter().any(|&(a, b)| {
            a < b
                && outputs
                    .get(outputs.partition_point(|&(_, end)| end <= a))
                    .is_some_and(|&(start, _)| start < b)
        })
    {
        return Err(Fault::Args);
    }
    Ok(())
}

/// # Safety
/// `ptr` addresses `len` initialized `T` the caller does not mutate during the call.
unsafe fn input<'a, T>(ptr: *const T, len: usize) -> Result<&'a [T], Fault> {
    span(ptr, len)?;
    if len == 0 {
        return Ok(&[]);
    }
    // SAFETY: `span` accepted (ptr, len); the caller contract covers the rest.
    Ok(unsafe { std::slice::from_raw_parts(ptr, len) })
}

/// # Safety
/// `ptr` addresses `len` writable `T` nothing else accesses until the borrow ends.
unsafe fn output<'a, T>(ptr: *mut T, len: usize) -> Result<&'a mut [T], Fault> {
    span(ptr.cast_const(), len)?;
    if len == 0 {
        return Ok(&mut []);
    }
    // SAFETY: as for `input`, exclusively.
    Ok(unsafe { std::slice::from_raw_parts_mut(ptr, len) })
}

fn put<T: Copy>(out: *mut T, value: T) -> Result<(), Fault> {
    // SAFETY: a one-element output slot the caller owns.
    let slot = unsafe { output(out, 1) }?;
    slot.iter_mut().for_each(|s| *s = value);
    Ok(())
}

#[unsafe(no_mangle)]
pub extern "C" fn pqio_abi_version() -> u32 {
    ABI_VERSION
}

/// Hash `[offset, offset+len)` of `fd`, reading into `dst` when it is non-null.
#[unsafe(no_mangle)]
pub extern "C" fn pqio_read_hash(
    fd_: i32,
    offset: u64,
    dst: *mut u8,
    len: u64,
    eof: u32,
    out: *mut u8,
) -> i32 {
    guarded(|| {
        let file = fd(fd_)?;
        let len_ = size(len)?;
        disjoint(
            &[
                if dst.is_null() {
                    (0, 0)
                } else {
                    span(dst.cast_const(), len_)?
                },
                span(out.cast_const().cast::<Sha>(), 1)?,
            ],
            &[],
        )?;
        let digest = if dst.is_null() {
            fused::hash_range(file, offset, len, eof != 0)?
        } else {
            // SAFETY: the caller lends `len` writable bytes at `dst` for the call.
            fused::read_hash_into(file, offset, unsafe { output(dst, len_) }?, eof != 0)?
        };
        put(out.cast::<Sha>(), digest)
    })
}

/// Copy `len` bytes of `src` from `offset` to `dst`'s position; their SHA-256 to `out`.
#[unsafe(no_mangle)]
pub extern "C" fn pqio_copy_hash(src: i32, dst: i32, offset: u64, len: u64, out: *mut u8) -> i32 {
    guarded(|| {
        put(
            out.cast::<Sha>(),
            fused::copy_hash(fd(src)?, fd(dst)?, offset, len)?,
        )
    })
}

/// Write `head`, then `n` spans `[begins[i], ends[i])` of `fds[i]`, to `dst`'s position.
#[unsafe(no_mangle)]
pub extern "C" fn pqio_write_concat(
    dst: i32,
    head: *const u8,
    head_len: u64,
    n: u64,
    fds: *const i32,
    begins: *const u64,
    ends: *const u64,
    out: *mut u8,
    out_total: *mut u64,
) -> i32 {
    guarded(|| {
        let (n, head_len) = (size(n)?, size(head_len)?);
        disjoint(
            &[
                span(out.cast_const().cast::<Sha>(), 1)?,
                span(out_total.cast_const(), 1)?,
            ],
            &[
                span(head, head_len)?,
                span(fds, n)?,
                span(begins, n)?,
                span(ends, n)?,
            ],
        )?;
        // SAFETY: caller-owned read-only arrays of the stated lengths, disjoint from the outputs.
        let (head, fds, begins, ends) = unsafe {
            (
                input(head, head_len)?,
                input(fds, n)?,
                input(begins, n)?,
                input(ends, n)?,
            )
        };
        let spans = fds
            .iter()
            .zip(begins.iter().zip(ends))
            .map(|(&raw, (&begin, &end))| {
                Ok(Span {
                    fd: fd(raw)?,
                    begin,
                    end,
                })
            })
            .collect::<Result<Vec<_>, Fault>>()?;
        let (digest, total) = fused::write_concat(fd(dst)?, head, &spans)?;
        put(out.cast::<Sha>(), digest)?;
        put(out_total, total)
    })
}

/// Read into disjoint caller buffers. Keep all descriptors open, the four input
/// arrays immutable and the destinations and status slots exclusive until return.
#[unsafe(no_mangle)]
pub extern "C" fn pqio_pread_batch(
    n: u64,
    fds: *const i32,
    offsets: *const u64,
    lens: *const u64,
    dsts: *const *mut u8,
    workers: u32,
    out_status: *mut i32,
) -> i32 {
    guarded(|| {
        if n == 0 {
            return Ok(());
        }
        let n = size(n)?;
        let metadata = [
            span(fds, n)?,
            span(offsets, n)?,
            span(lens, n)?,
            span(dsts, n)?,
            span(out_status, n)?,
        ];
        let (statuses, inputs) = metadata.split_last().ok_or(Fault::Args)?;
        disjoint(&[*statuses], inputs)?;
        // SAFETY: the caller supplies four immutable arrays of n elements.
        let (fds, offsets, lens, dsts) = unsafe {
            (
                input(fds, n)?,
                input(offsets, n)?,
                input(lens, n)?,
                input(dsts, n)?,
            )
        };
        let mut ranges = Vec::with_capacity(n);
        for ((&offset, &len), &dst) in offsets.iter().zip(lens).zip(dsts) {
            offset.checked_add(len).ok_or(Fault::Args)?;
            if len != 0 {
                ranges.push(span(dst, size(len)?)?);
            }
        }
        check_ranges(&mut ranges, &metadata)?;
        drop(ranges);
        let mut reads = Vec::with_capacity(n);
        for (((&raw, &offset), &len), &dst) in fds.iter().zip(offsets).zip(lens).zip(dsts) {
            reads.push(fused::Read {
                fd: fd(raw)?,
                offset,
                // SAFETY: all nonempty destinations are exclusive and disjoint from metadata.
                dst: unsafe { output(dst, size(len)?) }?,
            });
        }
        // SAFETY: the caller lends n writable slots disjoint from all other ranges.
        let codes = unsafe { output(out_status, n) }?;
        for (slot, result) in codes
            .iter_mut()
            .zip(fused::pread_batch(&mut reads, workers as usize)?)
        {
            *slot = status(result);
        }
        Ok(())
    })
}

/// Hash `n` whole files on `workers` threads; per-file status and digest, in order.
#[unsafe(no_mangle)]
pub extern "C" fn pqio_hash_files(
    n: u64,
    fds: *const i32,
    lens: *const u64,
    workers: u32,
    out: *mut u8,
    out_status: *mut i32,
) -> i32 {
    guarded(|| {
        let n = size(n)?;
        disjoint(
            &[
                span(out.cast_const().cast::<Sha>(), n)?,
                span(out_status.cast_const(), n)?,
            ],
            &[span(fds, n)?, span(lens, n)?],
        )?;
        // SAFETY: caller-owned arrays: `n` inputs each, `n` digests and statuses out; disjoint.
        let (fds, lens, digests, statuses) = unsafe {
            (
                input(fds, n)?,
                input(lens, n)?,
                output(out.cast::<Sha>(), n)?,
                output(out_status, n)?,
            )
        };
        let files = fds
            .iter()
            .zip(lens)
            .map(|(&raw, &len)| Ok((fd(raw)?, len)))
            .collect::<Result<Vec<_>, Fault>>()?;
        let results = fused::hash_many(&files, workers as usize)?;
        for ((result, digest), code) in results.into_iter().zip(digests).zip(statuses) {
            *code = status(result.map(|d| *digest = d));
        }
        Ok(())
    })
}

/// Check a safetensors header: payload base and tensor count, or status `10 + HeaderFault`.
#[unsafe(no_mangle)]
pub extern "C" fn pqio_check_header(
    fd_: i32,
    size_: u64,
    max_bytes: u64,
    out_base: *mut u64,
    out_tensors: *mut u64,
) -> i32 {
    let mut refusal = 0;
    let code = guarded(|| {
        disjoint(
            &[
                span(out_base.cast_const(), 1)?,
                span(out_tensors.cast_const(), 1)?,
            ],
            &[],
        )?;
        header_answer(
            fd(fd_)?,
            size_,
            max_bytes,
            out_base,
            out_tensors,
            &mut refusal,
        )
    });
    if code == 0 && refusal != 0 {
        refusal
    } else {
        code
    }
}

fn header_answer(
    file: BorrowedFd<'_>,
    size_: u64,
    max_bytes: u64,
    out_base: *mut u64,
    out_tensors: *mut u64,
    refusal: &mut i32,
) -> Result<(), Fault> {
    match header::check(file, size_, max_bytes)? {
        Ok(checked) => {
            put(out_base, checked.base)?;
            put(out_tensors, checked.tensors as u64)
        }
        Err(fault) => {
            *refusal = 10 + fault as i32;
            Ok(())
        }
    }
}

/// A spill ring on `fd`: `workers` threads, `depth` queued ops, `O_DIRECT` when `direct`.
#[unsafe(no_mangle)]
pub extern "C" fn pqio_ring_new(
    fd_: i32,
    workers: u32,
    depth: u32,
    direct: u32,
    align: u64,
    out: *mut *mut Ring,
) -> i32 {
    guarded(|| {
        let ring = Ring::new(
            fd(fd_)?,
            workers as usize,
            depth as usize,
            direct != 0,
            align,
        )?;
        put(out, Box::into_raw(Box::new(ring)))
    })
}

/// # Safety
/// `ring` came from `pqio_ring_new` and is not closed.
unsafe fn ring_ref<'a>(ring: *const Ring) -> Result<&'a Ring, Fault> {
    // SAFETY: forwarded caller contract; null is refused.
    unsafe { ring.as_ref() }.ok_or(Fault::Args)
}

/// Queue a write (`kind` 0) from, or a read (`kind` 1) into, `len` bytes at `buf`.
///
/// The caller keeps the bytes alive and untouched until `pqio_ring_wait` on
/// the ticket returns, or `pqio_ring_close` returns.
#[unsafe(no_mangle)]
pub extern "C" fn pqio_ring_submit(
    ring: *const Ring,
    kind: u32,
    buf: *mut u8,
    len: u64,
    offset: u64,
    out_ticket: *mut u64,
) -> i32 {
    guarded(|| {
        let len = size(len)?;
        // Every check that can fail runs before the ring owns the buffer: an
        // error after `submit` would leave a worker using memory the caller freed.
        let (buffer, ticket) = (
            span(buf.cast_const(), len)?,
            span(out_ticket.cast_const(), 1)?,
        );
        match kind {
            0 => disjoint(&[ticket], &[buffer])?,
            1 => disjoint(&[ticket, buffer], &[])?,
            _ => return Err(Fault::Args),
        }
        // SAFETY: a live ring handle (contract above).
        let ring = unsafe { ring_ref(ring) }?;
        let op = match kind {
            // SAFETY: the caller lends `len` bytes until the op's wait or the ring's close.
            0 => Op::Write(unsafe { input(buf.cast_const(), len) }?),
            // SAFETY: as above, exclusively.
            1 => Op::Read(unsafe { output(buf, len) }?),
            _ => return Err(Fault::Args),
        };
        put(out_ticket, ring.submit(op, offset)?)
    })
}

/// Block until the op `ticket` completes; its status.
#[unsafe(no_mangle)]
pub extern "C" fn pqio_ring_wait(ring: *const Ring, ticket: u64) -> i32 {
    // SAFETY: a live ring handle (contract above).
    guarded(|| unsafe { ring_ref(ring) }?.wait(ticket))
}

/// `[direct ops, buffered ops, O_DIRECT fallbacks, bytes written, bytes read]`.
#[unsafe(no_mangle)]
pub extern "C" fn pqio_ring_counters(ring: *const Ring, out: *mut u64) -> i32 {
    guarded(|| {
        // SAFETY: a live ring handle (contract above).
        let counters = unsafe { ring_ref(ring) }?.counters();
        put(out.cast::<[u64; 5]>(), counters)
    })
}

/// Drain every op, stop the workers and free the ring; the first failure by ticket.
#[unsafe(no_mangle)]
pub extern "C" fn pqio_ring_close(ring: *mut Ring) -> i32 {
    if ring.is_null() {
        return Fault::Args.status();
    }
    // SAFETY: `ring` came from `pqio_ring_new`; the caller closes it once, with no call in flight.
    let ring = unsafe { Box::from_raw(ring) };
    guarded(move || ring.close())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests {
    use super::*;
    use std::os::fd::AsRawFd;
    use std::ptr::{null, null_mut};

    #[test]
    fn batch_reports_short_reads_and_os_errors_per_slot() {
        assert_eq!(
            pqio_pread_batch(0, null(), null(), null(), null(), 2, null_mut()),
            0
        );
        let empty = std::fs::File::open("/dev/null").unwrap();
        let dir = std::fs::File::open(std::env::temp_dir()).unwrap();
        let fds = [empty.as_raw_fd(), dir.as_raw_fd(), empty.as_raw_fd()];
        let mut buf = [1u8; 2];
        let dsts = [
            buf.as_mut_ptr().wrapping_add(1),
            buf.as_mut_ptr(),
            null_mut(),
        ];
        let mut codes = [99; 3];
        assert_eq!(
            pqio_pread_batch(
                3,
                fds.as_ptr(),
                [0; 3].as_ptr(),
                [1, 1, 0].as_ptr(),
                dsts.as_ptr(),
                2,
                codes.as_mut_ptr()
            ),
            0
        );
        assert_eq!(
            codes,
            [
                Fault::Truncated.status(),
                -rustix::io::Errno::ISDIR.raw_os_error(),
                0
            ]
        );
    }

    #[test]
    fn batch_refuses_invalid_ranges_before_writing_any_output() {
        let file = std::fs::File::open("/dev/zero").unwrap();
        let raw = file.as_raw_fd();
        let mut bytes = [7u8; 4];
        let dst = bytes.as_mut_ptr();
        let mut codes = [99; 2];
        let status = codes.as_mut_ptr();
        let mut fds = [raw; 2];
        let inputs = fds.as_mut_ptr();
        let args = Fault::Args.status();
        for (second, offset, len) in [
            (dst.wrapping_add(1), 0, 2),
            (inputs.cast(), 0, 1),
            (status.cast(), 0, 1),
            (null_mut(), 0, 1),
            (dst.wrapping_add(2), u64::MAX, 1),
            (dst.wrapping_add(2), 0, u64::MAX),
            (std::ptr::without_provenance_mut(usize::MAX), 0, 1),
        ] {
            assert_eq!(
                pqio_pread_batch(
                    2,
                    inputs,
                    [0, offset].as_ptr(),
                    [2, len].as_ptr(),
                    [dst, second].as_ptr(),
                    2,
                    status
                ),
                args
            );
        }
        let dsts = [dst, dst.wrapping_add(2)];
        let invalid = [raw, -1];
        for (sources, out) in [(inputs.cast_const(), inputs), (invalid.as_ptr(), status)] {
            assert_eq!(
                pqio_pread_batch(
                    2,
                    sources,
                    [0; 2].as_ptr(),
                    [2; 2].as_ptr(),
                    dsts.as_ptr(),
                    2,
                    out
                ),
                args
            );
        }
        assert_eq!(bytes, [7; 4]);
        assert_eq!(codes, [99; 2]);
    }

    #[test]
    fn overlapping_outputs_and_a_bad_ticket_slot_are_refused_before_any_work() {
        assert_eq!(disjoint(&[(0, 8), (8, 16)], &[(16, 24)]), Ok(()));
        assert_eq!(disjoint(&[(0, 8), (4, 12)], &[]), Err(Fault::Args));
        assert_eq!(disjoint(&[(0, 8)], &[(7, 9)]), Err(Fault::Args));
        assert_eq!(
            disjoint(&[(5, 5)], &[(0, 9)]),
            Ok(()),
            "an empty range overlaps nothing"
        );
        // hash_files with its status array inside its digest array.
        let (fds, lens) = ([0i32], [0u64]);
        let mut scratch = [0u64; 8];
        let digests = scratch.as_mut_ptr().cast::<u8>();
        let statuses = scratch[1..].as_mut_ptr().cast::<i32>();
        let code = pqio_hash_files(1, fds.as_ptr(), lens.as_ptr(), 1, digests, statuses);
        assert_eq!(code, Fault::Args.status());
        // A ring never takes an op whose ticket slot is null or overlaps its buffer.
        let mut ring = std::ptr::null_mut();
        let file = std::fs::File::open("/dev/null").unwrap();
        let raw = std::os::fd::AsRawFd::as_raw_fd(&file);
        assert_eq!(pqio_ring_new(raw, 1, 1, 0, 4096, &mut ring), 0);
        let mut buf = [0u64; 4];
        let base = buf.as_mut_ptr();
        let null_ticket = pqio_ring_submit(ring, 1, base.cast(), 32, 0, std::ptr::null_mut());
        assert_eq!(null_ticket, Fault::Args.status());
        let inside = pqio_ring_submit(ring, 1, base.cast(), 32, 0, base.cast());
        assert_eq!(inside, Fault::Args.status());
        let mut counters = [0u64; 5];
        assert_eq!(pqio_ring_counters(ring, counters.as_mut_ptr()), 0);
        assert_eq!(counters, [0; 5], "no op ran");
        assert_eq!(pqio_ring_close(ring), 0);
    }

    #[test]
    fn sorted_ranges_match_all_pairs() {
        let mut seed = 17u32;
        for n in 0..100 {
            let mut range = || {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let a = seed as usize % 4096;
                (a, a + (seed >> 27) as usize % 5)
            };
            let out: Vec<_> = (0..n).map(|_| range()).collect();
            let inputs: Vec<_> = (0..n).map(|_| range()).collect();
            let clash = out.iter().enumerate().any(|(i, &(a, b))| {
                out[i + 1..]
                    .iter()
                    .chain(&inputs)
                    .any(|&(c, d)| a.max(c) < b.min(d))
            });
            assert_eq!(
                disjoint(&out, &inputs),
                if clash { Err(Fault::Args) } else { Ok(()) }
            );
        }
        let mut out: Vec<_> = (0..50_000).rev().map(|i| (i * 4, i * 4 + 2)).collect();
        out.push((5, 5));
        assert_eq!(disjoint(&out, &[(2, 4), (2, 3), (1, 1)]), Ok(()));
        assert_eq!(disjoint(&out, &[(199997, usize::MAX)]), Err(Fault::Args));
        out.push((3, 5));
        assert_eq!(disjoint(&out, &[]), Err(Fault::Args));
    }
}
