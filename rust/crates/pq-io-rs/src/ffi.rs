//! The only `unsafe` in the crate: both C boundaries.
//!
//! * Outbound, OpenSSL's `EVP` SHA-256 from the system `libcrypto.so.3`, the
//!   same assembly CPython's `hashlib` runs (AVX2 on x86 without SHA-NI, the
//!   ARMv8 SHA2 instructions on aarch64), behind the safe [`Sha256`].
//! * Inbound, the C ABI `prismaquant.io_rs` loads through ctypes.
//!
//! Status: 0 done, 1 truncated, 2 longer than declared, 3 short write,
//! 4 bad arguments, 5 libcrypto failure, 10..=20 a header refusal
//! (`10 + HeaderFault`), `-errno` an OS error, 99 a caught panic. Every entry
//! point checks its pointers and lengths and catches unwinds.
#![allow(unsafe_code)]

use crate::fused::{self, Sha, Span};
use crate::ring::{Op, Ring};
use crate::{Fault, header};
use rustix::fd::BorrowedFd;
use std::ffi::{c_int, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr::NonNull;

pub const ABI_VERSION: u32 = 1;
const PANICKED: i32 = 99;

// ---------------------------------------------------------------- libcrypto

#[link(name = "libcrypto.so.3", kind = "dylib", modifiers = "+verbatim")]
unsafe extern "C" {
    fn EVP_MD_CTX_new() -> *mut c_void;
    fn EVP_MD_CTX_free(ctx: *mut c_void);
    fn EVP_sha256() -> *const c_void;
    fn EVP_DigestInit_ex(ctx: *mut c_void, md: *const c_void, engine: *mut c_void) -> c_int;
    fn EVP_DigestUpdate(ctx: *mut c_void, data: *const c_void, len: usize) -> c_int;
    fn EVP_DigestFinal_ex(ctx: *mut c_void, out: *mut u8, len: *mut u32) -> c_int;
}

/// A streaming SHA-256 over OpenSSL's `EVP` interface.
pub struct Sha256(NonNull<c_void>);

// SAFETY: an EVP_MD_CTX has no thread affinity; `&mut self` serializes its use.
unsafe impl Send for Sha256 {}

impl Sha256 {
    pub fn new() -> Result<Self, Fault> {
        // SAFETY: EVP_MD_CTX_new takes no arguments; a null return is handled.
        let ctx = NonNull::new(unsafe { EVP_MD_CTX_new() }).ok_or(Fault::Crypto)?;
        let hasher = Sha256(ctx);
        // SAFETY: `ctx` is a live context; EVP_sha256 returns a static method table.
        if unsafe { EVP_DigestInit_ex(ctx.as_ptr(), EVP_sha256(), std::ptr::null_mut()) } != 1 {
            return Err(Fault::Crypto);
        }
        Ok(hasher)
    }

    pub fn update(&mut self, data: &[u8]) -> Result<(), Fault> {
        // SAFETY: the context is live and initialized; `data` is a valid slice.
        match unsafe { EVP_DigestUpdate(self.0.as_ptr(), data.as_ptr().cast(), data.len()) } {
            1 => Ok(()),
            _ => Err(Fault::Crypto),
        }
    }

    pub fn finalize(self) -> Result<Sha, Fault> {
        let mut out = [0u8; 32];
        let mut len = 0u32;
        // SAFETY: the context is live; `out` holds the 32 bytes SHA-256 writes.
        let ok = unsafe { EVP_DigestFinal_ex(self.0.as_ptr(), out.as_mut_ptr(), &mut len) };
        if ok == 1 && len == 32 {
            Ok(out)
        } else {
            Err(Fault::Crypto)
        }
    }
}

impl Drop for Sha256 {
    fn drop(&mut self) {
        // SAFETY: the context came from EVP_MD_CTX_new and is freed once, here.
        unsafe { EVP_MD_CTX_free(self.0.as_ptr()) }
    }
}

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

/// `len` elements at `ptr`: null only when empty, aligned, and not wrapping.
fn checked<T>(ptr: *const T, len: usize) -> Result<(), Fault> {
    let bytes = len
        .checked_mul(size_of::<T>())
        .filter(|&b| b <= isize::MAX as usize);
    let fits = bytes.is_some_and(|b| (ptr as usize).checked_add(b).is_some());
    if len > 0 && (ptr.is_null() || !ptr.is_aligned() || !fits) {
        return Err(Fault::Args);
    }
    Ok(())
}

/// # Safety
/// `ptr` addresses `len` initialized `T` the caller does not mutate during the call.
unsafe fn input<'a, T>(ptr: *const T, len: usize) -> Result<&'a [T], Fault> {
    checked(ptr, len)?;
    if len == 0 {
        return Ok(&[]);
    }
    // SAFETY: `checked` accepted (ptr, len); the caller contract covers the rest.
    Ok(unsafe { std::slice::from_raw_parts(ptr, len) })
}

/// # Safety
/// `ptr` addresses `len` writable `T` nothing else accesses until the borrow ends.
unsafe fn output<'a, T>(ptr: *mut T, len: usize) -> Result<&'a mut [T], Fault> {
    checked(ptr, len)?;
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
        let digest = if dst.is_null() {
            fused::hash_range(file, offset, len, eof != 0)?
        } else {
            // SAFETY: the caller lends `len` writable bytes at `dst` for the call.
            fused::read_hash_into(file, offset, unsafe { output(dst, size(len)?) }?, eof != 0)?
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
        let n = size(n)?;
        // SAFETY: caller-owned read-only arrays of the stated lengths.
        let (head, fds, begins, ends) = unsafe {
            (
                input(head, size(head_len)?)?,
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
        // SAFETY: caller-owned arrays: `n` inputs each, `n` digests and statuses out.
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
    let code = guarded(|| match header::check(fd(fd_)?, size_, max_bytes)? {
        Ok(checked) => {
            put(out_base, checked.base)?;
            put(out_tensors, checked.tensors as u64)
        }
        Err(fault) => {
            refusal = 10 + fault as i32;
            Ok(())
        }
    });
    if code == 0 && refusal != 0 {
        refusal
    } else {
        code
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
        let op = match kind {
            // SAFETY: the caller lends `len` bytes until the op's wait or the ring's close.
            0 => Op::Write(unsafe { input(buf.cast_const(), len) }?),
            // SAFETY: as above, exclusively.
            1 => Op::Read(unsafe { output(buf, len) }?),
            _ => return Err(Fault::Args),
        };
        // SAFETY: a live ring handle (contract above).
        let ticket = unsafe { ring_ref(ring) }?.submit(op, offset)?;
        put(out_ticket, ticket)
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
