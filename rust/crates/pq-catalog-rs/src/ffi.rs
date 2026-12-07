//! C ABI for `prismaquant/catalog_rs.py`.
//!
//! Every entry point validates pointers/lengths, catches unwinds, and returns
//! integer status codes (0 = OK, non-zero = specific error).
#![allow(unsafe_code)]

use crate::catalog::{
    CatalogError, bytes_sha256, decode_choices, encode_choices, hash_files_parallel_checked,
};
use crate::json_engine::{JsonError, canonical_encode_and_hash, strict_json_validate_and_hash};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::slice;

pub const ABI_VERSION: u32 = 2;

// Status codes
const OK: i32 = 0;
const ERR_ARGS: i32 = 1;
const ERR_INVALID_UTF8: i32 = 2;
const ERR_DUPLICATE_KEY: i32 = 3;
const ERR_NON_FINITE: i32 = 4;
const ERR_SYNTAX: i32 = 5;
const ERR_DEPTH: i32 = 6;
const ERR_BUF_TOO_SMALL: i32 = 7;
const ERR_INVALID_WIDTH: i32 = 8;
const ERR_INDEX_OUT_OF_RANGE: i32 = 9;
const ERR_INVALID_BASE64: i32 = 10;
const ERR_UNUSED_BITS: i32 = 11;
const ERR_IO: i32 = 12;
const ERR_IDENTITY_MISMATCH: i32 = 13;
const ERR_PANIC: i32 = 99;

#[unsafe(no_mangle)]
pub extern "C" fn pqcat_abi_version() -> u32 {
    ABI_VERSION
}

fn guard(f: impl FnOnce() -> i32) -> i32 {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or(ERR_PANIC)
}

unsafe fn write_msg(msg: &str, err_buf: *mut u8, err_cap: usize, err_len: *mut usize) {
    if err_buf.is_null() || err_len.is_null() {
        return;
    }
    let bytes = msg.as_bytes();
    let n = bytes.len().min(err_cap);
    if n > 0 {
        // SAFETY: caller guarantees `err_buf` has `err_cap` writable bytes.
        let dst = unsafe { slice::from_raw_parts_mut(err_buf, n) };
        if let Some(src) = bytes.get(..n) {
            dst.copy_from_slice(src);
        }
    }
    // SAFETY: caller guarantees `err_len` is valid for writes.
    unsafe {
        *err_len = n;
    }
}

fn map_json_err(err: JsonError, err_buf: *mut u8, err_cap: usize, err_len: *mut usize) -> i32 {
    match err {
        JsonError::InvalidUtf8 => ERR_INVALID_UTF8,
        JsonError::DuplicateKey(k) => {
            // SAFETY: forwarded from FFI caller.
            unsafe { write_msg(&k, err_buf, err_cap, err_len) };
            ERR_DUPLICATE_KEY
        }
        JsonError::NonFiniteConstant(c) => {
            // SAFETY: forwarded from FFI caller.
            unsafe { write_msg(&c, err_buf, err_cap, err_len) };
            ERR_NON_FINITE
        }
        JsonError::Syntax(s) => {
            // SAFETY: forwarded from FFI caller.
            unsafe { write_msg(&s, err_buf, err_cap, err_len) };
            ERR_SYNTAX
        }
        JsonError::DepthLimit => ERR_DEPTH,
    }
}

fn map_catalog_err(
    err: CatalogError,
    err_buf: *mut u8,
    err_cap: usize,
    err_len: *mut usize,
) -> i32 {
    match err {
        CatalogError::InvalidWidth => ERR_INVALID_WIDTH,
        CatalogError::IndexOutOfRange => ERR_INDEX_OUT_OF_RANGE,
        CatalogError::InvalidBase64 => ERR_INVALID_BASE64,
        CatalogError::UnusedBitsSet => ERR_UNUSED_BITS,
        CatalogError::IdentityMismatch(path) => {
            // SAFETY: forwarded from FFI caller.
            unsafe { write_msg(&path, err_buf, err_cap, err_len) };
            ERR_IDENTITY_MISMATCH
        }
        CatalogError::Io { path, message } => {
            let full = format!("{path}: {message}");
            // SAFETY: forwarded from FFI caller.
            unsafe { write_msg(&full, err_buf, err_cap, err_len) };
            ERR_IO
        }
    }
}

/// Compute SHA-256 of `data[..len]` into `out_hex[..64]`.
///
/// # Safety
/// `data` must be readable for `len` bytes (when `len > 0`) and `out_hex` writable for 64 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pqcat_bytes_sha256_hex(
    data: *const u8,
    len: usize,
    out_hex: *mut u8,
) -> i32 {
    guard(|| {
        if out_hex.is_null() || (len > 0 && data.is_null()) {
            return ERR_ARGS;
        }
        // SAFETY: validated above.
        let input = if len == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(data, len) }
        };
        let digest = bytes_sha256(input);
        let hex_str = hex::encode(digest);
        // SAFETY: caller guarantees `out_hex` has 64 writable bytes.
        let dst = unsafe { slice::from_raw_parts_mut(out_hex, 64) };
        dst.copy_from_slice(hex_str.as_bytes());
        OK
    })
}

/// Strictly validate JSON and compute SHA-256 hex digest of `data[..len]`.
///
/// # Safety
/// `data` readable for `len` bytes; `out_hex` writable for 64 bytes; `err_buf` writable for `err_cap` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pqcat_strict_json_validate_and_hash(
    data: *const u8,
    len: usize,
    reject_constants: u8,
    out_hex: *mut u8,
    err_buf: *mut u8,
    err_cap: usize,
    err_len: *mut usize,
) -> i32 {
    guard(|| {
        if out_hex.is_null() || (len > 0 && data.is_null()) {
            return ERR_ARGS;
        }
        // SAFETY: validated above.
        let input = if len == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(data, len) }
        };
        match strict_json_validate_and_hash(input, reject_constants != 0) {
            Ok(digest) => {
                let hex_str = hex::encode(digest);
                // SAFETY: caller guarantees 64 writable bytes.
                let dst = unsafe { slice::from_raw_parts_mut(out_hex, 64) };
                dst.copy_from_slice(hex_str.as_bytes());
                OK
            }
            Err(e) => map_json_err(e, err_buf, err_cap, err_len),
        }
    })
}

/// Canonically encode strict JSON and compute SHA-256 hex digest of the canonical bytes.
/// If `out_bytes` is non-null, writes canonical bytes into `out_bytes[..out_cap]` and sets `*out_len`.
/// If `out_cap` is too small, sets `*out_len` to required length and returns `ERR_BUF_TOO_SMALL`.
///
/// # Safety
/// Pointers must be valid for their declared capacities.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pqcat_canonical_encode_and_hash(
    data: *const u8,
    len: usize,
    ensure_ascii: u8,
    allow_nan: u8,
    out_hex: *mut u8,
    out_bytes: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
    err_buf: *mut u8,
    err_cap: usize,
    err_len: *mut usize,
) -> i32 {
    guard(|| {
        if out_hex.is_null() || (len > 0 && data.is_null()) {
            return ERR_ARGS;
        }
        // SAFETY: validated above.
        let input = if len == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(data, len) }
        };
        match canonical_encode_and_hash(input, ensure_ascii != 0, allow_nan != 0) {
            Ok((canonical, digest)) => {
                let hex_str = hex::encode(digest);
                // SAFETY: caller guarantees 64 writable bytes.
                let dst = unsafe { slice::from_raw_parts_mut(out_hex, 64) };
                dst.copy_from_slice(hex_str.as_bytes());
                if !out_len.is_null() {
                    // SAFETY: caller guarantees `out_len` is valid.
                    unsafe { *out_len = canonical.len() };
                }
                if !out_bytes.is_null() {
                    if canonical.len() > out_cap {
                        return ERR_BUF_TOO_SMALL;
                    }
                    if !canonical.is_empty() {
                        // SAFETY: caller guarantees `out_cap >= canonical.len()`.
                        let dst_b =
                            unsafe { slice::from_raw_parts_mut(out_bytes, canonical.len()) };
                        dst_b.copy_from_slice(&canonical);
                    }
                }
                OK
            }
            Err(e) => map_json_err(e, err_buf, err_cap, err_len),
        }
    })
}

/// Bit-pack `indices[..count]` at `width` bits and base64-encode into `out_b64[..out_cap]`.
///
/// # Safety
/// Pointers must be valid for their declared capacities.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pqcat_encode_choices(
    indices: *const u32,
    count: usize,
    width: u32,
    out_b64: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
) -> i32 {
    guard(|| {
        if out_len.is_null() || (count > 0 && indices.is_null()) {
            return ERR_ARGS;
        }
        // SAFETY: validated above.
        let slice_in = if count == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(indices, count) }
        };
        match encode_choices(slice_in, width) {
            Ok(encoded) => {
                let bytes = encoded.as_bytes();
                // SAFETY: validated above.
                unsafe { *out_len = bytes.len() };
                if out_b64.is_null() || bytes.len() > out_cap {
                    return ERR_BUF_TOO_SMALL;
                }
                if !bytes.is_empty() {
                    // SAFETY: validated above.
                    let dst = unsafe { slice::from_raw_parts_mut(out_b64, bytes.len()) };
                    dst.copy_from_slice(bytes);
                }
                OK
            }
            Err(e) => map_catalog_err(e, std::ptr::null_mut(), 0, std::ptr::null_mut()),
        }
    })
}

/// Strictly base64-decode `b64[..b64_len]` and unpack `count` `width`-bit choices into `out_indices[..count]`.
///
/// # Safety
/// Pointers must be valid for their declared lengths.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pqcat_decode_choices(
    b64: *const u8,
    b64_len: usize,
    count: usize,
    width: u32,
    out_indices: *mut u32,
) -> i32 {
    guard(|| {
        if (b64_len > 0 && b64.is_null()) || (count > 0 && out_indices.is_null()) {
            return ERR_ARGS;
        }
        // SAFETY: validated above.
        let raw_b64 = if b64_len == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(b64, b64_len) }
        };
        let Ok(b64_str) = std::str::from_utf8(raw_b64) else {
            return ERR_INVALID_BASE64;
        };
        match decode_choices(b64_str, count, width) {
            Ok(vals) => {
                if count > 0 {
                    // SAFETY: validated above.
                    let dst = unsafe { slice::from_raw_parts_mut(out_indices, count) };
                    dst.copy_from_slice(&vals);
                }
                OK
            }
            Err(e) => map_catalog_err(e, std::ptr::null_mut(), 0, std::ptr::null_mut()),
        }
    })
}

/// Hash `count` NUL-separated UTF-8 file paths in `paths_buf[..paths_len]` in parallel using Rayon,
/// opening each with `O_NOFOLLOW` and verifying its open fd matches `(devs[i], inos[i], sizes[i])`.
/// Writes `count * 64` lowercase ASCII hex bytes into `out_hex`.
///
/// # Safety
/// `paths_buf` readable for `paths_len` bytes; `devs`, `inos`, `sizes` readable for `count` u64s;
/// `out_hex` writable for `count * 64` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pqcat_hash_files_parallel(
    paths_buf: *const u8,
    paths_len: usize,
    count: usize,
    devs: *const u64,
    inos: *const u64,
    sizes: *const u64,
    out_hex: *mut u8,
    err_buf: *mut u8,
    err_cap: usize,
    err_len: *mut usize,
) -> i32 {
    guard(|| {
        if count == 0 {
            return OK;
        }
        if paths_buf.is_null()
            || devs.is_null()
            || inos.is_null()
            || sizes.is_null()
            || out_hex.is_null()
        {
            return ERR_ARGS;
        }
        // SAFETY: validated above.
        let raw = unsafe { slice::from_raw_parts(paths_buf, paths_len) };
        let dev_slice = unsafe { slice::from_raw_parts(devs, count) };
        let ino_slice = unsafe { slice::from_raw_parts(inos, count) };
        let size_slice = unsafe { slice::from_raw_parts(sizes, count) };
        let Ok(text) = std::str::from_utf8(raw) else {
            return ERR_INVALID_UTF8;
        };
        let paths: Vec<String> = text.split('\0').map(str::to_string).collect();
        if paths.len() != count {
            return ERR_ARGS;
        }
        let entries: Vec<(String, u64, u64, u64)> = paths
            .into_iter()
            .zip(dev_slice.iter().copied())
            .zip(ino_slice.iter().copied())
            .zip(size_slice.iter().copied())
            .map(|(((p, d), i), s)| (p, d, i, s))
            .collect();
        match hash_files_parallel_checked(&entries) {
            Ok(digests) => {
                // SAFETY: caller guarantees `count * 64` writable bytes.
                let dst = unsafe { slice::from_raw_parts_mut(out_hex, count * 64) };
                for (i, d) in digests.iter().enumerate() {
                    let h = hex::encode(d);
                    if let Some(slot) = dst.get_mut(i * 64..(i + 1) * 64) {
                        slot.copy_from_slice(h.as_bytes());
                    }
                }
                OK
            }
            Err(e) => map_catalog_err(e, err_buf, err_cap, err_len),
        }
    })
}
