//! Byte movement for `prismaquant.io_rs` (stdlib-only Python bridge).
//!
//! Every primitive takes descriptors the caller opened and fenced. This crate
//! never opens a path, so the no-follow opens, the stat fingerprints and the
//! error text stay in Python, where the reference implementation lives.
//!
//! * [`fused`]: one pass over a byte range that reads (or copies) and hashes.
//! * [`header`]: a strict safetensors header check.
//! * [`ring`]: an asynchronous, bounded spill ring over caller buffers, with
//!   `O_DIRECT` when the file system accepts it and buffered IO when not.
//!
//! Only `ffi` holds `unsafe` (the C ABI); every other module forbids it. SHA-256
//! is `ring`'s, compiled into the library: the library needs no `libcrypto` of
//! the host, and uses the SHA instructions of the CPU on x86_64 and aarch64.
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod fused;
pub mod header;
pub mod ring;

mod ffi;

/// Why a call did not complete. The C ABI status is [`Fault::status`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fault {
    /// The source ended before the requested length.
    Truncated,
    /// The source holds bytes past the requested length (a whole-file read).
    Longer,
    /// A write accepted zero bytes.
    ShortWrite,
    /// A caller argument is out of range or inconsistent.
    Args,
    /// The kernel refused the call with this errno.
    Os(i32),
}

impl Fault {
    /// The C ABI status: `-errno` for an OS error, a small positive code otherwise.
    pub fn status(self) -> i32 {
        match self {
            Fault::Truncated => 1,
            Fault::Longer => 2,
            Fault::ShortWrite => 3,
            Fault::Args => 4,
            Fault::Os(errno) => -errno.max(1),
        }
    }
}

impl From<rustix::io::Errno> for Fault {
    fn from(errno: rustix::io::Errno) -> Self {
        Fault::Os(errno.raw_os_error())
    }
}
