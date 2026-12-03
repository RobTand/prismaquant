//! Anchored AURA cost kernels for `prismaquant.anchored_cost`: pure CPU, deterministic, panic-free.
//! The exported C ABI takes flat arrays and returns 0 or a `Refusal` code; Python then re-runs
//! its reference on any refusal, so the native error type and message always come from Python.
pub mod ffi;
mod fsum;
mod libm;
pub mod shape;

pub use fsum::{fsum, FsumError};
