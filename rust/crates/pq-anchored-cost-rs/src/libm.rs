//! The C library's `log10`, the symbol CPython's `math.log10` calls: bit parity by construction.
#![allow(unsafe_code)]

extern "C" {
    fn log10(x: f64) -> f64;
}

pub fn log10_c(x: f64) -> f64 {
    // SAFETY: `log10` is a pure libm function with no pointer arguments.
    unsafe { log10(x) }
}
