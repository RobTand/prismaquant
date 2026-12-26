//! A strict safetensors header check: the rules the reference `safetensors`
//! loader enforces, read from one descriptor without touching the payload.
//!
//! The 8-byte prefix follows `prismaquant.safetensors_header`. The body must
//! be a JSON object whose `__metadata__` maps strings to strings and whose
//! tensors each name a known dtype, a shape and `data_offsets` whose length
//! is the shape's byte size; sorted by start, the tensors must tile the
//! payload exactly, with no gap and no overlap.
#![forbid(unsafe_code)]

use crate::Fault;
use crate::fused::pread_full;
use rustix::fd::BorrowedFd;
use serde_json::{Map, Value};

/// Why a header is refused; the C ABI status is `10 + self as i32`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeaderFault {
    Short = 0,
    Length = 1,
    Json = 2,
    NotObject = 3,
    Metadata = 4,
    Entry = 5,
    Dtype = 6,
    Shape = 7,
    Offsets = 8,
    Size = 9,
    Tiling = 10,
}

/// A checked header: where the payload starts and how many tensors it holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Checked {
    pub base: u64,
    pub tensors: usize,
}

/// Bits per element of each safetensors dtype.
fn dtype_bits(name: &str) -> Option<u64> {
    Some(match name {
        "F4" => 4,
        "F6_E2M3" | "F6_E3M2" => 6,
        "BOOL" | "U8" | "I8" | "F8_E5M2" | "F8_E4M3" | "F8_E8M0" => 8,
        "I16" | "U16" | "F16" | "BF16" => 16,
        "I32" | "U32" | "F32" => 32,
        "I64" | "U64" | "F64" | "C64" => 64,
        _ => return None,
    })
}

fn tensor_span(entry: &Value, payload: u64) -> Result<(u64, u64), HeaderFault> {
    let row = entry.as_object().ok_or(HeaderFault::Entry)?;
    let bits = row
        .get("dtype")
        .and_then(Value::as_str)
        .and_then(dtype_bits)
        .ok_or(HeaderFault::Dtype)?;
    let shape = row
        .get("shape")
        .and_then(Value::as_array)
        .ok_or(HeaderFault::Shape)?;
    let elements = shape.iter().try_fold(1u64, |n, dim| {
        dim.as_u64().and_then(|dim| n.checked_mul(dim))
    });
    let offsets = row
        .get("data_offsets")
        .and_then(Value::as_array)
        .ok_or(HeaderFault::Offsets)?;
    let (begin, end) = match offsets.as_slice() {
        [begin, end] => (begin.as_u64(), end.as_u64()),
        _ => (None, None),
    };
    let (begin, end) = begin
        .zip(end)
        .filter(|(b, e)| b <= e && *e <= payload)
        .ok_or(HeaderFault::Offsets)?;
    let bits = elements
        .and_then(|n| n.checked_mul(bits))
        .ok_or(HeaderFault::Shape)?;
    if bits % 8 != 0 || bits / 8 != end - begin {
        return Err(HeaderFault::Size);
    }
    Ok((begin, end))
}

fn check_body(body: &Map<String, Value>, payload: u64) -> Result<usize, HeaderFault> {
    let mut spans = Vec::with_capacity(body.len());
    for (name, entry) in body {
        if name == "__metadata__" {
            let strings = entry
                .as_object()
                .is_some_and(|map| map.values().all(Value::is_string));
            if !strings {
                return Err(HeaderFault::Metadata);
            }
        } else {
            spans.push(tensor_span(entry, payload)?);
        }
    }
    spans.sort_unstable();
    let end = spans
        .iter()
        .try_fold(0u64, |at, &(begin, end)| (begin == at).then_some(end));
    if end != Some(payload) {
        return Err(HeaderFault::Tiling);
    }
    Ok(spans.len())
}

/// Check the header of the safetensors file `fd` (`size` bytes long).
pub fn check(
    fd: BorrowedFd<'_>,
    size: u64,
    max_bytes: u64,
) -> Result<Result<Checked, HeaderFault>, Fault> {
    let mut prefix = [0u8; 8];
    if pread_full(fd, &mut prefix, 0)? != 8 {
        return Ok(Err(HeaderFault::Short));
    }
    let length = u64::from_le_bytes(prefix);
    if length == 0 || length > max_bytes.min(size.saturating_sub(8)) {
        return Ok(Err(HeaderFault::Length));
    }
    let len = usize::try_from(length).map_err(|_| Fault::Args)?;
    let mut raw = Vec::new();
    raw.try_reserve_exact(len).map_err(|_| Fault::Args)?;
    raw.resize(len, 0);
    if pread_full(fd, &mut raw, 8)? != raw.len() {
        return Ok(Err(HeaderFault::Short));
    }
    let base = length.checked_add(8).ok_or(Fault::Args)?;
    Ok(match serde_json::from_slice::<Value>(&raw) {
        Err(_) => Err(HeaderFault::Json),
        Ok(Value::Object(body)) => {
            check_body(&body, size - base).map(|tensors| Checked { base, tensors })
        }
        Ok(_) => Err(HeaderFault::NotObject),
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::os::fd::AsFd;

    fn run(body: &str, payload: usize) -> Result<Checked, HeaderFault> {
        let path = std::env::temp_dir().join(format!(
            "pq-io-rs-hdr-{}-{}",
            std::process::id(),
            body.len()
        ));
        let mut file = std::fs::File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)
            .unwrap();
        std::fs::remove_file(&path).unwrap();
        file.write_all(&(body.len() as u64).to_le_bytes()).unwrap();
        file.write_all(body.as_bytes()).unwrap();
        let size = (8 + body.len() + payload) as u64;
        file.set_len(size).unwrap();
        check(file.as_fd(), size, 100_000_000).unwrap()
    }

    #[test]
    fn accepts_a_tiled_header_and_refuses_each_rule() {
        let good = r#"{"__metadata__":{"format":"pt"},"b":{"dtype":"BF16","shape":[2,3],"data_offsets":[4,16]},"a":{"dtype":"F4","shape":[8],"data_offsets":[0,4]}}"#;
        assert_eq!(
            run(good, 16),
            Ok(Checked {
                base: 8 + good.len() as u64,
                tensors: 2
            })
        );
        let cases = [
            (r#"[]"#, 0, HeaderFault::NotObject),
            (r#"{"a":"#, 0, HeaderFault::Json),
            (r#"{"__metadata__":{"x":1}}"#, 0, HeaderFault::Metadata),
            (r#"{"a":1}"#, 0, HeaderFault::Entry),
            (
                r#"{"a":{"dtype":"Q9","shape":[],"data_offsets":[0,0]}}"#,
                0,
                HeaderFault::Dtype,
            ),
            (
                r#"{"a":{"dtype":"U8","shape":[-1],"data_offsets":[0,0]}}"#,
                0,
                HeaderFault::Shape,
            ),
            (
                r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,9]}}"#,
                1,
                HeaderFault::Offsets,
            ),
            (
                r#"{"a":{"dtype":"U8","shape":[2],"data_offsets":[0,1]}}"#,
                1,
                HeaderFault::Size,
            ),
            (
                r#"{"a":{"dtype":"F4","shape":[1],"data_offsets":[0,0]}}"#,
                0,
                HeaderFault::Size,
            ),
            (
                r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}}"#,
                2,
                HeaderFault::Tiling,
            ),
            (
                r#"{"a":{"dtype":"U8","shape":[2],"data_offsets":[0,2]},"b":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}}"#,
                2,
                HeaderFault::Tiling,
            ),
            (
                r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#,
                2,
                HeaderFault::Tiling,
            ),
        ];
        for (body, payload, fault) in cases {
            assert_eq!(run(body, payload), Err(fault), "{body}");
        }
    }

    #[test]
    fn sparse_shard_and_overflowing_shapes() {
        let n = 46_681;
        let unit = 5_000_000usize;
        let entries: Vec<_> = (0..n)
            .map(|i| {
                format!(
                    r#""m{i}":{{"dtype":"BF16","shape":[2500000],"data_offsets":[{},{}]}}"#,
                    i * unit,
                    (i + 1) * unit
                )
            })
            .collect();
        let body = format!("{{{}}}", entries.join(","));
        assert_eq!(
            run(&body, n * unit),
            Ok(Checked {
                base: 8 + body.len() as u64,
                tensors: n
            })
        );
        for shape in ["18446744073709551615,2", "9223372036854775808"] {
            let body =
                format!(r#"{{"m":{{"dtype":"F64","shape":[{shape}],"data_offsets":[0,0]}}}}"#);
            assert_eq!(run(&body, 0), Err(HeaderFault::Shape));
        }
    }
}
