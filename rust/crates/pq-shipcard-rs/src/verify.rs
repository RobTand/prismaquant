//! The read loop of `shipcard.verify_safetensors_content_once`
//! (`_read_safetensors_containers`): one forward pass per container that hashes
//! the container and every tensor span, containers in parallel.

use crate::fsx::{self, ContentStat, R, decline};
use crate::json::{self, J, int, obj};
use ring::digest::{Context, SHA256};
use rustix::fs::FileType;
use std::fs::File;
use std::io::Read;

const MAX_HEADER_BYTES: u64 = 100 * 1024 * 1024;

fn dtype_bits(dtype: &str) -> Option<u128> {
    Some(match dtype {
        "BOOL" | "U8" | "I8" | "F8_E4M3" | "F8_E4M3FN" | "F8_E4M3FNUZ" | "F8_E5M2"
        | "F8_E5M2FNUZ" | "F8_E8M0" => 8,
        "F4" | "F4_E2M1" => 4,
        "F6_E2M3" | "F6_E3M2" => 6,
        "U16" | "I16" | "F16" | "BF16" => 16,
        "U32" | "I32" | "F32" => 32,
        "U64" | "I64" | "F64" => 64,
        _ => return None,
    })
}

/// `shipcard.safetensors_header_spans` for a header the reference accepts.
pub fn header_spans(header: &J, data_bytes: u64) -> R<Vec<(u128, u128, String)>> {
    let J::Obj(items) = header else {
        return decline("header is not an object");
    };
    let mut spans = Vec::new();
    for (name, descriptor) in items {
        if name == "__metadata__" {
            match descriptor {
                J::Obj(meta) if meta.iter().all(|(_, v)| matches!(v, J::Str(_))) => continue,
                _ => return decline("invalid __metadata__"),
            }
        }
        let J::Obj(fields) = descriptor else {
            return decline("invalid tensor header");
        };
        let mut keys: Vec<&str> = fields.iter().map(|(k, _)| k.as_str()).collect();
        keys.sort_unstable();
        let (Some(dtype), Some(J::Arr(shape)), Some(J::Arr(offsets))) = (
            descriptor.get("dtype").and_then(J::as_str),
            descriptor.get("shape"),
            descriptor.get("data_offsets"),
        ) else {
            return decline("invalid tensor header");
        };
        let Some(bits) = dtype_bits(dtype) else {
            return decline("invalid dtype");
        };
        let dims: Option<Vec<u128>> = shape.iter().map(J::as_u128).collect();
        let bounds: Option<Vec<u128>> = offsets.iter().map(J::as_u128).collect();
        let (Some(dims), Some(bounds)) = (dims, bounds) else {
            return decline("invalid tensor header");
        };
        if name.is_empty() || keys != ["data_offsets", "dtype", "shape"] || bounds.len() != 2 {
            return decline("invalid tensor header");
        }
        let (start, end) = (bounds[0], bounds[1]);
        if !(start <= end && end <= data_bytes as u128) {
            return decline("invalid data span");
        }
        let expected_bits = dims.into_iter().try_fold(bits, u128::checked_mul);
        if expected_bits.is_none() || expected_bits != (end - start).checked_mul(8) {
            return decline("tensor span size differs from dtype and shape");
        }
        spans.push((start, end, name.clone()));
    }
    spans.sort();
    let mut cursor = 0u128;
    for (start, end, _) in &spans {
        if *start != cursor {
            return decline("tensor spans are not contiguous");
        }
        cursor = *end;
    }
    if spans.is_empty() || cursor != data_bytes as u128 {
        return decline("tensor spans do not cover the data area");
    }
    Ok(spans)
}

#[test]
fn subbyte_spans_must_fill_whole_bytes() {
    for (dtype, elements, bytes, valid) in [
        ("F4", 1, 1, false),
        ("F4", 2, 1, true),
        ("F6_E2M3", 3, 3, false),
        ("F6_E3M2", 4, 3, true),
        ("F4", 1u128 << 126, 0, false),
    ] {
        let header = format!(
            r#"{{"x":{{"dtype":"{dtype}","shape":[{elements}],"data_offsets":[0,{bytes}]}}}}"#
        );
        let parsed = json::parse(header.as_bytes(), true, 0).unwrap();
        assert_eq!(header_spans(&parsed, bytes).is_ok(), valid, "{header}");
    }
}

/// `shipcard._read_exact_fd`: same chunking, so `read_calls` is the same count.
fn read_exact(
    file: &mut File,
    length: u128,
    full: &mut Context,
    mut tensor: Option<&mut Context>,
    keep: bool,
) -> R<(Vec<u8>, u64)> {
    let mut kept = Vec::new();
    let mut buffer = vec![0u8; fsx::CHUNK];
    let mut remaining = length;
    let mut calls = 0u64;
    while remaining > 0 {
        let want = remaining.min(fsx::CHUNK as u128) as usize;
        let n = file.read(&mut buffer[..want])?;
        calls += 1;
        if n == 0 {
            return decline("truncated safetensors content during verification");
        }
        full.update(&buffer[..n]);
        if let Some(t) = tensor.as_deref_mut() {
            t.update(&buffer[..n]);
        }
        if keep {
            kept.extend_from_slice(&buffer[..n]);
        }
        remaining -= n as u128;
    }
    Ok((kept, calls))
}

pub struct Container {
    stat: ContentStat,
    sha256: String,
    tensors: Vec<(String, String)>,
    bytes_read: u64,
    read_calls: u64,
}

/// `shipcard._verify_open_safetensors_fd` on one container.
fn verify_container(root: &std::os::fd::OwnedFd, name: &str, int_digits: usize) -> R<Container> {
    let (mut file, opened) = fsx::open_regular(root, name)?;
    let initial = fsx::content_stat(&opened);
    let mut full = Context::new(&SHA256);
    let (prefix, mut calls) = read_exact(&mut file, 8, &mut full, None, true)?;
    let mut raw = [0u8; 8];
    raw.copy_from_slice(&prefix);
    let header_length = u64::from_le_bytes(raw);
    if !(0 < header_length
        && header_length <= MAX_HEADER_BYTES.min(initial.bytes.saturating_sub(8)))
    {
        return decline("invalid safetensors header length");
    }
    let (header, n) = read_exact(&mut file, header_length as u128, &mut full, None, true)?;
    calls += n;
    let header = json::parse(&header, true, int_digits).map_err(fsx::Decline)?;
    let spans = header_spans(&header, initial.bytes - 8 - header_length)?;
    let mut tensors = Vec::with_capacity(spans.len());
    for (start, end, tensor) in spans {
        let mut digest = Context::new(&SHA256);
        calls += read_exact(&mut file, end - start, &mut full, Some(&mut digest), false)?.1;
        tensors.push((tensor, fsx::hex(digest.finish().as_ref())));
    }
    if fsx::content_stat(&rustix::fs::fstat(&file)?) != initial {
        return decline("file stat changed during content verification");
    }
    drop(file);
    let current = fsx::lstat_at(root, name)?;
    if fsx::kind(&current) != FileType::RegularFile || fsx::content_stat(&current) != initial {
        return decline("path changed during content verification");
    }
    tensors.sort();
    Ok(Container {
        stat: initial,
        sha256: fsx::hex(full.finish().as_ref()),
        tensors,
        bytes_read: initial.bytes,
        read_calls: calls,
    })
}

/// `[root_identity, files, content_bytes_read, read_calls]`, as the reference returns them.
pub fn read_containers(
    root_path: &str,
    expected: &[String],
    threads: usize,
    int_digits: usize,
) -> R<J> {
    let (root, opened) = fsx::open_root(root_path)?;
    let root_stat = fsx::content_stat(&opened);
    let names: Vec<String> = fsx::names(&root)?
        .into_iter()
        .filter(|n| n.ends_with(".safetensors"))
        .collect();
    if names != expected {
        return decline("safetensors set differs from the expected names");
    }
    let containers = fsx::par_map(
        &names,
        |_| 0,
        threads,
        |name| verify_container(&root, name, int_digits),
    )?;
    let again: Vec<String> = fsx::names(&root)?
        .into_iter()
        .filter(|n| n.ends_with(".safetensors"))
        .collect();
    // Walk the path again without following a link: the same directory must still be there.
    fsx::require_same_root(root_path, &opened)?;
    if again != names {
        return decline("artifact namespace changed during verification");
    }
    let (bytes, calls) = containers
        .iter()
        .fold((0, 0), |(b, c), x| (b + x.bytes_read, c + x.read_calls));
    let files = names
        .iter()
        .zip(&containers)
        .map(|(name, c)| {
            let stat = obj(vec![
                ("device", int(c.stat.device)),
                ("inode", int(c.stat.inode)),
                ("bytes", int(c.stat.bytes)),
                ("mtime_ns", int(c.stat.mtime_ns)),
                ("ctime_ns", int(c.stat.ctime_ns)),
            ]);
            let tensors = c
                .tensors
                .iter()
                .map(|(t, d)| (t.clone(), J::Str(d.clone())))
                .collect();
            (
                name.clone(),
                obj(vec![
                    ("stat", stat),
                    ("sha256", J::Str(c.sha256.clone())),
                    ("tensor_sha256", J::Obj(tensors)),
                ]),
            )
        })
        .collect();
    Ok(J::Arr(vec![
        obj(vec![
            ("device", int(root_stat.device)),
            ("inode", int(root_stat.inode)),
        ]),
        J::Obj(files),
        int(bytes),
        int(calls),
    ]))
}
