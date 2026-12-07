#![forbid(unsafe_code)]

use base64::{Engine as _, engine::general_purpose::STANDARD};
use rayon::prelude::*;
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::Read;
use thiserror::Error;

const FILE_BLOCK_BYTES: usize = 8 << 20;

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum CatalogError {
    #[error("invalid frontier choice width")]
    InvalidWidth,
    #[error("choice index exceeds width")]
    IndexOutOfRange,
    #[error("invalid base64 encoding")]
    InvalidBase64,
    #[error("unused frontier choice bits are set")]
    UnusedBitsSet,
    #[error("I/O error for {path}: {message}")]
    Io { path: String, message: String },
}

/// Bit-pack `indices` at `width` bits each (1..=16) in little-endian order and base64-encode.
/// Exact parity with `prismaquant.pact_checkpoint_catalog.encode_choices`.
pub fn encode_choices(indices: &[u32], width: u32) -> Result<String, CatalogError> {
    if width == 0 || width > 16 {
        return Err(CatalogError::InvalidWidth);
    }
    let max_val = 1u32 << width;
    let total_bits = indices
        .len()
        .checked_mul(width as usize)
        .ok_or(CatalogError::InvalidWidth)?;
    let byte_len = total_bits.div_ceil(8);
    let mut buf = vec![0u8; byte_len];

    for (i, &idx) in indices.iter().enumerate() {
        if idx >= max_val {
            return Err(CatalogError::IndexOutOfRange);
        }
        let bit_pos = i * width as usize;
        let byte_idx = bit_pos / 8;
        let bit_off = bit_pos % 8;
        let shifted = u64::from(idx) << bit_off;
        if let Some(b0) = buf.get_mut(byte_idx) {
            *b0 |= (shifted & 0xFF) as u8;
        }
        if (shifted >> 8) != 0
            && let Some(b1) = buf.get_mut(byte_idx + 1)
        {
            *b1 |= ((shifted >> 8) & 0xFF) as u8;
        }
        if (shifted >> 16) != 0
            && let Some(b2) = buf.get_mut(byte_idx + 2)
        {
            *b2 |= ((shifted >> 16) & 0xFF) as u8;
        }
    }

    Ok(STANDARD.encode(&buf))
}

/// Strictly base64-decode and unpack `count` bit-packed `width`-bit choices (little-endian).
/// Verifies that all unused high bits are zero.
pub fn decode_choices(b64: &str, count: usize, width: u32) -> Result<Vec<u32>, CatalogError> {
    if width == 0 || width > 16 {
        return Err(CatalogError::InvalidWidth);
    }
    let raw = STANDARD
        .decode(b64.as_bytes())
        .map_err(|_| CatalogError::InvalidBase64)?;
    let total_bits = count
        .checked_mul(width as usize)
        .ok_or(CatalogError::InvalidWidth)?;
    let used_bytes = total_bits.div_ceil(8);

    // Check any trailing bytes beyond used_bytes are zero.
    if let Some(trailing) = raw.get(used_bytes..)
        && trailing.iter().any(|&b| b != 0)
    {
        return Err(CatalogError::UnusedBitsSet);
    }
    // Check unused high bits in the last used byte.
    let rem_bits = total_bits % 8;
    if rem_bits != 0
        && let Some(&last) = raw.get(used_bytes - 1)
        && (last >> rem_bits) != 0
    {
        return Err(CatalogError::UnusedBitsSet);
    }

    let mask = (1u64 << width) - 1;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let bit_pos = i * width as usize;
        let byte_idx = bit_pos / 8;
        let bit_off = bit_pos % 8;
        let b0 = u64::from(raw.get(byte_idx).copied().unwrap_or(0));
        let b1 = u64::from(raw.get(byte_idx + 1).copied().unwrap_or(0));
        let b2 = u64::from(raw.get(byte_idx + 2).copied().unwrap_or(0));
        let word = b0 | (b1 << 8) | (b2 << 16);
        let val = ((word >> bit_off) & mask) as u32;
        out.push(val);
    }
    Ok(out)
}

/// Compute SHA-256 of raw bytes.
pub fn bytes_sha256(data: &[u8]) -> [u8; 32] {
    let digest = Sha256::digest(data);
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

/// Stream-hash a single file in 8 MiB chunks.
pub fn file_sha256(path: &str) -> Result<[u8; 32], CatalogError> {
    let mut file = File::open(path).map_err(|e| CatalogError::Io {
        path: path.to_string(),
        message: e.to_string(),
    })?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; FILE_BLOCK_BYTES];
    loop {
        let n = file.read(&mut buf).map_err(|e| CatalogError::Io {
            path: path.to_string(),
            message: e.to_string(),
        })?;
        if n == 0 {
            break;
        }
        if let Some(slice) = buf.get(..n) {
            hasher.update(slice);
        }
    }
    let digest = hasher.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    Ok(out)
}

/// Hash multiple files in parallel using Rayon.
pub fn hash_files_parallel(paths: &[String]) -> Result<Vec<[u8; 32]>, CatalogError> {
    paths.par_iter().map(|p| file_sha256(p)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_choices_above_one_byte_width() {
        let indices = vec![0, 1, 255, 256, 300, 511, 42, 17];
        let encoded = encode_choices(&indices, 9).unwrap_or_default();
        let decoded = decode_choices(&encoded, indices.len(), 9).unwrap_or_default();
        assert_eq!(decoded, indices);
    }

    #[test]
    fn rejects_unused_high_bits() {
        // 1 index of width 2 -> 1 byte, only bits 0..2 may be set. 0b0000_0100 = 4 -> base64 "BA=="
        let res = decode_choices("BA==", 1, 2);
        assert_eq!(res, Err(CatalogError::UnusedBitsSet));
    }

    #[test]
    fn parallel_file_hashing_matches_bytes() {
        let dir = tempfile::tempdir().ok();
        assert!(dir.is_some());
        if let Some(d) = dir {
            let p1 = d.path().join("a.bin");
            let p2 = d.path().join("b.bin");
            let _ = std::fs::write(&p1, b"hello world");
            let _ = std::fs::write(&p2, b"prismaquant catalog");
            let paths = vec![
                p1.to_string_lossy().into_owned(),
                p2.to_string_lossy().into_owned(),
            ];
            let hashes = hash_files_parallel(&paths).unwrap_or_default();
            assert_eq!(hashes.len(), 2);
            assert_eq!(hashes.first().copied(), Some(bytes_sha256(b"hello world")));
            assert_eq!(
                hashes.get(1).copied(),
                Some(bytes_sha256(b"prismaquant catalog"))
            );
        }
    }
}
