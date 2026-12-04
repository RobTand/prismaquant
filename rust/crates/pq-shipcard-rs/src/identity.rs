//! `shipcard.compute_model_sha` for any set of scopes, one read per file.
//!
//! Each scope is the reference's `(legacy_native_scope, legacy_readme_hashed,
//! legacy_figures_hashed)` triple. Every file is hashed once however many
//! scopes ask for it, which is what makes `accepted_model_shas` one pass.

use crate::fsx::{self, Entry, R, decline};
use crate::json::{self, J, int, obj, py_eq};
use std::collections::BTreeMap;

pub const MANIFEST_SCHEMA: &str = "prismaquant.weight_content_manifest/1";
const SHIPCARD: &str = "shipcard.json";
const QUANT: &str = "quant_config.json";
const SIDECAR: &str = "weight_content_manifest.json";
const ALWAYS_EXCLUDED: [&str; 3] = [SHIPCARD, QUANT, "serve_manifest.json"];
const README: &str = "README.md";
const FIGURES: [&str; 2] = ["allocation-map.png", "byte-budget.png"];

#[derive(Clone, Copy)]
pub struct Scope {
    pub native: bool,
    pub readme: bool,
    pub figures: bool,
}

/// `pathlib.PurePath.suffix`.
fn suffix(name: &str) -> &str {
    match name.rfind('.') {
        Some(i) if 0 < i && i < name.len() - 1 => &name[i..],
        _ => "",
    }
}

/// `shipcard._require_not_shipcard_stage` for a top-level name: `Some(true)`
/// is the reference's refusal, `None` a suffix whose Unicode class this engine
/// does not decide.
fn is_stage(name: &str) -> Option<bool> {
    let Some(rest) = name.strip_prefix(&format!("{SHIPCARD}.tmp")) else {
        return Some(false);
    };
    if !rest.is_ascii() {
        return None;
    }
    Some(
        !rest.is_empty()
            && rest.bytes().all(|b| b.is_ascii_alphanumeric())
            && rest.ends_with(|c: char| c.is_ascii_digit()),
    )
}

pub fn sha_text(text: &str) -> String {
    fsx::hex(ring::digest::digest(&ring::digest::SHA256, text.as_bytes()).as_ref())
}

fn hex64(v: Option<&J>) -> bool {
    v.and_then(J::as_str)
        .is_some_and(|s| s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')))
}

fn is_route_census_evidence(name: &str) -> bool {
    let Some((digest, suffix)) = name
        .strip_prefix("shipcard.route-census-")
        .and_then(|rest| rest.split_once(".json"))
    else {
        return false;
    };
    digest.len() == 64
        && digest
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        && (suffix.is_empty() || suffix.starts_with(".tmp"))
}

/// `shipcard._validate_weight_content_manifest`: `true` when the reference accepts.
fn manifest_valid(manifest: &J, weights: &BTreeMap<String, u64>) -> bool {
    let (J::Obj(_), Some(J::Obj(files))) = (manifest, manifest.get("files")) else {
        return false;
    };
    manifest.get("schema").and_then(J::as_str) == Some(MANIFEST_SCHEMA)
        && manifest.get("algorithm").and_then(J::as_str) == Some("sha256")
        && files.len() == weights.len()
        && weights.iter().all(|(name, bytes)| {
            let row = files.iter().find(|(k, _)| k == name).map(|(_, v)| v);
            matches!(row, Some(J::Obj(_)))
                && row
                    .and_then(|r| r.get("bytes"))
                    .is_some_and(|b| py_eq(b, &int(*bytes)))
                && hex64(row.and_then(|r| r.get("sha256")))
        })
}

fn strict_object(bytes: &[u8], name: &str, int_digits: usize) -> R<J> {
    match json::parse(bytes, true, int_digits) {
        Ok(value @ J::Obj(_)) => Ok(value),
        _ => decline(format!("{name}: not a strict JSON object")),
    }
}

fn sizes(entries: &[&Entry], ext: &str) -> R<BTreeMap<String, u64>> {
    let mut out = BTreeMap::new();
    for e in entries.iter().filter(|e| e.top && e.name.ends_with(ext)) {
        if e.dir {
            return decline(format!("{}: directory matches *{ext}", e.rel));
        }
        out.insert(e.name.clone(), e.size);
    }
    Ok(out)
}

fn files_obj<'a>(
    names: impl Iterator<Item = &'a String>,
    hashed: &BTreeMap<String, (u64, String)>,
) -> R<J> {
    let mut rows = Vec::new();
    for name in names {
        let Some((bytes, sha)) = hashed.get(name) else {
            return decline("unhashed file");
        };
        rows.push((
            name.clone(),
            obj(vec![
                ("bytes", int(*bytes)),
                ("sha256", J::Str(sha.clone())),
            ]),
        ));
    }
    Ok(J::Obj(rows))
}

pub fn model_shas(
    root_path: &str,
    scopes: &[Scope],
    threads: usize,
    int_digits: usize,
) -> R<Vec<String>> {
    let (root, opened) = fsx::open_root(root_path)?;
    let tree = fsx::walk(&root)?;
    if let Some(e) = tree.iter().find(|e| {
        !e.top
            && !e.dir
            && [".safetensors", ".pqcb", ".gguf"]
                .iter()
                .any(|ext| e.name.ends_with(ext))
    }) {
        return decline(format!("nested weight container is unsupported: {}", e.rel));
    }
    let top: Vec<&Entry> = tree.iter().filter(|e| e.top).collect();
    for e in &top {
        match is_stage(&e.name) {
            Some(false) => {}
            _ => return decline(format!("{}: shipcard publication stage", e.name)),
        }
    }
    let regular = |name: &str| top.iter().any(|e| e.name == name && !e.dir);

    let quant = if regular(QUANT) {
        Some(strict_object(
            &fsx::read_file(&root, QUANT)?,
            QUANT,
            int_digits,
        )?)
    } else {
        None
    };
    let safetensors = sizes(&top, ".safetensors")?;
    let weights = if safetensors.is_empty() {
        sizes(&top, ".gguf")?
    } else {
        safetensors.clone()
    };
    let codebooks = sizes(&top, ".pqcb")?;

    // read_weight_content_manifest
    let provenance = quant
        .as_ref()
        .and_then(|q| q.get("provenance"))
        .filter(|p| matches!(p, J::Obj(_)));
    let embedded = provenance.and_then(|p| p.get_some("weight_content_manifest"));
    // The sidecar is also an auxiliary file: one read both parses and hashes it.
    let mut hashed: BTreeMap<String, (u64, String)> = BTreeMap::new();
    let sidecar = if regular(SIDECAR) {
        let bytes = fsx::read_file(&root, SIDECAR)?;
        let digest = ring::digest::digest(&ring::digest::SHA256, &bytes);
        hashed.insert(
            SIDECAR.into(),
            (bytes.len() as u64, fsx::hex(digest.as_ref())),
        );
        Some(strict_object(&bytes, SIDECAR, int_digits)?)
    } else {
        None
    };
    if let (Some(s), Some(e)) = (&sidecar, embedded)
        && !py_eq(s, e)
    {
        return decline("native and embedded weight content manifests conflict");
    }
    let manifest = sidecar.as_ref().or(embedded);
    if manifest.is_some_and(|m| !manifest_valid(m, &safetensors)) {
        return decline("invalid weight content manifest");
    }
    if embedded.is_some_and(|m| !manifest_valid(m, &weights)) {
        return decline("invalid embedded weight content manifest");
    }
    let quant_sha = quant.as_ref().map(|q| {
        let mut canonical = q.clone();
        if let J::Obj(items) = &mut canonical
            && let Some((_, J::Obj(p))) = items.iter_mut().find(|(k, _)| k == "provenance")
        {
            p.retain(|(k, _)| k != "artifact_inventory");
        }
        sha_text(&json::canonical(&canonical))
    });

    let auxiliary = |e: &&Entry| {
        !e.dir
            && !(e.top && is_route_census_evidence(&e.name))
            && !ALWAYS_EXCLUDED.contains(&e.name.as_str())
            && !e.name.starts_with(".shipcard.")
            && !matches!(suffix(&e.name), ".safetensors" | ".pqcb")
    };
    let needs_auxiliary = quant.is_some() || scopes.iter().any(|s| !s.native);
    let mut wanted: Vec<&Entry> = tree
        .iter()
        .filter(|e| needs_auxiliary && auxiliary(e))
        .collect();
    wanted.extend(
        top.iter()
            .filter(|e| e.name.ends_with(".pqcb") || e.name == "config.json"),
    );
    wanted.sort_by(|a, b| a.rel.cmp(&b.rel));
    wanted.dedup_by(|a, b| a.rel == b.rel);
    wanted.retain(|e| !hashed.contains_key(&e.rel));
    let digests = fsx::par_map(
        &wanted,
        |e| e.size,
        threads,
        |e| fsx::hash_file(&root, &e.rel),
    )?;
    hashed.extend(wanted.iter().map(|e| e.rel.clone()).zip(digests));

    let mut out = Vec::new();
    for scope in scopes {
        let mut payload: Vec<(&str, J)> = Vec::new();
        if let Some((_, sha)) = regular("config.json")
            .then(|| hashed.get("config.json"))
            .flatten()
        {
            payload.push(("config_sha", J::Str(sha.clone())));
        }
        payload.push((
            "weights",
            J::Obj(weights.iter().map(|(k, v)| (k.clone(), int(*v))).collect()),
        ));
        if let (Some(m), None) = (manifest, embedded) {
            payload.push(("weight_content_manifest", m.clone()));
        }
        if let Some(sha) = &quant_sha {
            payload.push(("quant_config_sha", J::Str(sha.clone())));
        }
        if !codebooks.is_empty() {
            payload.push(("codebooks", files_obj(codebooks.keys(), &hashed)?));
        }
        if quant.is_some() || !scope.native {
            let excluded = |name: &str| {
                (!scope.readme && name == README) || (!scope.figures && FIGURES.contains(&name))
            };
            let rels: Vec<&String> = tree
                .iter()
                .filter(auxiliary)
                .filter(|e| !excluded(&e.name))
                .map(|e| &e.rel)
                .collect();
            if !rels.is_empty() {
                payload.push(("auxiliary_files", files_obj(rels.into_iter(), &hashed)?));
            }
        }
        out.push(sha_text(&json::canonical(&obj(payload))));
    }
    fsx::require_same_root(root_path, &opened)?;
    Ok(out)
}

/// `shipcard.build_weight_content_manifest`, every container hashed in parallel.
pub fn weight_manifest(root_path: &str, threads: usize) -> R<J> {
    let (root, opened) = fsx::open_root(root_path)?;
    let attest = || -> R<Vec<(String, fsx::ContentStat)>> {
        let mut rows = Vec::new();
        for name in fsx::names(&root)?
            .into_iter()
            .filter(|n| n.ends_with(".safetensors"))
        {
            let st = fsx::lstat_at(&root, &name)?;
            if fsx::kind(&st) != rustix::fs::FileType::RegularFile {
                return decline(format!("{name}: not a regular file"));
            }
            rows.push((name, fsx::content_stat(&st)));
        }
        Ok(rows)
    };
    let before = attest()?;
    if before.is_empty() {
        return decline("no safetensors weights to attest");
    }
    let digests = fsx::par_map(
        &before,
        |(_, st)| st.bytes,
        threads,
        |(name, _)| fsx::hash_file(&root, name),
    )?;
    if attest()? != before {
        return decline("weight files changed while building their content manifest");
    }
    let files = before
        .iter()
        .zip(digests)
        .map(|((name, _), (bytes, sha))| {
            (
                name.clone(),
                obj(vec![("bytes", int(bytes)), ("sha256", J::Str(sha))]),
            )
        })
        .collect();
    fsx::require_same_root(root_path, &opened)?;
    Ok(obj(vec![
        ("schema", J::Str(MANIFEST_SCHEMA.into())),
        ("algorithm", J::Str("sha256".into())),
        ("files", J::Obj(files)),
    ]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_weight_files_decline_identity() {
        let root =
            std::env::temp_dir().join(format!("pq-shipcard-rs-nested-{}", std::process::id()));
        std::fs::create_dir(&root).expect("create private test path");
        let nested = root.join("subdir");
        std::fs::create_dir(&nested).expect("mkdir");
        let scopes = [Scope {
            native: false,
            readme: false,
            figures: false,
        }];
        let mut results = Vec::new();
        for suffix in ["safetensors", "pqcb", "gguf"] {
            let name = format!("weights.{suffix}");
            let path = nested.join(&name);
            std::fs::write(&path, b"fixture").expect("write nested file");
            let before = model_shas(root.to_str().expect("utf-8"), &scopes, 1, 0);
            std::fs::rename(path, root.join(&name)).expect("move file to root");
            let after = model_shas(root.to_str().expect("utf-8"), &scopes, 1, 0);
            results.push((name, before, after));
        }
        std::fs::remove_dir_all(&root).expect("cleanup");
        for (name, nested, top) in results {
            assert_eq!(
                nested.unwrap_err().0,
                format!("nested weight container is unsupported: subdir/{name}")
            );
            assert_eq!(top.expect("top-level file is supported").len(), 1);
        }
    }

    #[test]
    fn suffix_matches_pathlib() {
        for (name, want) in [
            ("a.safetensors", ".safetensors"),
            (".safetensors", ""),
            ("..pqcb", ".pqcb"),
            ("x.", ""),
            ("noext", ""),
            ("a.b.c", ".c"),
        ] {
            assert_eq!(suffix(name), want, "{name}");
        }
    }

    #[test]
    fn stage_names_match_reference() {
        assert_eq!(is_stage("shipcard.json.tmp1"), Some(true));
        assert_eq!(is_stage("shipcard.json.tmpab3"), Some(true));
        assert_eq!(is_stage("shipcard.json.tmpab"), Some(false));
        assert_eq!(is_stage("shipcard.json.tmp"), Some(false));
        assert_eq!(is_stage("shipcard.json.tmp-1"), Some(false));
        assert_eq!(is_stage("shipcard.json.tmp\u{0661}"), None);
        assert_eq!(is_stage("config.json"), Some(false));
    }
}
