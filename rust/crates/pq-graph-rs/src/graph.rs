use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufRead, BufReader, Read};
use std::path::Path;
use std::process::Command;
use std::sync::LazyLock;

use anyhow::{Context, Result, bail};
use fixedbitset::FixedBitSet as Bits;
use rayon::prelude::*;
use regex::Regex;
use serde::Serialize;
use serde_json::Value;

use crate::checkout::{Checkout, decode, text};
use crate::paths::{REPOSITORY, normalize};
use crate::scan::{DASH_M, Facts, MAX_SOURCE_BYTES, STDLIB, embedded_paths, relative_module, scan};
use crate::{Map, Set, basename, dirname, is_test_side, join};

pub const HANDWRITTEN: &str = "tools/bazel/";
pub const BUILD_FILES: [&str; 3] = [
    "BUILD.bazel",
    "tests/BUILD.bazel",
    "tools/bazel/BUILD.bazel",
];
const LAUNCH: &str = "launch arguments not followed";
const SYS_PATH: &str = "sys.path entry not followed";
const DYNAMIC: &str = "dynamic import not followed";
const SYNTAX: &str = "not parseable as Python";
const PIP_MODULES: &str = "tools/bazel/pip_modules.json";
const SERVING_PROFILE_STATIC_MODULES: &[&str] = &["prismaquant.runtime_shape_validators"];
static DATA_MODULE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"["']([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+)(?::[\w.]+)?["']"#).unwrap()
});

fn serving_profile_spec_modules(payload: &Value) -> Option<Vec<&str>> {
    let fields: &[(&str, &[&str])] = &[
        ("export_lane", &["codec_formats_from"]),
        ("format_rules", &["allow_formats_from", "deny_formats_from"]),
        ("shape_rules", &["formats_from"]),
        ("serving_lanes", &["formats_from"]),
        ("runtime_shape_validators", &["callable", "callable_path"]),
    ];
    let payload = payload.as_object()?;
    let mut modules = Vec::new();
    for (section, keys) in fields {
        let Some(value) = payload.get(*section).filter(|value| !value.is_null()) else {
            continue;
        };
        let rows = if *section == "export_lane" {
            std::slice::from_ref(value)
        } else {
            value.as_array()?
        };
        for row in rows {
            let row = row.as_object()?;
            for key in *keys {
                let Some(value) = row.get(*key).filter(|value| !value.is_null()) else {
                    continue;
                };
                let refs = if *section == "runtime_shape_validators" {
                    std::slice::from_ref(value)
                } else {
                    value.as_array()?
                };
                for value in refs {
                    let name = value.as_str()?;
                    let module = name
                        .split_once(':')
                        .or_else(|| name.rsplit_once('.'))
                        .map_or(name, |(module, _)| module);
                    modules.push(module);
                }
            }
        }
    }
    Some(modules)
}

pub fn git(root: &Path, args: &[&str]) -> Result<String> {
    let result = Command::new("git").args(args).current_dir(root).output()?;
    // Git can report an unreadable directory and still return a successful exit status.
    if !result.status.success() || !result.stderr.is_empty() {
        bail!(
            "git {}: {}",
            args.join(" "),
            String::from_utf8_lossy(&result.stderr).trim_end()
        );
    }
    Ok(String::from_utf8(result.stdout)?)
}

pub fn read(root: &Path, path: &str) -> Result<String> {
    text(Checkout::open(root)?.file(path)?).with_context(|| format!("read {path}"))
}

pub fn optional(root: &Path, path: &str) -> Result<String> {
    Ok(Checkout::open(root)?.optional(path)?.unwrap_or_default())
}

pub fn is_module(path: &str) -> bool {
    path.ends_with(".py") && !path.starts_with(HANDWRITTEN)
}
pub fn is_test(path: &str) -> bool {
    path.starts_with("tests/") && basename(path).starts_with("test_") && path.ends_with(".py")
}
pub fn package(path: &str) -> &'static str {
    if path.starts_with(HANDWRITTEN) {
        "tools/bazel"
    } else if path.starts_with("tests/") {
        "tests"
    } else {
        ""
    }
}

fn dotted(path: &str) -> String {
    let stem = path.strip_suffix(".py").unwrap_or(path);
    if stem == "__init__" {
        String::new()
    } else {
        stem.trim_end_matches("/__init__").replace('/', ".")
    }
}

fn identifier(name: &str) -> bool {
    let mut chars = name.chars();
    chars
        .next()
        .is_some_and(|c| c == '_' || unicode_ident::is_xid_start(c))
        && chars.all(unicode_ident::is_xid_continue)
}

fn wildcard(path: &str) -> bool {
    path.strip_prefix("**/")
        .unwrap_or(path)
        .contains(['*', '?'])
}

fn bits(values: impl IntoIterator<Item = usize>) -> Bits {
    let mut result = Bits::new();
    for value in values {
        result.grow_and_insert(value);
    }
    result
}

fn add(values: &mut Bits, value: usize) {
    values.grow_and_insert(value);
}

struct Catalog {
    paths: Vec<String>,
    ids: Map<String, usize>,
    tracked: Bits,
    modules: Vec<usize>,
    scripts: Vec<usize>,
    directories: Map<String, Vec<usize>>,
}

impl Catalog {
    fn read(root: &Checkout<'_>) -> Result<Self> {
        let listing = git(root.path, &["ls-files", "-z", "--cached"])?;
        let mut tracked = BTreeSet::new();
        for path in listing.split('\0').filter(|path| {
            !path.is_empty()
                && !path.starts_with(".git/")
                && !path.starts_with("bazel-")
                && basename(path) != "BUILD.bazel"
        }) {
            if root.is_file(path)? {
                tracked.insert(path);
            }
        }
        let paths: Vec<_> = tracked
            .iter()
            .copied()
            .chain(BUILD_FILES)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .map(str::to_owned)
            .collect();
        let ids = paths
            .iter()
            .enumerate()
            .map(|(id, path)| (path.clone(), id))
            .collect();
        let mut catalog = Self {
            paths,
            ids,
            tracked: Bits::new(),
            modules: Vec::new(),
            scripts: Vec::new(),
            directories: Map::default(),
        };
        for (id, path) in catalog.paths.iter().enumerate() {
            if !tracked.contains(path.as_str()) {
                continue;
            }
            add(&mut catalog.tracked, id);
            if is_module(path) {
                catalog.modules.push(id);
            }
            if (path.starts_with("tools/") || path.starts_with("scripts/"))
                && !basename(path).contains('.')
                && !path.starts_with(HANDWRITTEN)
            {
                let mut first = Vec::new();
                BufReader::new(root.file(path)?)
                    .take(200)
                    .read_until(b'\n', &mut first)?;
                if first.starts_with(b"#!") && first.windows(6).any(|part| part == b"python") {
                    catalog.scripts.push(id);
                }
            }
            let mut parent = dirname(path);
            while !parent.is_empty() {
                catalog
                    .directories
                    .entry(parent.into())
                    .or_default()
                    .push(id);
                parent = dirname(parent);
            }
            catalog.directories.entry(".".into()).or_default().push(id);
        }
        Ok(catalog)
    }

    fn subtree(&self, names: impl IntoIterator<Item = impl AsRef<str>>) -> Bits {
        let mut output = Bits::new();
        for name in names {
            let dir = name.as_ref().trim_end_matches('/');
            if let Some(files) = self.directories.get(dir)
                && !self.ids.contains_key(dir)
                && dir != "."
            {
                for &id in files {
                    add(&mut output, id);
                }
            }
        }
        output
    }
}

fn aliases(path: &str, roots: &BTreeSet<String>) -> Set<String> {
    let from_root = dotted(path);
    let mut names = Set::default();
    if path.starts_with("tools/") || path.starts_with("tests/") {
        for (i, _) in from_root.match_indices('.') {
            names.insert(from_root[i + 1..].to_owned());
        }
        if from_root.starts_with("tools.") || from_root.starts_with("tests.") {
            names.insert(from_root.clone());
        }
    }
    if path.starts_with("prismaquant/") {
        names.insert(from_root.clone());
    }
    for prefix in roots {
        if let Some(tail) = path.strip_prefix(prefix).and_then(|p| p.strip_prefix('/')) {
            names.insert(dotted(tail));
        }
    }
    names.retain(|name| {
        !STDLIB.contains(name.split('.').next().unwrap_or("")) && name.split('.').all(identifier)
    });
    if from_root.split('.').all(identifier) {
        names.insert(from_root);
    }
    names
}

fn repository_dir(value: &str) -> Option<String> {
    let relative = value.strip_prefix(REPOSITORY)?.strip_prefix('/')?;
    Some(normalize(relative))
}

type Imports = Map<String, Bits>;
type LazyImports = Map<String, Map<String, Bits>>;

fn imported(aliases: &Imports, lazy: &LazyImports, name: &str) -> Bits {
    let mut output = Bits::new();
    for end in name
        .match_indices('.')
        .map(|(end, _)| end)
        .chain([name.len()])
    {
        let prefix = &name[..end];
        if let Some(ids) = aliases.get(prefix) {
            output.union_with(ids);
        }
        if let Some(suffix) = name.get(end + 1..)
            && let Some(table) = lazy.get(prefix)
            && let Some(ids) = table.get(suffix.split('.').next().unwrap_or(""))
        {
            output.union_with(ids);
        }
    }
    output
}

fn glob_regex(pattern: &str) -> Option<Regex> {
    let mut escaped = String::from("\\A(?s:");
    let mut chars = pattern.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '*' => {
                while chars.next_if_eq(&'*').is_some() {}
                escaped.push_str(".*");
            }
            '?' => escaped.push('.'),
            '[' => {
                let mut ahead = chars.clone();
                let negated = ahead.next_if_eq(&'!').is_some();
                let leading = ahead.next_if_eq(&']').is_some();
                let class: String = ahead.by_ref().take_while(|c| *c != ']').collect();
                let consumed = chars.clone().count() - ahead.clone().count();
                if consumed > class.chars().count() + usize::from(negated) + usize::from(leading) {
                    escaped.push('[');
                    if negated {
                        escaped.push('^');
                    }
                    if leading {
                        escaped.push_str(r"\]");
                    }
                    for c in class.chars() {
                        if matches!(c, '[' | '\\' | '^' | '&' | '~' | '|') {
                            escaped.push('\\');
                        }
                        escaped.push(c);
                    }
                    escaped.push(']');
                    chars = ahead;
                } else {
                    escaped.push_str(r"\[");
                }
            }
            _ => {
                if ".+(){}|^$\\]".contains(c) {
                    escaped.push('\\');
                }
                escaped.push(c);
            }
        }
    }
    escaped.push_str(")\\z");
    Regex::new(&escaped).ok()
}

struct Evidence<'a> {
    root: &'a Checkout<'a>,
    catalog: &'a Catalog,
    aliases: Imports,
    lazy: LazyImports,
    patterns: Map<String, Bits>,
    pip: Map<String, Vec<String>>,
    sys_paths: BTreeSet<String>,
}

impl<'a> Evidence<'a> {
    fn read(
        root: &'a Checkout<'a>,
        catalog: &'a Catalog,
        facts: &[Option<Facts>],
        uncertain: &mut BTreeMap<usize, BTreeSet<&'static str>>,
    ) -> Result<Self> {
        let mut sys_paths = BTreeSet::new();
        for &id in &catalog.modules {
            let Some(fact) = &facts[id] else {
                continue;
            };
            for (paths, opaque) in &fact.sys_paths {
                let mut dirs = BTreeSet::new();
                for path in paths {
                    if path == REPOSITORY {
                        dirs.insert(String::new());
                    } else if let Some(dir) = repository_dir(path) {
                        if catalog.directories.contains_key(&dir) {
                            dirs.insert(dir);
                        }
                    } else if !path.starts_with(['/', '*']) {
                        let path = normalize(path);
                        if catalog.directories.contains_key(&path) {
                            dirs.insert(path);
                        }
                    }
                }
                if *opaque || dirs.is_empty() {
                    uncertain.entry(id).or_default().insert(SYS_PATH);
                }
                sys_paths.extend(dirs.into_iter().filter(|dir| !dir.is_empty()));
            }
        }
        let mut names = Imports::default();
        for &id in &catalog.modules {
            for alias in aliases(&catalog.paths[id], &sys_paths) {
                add(names.entry(alias).or_default(), id);
            }
        }
        for &id in &catalog.modules {
            let Some(fact) = &facts[id] else {
                continue;
            };
            for dir in fact
                .redirects
                .iter()
                .filter_map(|value| repository_dir(value))
            {
                if let Some(members) = catalog.directories.get(&dir) {
                    for &module in members
                        .iter()
                        .filter(|&&file| is_module(&catalog.paths[file]))
                    {
                        let tail = dotted(&catalog.paths[module][dir.len() + 1..]);
                        for alias in aliases(&catalog.paths[id], &sys_paths) {
                            let alias = if tail.is_empty() {
                                alias
                            } else {
                                format!("{alias}.{tail}")
                            };
                            add(names.entry(alias).or_default(), module);
                        }
                    }
                }
            }
        }
        let mut lazy = LazyImports::default();
        for &id in &catalog.modules {
            let Some(fact) = &facts[id] else {
                continue;
            };
            if fact.lazy.is_empty() {
                continue;
            }
            let package = dotted(&catalog.paths[id]);
            let mapped = fact
                .lazy
                .iter()
                .map(|(key, value)| {
                    (
                        key.clone(),
                        imported(&names, &lazy, &relative_module(&package, value)),
                    )
                })
                .collect();
            lazy.insert(package, mapped);
        }
        let pip = if let Some(metadata) = root.optional(PIP_MODULES)? {
            serde_json::from_str(&metadata)?
        } else {
            Map::default()
        };
        Ok(Self {
            root,
            catalog,
            aliases: names,
            lazy,
            patterns: Map::default(),
            pip,
            sys_paths,
        })
    }

    fn imports<'b>(&self, names: impl IntoIterator<Item = &'b str>) -> Bits {
        let mut output = Bits::new();
        for name in names {
            output.union_with(&imported(&self.aliases, &self.lazy, name));
        }
        output
    }

    fn referenced<'b>(
        &mut self,
        refs: impl IntoIterator<Item = &'b str>,
        patterns: bool,
    ) -> (Bits, Bits) {
        let mut exact = Bits::new();
        let mut matched = Bits::new();
        for raw in refs {
            let ref_path = if let Some(path) = raw.strip_prefix("**/") {
                if path.is_empty() || path == "**" {
                    continue;
                }
                path
            } else {
                raw
            };
            if let Some(&id) = self.catalog.ids.get(ref_path) {
                add(&mut exact, id);
            }
            if patterns && ref_path.contains("**") {
                if ref_path == "**" {
                    matched.union_with(&self.catalog.tracked);
                    continue;
                }
                if ref_path.trim_matches(['/', '*', '?', '.']).is_empty() {
                    continue;
                }
                let members = self.patterns.entry(ref_path.into()).or_insert_with(|| {
                    if let Some(dir) = ref_path.strip_suffix("/**")
                        && !dir.contains(['*', '?', '['])
                    {
                        return bits(
                            self.catalog
                                .directories
                                .get(dir)
                                .into_iter()
                                .flatten()
                                .copied(),
                        );
                    }
                    let full = glob_regex(ref_path);
                    let suffix = ref_path.strip_prefix("**/").and_then(glob_regex);
                    bits(self.catalog.tracked.ones().filter(|&id| {
                        let file = &self.catalog.paths[id];
                        full.as_ref().is_some_and(|r| r.is_match(file))
                            || suffix.as_ref().is_some_and(|r| r.is_match(file))
                    }))
                });
                matched.union_with(members);
            }
        }
        matched.difference_with(&exact);
        (exact, matched)
    }

    fn data_modules(&self, data: &Bits, test_side: bool, proof: Option<&Facts>) -> Result<Bits> {
        let lane_plugins = proof.is_some_and(|fact| fact.lane_plugins);
        let serving_profiles = proof.is_some_and(|fact| fact.serving_profile_loaders);
        let mut found = Bits::new();
        if serving_profiles {
            found.union_with(&self.imports(SERVING_PROFILE_STATIC_MODULES.iter().copied()));
        }
        for file in self.catalog.labels(data) {
            if ![".json", ".toml", ".yaml", ".yml"]
                .iter()
                .any(|end| file.ends_with(end))
            {
                continue;
            }
            let Some(text) = self.root.optional(file)? else {
                continue;
            };
            let profile = (serving_profiles
                && dirname(file) == "prismaquant/serving_profile_specs"
                && file.ends_with(".json"))
            .then(|| serde_json::from_str::<Value>(&text).ok())
            .flatten();
            if lane_plugins && dirname(file) == "prismaquant/lane_specs" && file.ends_with(".json")
            {
                let record: serde_json::Value = serde_json::from_str(&text)?;
                let plugin = record["plugin"].as_str().unwrap_or("").trim();
                found.union_with(&self.imports([plugin]));
            } else if let Some(modules) = profile.as_ref().and_then(serving_profile_spec_modules) {
                found.union_with(&self.imports(modules));
            } else {
                found.union_with(
                    &self.imports(
                        DATA_MODULE
                            .captures_iter(&text)
                            .map(|cap| cap.get(1).unwrap().as_str()),
                    ),
                );
            }
            if test_side {
                for path in embedded_paths(&text).filter(|path| is_module(path)) {
                    if let Some(&id) = self.catalog.ids.get(path) {
                        add(&mut found, id);
                    }
                }
            }
        }
        Ok(bits(
            found
                .ones()
                .filter(|&id| !is_test_side(&self.catalog.paths[id])),
        ))
    }

    fn reads(&mut self, path: &str, fact: &Facts) -> Bits {
        let (mut exact, _) = self.referenced(
            fact.references
                .iter()
                .filter(|p| !wildcard(p))
                .map(String::as_str),
            false,
        );
        for name in &fact.siblings {
            let named = join(dirname(path), name);
            if let Some(&id) = self.catalog.ids.get(&named)
                && self.catalog.tracked.contains(id)
            {
                add(&mut exact, id);
            }
            exact.union_with(&self.referenced([format!("{named}/**").as_str()], true).1);
        }
        let own = format!("{}/", dirname(path));
        let beside = fact
            .references
            .iter()
            .filter(|reference| {
                wildcard(reference)
                    && reference
                        .strip_prefix(&own)
                        .is_some_and(|rel| rel.split('*').next().unwrap_or("").contains('/'))
            })
            .map(String::as_str);
        exact.union_with(&self.referenced(beside, true).1);
        let dirs = fact.references.iter().filter(|reference| {
            !wildcard(reference)
                && reference.starts_with(&own)
                && reference.trim_end_matches('/').len() > own.len()
        });
        exact.union_with(&self.catalog.subtree(dirs));
        exact
    }

    fn runs(&mut self, id: usize, fact: &Facts, facts: &[Option<Facts>]) -> Result<Bits> {
        let path = &self.catalog.paths[id];
        let test_side = is_test_side(path);
        let references = if test_side {
            &fact.references
        } else {
            &fact.launched
        };
        let (mut exact, _) = self.referenced(
            references
                .iter()
                .filter(|p| !wildcard(p))
                .map(String::as_str),
            false,
        );
        if !test_side && fact.uncertain_launch {
            exact.union_with(
                &self
                    .referenced(
                        fact.references
                            .iter()
                            .filter(|p| !wildcard(p))
                            .map(String::as_str),
                        false,
                    )
                    .0,
            );
        }
        let mut found = Bits::new();
        if !test_side {
            // Basename path builders add only launched Python modules.
            for name in &fact.built_names {
                let suffix = format!("/{name}");
                let matching_loaders = name == "__init__.py"
                    && !fact.uncertain_launch
                    && fact
                        .loaders
                        .iter()
                        .any(|p| p.ends_with(&suffix) && !wildcard(p));
                if matching_loaders {
                    let matched = self
                        .referenced(
                            fact.loaders
                                .iter()
                                .filter(|p| p.ends_with(&suffix) && !wildcard(p))
                                .map(String::as_str),
                            false,
                        )
                        .0;
                    exact.union_with(&matched);
                } else {
                    for &id in &self.catalog.modules {
                        if self.catalog.paths[id].ends_with(&suffix) {
                            add(&mut exact, id);
                        }
                    }
                }
            }
            for id in exact.ones() {
                let path = &self.catalog.paths[id];
                if is_module(path) && !is_test_side(path) {
                    add(&mut found, id);
                }
            }
            found.union_with(&self.imports(fact.launched_modules.iter().map(String::as_str)));
        }
        for shell in self
            .catalog
            .labels(&exact)
            .filter(|path| path.ends_with(".sh"))
        {
            let text = text(self.root.file(shell)?)?;
            let modules = self.imports(
                DASH_M
                    .captures_iter(&text)
                    .map(|cap| cap.get(1).unwrap().as_str()),
            );
            for id in modules
                .ones()
                .filter(|&id| !is_test_side(&self.catalog.paths[id]))
            {
                add(&mut found, id);
            }
            for path in embedded_paths(&text).filter(|path| is_module(path) && !is_test_side(path))
            {
                if let Some(&id) = self.catalog.ids.get(path) {
                    add(&mut found, id);
                }
            }
        }
        for &script in self
            .catalog
            .scripts
            .iter()
            .filter(|&&script| exact.contains(script))
        {
            add(&mut found, script);
            if let Some(fact) = &facts[script] {
                found.union_with(&self.imports(fact.names.iter().map(String::as_str)));
            }
        }
        Ok(found)
    }
}

impl Catalog {
    fn labels<'a>(&'a self, ids: &'a Bits) -> impl Iterator<Item = &'a str> {
        ids.ones().map(|id| self.paths[id].as_str())
    }
}

pub struct Test {
    pub id: usize,
    pub conftests: Vec<usize>,
    pub deps: Bits,
    pub modules: Bits,
    pub own_data: Bits,
    pub launched: Bits,
}

pub struct Graph {
    pub paths: Vec<String>,
    pub ids: Map<String, usize>,
    pub tracked: Bits,
    pub modules: Vec<usize>,
    pub scripts: Vec<usize>,
    pub edges: Vec<Bits>,
    pub data: Vec<Bits>,
    pub wheels: Vec<BTreeSet<String>>,
    pub components: Vec<Vec<usize>>,
    pub tests: Vec<Test>,
    pub uncertain: BTreeMap<usize, BTreeSet<&'static str>>,
    sys_paths: BTreeSet<String>,
    reach: Vec<Bits>,
}

impl Graph {
    pub fn read(root: &Path) -> Result<Self> {
        let root = Checkout::open(root)?;
        let catalog = Catalog::read(&root)?;
        let mut population = catalog.modules.clone();
        population.extend(&catalog.scripts);
        // Python files in the handwritten Bazel tree have no library; a module that loads one takes its evidence.
        let handwritten = bits(catalog.tracked.ones().filter(|&id| {
            let path = &catalog.paths[id];
            path.starts_with(HANDWRITTEN) && path.ends_with(".py")
        }));
        population.extend(handwritten.ones());
        let scanned: Vec<_> = population
            .par_iter()
            .map(|&id| {
                let path = &catalog.paths[id];
                let mut bytes = Vec::new();
                root.file(path)?
                    .take((MAX_SOURCE_BYTES + 1) as u64)
                    .read_to_end(&mut bytes)?;
                let facts = (bytes.len() <= MAX_SOURCE_BYTES)
                    .then(|| scan(path, &decode(&bytes)))
                    .flatten();
                Ok((id, facts))
            })
            .collect::<Result<_>>()?;
        let mut facts: Vec<_> = catalog.paths.iter().map(|_| None).collect();
        let mut uncertain: BTreeMap<usize, BTreeSet<&'static str>> = BTreeMap::new();
        for (id, record) in scanned {
            if record.is_none() {
                uncertain.entry(id).or_default().insert(SYNTAX);
            }
            facts[id] = record;
        }
        let mut evidence = Evidence::read(&root, &catalog, &facts, &mut uncertain)?;
        let n = catalog.paths.len();
        let mut data = vec![Bits::new(); n];
        let mut edges = vec![Bits::new(); n];
        let mut wheels = vec![BTreeSet::new(); n];
        let mut runs = vec![Bits::new(); n];
        let mut tree_reads = vec![Bits::new(); n];
        let mut carried = vec![Bits::new(); n];
        for &id in &population {
            let path = &catalog.paths[id];
            let Some(fact) = &facts[id] else {
                continue;
            };
            if fact.dynamic && !is_test(path) && !fact.lazy_followed {
                uncertain.entry(id).or_default().insert(DYNAMIC);
            }
            let test_side = is_test_side(path);
            if !test_side && fact.uncertain_launch {
                uncertain.entry(id).or_default().insert(LAUNCH);
            }
            runs[id] = evidence.runs(id, fact, &facts)?;
            if !is_module(path) && !handwritten.contains(id) {
                continue;
            }
            let mut imports = evidence.imports(fact.names.iter().map(String::as_str));
            let loaded = evidence
                .referenced(
                    fact.loaders
                        .iter()
                        .filter(|p| !wildcard(p))
                        .map(String::as_str),
                    false,
                )
                .0;
            carried[id] = &loaded & &handwritten;
            imports.union_with(&bits(loaded.ones().filter(|&id| {
                let path = &catalog.paths[id];
                is_module(path) && (test_side || !is_test_side(path))
            })));
            if test_side {
                let (mut exact, matched) = evidence.referenced(
                    fact.references
                        .iter()
                        .chain(&fact.named_paths)
                        .map(String::as_str),
                    true,
                );
                imports.union_with(&bits(exact.ones().filter(|&id| {
                    let path = &catalog.paths[id];
                    is_module(path) && !is_test_side(path)
                })));
                exact.union_with(
                    &catalog.subtree(
                        fact.references
                            .iter()
                            .filter(|p| p.contains('/') && !wildcard(p)),
                    ),
                );
                imports.union_with(
                    &evidence.imports(fact.launched_modules.iter().map(String::as_str)),
                );
                if basename(path) != "conftest.py" {
                    exact.union_with(&matched);
                }
                data[id] = exact;
            } else {
                data[id] = evidence.reads(path, fact);
                if uncertain
                    .get(&id)
                    .is_some_and(|reasons| reasons.contains(DYNAMIC))
                {
                    imports.union_with(&evidence.data_modules(&data[id], false, Some(fact))?);
                }
                let (exact, matched) = evidence.referenced(
                    fact.references
                        .iter()
                        .filter(|p| wildcard(p))
                        .map(String::as_str),
                    true,
                );
                tree_reads[id] = &exact | &matched;
            }
            if id < imports.len() {
                imports.set(id, false);
            }
            edges[id] = imports;
            wheels[id] = fact
                .names
                .iter()
                .chain(&fact.launched_modules)
                .filter_map(|name| {
                    let top = name.split('.').next().unwrap_or("");
                    if evidence.aliases.contains_key(top) {
                        None
                    } else {
                        evidence.pip.get(top)
                    }
                })
                .flatten()
                .cloned()
                .collect();
        }
        // A test's own data stay the tree reads of the modules it imports itself.
        let mut direct = Map::default();
        for &id in &catalog.modules {
            let mut reached = carried[id].clone();
            let mut pending = reached.clone();
            while !pending.is_clear() {
                let mut next = Bits::new();
                for file in pending.ones() {
                    next.union_with(&carried[file]);
                }
                next.difference_with(&reached);
                reached.union_with(&next);
                pending = next;
            }
            if reached.is_clear() {
                continue;
            }
            direct.insert(id, edges[id].clone());
            for file in reached.ones() {
                let (more_edges, more_data) = (edges[file].clone(), data[file].clone());
                edges[id].union_with(&more_edges);
                data[id].union_with(&more_data);
                let more_wheels = wheels[file].clone();
                wheels[id].extend(more_wheels);
            }
            if id < edges[id].len() {
                edges[id].set(id, false);
            }
        }
        let (components, reach) = reachability(&catalog, &edges);
        let tests: Vec<_> = catalog
            .modules
            .iter()
            .copied()
            .filter(|&id| is_test(&catalog.paths[id]))
            .map(|id| -> Result<_> {
                let path = &catalog.paths[id];
                let mut conftests = Vec::new();
                if let Some(&root) = catalog.ids.get("conftest.py") {
                    conftests.push(root);
                }
                for (end, _) in path.match_indices('/') {
                    if let Some(&conftest) =
                        catalog.ids.get(&format!("{}/conftest.py", &path[..end]))
                    {
                        conftests.push(conftest);
                    }
                }
                let mut deps = Bits::new();
                if let Some(fact) = &facts[id] {
                    deps = evidence.imports(fact.test_names.iter().map(String::as_str));
                    if !deps.is_clear()
                        || !fact.launched_modules.is_empty()
                        || fact.child_pytest
                        || fact.runs_command
                    {
                        let (exact, _) =
                            evidence.referenced(fact.references.iter().map(String::as_str), false);
                        deps.union_with(&evidence.data_modules(&exact, true, None)?);
                        if fact.child_pytest {
                            deps.union_with(&bits(
                                exact.ones().filter(|&id| is_test(&catalog.paths[id])),
                            ));
                        }
                    }
                    if id < deps.len() {
                        deps.set(id, false);
                    }
                }
                let mut own_data = Bits::new();
                for target in direct.get(&id).unwrap_or(&edges[id]).ones() {
                    own_data.union_with(&tree_reads[target]);
                }
                let mut modules = reach[id].clone();
                for target in deps.ones().chain(conftests.iter().copied()) {
                    modules.union_with(&reach[target]);
                }
                let mut reached = modules.clone();
                let mut pending = reached.clone();
                let mut launched = Bits::new();
                while !pending.is_clear() {
                    let mut next = Bits::new();
                    for module in pending.ones() {
                        next.union_with(&runs[module]);
                    }
                    next.difference_with(&reached);
                    launched.union_with(&next);
                    pending.clear();
                    for target in next.ones() {
                        pending.union_with(&reach[target]);
                    }
                    pending.difference_with(&reached);
                    reached.union_with(&pending);
                }
                Ok(Test {
                    id,
                    conftests,
                    deps,
                    modules,
                    own_data,
                    launched,
                })
            })
            .collect::<Result<_>>()?;
        let sys_paths = evidence.sys_paths;
        Ok(Self {
            paths: catalog.paths,
            ids: catalog.ids,
            tracked: catalog.tracked,
            modules: catalog.modules,
            scripts: catalog.scripts,
            edges,
            data,
            wheels,
            components,
            tests,
            uncertain,
            sys_paths,
            reach,
        })
    }

    pub fn labels<'a>(&'a self, ids: &'a Bits) -> impl Iterator<Item = &'a str> {
        ids.ones().map(|id| self.paths[id].as_str())
    }

    fn programs(&self, launched: &Bits) -> Bits {
        let mut output = Bits::new();
        let mut members = Bits::new();
        for id in launched.ones() {
            members.union_with(&self.reach[id]);
        }
        output.union_with(&members);
        for id in members.ones() {
            output.union_with(&self.data[id]);
        }
        output
    }

    pub fn record(&self) -> impl Serialize {
        #[derive(Serialize)]
        struct TestRecord<'a> {
            conftests: Vec<&'a str>,
            deps: Vec<&'a str>,
            own_data: Vec<&'a str>,
            programs: Vec<&'a str>,
            in_population: bool,
        }
        #[derive(Serialize)]
        struct Record<'a> {
            schema: &'static str,
            modules: Vec<&'a str>,
            scripts: Vec<&'a str>,
            sys_path_roots: &'a BTreeSet<String>,
            edges: BTreeMap<&'a str, Vec<&'a str>>,
            data: BTreeMap<&'a str, Vec<&'a str>>,
            cycles: Vec<Vec<&'a str>>,
            tests: BTreeMap<&'a str, TestRecord<'a>>,
            uncertain: BTreeMap<&'a str, &'a BTreeSet<&'static str>>,
        }
        let labels = |ids: &[usize]| ids.iter().map(|&id| self.paths[id].as_str()).collect();
        Record {
            schema: "prismaquant.bazel_graph.v1",
            modules: labels(&self.modules),
            scripts: labels(&self.scripts),
            sys_path_roots: &self.sys_paths,
            edges: self
                .modules
                .iter()
                .map(|&id| {
                    (
                        self.paths[id].as_str(),
                        self.labels(&self.edges[id]).collect(),
                    )
                })
                .collect(),
            data: self
                .modules
                .iter()
                .filter(|&&id| !self.data[id].is_clear())
                .map(|&id| {
                    (
                        self.paths[id].as_str(),
                        self.labels(&self.data[id]).collect(),
                    )
                })
                .collect(),
            cycles: self
                .components
                .iter()
                .filter(|comp| comp.len() > 1)
                .map(|comp| labels(comp))
                .collect(),
            tests: self
                .tests
                .iter()
                .map(|test| {
                    (
                        self.paths[test.id].as_str(),
                        TestRecord {
                            conftests: labels(&test.conftests),
                            deps: self.labels(&test.deps).collect(),
                            own_data: self.labels(&test.own_data).collect(),
                            programs: self
                                .programs(&test.launched)
                                .ones()
                                .map(|id| self.paths[id].as_str())
                                .collect(),
                            in_population: true,
                        },
                    )
                })
                .collect(),
            uncertain: self
                .uncertain
                .iter()
                .map(|(&id, reasons)| (self.paths[id].as_str(), reasons))
                .collect(),
        }
    }
}

fn reachability(catalog: &Catalog, edges: &[Bits]) -> (Vec<Vec<usize>>, Vec<Bits>) {
    let count = catalog.paths.len();
    let mut reach = vec![Bits::new(); count];
    for &id in &catalog.scripts {
        add(&mut reach[id], id);
    }
    let mut components = Vec::new();
    let (mut index, mut low, mut on_stack) = (vec![0; count], vec![0; count], vec![false; count]);
    let mut active = Vec::new();
    let mut work = Vec::new();
    let mut next = 1;
    for &start in &catalog.modules {
        if index[start] != 0 {
            continue;
        }
        let mut discover = |id,
                            index: &mut [usize],
                            low: &mut [usize],
                            on_stack: &mut [bool],
                            active: &mut Vec<usize>| {
            index[id] = next;
            low[id] = next;
            on_stack[id] = true;
            active.push(id);
            next += 1;
            (id, edges[id].ones())
        };
        work.push(discover(
            start,
            &mut index,
            &mut low,
            &mut on_stack,
            &mut active,
        ));
        while let Some((id, children)) = work.last_mut() {
            let id = *id;
            if let Some(child) = children.next() {
                if index[child] == 0 {
                    work.push(discover(
                        child,
                        &mut index,
                        &mut low,
                        &mut on_stack,
                        &mut active,
                    ));
                } else if on_stack[child] {
                    low[id] = low[id].min(index[child]);
                }
                continue;
            }
            work.pop();
            if let Some((parent, _)) = work.last() {
                low[*parent] = low[*parent].min(low[id]);
            }
            if low[id] != index[id] {
                continue;
            }
            let mut members = Vec::new();
            loop {
                let member = active.pop().expect("the component root is active");
                on_stack[member] = false;
                members.push(member);
                if member == id {
                    break;
                }
            }
            members.sort_unstable();
            let mut closure = bits(members.iter().copied());
            for &id in &members {
                for child in edges[id].ones() {
                    closure.union_with(&reach[child]);
                }
            }
            for &id in &members {
                reach[id] = closure.clone();
            }
            components.push(members);
        }
    }
    components.sort_unstable();
    (components, reach)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn recheck_unreadable_tracked_ancestor_fails_the_inventory() -> Result<()> {
        use std::os::unix::fs::PermissionsExt;

        let repo = tempfile::tempdir()?;
        let root = repo.path();
        let directory = root.join("prismaquant");
        fs::create_dir(&directory)?;
        fs::write(directory.join("hidden.py"), "import sys")?;
        git(root, &["init", "-q"])?;
        git(root, &["add", "."])?;
        let permissions = fs::metadata(&directory)?.permissions();
        fs::set_permissions(&directory, fs::Permissions::from_mode(0o000))?;
        let result = Graph::read(root);
        fs::set_permissions(directory, permissions)?;
        let Err(error) = result else {
            panic!("the inventory silently omitted hidden.py")
        };
        assert_eq!(
            error.downcast_ref::<rustix::io::Errno>(),
            Some(&rustix::io::Errno::ACCESS)
        );
        assert!(format!("{error:#}").contains("prismaquant/hidden.py"));
        Ok(())
    }

    #[test]
    fn review_ancestor_symlink_is_not_scanned() -> Result<()> {
        let repo = tempfile::tempdir()?;
        let outside = tempfile::tempdir()?;
        let root = repo.path();
        fs::create_dir(root.join("prismaquant"))?;
        fs::write(root.join("prismaquant/a.py"), "import sys")?;
        git(root, &["init", "-q"])?;
        git(root, &["add", "."])?;
        fs::rename(root.join("prismaquant"), root.join("saved"))?;
        fs::write(outside.path().join("a.py"), "import os")?;
        std::os::unix::fs::symlink(outside.path(), root.join("prismaquant"))?;
        assert!(Graph::read(root)?.modules.is_empty());
        Ok(())
    }

    #[test]
    fn deep_cycle_uses_a_bounded_native_stack() {
        std::thread::Builder::new()
            .stack_size(256 * 1024)
            .spawn(|| {
                let n = 4096;
                let mut edges: Vec<_> = (0..n).map(|id| bits([(id + 1) % n])).collect();
                add(&mut edges[n - 1], n);
                edges.push(Bits::new());
                let catalog = Catalog {
                    paths: vec![String::new(); n + 1],
                    ids: Map::default(),
                    tracked: Bits::new(),
                    modules: (0..=n).collect(),
                    scripts: Vec::new(),
                    directories: Map::default(),
                };
                let (components, reach) = reachability(&catalog, &edges);
                assert_eq!(components, [(0..n).collect::<Vec<_>>(), vec![n]]);
                assert_eq!(reach[0].ones().count(), n + 1);
                assert_eq!(reach[n].ones().collect::<Vec<_>>(), [n]);
            })
            .unwrap()
            .join()
            .unwrap();
    }
}
