#![forbid(unsafe_code)]

mod checkout;
mod graph;
mod paths;
mod profile;
mod render;
mod scan;

use rustc_hash::{FxHashMap, FxHashSet};

type Map<K, V> = FxHashMap<K, V>;
type Set<T> = FxHashSet<T>;

fn basename(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or("")
}

fn dirname(path: &str) -> &str {
    path.rsplit_once('/').map_or("", |(head, _)| {
        if head.bytes().all(|c| c == b'/') {
            &path[..head.len() + 1]
        } else {
            head.trim_end_matches('/')
        }
    })
}

fn join(base: &str, tail: &str) -> String {
    if base.is_empty() || tail.starts_with('/') {
        tail.into()
    } else if base.ends_with('/') {
        format!("{base}{tail}")
    } else {
        format!("{base}/{tail}")
    }
}

fn is_test_side(path: &str) -> bool {
    path.starts_with("tests/") || basename(path) == "conftest.py"
}

use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::{Context, Result, bail};
use graph::Graph;

#[derive(Default)]
struct Options {
    root: PathBuf,
    graph: Option<PathBuf>,
    check: bool,
    uncertain: bool,
}

impl Options {
    fn parse() -> Result<Option<Self>> {
        let mut result = Self {
            root: std::env::current_dir()?,
            ..Self::default()
        };
        let mut args = std::env::args_os().skip(1);
        while let Some(arg) = args.next() {
            match arg.to_str() {
                Some("-h" | "--help") => return Ok(None),
                Some("--check") => result.check = true,
                Some("--uncertain") => result.uncertain = true,
                Some("--root") => {
                    result.root = args.next().context("--root requires a path")?.into()
                }
                Some("--graph-json") => {
                    result.graph = Some(args.next().context("--graph-json requires a path")?.into())
                }
                Some(flag) if flag.starts_with("--root=") => {
                    result.root = PathBuf::from(&flag["--root=".len()..])
                }
                Some(flag) if flag.starts_with("--graph-json=") => {
                    result.graph = Some(PathBuf::from(&flag["--graph-json=".len()..]))
                }
                _ => bail!("unrecognized argument {}", arg.to_string_lossy()),
            }
        }
        Ok(Some(result))
    }
}

fn run(opts: Options) -> Result<()> {
    let graph = Graph::read(&opts.root)?;
    if opts.uncertain || opts.graph.is_some() {
        if opts.uncertain {
            for (&id, reasons) in &graph.uncertain {
                println!(
                    "{}\t{}",
                    graph.paths[id],
                    reasons.iter().copied().collect::<Vec<_>>().join("; ")
                );
            }
        }
        if let Some(path) = opts.graph {
            render::Durations::read(&opts.root, &graph)?;
            checkout::write_path(&path, render::json(&graph.record())?.as_bytes())?;
        }
    } else {
        let outputs = render::outputs(&opts.root, &graph)
            .map_err(|error| anyhow::anyhow!("Cannot generate BUILD files: {error:#}"))?;
        render::write_generated(&opts.root, &outputs, opts.check)?;
    }
    Ok(())
}

fn main() -> ExitCode {
    let options = match Options::parse() {
        Ok(Some(options)) => options,
        Ok(None) => {
            println!("Usage: pq-graph-rs [--root DIR] [--check] [--graph-json PATH] [--uncertain]");
            return ExitCode::SUCCESS;
        }
        Err(error) => {
            eprintln!("{error:#}");
            return ExitCode::from(2);
        }
    };
    match run(options) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error:#}");
            ExitCode::FAILURE
        }
    }
}
