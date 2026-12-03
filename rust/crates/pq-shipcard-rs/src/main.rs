//! `pq-shipcard-rs`: one JSON request on stdin, one JSON reply on stdout.
//!
//! The reply is `{"status":"ok","result":...}` or
//! `{"status":"declined","reason":...}`. A decline means the Python reference
//! in `prismaquant/shipcard.py` must answer, including with its own refusal;
//! this engine never writes a refusal. A malformed request exits 2.

mod fsx;
mod identity;
mod json;
mod verify;

use json::J;
use std::io::{Read, Write};

fn field<'a>(request: &'a J, key: &str) -> Result<&'a J, String> {
    request
        .get(key)
        .ok_or_else(|| format!("request lacks {key}"))
}

fn text<'a>(request: &'a J, key: &str) -> Result<&'a str, String> {
    field(request, key)?
        .as_str()
        .ok_or_else(|| format!("{key} must be a string"))
}

fn bools(value: &J) -> Option<identity::Scope> {
    match value {
        J::Arr(v) => match v.as_slice() {
            [J::Bool(native), J::Bool(readme), J::Bool(figures)] => Some(identity::Scope {
                native: *native,
                readme: *readme,
                figures: *figures,
            }),
            _ => None,
        },
        _ => None,
    }
}

fn run(request: &J) -> Result<Result<J, fsx::Decline>, String> {
    let threads = field(request, "threads")?
        .as_u128()
        .filter(|n| (1..=256).contains(n))
        .ok_or("threads must be 1..256")? as usize;
    let root = text(request, "root")?;
    // The caller's sys.get_int_max_str_digits(); 0 means unlimited.
    let int_digits = field(request, "int_max_str_digits")?
        .as_u128()
        .and_then(|n| usize::try_from(n).ok())
        .ok_or("int_max_str_digits must be a non-negative integer that fits usize")?;
    Ok(match text(request, "op")? {
        "identity" => {
            let J::Arr(raw) = field(request, "scopes")? else {
                return Err("scopes must be a list".into());
            };
            let scopes: Option<Vec<_>> = raw.iter().map(bools).collect();
            let scopes = scopes.ok_or("each scope is [native, readme, figures]")?;
            identity::model_shas(root, &scopes, threads, int_digits)
                .map(|shas| J::Arr(shas.into_iter().map(J::Str).collect()))
        }
        "weight_manifest" => identity::weight_manifest(root, threads),
        "verify_safetensors" => {
            let J::Arr(raw) = field(request, "names")? else {
                return Err("names must be a list".into());
            };
            let names: Option<Vec<String>> =
                raw.iter().map(|n| n.as_str().map(str::to_owned)).collect();
            let names = names.ok_or("names must be strings")?;
            verify::read_containers(root, &names, threads, int_digits)
        }
        other => return Err(format!("unknown op {other:?}")),
    })
}

fn main() {
    let started = std::time::Instant::now();
    if std::env::args_os().len() != 1 {
        eprintln!("pq-shipcard-rs: takes no arguments; the request is JSON on stdin");
        std::process::exit(2);
    }
    let mut input = Vec::new();
    let reply = std::io::stdin()
        .read_to_end(&mut input)
        .map_err(|e| e.to_string())
        .and_then(|_| json::parse(&input, true, 0))
        .and_then(|request| run(&request));
    let reply = match reply {
        Ok(Ok(result)) => json::obj(vec![("status", J::Str("ok".into())), ("result", result)]),
        Ok(Err(fsx::Decline(reason))) => json::obj(vec![
            ("status", J::Str("declined".into())),
            ("reason", J::Str(reason)),
        ]),
        Err(message) => {
            eprintln!("pq-shipcard-rs: {message}");
            std::process::exit(2);
        }
    };
    fsx::note("engine_wall_s", started.elapsed().as_secs_f64());
    if fsx::profiling()
        && let Ok(rows) = fsx::PROFILE.lock()
    {
        let rows = rows
            .iter()
            .map(|(label, s)| J::Arr(vec![J::Str((*label).into()), J::Float(*s)]));
        let mut line = String::new();
        json::write(&J::Arr(rows.collect()), false, &mut line);
        eprintln!("pq-shipcard-rs profile {line}");
    }
    let mut out = String::new();
    json::write(&reply, false, &mut out);
    let mut stdout = std::io::stdout().lock();
    if let Err(error) = stdout
        .write_all(out.as_bytes())
        .and_then(|()| stdout.flush())
    {
        eprintln!("pq-shipcard-rs: cannot write the reply: {error}");
        std::process::exit(1);
    }
}
