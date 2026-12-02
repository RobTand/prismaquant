//! JSON in on stdin, JSON out on stdout. Exit 2 with a reason on stderr is a refusal:
//! the caller then runs its Python reference, which owns every exception.
use std::io::{Read, Write};
use std::process::ExitCode;

fn main() -> ExitCode {
    let outcome = std::panic::catch_unwind(|| {
        let mut text = String::new();
        std::io::stdin().read_to_string(&mut text).map_err(|e| e.to_string())?;
        pq_rate_surface_rs::run(&text)
    });
    match outcome {
        Ok(Ok(out)) if std::io::stdout().write_all(out.as_bytes()).is_ok() => ExitCode::SUCCESS,
        Ok(Ok(_)) => ExitCode::from(3),
        Ok(Err(reason)) => {
            eprintln!("refused: {reason}");
            ExitCode::from(2)
        }
        Err(_) => {
            eprintln!("refused: internal panic");
            ExitCode::from(2)
        }
    }
}
