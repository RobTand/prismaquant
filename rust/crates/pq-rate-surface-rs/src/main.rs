//! JSON in on stdin, JSON out on stdout. Exit codes: 0 result; 2 refusal of input outside the engine's
//! domain (the caller then runs its Python reference, which owns every exception); 1 internal error;
//! 3 stdout write failed; 101 panic. Only 2 is ever a deliberate refusal.
use pq_rate_surface_rs::Fail;
use std::io::{Read, Write};
use std::process::ExitCode;

fn main() -> ExitCode {
    let outcome = std::panic::catch_unwind(|| {
        let mut text = String::new();
        std::io::stdin()
            .read_to_string(&mut text)
            .map_err(|e| Fail::Internal(e.to_string()))?;
        pq_rate_surface_rs::run(&text)
    });
    match outcome {
        Ok(Ok(out)) => {
            let mut stdout = std::io::stdout().lock();
            // Flush here: the exit-time flush ignores its error, and a reply that never arrived is not a success.
            match stdout
                .write_all(out.as_bytes())
                .and_then(|()| stdout.flush())
            {
                Ok(()) => ExitCode::SUCCESS,
                Err(_) => ExitCode::from(3),
            }
        }
        Ok(Err(Fail::Refused(reason))) => {
            eprintln!("refused: {reason}");
            ExitCode::from(2)
        }
        Ok(Err(Fail::Internal(reason))) => {
            eprintln!("internal error: {reason}");
            ExitCode::from(1)
        }
        Err(_) => ExitCode::from(101),
    }
}
