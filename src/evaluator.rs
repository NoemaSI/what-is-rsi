use crate::candidate::{Candidate, Evaluation};
use crate::compiler;
use std::path::Path;
use std::time::{Duration, Instant};
use tokio::process::Command;

const BINARY_TIMEOUT: Duration = Duration::from_secs(15);

pub async fn run_benchmark(
    candidate: &Candidate,
    input: &Path,
    expected: &Path,
) -> anyhow::Result<Evaluation> {
    let bin = compiler::cargo_build_release(&candidate.dir).await?;
    let expected_text =
        std::fs::read_to_string(expected).map_err(|e| anyhow::anyhow!("reading expected: {e}"))?;

    let start = Instant::now();
    let run = tokio::time::timeout(BINARY_TIMEOUT, {
        Command::new(&bin).arg(input).output()
    })
    .await;
    let latency_ms = start.elapsed().as_secs_f64() * 1000.0;

    match run {
        Err(_) => Ok(Evaluation {
            compiles: true,
            tests_passed: true,
            correct: false,
            task_score: 0.0,
            latency_ms: BINARY_TIMEOUT.as_secs_f64() * 1000.0,
            note: format!("binary timed out (>{:?})", BINARY_TIMEOUT),
        }),
        Ok(Err(e)) => Ok(Evaluation {
            compiles: true,
            tests_passed: true,
            correct: false,
            task_score: 0.0,
            latency_ms,
            note: format!("binary failed to run: {e}"),
        }),
        Ok(Ok(out)) => {
            let actual = String::from_utf8_lossy(&out.stdout).into_owned();
            let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
            let ok = out.status.success() && normalize(&actual) == normalize(&expected_text);
            let note = if !out.status.success() {
                format!(
                    "exit {:?}: {}",
                    out.status.code().unwrap_or(-1),
                    truncate(&stderr, 400)
                )
            } else if ok {
                "correct".to_string()
            } else {
                "wrong output".to_string()
            };
            Ok(Evaluation {
                compiles: true,
                tests_passed: true,
                correct: ok,
                task_score: if ok { 1.0 } else { 0.0 },
                latency_ms,
                note,
            })
        }
    }
}

fn normalize(s: &str) -> String {
    s.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

fn truncate(s: &str, max: usize) -> String {
    if s.len() <= max {
        return s.to_string();
    }
    let mut end = max;
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    format!("…{}", &s[..end])
}
