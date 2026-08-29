use crate::candidate::{Candidate, Evaluation};
use std::path::PathBuf;
use std::time::{Duration, Instant};
use tokio::process::Command;

pub struct EvalConfig {
    /// Repo root (workspace containing the rl-eval crate).
    pub repo_root: PathBuf,
    /// Absolute path to the fixed scene XML.
    pub scene: PathBuf,
    pub base_port: u16,
    pub workers: u32,
    pub updates: u32,
    pub batch: u32,
    pub train_timeout: Duration,
    pub eval_episodes: u32,
    pub eval_seed: u64,
    pub eval_noise: f64,
    pub eval_timeout: Duration,
}

impl EvalConfig {
    /// Train ports for gen `g`: base + g*(workers+16) .. +workers. Eval port: +workers+8.
    fn ports(&self, gen_id: u32) -> (u16, u16) {
        let stride = (self.workers as u16) + 16;
        let base = self.base_port + (gen_id as u16) * stride;
        (base, base + self.workers as u16 + 8)
    }
}

/// Train the candidate (cargo run --release in its dir), then score the resulting
/// checkpoint with the fixed rl-eval crate. Never trusts candidate output for scoring.
pub async fn run_candidate(
    candidate: &Candidate,
    gen_id: u32,
    cfg: &EvalConfig,
) -> anyhow::Result<Evaluation> {
    let (train_port, eval_port) = cfg.ports(gen_id);
    let ckpt = candidate.dir.join("policy.ckpt");
    let _ = std::fs::remove_file(&ckpt);

    // ── Stage 1: training run ────────────────────────────────────────────────
    let train_start = Instant::now();
    let mut cmd = Command::new("cargo");
    cmd.current_dir(&candidate.dir)
        .args(["run", "--release", "--quiet"])
        .env("WORKERS", cfg.workers.to_string())
        .env("UPDATES", cfg.updates.to_string())
        .env("BATCH", cfg.batch.to_string())
        .env("BASE_PORT", train_port.to_string())
        .env("SCENE", &cfg.scene)
        .env("SEED", (1000 + gen_id as u64).to_string())
        .env("CKPT_OUT", &ckpt)
        .env("CARGO_TERM_COLOR", "never")
        .kill_on_drop(true);
    if let Ok(d) = std::env::var("MUJOCO_DYNAMIC_LINK_DIR") {
        cmd.env("MUJOCO_DYNAMIC_LINK_DIR", d);
    }

    let train_out = match tokio::time::timeout(cfg.train_timeout, cmd.output()).await {
        Err(_) => {
            return Ok(Evaluation {
                compiles: true,
                trained: false,
                train_secs: cfg.train_timeout.as_secs_f64(),
                ..Evaluation::stuck_at_train()
            }
            .with_note(format!(
                "training timed out after {:?} and was killed",
                cfg.train_timeout
            )));
        }
        Ok(r) => r?,
    };
    let train_secs = train_start.elapsed().as_secs_f64();

    let mut train_log = String::from_utf8_lossy(&train_out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&train_out.stderr).into_owned();
    train_log.push('\n');
    train_log.push_str(&stderr);
    let _ = std::fs::write(candidate.dir.join("train.log"), &train_log);

    if !train_out.status.success() {
        let looks_like_build = train_log.contains("could not compile")
            || train_log.contains("error[E")
            || train_log.contains("error: could not find");
        return Ok(Evaluation {
            compiles: !looks_like_build,
            trained: false,
            train_secs,
            ..Evaluation::stuck_at_train()
        }
        .with_note(format!(
            "training run failed (exit {:?}): {}",
            train_out.status.code().unwrap_or(-1),
            tail_chars(&train_log, 1200)
        )));
    }
    if !ckpt.exists() {
        return Ok(Evaluation {
            compiles: true,
            trained: false,
            train_secs,
            ..Evaluation::stuck_at_train()
        }
        .with_note(format!(
            "training exited 0 but wrote no checkpoint at {}; output: {}",
            ckpt.display(),
            tail_chars(&train_log, 1200)
        )));
    }

    // ── Stage 2: fixed external evaluation ───────────────────────────────────
    let eval_start = Instant::now();
    let mut cmd = Command::new("cargo");
    cmd.current_dir(&cfg.repo_root)
        .args(["run", "--release", "--quiet", "-p", "rl-eval"])
        .env("CKPT", &ckpt)
        .env("SCENE", &cfg.scene)
        .env("PORT", eval_port.to_string())
        .env("EPISODES", cfg.eval_episodes.to_string())
        .env("EVAL_SEED", cfg.eval_seed.to_string())
        .env("NOISE", cfg.eval_noise.to_string())
        .env("CARGO_TERM_COLOR", "never")
        .kill_on_drop(true);
    if let Ok(d) = std::env::var("MUJOCO_DYNAMIC_LINK_DIR") {
        cmd.env("MUJOCO_DYNAMIC_LINK_DIR", d);
    }

    let eval_out = match tokio::time::timeout(cfg.eval_timeout, cmd.output()).await {
        Err(_) => {
            return Ok(Evaluation {
                compiles: true,
                trained: false,
                train_secs,
                ..Evaluation::stuck_at_train()
            }
            .with_note("evaluation timed out".to_string()));
        }
        Ok(r) => r?,
    };
    let eval_secs = eval_start.elapsed().as_secs_f64();

    let eval_log = String::from_utf8_lossy(&eval_out.stdout).into_owned();
    let eval_stderr = String::from_utf8_lossy(&eval_out.stderr).into_owned();
    let _ = std::fs::write(
        candidate.dir.join("eval.log"),
        format!("{eval_log}\n--- stderr ---\n{eval_stderr}"),
    );

    let Some(json_line) = eval_log.lines().find(|l| l.contains("\"landed_rate\"")) else {
        return Ok(Evaluation {
            compiles: true,
            trained: false,
            train_secs,
            eval_secs,
            ..Evaluation::stuck_at_train()
        }
        .with_note(format!(
            "evaluator produced no result line: {}",
            tail_chars(&format!("{eval_log}{eval_stderr}"), 800)
        )));
    };

    match serde_json::from_str::<serde_json::Value>(json_line.trim()) {
        Ok(v) => {
            let episodes = v["episodes"].as_u64().unwrap_or(0);
            let landed = v["landed"].as_u64().unwrap_or(0);
            let landed_rate = v["landed_rate"].as_f64().unwrap_or(0.0);
            let mean_len = v["mean_len"].as_f64().unwrap_or(0.0);
            Ok(Evaluation {
                compiles: true,
                trained: true,
                landed_rate,
                mean_len,
                train_secs,
                eval_secs,
                note: format!("landed {landed}/{episodes} eval episodes"),
            })
        }
        Err(e) => Ok(Evaluation {
            compiles: true,
            trained: false,
            train_secs,
            eval_secs,
            ..Evaluation::stuck_at_train()
        }
        .with_note(format!("unparseable eval line ({e}): {json_line}"))),
    }
}

impl Evaluation {
    fn with_note(mut self, note: String) -> Self {
        self.note = note;
        self
    }
}

fn tail_chars(s: &str, max: usize) -> String {
    if s.len() <= max {
        return s.to_string();
    }
    let mut start = s.len() - max;
    while !s.is_char_boundary(start) {
        start += 1;
    }
    format!("…{}", &s[start..])
}
