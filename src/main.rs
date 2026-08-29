mod candidate;
mod compiler;
mod evaluator;
mod factory;
mod prompts;
mod supervisor;
mod validator;

use std::path::PathBuf;
use std::time::Duration;

use factory::init_agent;

fn env_or(key: &str, default: u32) -> u32 {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn env_or_f64(key: &str, default: f64) -> f64 {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn env_path(key: &str, default: PathBuf) -> PathBuf {
    let p = match std::env::var(key) {
        Ok(v) => PathBuf::from(v),
        Err(_) => default,
    };
    p.canonicalize().unwrap_or(p)
}

fn env_required(key: &str) -> anyhow::Result<String> {
    std::env::var(key).map_err(|_| anyhow::anyhow!("required environment variable {key} is not set"))
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let base_url = env_required("RWSI_BASE_URL")?;
    let api_key = env_required("RWSI_API_KEY")?;
    let model = env_required("RWSI_MODEL")?;

    let agent = init_agent(&base_url, &api_key, &model, prompts::system())?;

    // The rsi repo root (contains crates/rl-eval and models/). Default assumes the
    // harness runs from crates/what-is-rsi.
    let repo_root = env_path("RWSI_REPO_ROOT", PathBuf::from("../.."));
    let workspace = env_path("RWSI_WORKSPACE", PathBuf::from("workspace"));

    let workers = env_or("RWSI_WORKERS", 4);

    let cfg = supervisor::SupervisorConfig {
        boot: supervisor::BootConfig {
            base_url: base_url.clone(),
            api_key: api_key.clone(),
            model: model.clone(),
        },
        gen_root: workspace.join("gen"),
        baseline_dir: env_path("RWSI_BASELINE", PathBuf::from("baseline")),
        pinned_deps: vec![
            ("sim-server".to_string(), repo_root.join("crates/sim-server")),
            ("mujoco-client".to_string(), repo_root.join("crates/mujoco-client")),
        ],
        eval: evaluator::EvalConfig {
            repo_root: repo_root.clone(),
            scene: env_path("RWSI_SCENE", repo_root.join("models/demo_3ac.xml")),
            base_port: env_or("RWSI_BASE_PORT", 9700) as u16,
            workers,
            updates: env_or("RWSI_UPDATES", 200),
            batch: env_or("RWSI_BATCH", 1024),
            train_timeout: Duration::from_secs(env_or("RWSI_TRAIN_TIMEOUT", 900) as u64),
            eval_episodes: env_or("RWSI_EVAL_EPISODES", 32),
            eval_seed: env_or("RWSI_EVAL_SEED", 1234) as u64,
            eval_noise: env_or_f64("RWSI_EVAL_NOISE", 0.1),
            eval_timeout: Duration::from_secs(env_or("RWSI_EVAL_TIMEOUT", 300) as u64),
        },
        max_generations: env_or("RWSI_GENS", 10),
        max_fix_attempts: env_or("RWSI_FIXES", 3),
        token_budget: env_or("RWSI_TOKENS", 100_000),
    };

    println!(
        "supervisor: gens={} fixes={} token_budget={} workers={} updates={} batch={} scene={}",
        cfg.max_generations,
        cfg.max_fix_attempts,
        cfg.token_budget,
        cfg.eval.workers,
        cfg.eval.updates,
        cfg.eval.batch,
        cfg.eval.scene.display()
    );

    supervisor::run(agent, cfg).await
}
