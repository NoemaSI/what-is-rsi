mod candidate;
mod compiler;
mod evaluator;
mod factory;
mod prompts;
mod supervisor;
mod validator;

use std::path::PathBuf;

use factory::init_agent;

fn env_or(key: &str, default: u32) -> u32 {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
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

    let cfg = supervisor::SupervisorConfig {
        gen_root: PathBuf::from("workspace/gen"),
        baseline_dir: PathBuf::from("workspace/baseline"),
        input_file: PathBuf::from("workspace/input/primes.txt"),
        expected: PathBuf::from("workspace/expected/expected.txt"),
        max_generations: env_or("RWSI_GENS", 10),
        max_fix_attempts: env_or("RWSI_FIXES", 3),
        token_budget: env_or("RWSI_TOKENS", 100_000),
    };

    println!(
        "supervisor: gens={} fixes={} token_budget={}",
        cfg.max_generations, cfg.max_fix_attempts, cfg.token_budget
    );

    supervisor::run(agent, cfg).await
}
