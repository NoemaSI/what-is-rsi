mod candidate;
mod compiler;
mod evaluator;
mod factory;
mod prompts;
mod supervisor;
mod validator;

use std::path::PathBuf;

use factory::init_cenote_agent_nothink;

fn env_or(key: &str, default: u32) -> u32 {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let agent = init_cenote_agent_nothink(prompts::system())?;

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
