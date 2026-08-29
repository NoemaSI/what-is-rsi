use agent_boot::bootstrap::AgentBootstrap;
use std::env;

#[tokio::main]
async fn main() {
    let boot = AgentBootstrap::builder("/tmp/boot")
        .from_env()
        .build()
        .expect("failed to build agent");

    let prompt = env::args()
        .skip(1)
        .collect::<Vec<_>>()
        .join(" ");

    if prompt.is_empty() {
        eprintln!("usage: {} 'your prompt here'", file!());
        return;
    }

    if let Err(e) = agent_boot::reply_stream(&boot, prompt).await {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
