//! This lib provides a bootstrap agent. The goal of Noema agents is to modify it's code, agent-boot
//! provides the minimal starting point.

use std::path::PathBuf;

use anyhow::anyhow;
use futures::StreamExt;
use rig::agent::MultiTurnStreamItem;
use rig::prelude::{Prompt, StreamingPrompt};
use rig::providers::openai::GenericCompletionModel;
use rig::streaming::StreamedAssistantContent;
use rig::Agent;

use crate::bootstrap::AgentBootstrap;
use crate::env::env_required;
use crate::factory::init_agent;

pub mod env;
pub mod factory;
pub mod prompts;
pub mod bootstrap;
pub mod rig_bridge;


/// sanity check if the agent can work.
pub async fn reply(agent_bootstrap: &AgentBootstrap, prompt: String) -> Result<String, anyhow::Error> {
    let hello = match agent_bootstrap.work_dir.to_str() {
        Some(workdir) => format!("Working in {}", workdir ),
        None =>  "Unable to read workdir".to_string()
    };

    println!("{}", hello);

    let agent = agent_bootstrap.agent.clone();
    let result =  match agent.prompt(&prompt).await {
        Ok(response) => response,
        Err(e) => e.to_string()
    };

    Ok(result)
}

/// Run the agent with verbose streaming output.
pub async fn reply_stream(agent_bootstrap: &AgentBootstrap, prompt: String) -> anyhow::Result<()> {
    let hello = match agent_bootstrap.work_dir.to_str() {
        Some(workdir) => format!("Working in {}", workdir),
        None => "Unable to read workdir".to_string(),
    };
    println!("{}", hello);

    let agent = agent_bootstrap.agent.clone();
    let mut stream = agent.stream_prompt(&prompt).await;

    while let Some(item) = stream.next().await {
        match item? {
            MultiTurnStreamItem::StreamAssistantItem(content) => match content {
                StreamedAssistantContent::Text(delta) => {
                    print!("{}", delta.text);
                }
                StreamedAssistantContent::ToolCallDelta { content, .. } => {
                    eprintln!("[tool-call delta] {content:?}");
                }
                _ => {}
            },
            MultiTurnStreamItem::ToolExecutionCommitted { internal_call_id, .. } => {
                eprintln!("[tool executed] {internal_call_id}");
            }
            MultiTurnStreamItem::StreamUserItem(_) => {
                eprintln!("[tool result]");
            }
            MultiTurnStreamItem::CompletionCall(_) => {
                eprintln!("[completion call]");
            }
            MultiTurnStreamItem::ModelTurnRetried { turn } => {
                eprintln!("[model turn retried] {turn}");
            }
            MultiTurnStreamItem::FinalResponse(_) => {
                eprintln!("\n[turn completed]");
            }
            _ => {
                panic!("")
            }
        }
    }
    Ok(())
}
