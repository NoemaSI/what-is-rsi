use std::path::PathBuf;

use reloaded_code_core::{AllowedPathResolver, PathResolver, TaskInput, TodoState};
use rig::agent::AgentBuilder;
use rig::client::{AgentModelExt, Client};
use rig::providers::openai::{GenericCompletionModel, OpenAIResponsesExt};
use rig::{agent::Agent, client::CompletionClient, providers::openai};
use reloaded_code_serdesai::{BashTool, EditTool, GlobTool, GrepTool, ReadTool, SystemPromptBuilder, TodoReadTool, TodoWriteTool, WriteTool};
use rig::completion::Prompt;
use serde_json::json;

use crate::rig_bridge::rig_tool;

/// Build a coder agent
 pub fn init_coder(
    base_url: &str,
    api_key: &str,
    model: &str,
    working_dir: impl Into<PathBuf>,
 ) -> Result<Agent<GenericCompletionModel>, anyhow::Error> {

    let working_dir: PathBuf = working_dir.into();
    let working_dir_resolved = working_dir.display().to_string();
     let mut pb = SystemPromptBuilder::new()
         .working_directory(&working_dir_resolved);

    let sandbox = AllowedPathResolver::new([&working_dir_resolved])?;
    let todos = TodoState::new();

    //     // Fine-grained sandbox with glob policy (workspace-relative patterns).
    // let root = resolve_workspace_root()?;
    // let glob = AllowedGlobResolver::new(&root)?
    //     .with_policy(
    //         GlobPolicy::builder()
    //             .add("src/**", RuleAction::Allow)?    // Matches src/lib.rs
    //             .add("*.rs", RuleAction::Allow)?      // Also matches src/lib.rs
    //             .add("target/**", RuleAction::Deny)?  // Blocks target/ even if *.rs matches
    //             .build()?
    //     );
    // let _lib = g


    // construct tools
    let bash_tool = pb.track(BashTool::host().with_default_workdir(working_dir_resolved.clone()));
    let readfile_tool = pb.track(ReadTool::new(sandbox.clone()));
    let write_tool = pb.track(WriteTool::new(sandbox.clone()));
    let edit_tool = pb.track(EditTool::new(sandbox.clone()));
    let grep_tool = pb.track(GrepTool::new(sandbox.clone()));
    let glob_tool = pb.track(GlobTool::new(sandbox.clone()));
    let todo_read_tool = pb.track(TodoReadTool::new(todos.clone()));
    let todo_write_tool = pb.track(TodoWriteTool::new(todos.clone()));

    let system_prompt = pb.build();
    let agent_builder = init_cenote_agent_nothink_builder(
        system_prompt.clone(),
        base_url,
        api_key,
        model
    )
    .expect("unable to build coder agent");

    let agent = agent_builder
        .dynamic_tool(rig_tool::<_, ()>(bash_tool))
        .dynamic_tool(rig_tool::<_, ()>(readfile_tool))
        .dynamic_tool(rig_tool::<_, ()>(write_tool))
        .dynamic_tool(rig_tool::<_, ()>(edit_tool))
        .dynamic_tool(rig_tool::<_, ()>(grep_tool))
        .dynamic_tool(rig_tool::<_, ()>(glob_tool))
        .dynamic_tool(rig_tool::<_, ()>(todo_read_tool))
        .dynamic_tool(rig_tool::<_, ()>(todo_write_tool))
        .default_max_turns(40)
        .build();

     Ok(agent)

 }

/// Build the agent used by the supervisor: no-thinking completion agent with a
/// system prompt, configured entirely from caller-supplied connection settings.
pub fn init_agent(
    base_url: &str,
    api_key: &str,
    model: &str,
    system_prompt: String,
) -> Result<Agent<GenericCompletionModel>, anyhow::Error> {
    init_cenote_agent_nothink(system_prompt, base_url, api_key, model)
}

pub fn init_cenote_client(
    base_url: &str,
    api_key: &str,
) -> Result<Client<OpenAIResponsesExt>, anyhow::Error> {
    let cenote = openai::Client::builder()
        .base_url(base_url)
        .api_key(api_key)
        .build()?;
    Ok(cenote)
}

pub fn init_cenote_completion_model(
    base_url: &str,
    api_key: &str,
    model: &str,
) -> Result<GenericCompletionModel, anyhow::Error> {
    let cenote = init_cenote_client(base_url, api_key).expect("unable to build client");
    Ok(cenote.completions_api().completion_model(model))
}

pub fn init_cenote_agent(
    system_prompt: String,
    base_url: &str,
    api_key: &str,
    model: &str,
) -> Result<Agent<GenericCompletionModel>, anyhow::Error> {
    let cenote = openai::Client::builder()
        .base_url(base_url)
        .api_key(api_key)
        .build()?;

    let agent = cenote
        .completion_model(model)
        .completions_api()
        .into_agent_builder()
        .preamble(&system_prompt)
        .build();
    Ok(agent)
}

pub fn init_cenote_agent_nothink_builder(
    system_prompt: String,
    base_url: &str,
    api_key: &str,
    model: &str,
) -> Result<AgentBuilder<GenericCompletionModel>, anyhow::Error> {
    let cenote = openai::Client::builder()
        .base_url(base_url)
        .api_key(api_key)
        .build()?;

    let no_thinking = json!({
        "chat_template_kwargs": { "enable_thinking": false }
    });

    let agent = cenote
        .completion_model(model)
        .completions_api()
        .into_agent_builder()
        .preamble(&system_prompt)
        .additional_params(no_thinking);
    Ok(agent)
}

pub fn init_cenote_agent_nothink(
    system_prompt: String,
    base_url: &str,
    api_key: &str,
    model: &str,
) -> Result<Agent<GenericCompletionModel>, anyhow::Error> {
    let agent = init_cenote_agent_nothink_builder(system_prompt, base_url, api_key, model)?.build();
    Ok(agent)
}
