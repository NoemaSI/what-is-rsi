use rig::agent::AgentBuilder;
use rig::client::{AgentModelExt, Client};
use rig::providers::openai::{GenericCompletionModel, OpenAIResponsesExt};
use rig::{agent::Agent, client::CompletionClient, providers::openai};
use serde_json::json;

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

pub fn init_cenote_agent_broken(
    system_prompt: String,
    context_documents: Vec<String>,
    base_url: &str,
    api_key: &str,
    model: &str,
) -> Result<Agent<openai::responses_api::GenericResponsesCompletionModel>, anyhow::Error> {
    let cenote = openai::Client::builder()
        .base_url(base_url)
        .api_key(api_key)
        .build()?;

    let completion_model = cenote.completion_model(model);

    let mut builder = AgentBuilder::new(completion_model)
        .preamble(&system_prompt)
        .temperature(0.8);

    for doc in context_documents {
        builder = builder.context(&doc);
    }

    Ok(builder.build())
}
