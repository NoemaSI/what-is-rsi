use rig::agent::AgentBuilder;
use rig::client::{AgentModelExt, Client};
use rig::providers::openai::{GenericCompletionModel, OpenAIResponsesExt};
use rig::{agent::Agent, client::CompletionClient, providers::openai};
use serde_json::json;

const DEFAULT_MODEL: &str = "Qwen3-27B-FP8";

pub fn init_cenote_client() -> Result<Client<OpenAIResponsesExt>, anyhow::Error> {
    let cenote = openai::Client::builder()
        .base_url("http://lang.cenote.myzel.io/v1")
        .api_key("NOPE")
        .build()?;
    Ok(cenote)
}

pub fn init_cenote_completion_model() -> Result<GenericCompletionModel, anyhow::Error> {
    let cenote = init_cenote_client().expect("unable to build client");
    Ok(cenote.completions_api().completion_model(DEFAULT_MODEL))
}

pub fn init_cenote_agent(
    system_prompt: String,
) -> Result<Agent<GenericCompletionModel>, anyhow::Error> {
    let cenote = openai::Client::builder()
        .base_url("http://lang.cenote.myzel.io/v1")
        .api_key("NOPE")
        .build()?;

    let agent = cenote
        .completion_model("Qwen3-27B-FP8")
        .completions_api()
        .into_agent_builder()
        .preamble(&system_prompt)
        .build();
    Ok(agent)
}

pub fn init_cenote_agent_nothink_builder(
    system_prompt: String,
) -> Result<AgentBuilder<GenericCompletionModel>, anyhow::Error> {
    let cenote = openai::Client::builder()
        .base_url("http://lang.cenote.myzel.io/v1")
        .api_key("NOPE")
        .build()?;

    let no_thinking = json!({
        "chat_template_kwargs": { "enable_thinking": false }
    });

    let agent = cenote
        .completion_model("Qwen3-27B-FP8")
        .completions_api()
        .into_agent_builder()
        .preamble(&system_prompt)
        .additional_params(no_thinking);
    Ok(agent)
}

pub fn init_cenote_agent_nothink(
    system_prompt: String,
) -> Result<Agent<GenericCompletionModel>, anyhow::Error> {
    let agent = init_cenote_agent_nothink_builder(system_prompt)?.build();
    Ok(agent)
}

pub fn init_cenote_agent_broken(
    system_prompt: String,
    context_documents: Vec<String>,
) -> Result<Agent<openai::responses_api::GenericResponsesCompletionModel>, anyhow::Error> {
    let cenote = openai::Client::builder()
        .base_url("http://lang.cenote.myzel.io/v1")
        .api_key("NOPE")
        .build()?;

    let model = cenote.completion_model("Qwen3-27B-FP8");

    let mut builder = AgentBuilder::new(model)
        .preamble(&system_prompt)
        .temperature(0.8);

    for doc in context_documents {
        builder = builder.context(&doc);
    }

    Ok(builder.build())
}
