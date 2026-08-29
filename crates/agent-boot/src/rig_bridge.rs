
use std::sync::Arc;

use rig_agent::tool::{DynamicTool, ToolExecutionError, ToolOutput};
use serde_json::Value;
use serdes_ai::core::messages::ToolReturnContent;
use serdes_ai::tools::{RunContext, Tool as SerdesTool, ToolReturn};

pub fn rig_tool<T, Deps>(tool: T) -> DynamicTool
where
    T: SerdesTool<Deps> + Send + Sync + 'static,
    Deps: Default + Send + Sync + 'static,
{
    let def = tool.definition();
    let name = def.name;
    let description = def.description;
    let parameters = def.parameters_json_schema;
    let tool = Arc::new(tool);

    DynamicTool::new(
        name,
        description,
        parameters,
        move |_ctx: &mut rig_agent::tool::ToolContext, args: Value| {
            let tool = Arc::clone(&tool);
            Box::pin(async move {
                let run_ctx = RunContext::new(Deps::default(), "rig");
                match tool.call(&run_ctx, args).await {
                    Ok(ToolReturn { content, .. }) => Ok(render(content)),
                    Err(e) => Err(ToolExecutionError::from_error(e)),
                }
            })
        },
    )
}

fn render(content: ToolReturnContent) -> ToolOutput {
    match content {
        ToolReturnContent::Text { content } => ToolOutput::text(content),
        ToolReturnContent::Json { content } => ToolOutput::json(content),
        ToolReturnContent::Error { error } => ToolOutput::text(error.message),
        ToolReturnContent::Image { .. } => ToolOutput::text("[tool returned image content]"),
        ToolReturnContent::Multiple { items } => {
            match serde_json::to_value(&items) {
                Ok(v) => ToolOutput::json(v),
                Err(_) => ToolOutput::text("[tool returned multiple items]"),
            }
        }
    }
}
