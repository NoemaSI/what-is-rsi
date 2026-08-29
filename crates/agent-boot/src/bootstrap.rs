use std::path::PathBuf;
use anyhow::anyhow;

use rig::{Agent, providers::openai::GenericCompletionModel};

use crate::{env::env_required, factory::{init_agent, init_coder}, prompts};

pub struct AgentBootstrap {
    pub work_dir: PathBuf,
    pub agent: Agent<GenericCompletionModel>,
}

impl AgentBootstrap {
    pub fn builder(work_dir: impl Into<PathBuf>) -> AgentBootstrapBuilder {
        AgentBootstrapBuilder {
            work_dir: work_dir.into(),
            base_url: None,
            api_key: None,
            model: None,
        }
    }
}

pub struct AgentBootstrapBuilder {
    work_dir: PathBuf,
    base_url: Option<String>,
    api_key: Option<String>,
    model: Option<String>,
}

impl AgentBootstrapBuilder {
    pub fn base_url(mut self, v: impl Into<String>) -> Self {
        self.base_url = Some(v.into());
        self
    }

    pub fn api_key(mut self, v: impl Into<String>) -> Self {
        self.api_key = Some(v.into());
        self
    }

    pub fn model(mut self, v: impl Into<String>) -> Self {
        self.model = Some(v.into());
        self
    }

    /// Fills any unset fields from RWSI_* env vars.
    pub fn from_env(mut self) -> Self {
        if self.base_url.is_none() {
            self.base_url = env_required("RWSI_BASE_URL").ok();
        }
        if self.api_key.is_none() {
            self.api_key = env_required("RWSI_API_KEY").ok();
        }
        if self.model.is_none() {
            self.model = env_required("RWSI_MODEL").ok();
        }
        self
    }

    pub fn build(self) -> anyhow::Result<AgentBootstrap> {
        if !self.work_dir.exists() {
            return Err(anyhow!("work_dir does not exist: {}", self.work_dir.display()));
        }

        let base_url = self.base_url.ok_or_else(|| anyhow!("base_url not set"))?;
        let api_key = self.api_key.ok_or_else(|| anyhow!("api_key not set"))?;
        let model = self.model.ok_or_else(|| anyhow!("model not set"))?;

        //let agent = init_agent(&base_url, &api_key, &model, prompts::system())?;
        let agent = init_coder(&base_url, &api_key, &model, self.work_dir.clone())?;

        Ok(AgentBootstrap {
            work_dir: self.work_dir,
            agent,
        })
    }
}

