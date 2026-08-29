use crate::candidate::{AttemptRecord, Candidate, Evaluation};
use crate::evaluator::{self, EvalConfig};
use crate::prompts;
use crate::validator;
use agent_boot::bootstrap::AgentBootstrap;
use anyhow::Result;
use futures::StreamExt;
use rig::agent::{Agent, MultiTurnStreamItem};
use rig::completion::Prompt;
use rig::prelude::StreamingPrompt;
use rig::providers::openai::GenericCompletionModel;
use rig::streaming::StreamedAssistantContent;
use std::path::PathBuf;

const MIN_CALL_RESERVE: u32 = 2_000;

pub struct TokenLedger {
    pub budget: u32,
    pub used: u32,
}

impl TokenLedger {
    pub fn new(budget: u32) -> Self {
        Self { budget, used: 0 }
    }

    pub fn remaining(&self) -> u32 {
        self.budget.saturating_sub(self.used)
    }

    pub fn exhausted(&self) -> bool {
        self.remaining() < MIN_CALL_RESERVE
    }

    pub fn charge(&mut self, in_tok: u32, out_tok: u32) {
        self.used = self.used.saturating_add(in_tok).saturating_add(out_tok);
    }
}

/// Connection settings used to (re)boot the coder subagent each generation.
pub struct BootConfig {
    pub base_url: String,
    pub api_key: String,
    pub model: String,
}

pub struct SupervisorConfig {
    pub boot: BootConfig,
    pub gen_root: PathBuf,
    pub baseline_dir: PathBuf,
    /// Frozen harness path dependencies (dep name, absolute path) injected into every
    /// candidate Cargo.toml (e.g. sim-server, mujoco-client).
    pub pinned_deps: Vec<(String, PathBuf)>,
    pub eval: EvalConfig,
    pub max_generations: u32,
    pub max_fix_attempts: u32,
    pub token_budget: u32,
}

pub async fn run(agent: Agent<GenericCompletionModel>, cfg: SupervisorConfig) -> Result<()> {
    let mut ledger = TokenLedger::new(cfg.token_budget);
    std::fs::create_dir_all(&cfg.gen_root)?;

    println!(
        "supervisor: gens={} fixes={} token_budget={}",
        cfg.max_generations, cfg.max_fix_attempts, cfg.token_budget
    );

    // Generation 0: baseline
    let mut current =
        Candidate::materialize(&cfg.gen_root, 0, &cfg.baseline_dir, None, &cfg.pinned_deps)?;
    let mut current_eval = evaluator::run_candidate(&current, 0, &cfg.eval).await?;
    current.persist(&current_eval)?;
    println!(
        "[gen 0] baseline: trained={} landed_rate={:.4} mean_len={:.1} note={}",
        current_eval.trained, current_eval.landed_rate, current_eval.mean_len, current_eval.note
    );

    let mut best_landed = current_eval.landed_rate;
    let mut best_len = current_eval.mean_len;

    let mut history: Vec<AttemptRecord> = vec![AttemptRecord {
        gen_id: 0,
        plan: "(baseline) stock PPO trainer with in-process sim servers".to_string(),
        outcome: outcome_line(&current_eval),
    }];

    // Outer loop: generations 1..=max
    for gen_id in 1..=cfg.max_generations {
        if ledger.exhausted() {
            println!(
                "[gen {gen_id}] stopping: token budget exhausted ({} used / {} budget)",
                ledger.used, ledger.budget
            );
            break;
        }

        // 1. Plan: one-sentence note of what this attempt will try (before any code)
        let history_str = prompts::format_history(&history);
        let plan = match llm_call(
            &agent,
            &mut ledger,
            &prompts::plan_note(&current_eval, &history_str),
        )
        .await
        {
            Ok(p) => p.trim().to_string(),
            Err(e) => {
                println!("[gen {gen_id}] plan call failed: {e} — aborting");
                history.push(AttemptRecord {
                    gen_id,
                    plan: "(plan call failed)".to_string(),
                    outcome: format!("LLM error: {e}"),
                });
                break;
            }
        };
        println!("[gen {gen_id}] plan: {plan}");

        // 2. Materialize new candidate (old source injected by the copy)
        let mut candidate = Candidate::materialize(
            &cfg.gen_root,
            gen_id,
            &current.dir,
            Some(current.id),
            &cfg.pinned_deps,
        )?;

        // 3. Boot the coder subagent inside the candidate dir; it edits files in place
        let task = prompts::boot_task(&current_eval, &history_str, &plan);
        let summary = match boot_improve(&cfg.boot, &candidate, &mut ledger, &task).await {
            Ok(s) => s,
            Err(e) => {
                println!("\n[gen {gen_id}] subagent failed: {e} — skipping");
                let eval = Evaluation::error_note(&format!("subagent error: {e}"));
                let _ = candidate.persist(&eval);
                history.push(AttemptRecord {
                    gen_id,
                    plan,
                    outcome: format!("subagent error: {e}"),
                });
                continue;
            }
        };
        let head: String = summary.trim().chars().take(300).collect();
        println!("[gen {gen_id}] subagent finished: {head}");

        // The subagent may have rewritten Cargo.toml; re-pin the frozen path deps.
        candidate.rewrite_pinned_deps()?;

        // 5. Validate (inner compile / train+eval loop)
        let outcome = match validator::validate(
            &mut candidate,
            &cfg.boot,
            &mut ledger,
            cfg.max_fix_attempts,
            &cfg.eval,
            gen_id,
        )
        .await
        {
            Ok(o) => o,
            Err(e) => {
                println!("[gen {gen_id}] validation error: {e} — discarding");
                let eval = Evaluation::error_note(&format!("validation error: {e}"));
                let _ = candidate.persist(&eval);
                history.push(AttemptRecord {
                    gen_id,
                    plan,
                    outcome: format!("validation error: {e}"),
                });
                continue;
            }
        };

        // 6. Persist + promote or discard
        let eval = match outcome {
            validator::ValidationOutcome::Scored(e) => e,
            validator::ValidationOutcome::Stuck { stage, eval } => {
                let _ = candidate.persist(&eval);
                println!("[gen {gen_id}] stuck at {stage}: {}", eval.note);
                history.push(AttemptRecord {
                    gen_id,
                    plan,
                    outcome: format!(
                        "stuck at {stage} after {} fix attempts: {}",
                        cfg.max_fix_attempts, eval.note
                    ),
                });
                continue;
            }
        };
        candidate.persist(&eval)?;

        let improved = eval.landed_rate > best_landed
            || ((eval.landed_rate - best_landed).abs() < 1e-9 && eval.mean_len < best_len);

        if improved {
            println!(
                "[gen {gen_id}] PROMOTED: landed_rate={:.4} mean_len={:.1} (best was {:.4}/{:.1}) note={}",
                eval.landed_rate, eval.mean_len, best_landed, best_len, eval.note
            );
            history.push(AttemptRecord {
                gen_id,
                plan,
                outcome: format!(
                    "PROMOTED: landed_rate {:.4} (prev best {:.4}), mean_len {:.1}",
                    eval.landed_rate, best_landed, eval.mean_len
                ),
            });
            best_landed = eval.landed_rate;
            best_len = eval.mean_len;
            current = candidate;
            current_eval = eval;
        } else {
            println!(
                "[gen {gen_id}] discarded: landed_rate={:.4} mean_len={:.1} (best {:.4}/{:.1}) note={}",
                eval.landed_rate, eval.mean_len, best_landed, best_len, eval.note
            );
            history.push(AttemptRecord {
                gen_id,
                plan,
                outcome: format!(
                    "discarded: landed_rate={:.4} mean_len={:.1} (best {:.4}/{:.1})",
                    eval.landed_rate, eval.mean_len, best_landed, best_len
                ),
            });
        }
    }

    println!();
    println!("=== done ===");
    println!("best landed_rate: {best_landed:.4}  mean_len: {best_len:.1}");
    println!("tokens used: {}/{}", ledger.used, ledger.budget);
    println!();
    println!("EXPERIMENT LOG:");
    for r in &history {
        println!("{}", r.line());
    }
    Ok(())
}

fn outcome_line(eval: &Evaluation) -> String {
    if eval.trained {
        format!(
            "landed_rate={:.4} mean_len={:.1} train_secs={:.1}",
            eval.landed_rate, eval.mean_len, eval.train_secs
        )
    } else {
        format!("not trained: {}", eval.note)
    }
}

/// Boot an agent-boot coder subagent in the candidate's directory and let it
/// implement the improvement directly on the files. Streams its output and charges
/// token usage (from the final response) to the shared ledger.
pub async fn boot_improve(
    boot_cfg: &BootConfig,
    candidate: &Candidate,
    ledger: &mut TokenLedger,
    task: &str,
) -> Result<String> {
    let agent_boot = AgentBootstrap::builder(candidate.dir.clone())
        .base_url(&boot_cfg.base_url)
        .api_key(&boot_cfg.api_key)
        .model(&boot_cfg.model)
        .build()?;
    println!("[boot] coder subagent in {}", agent_boot.work_dir.display());

    let agent = agent_boot.agent.clone();
    let mut stream = agent.stream_prompt(task).await;
    let mut text = String::new();

    while let Some(item) = stream.next().await {
        match item? {
            MultiTurnStreamItem::StreamAssistantItem(content) => match content {
                StreamedAssistantContent::Text(delta) => {
                    print!("{}", delta.text);
                    text.push_str(&delta.text);
                }
                StreamedAssistantContent::ToolCallDelta { content, .. } => {
                    eprintln!("[tool-call delta] {content:?}");
                }
                _ => {}
            },
            MultiTurnStreamItem::ToolExecutionCommitted { internal_call_id, .. } => {
                println!("  [subagent tool {internal_call_id} done]");
            }
            MultiTurnStreamItem::FinalResponse(resp) => {
                let usage = resp.usage();
                let in_tok = usage.input_tokens as u32;
                let out_tok = usage.output_tokens as u32;
                ledger.charge(in_tok, out_tok);
                println!(
                    "\n  [subagent llm] {} in / {} out  (total {}/{})",
                    in_tok,
                    out_tok,
                    ledger.used,
                    ledger.budget
                );
            }
            _ => {}
        }
    }
    Ok(text)
}

pub async fn llm_call(
    agent: &Agent<GenericCompletionModel>,
    ledger: &mut TokenLedger,
    user: &str,
) -> Result<String> {
    let response = agent.prompt(user).extended_details().await?;
    let in_tok = response.usage.input_tokens as u32;
    let out_tok = response.usage.output_tokens as u32;
    ledger.charge(in_tok, out_tok);
    println!(
        "  [llm] {} in / {} out  (total {}/{})",
        in_tok,
        out_tok,
        ledger.used,
        ledger.budget
    );
    Ok(response.output.to_string())
}
