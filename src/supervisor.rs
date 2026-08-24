use crate::candidate::{AttemptRecord, Candidate, Evaluation};
use crate::evaluator;
use crate::prompts;
use crate::validator;
use anyhow::Result;
use rig::agent::Agent;
use rig::completion::Prompt;
use rig::providers::openai::GenericCompletionModel;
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

pub struct SupervisorConfig {
    pub gen_root: PathBuf,
    pub baseline_dir: PathBuf,
    pub input_file: PathBuf,
    pub expected: PathBuf,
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
    let mut current = Candidate::materialize(&cfg.gen_root, 0, &cfg.baseline_dir, None)?;
    let mut current_eval =
        evaluator::run_benchmark(&current, &cfg.input_file, &cfg.expected).await?;
    current.persist(&current_eval)?;
    println!(
        "[gen 0] baseline: correct={} score={} latency={:.2}ms note={}",
        current_eval.correct, current_eval.task_score, current_eval.latency_ms, current_eval.note
    );

    let mut best_score = current_eval.task_score;
    let mut best_latency = if current_eval.correct {
        current_eval.latency_ms
    } else {
        f64::MAX
    };

    let mut history: Vec<AttemptRecord> = vec![AttemptRecord {
        gen_id: 0,
        plan: "(baseline) naive trial division, no sieve".to_string(),
        outcome: if current_eval.correct {
            format!("correct, {:.2}ms", current_eval.latency_ms)
        } else {
            format!("incorrect: {}", current_eval.note)
        },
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
        let plan =
            match llm_call(&agent, &mut ledger, &prompts::plan_note(&current_eval, &history_str)).await
            {
                Ok(p) => p.trim().to_string(),
                Err(e) => {
                    println!("[gen {gen_id}] plan call failed: {e} — aborting");
                    history.push(AttemptRecord {
                        gen_id: gen_id,
                        plan: "(plan call failed)".to_string(),
                        outcome: format!("LLM error: {e}"),
                    });
                    break;
                }
            };
        println!("[gen {gen_id}] plan: {plan}");

        // 2. Propose improvement
        let source = current.source_text()?;
        let improvement_prompt = prompts::improvement(&source, &current_eval, &history_str, &plan);
        let proposal = match llm_call(&agent, &mut ledger, &improvement_prompt).await {
            Ok(p) => p,
            Err(e) => {
                println!("[gen {gen_id}] LLM call failed: {e} — stopping");
                history.push(AttemptRecord {
                    gen_id: gen_id,
                    plan,
                    outcome: format!("LLM error: {e}"),
                });
                break;
            }
        };

        // 3. Materialize new candidate
        let mut candidate =
            Candidate::materialize(&cfg.gen_root, gen_id, &current.dir, Some(current.id))?;

        // 4. Apply proposal (with one retry on malformed JSON)
        match candidate.apply_source(&proposal) {
            Ok(()) => {}
            Err(e) => {
                println!("[gen {gen_id}] proposal invalid: {e} — retrying once");
                if ledger.exhausted() {
                    println!("[gen {gen_id}] budget exhausted before retry — skipping");
                    history.push(AttemptRecord {
                        gen_id: gen_id,
                        plan,
                        outcome: format!("invalid JSON: {e}"),
                    });
                    continue;
                }
                let retry_prompt = prompts::repair_instruction(&proposal, &e.to_string());
                let retry = match llm_call(&agent, &mut ledger, &retry_prompt).await {
                    Ok(r) => r,
                    Err(e2) => {
                        println!("[gen {gen_id}] retry LLM call failed: {e2} — skipping");
                        history.push(AttemptRecord {
                            gen_id: gen_id,
                            plan,
                            outcome: format!("invalid JSON, retry LLM error: {e2}"),
                        });
                        continue;
                    }
                };
                if let Err(e2) = candidate.apply_source(&retry) {
                    println!("[gen {gen_id}] retry still invalid: {e2} — skipping");
                    history.push(AttemptRecord {
                        gen_id: gen_id,
                        plan,
                        outcome: format!("invalid JSON (retry too): {e2}"),
                    });
                    continue;
                }
            }
        }

        // 5. Validate (inner compile/test/benchmark loop)
        let outcome = match validator::validate(
            &mut candidate,
            &agent,
            &mut ledger,
            cfg.max_fix_attempts,
            &cfg.input_file,
            &cfg.expected,
        )
        .await
        {
            Ok(o) => o,
            Err(e) => {
                println!("[gen {gen_id}] validation error: {e} — discarding");
                let eval = Evaluation::error_note(&format!("validation error: {e}"));
                let _ = candidate.persist(&eval);
                history.push(AttemptRecord {
                    gen_id: gen_id,
                    plan,
                    outcome: format!("validation error: {e}"),
                });
                continue;
            }
        };

        // 6. Persist + promote or discard
        let eval = match outcome {
            validator::ValidationOutcome::Scored(e) => e,
            validator::ValidationOutcome::Stuck { stage } => {
                let eval = match stage {
                    validator::Stage::Compile => Evaluation::stuck_at_compile(),
                    validator::Stage::Test => Evaluation::stuck_at_test(),
                };
                let _ = candidate.persist(&eval);
                println!("[gen {gen_id}] stuck at {stage}");
                history.push(AttemptRecord {
                    gen_id: gen_id,
                    plan,
                    outcome: format!("stuck at {stage} after {} fix attempts", cfg.max_fix_attempts),
                });
                continue;
            }
        };
        candidate.persist(&eval)?;

        let improved = eval.task_score > best_score
            || (eval.task_score == best_score && eval.correct && eval.latency_ms < best_latency);

        if improved {
            println!(
                "[gen {gen_id}] PROMOTED: correct={} score={} latency={:.2}ms note={}",
                eval.correct, eval.task_score, eval.latency_ms, eval.note
            );
            history.push(AttemptRecord {
                gen_id: gen_id,
                plan,
                outcome: format!(
                    "PROMOTED: correct, latency {:.2}ms (prev best {:.2}ms)",
                    eval.latency_ms, best_latency
                ),
            });
            if eval.correct {
                best_score = eval.task_score;
                best_latency = eval.latency_ms;
            }
            current = candidate;
            current_eval = eval;
        } else {
            println!(
                "[gen {gen_id}] discarded: correct={} score={} latency={:.2}ms note={}",
                eval.correct, eval.task_score, eval.latency_ms, eval.note
            );
            history.push(AttemptRecord {
                gen_id: gen_id,
                plan,
                outcome: format!(
                    "discarded: correct={} latency={:.2}ms (best {:.2}ms)",
                    eval.correct, eval.latency_ms, best_latency
                ),
            });
        }
    }

    println!();
    println!("=== done ===");
    println!("best score: {best_score}");
    println!("tokens used: {}/{}", ledger.used, ledger.budget);
    println!();
    println!("EXPERIMENT LOG:");
    for r in &history {
        println!("{}", r.line());
    }
    Ok(())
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
