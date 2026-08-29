use crate::candidate::{Candidate, Evaluation};
use crate::compiler;
use crate::evaluator::{self, EvalConfig};
use crate::prompts;
use crate::supervisor::{llm_call, TokenLedger};
use anyhow::Result;
use rig::agent::Agent;
use rig::providers::openai::GenericCompletionModel;

pub enum ValidationOutcome {
    Scored(Evaluation),
    Stuck { stage: Stage, eval: Evaluation },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Stage {
    Compile,
    Train,
}

impl std::fmt::Display for Stage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Stage::Compile => "compile",
            Stage::Train => "train",
        })
    }
}

pub async fn validate(
    candidate: &mut Candidate,
    agent: &Agent<GenericCompletionModel>,
    ledger: &mut TokenLedger,
    max_fix_attempts: u32,
    eval_cfg: &EvalConfig,
    gen_id: u32,
) -> Result<ValidationOutcome> {
    // Stage 1: compile
    let mut compiled = false;
    for _ in 0..=max_fix_attempts {
        let r = compiler::cargo_check(&candidate.dir).await?;
        if r.success {
            compiled = true;
            break;
        }
        if ledger.exhausted() {
            break;
        }
        panic!("we need to integrate the boot_agent here, exit!!!");
        let diags = compiler::format_diagnostics(&r.diagnostics);
        let source = candidate.source_text()?;
        let fix = llm_call(agent, ledger, &prompts::compile_fix(&source, &diags)).await?;
        if let Err(e) = candidate.apply_source(&fix) {
            println!("    [compile-fix] bad JSON from LLM: {e}");
        }
    }
    if !compiled {
        return Ok(ValidationOutcome::Stuck {
            stage: Stage::Compile,
            eval: Evaluation::stuck_at_compile(),
        });
    }

    // Stage 2: train + fixed external evaluation (with runtime-fix loop)
    let mut last_eval = None;
    for _ in 0..=max_fix_attempts {
        let eval = evaluator::run_candidate(candidate, gen_id, eval_cfg).await?;
        if eval.trained {
            return Ok(ValidationOutcome::Scored(eval));
        }
        let failed_note = eval.note.clone();
        last_eval = Some(eval);
        if ledger.exhausted() {
            break;
        }
        let source = candidate.source_text()?;
        let fix = llm_call(agent, ledger, &prompts::train_fix(&source, &failed_note)).await?;
        if let Err(e) = candidate.apply_source(&fix) {
            println!("    [train-fix] bad JSON from LLM: {e}");
        }
    }
    let eval = last_eval.unwrap_or_else(Evaluation::stuck_at_train);
    Ok(ValidationOutcome::Stuck {
        stage: Stage::Train,
        eval,
    })
}
