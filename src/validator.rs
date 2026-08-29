use crate::candidate::{Candidate, Evaluation};
use crate::compiler;
use crate::evaluator::{self, EvalConfig};
use crate::prompts;
use crate::supervisor::{BootConfig, TokenLedger, boot_improve};
use anyhow::Result;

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
    boot_cfg: &BootConfig,
    ledger: &mut TokenLedger,
    max_fix_attempts: u32,
    eval_cfg: &EvalConfig,
    gen_id: u32,
) -> Result<ValidationOutcome> {
    // Stage 1: compile (fixer subagent edits the crate in place on failure)
    let mut compiled = false;
    for attempt in 0..=max_fix_attempts {
        let r = compiler::cargo_check(&candidate.dir).await?;
        if r.success {
            compiled = true;
            break;
        }
        if ledger.exhausted() {
            break;
        }
        let diags = compiler::format_diagnostics(&r.diagnostics);
        println!("    [compile-fix {attempt}] booting fixer subagent");
        if let Err(e) =
            boot_improve(boot_cfg, candidate, ledger, &prompts::compile_fix_task(&diags)).await
        {
            println!("    [compile-fix] subagent error: {e}");
        }
        candidate.rewrite_pinned_deps()?;
    }
    if !compiled {
        return Ok(ValidationOutcome::Stuck {
            stage: Stage::Compile,
            eval: Evaluation::stuck_at_compile(),
        });
    }

    // Stage 2: train + fixed external evaluation (fixer subagent on runtime failure)
    let mut last_eval = None;
    for attempt in 0..=max_fix_attempts {
        let eval = evaluator::run_candidate(candidate, gen_id, eval_cfg).await?;
        if eval.trained {
            return Ok(ValidationOutcome::Scored(eval));
        }
        let failed_note = eval.note.clone();
        last_eval = Some(eval);
        if ledger.exhausted() {
            break;
        }
        println!("    [train-fix {attempt}] booting fixer subagent");
        if let Err(e) =
            boot_improve(boot_cfg, candidate, ledger, &prompts::train_fix_task(&failed_note)).await
        {
            println!("    [train-fix] subagent error: {e}");
        }
        candidate.rewrite_pinned_deps()?;
    }
    let eval = last_eval.unwrap_or_else(Evaluation::stuck_at_train);
    Ok(ValidationOutcome::Stuck {
        stage: Stage::Train,
        eval,
    })
}
