use crate::candidate::{Candidate, Evaluation};
use crate::compiler;
use crate::evaluator;
use crate::prompts;
use crate::supervisor::{llm_call, TokenLedger};
use anyhow::Result;
use rig::agent::Agent;
use rig::providers::openai::GenericCompletionModel;
use std::path::Path;

pub enum ValidationOutcome {
    Scored(Evaluation),
    Stuck { stage: Stage },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Stage {
    Compile,
    Test,
}

impl std::fmt::Display for Stage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Stage::Compile => "compile",
            Stage::Test => "test",
        })
    }
}

pub async fn validate(
    candidate: &mut Candidate,
    agent: &Agent<GenericCompletionModel>,
    ledger: &mut TokenLedger,
    max_fix_attempts: u32,
    input: &Path,
    expected: &Path,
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
        });
    }

    // Stage 2: tests
    let mut tests_ok = false;
    for _ in 0..=max_fix_attempts {
        let t = compiler::cargo_test(&candidate.dir).await?;
        if t.success {
            tests_ok = true;
            break;
        }
        if ledger.exhausted() {
            break;
        }
        let source = candidate.source_text()?;
        let fix = llm_call(agent, ledger, &prompts::test_fix(&source, &t.output)).await?;
        if let Err(e) = candidate.apply_source(&fix) {
            println!("    [test-fix] bad JSON from LLM: {e}");
        }
    }
    if !tests_ok {
        return Ok(ValidationOutcome::Stuck {
            stage: Stage::Test,
        });
    }

    // Stage 3: benchmark
    let eval = evaluator::run_benchmark(candidate, input, expected).await?;
    Ok(ValidationOutcome::Scored(eval))
}
