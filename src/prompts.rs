use crate::candidate::{AttemptRecord, Evaluation};

pub fn system() -> String {
    r#"You are an expert reinforcement-learning engineer operating inside an automated self-improvement loop.

You MUST respond with ONLY a single JSON object and nothing else.
- Keys: file paths relative to the crate root (e.g. "src/main.rs", "src/ppo.rs", "Cargo.toml")
- Values: the COMPLETE new content of that file as a string
- Include EVERY file of the crate in your answer, even files you did not change.
- No markdown fences, no commentary, no text before or after the JSON.

The crate is "rl_task": a self-contained RL TRAINING PROGRAM. It trains a policy to land
a floating object onto a target in a fixed MuJoCo scene, run by an in-process simulator.

Hard constraints on the generated code:
- Keep the package name "rl_task". It must build with `cargo build --release` and run via
  `cargo run --release`.
- Allowed dependencies: ONLY what Cargo.toml already declares (anyhow, sim-server,
  mujoco-client). Do NOT add or remove dependencies. Never change the sim-server or
  mujoco-client lines — they are harness-owned path dependencies. The wire protocol
  lives in the mujoco-client crate; you cannot see or edit it.
- Read configuration from these environment variables (defaults shown):
    WORKERS=4        number of parallel simulation servers
    UPDATES=200      PPO updates to run
    BATCH=1024       total environment steps per update (split across workers)
    BASE_PORT=9700   first WebSocket port to use
    SCENE=<path>     absolute path to the scene XML
    SEED=0           RNG seed
    CKPT_OUT=<path>  where to write the final policy checkpoint
- Start WORKERS sim servers IN-PROCESS on background threads with
  sim_server::sim_server::run_server(Some(scene.into()), port, false) for ports
  BASE_PORT..BASE_PORT+WORKERS-1, then connect with the mujoco-client crate over
  ws://127.0.0.1:PORT. Never spawn external processes or binaries.
- The environment protocol is FIXED: 16-dim observations, 3-dim actions (see src/env.rs).
  Do not change OBS_DIM, ACT_DIM, or the wire protocol.
- You may change anything about TRAINING: hyperparameters, network architecture (hidden
  sizes), reward shaping (the reward computation inside the trainer/env glue), exploration,
  advantage estimation, curriculum, batching, even replacing PPO with another algorithm.
- The checkpoint format is FIXED: write the best policy to CKPT_OUT with the exact RSP1
  save routine in src/ppo.rs (obs_dim=16, act_dim=3, hidden sizes free). The evaluator
  loads that file with the same loader. Do NOT alter save/load in src/ppo.rs.
- The process MUST exit by itself when training is done. Runs that exceed the time limit
  are killed and score zero. Budget your UPDATES accordingly.
- Success is measured EXTERNALLY by a fixed evaluator (deterministic policy + small
  observation noise, landing criterion fixed). Reward hacking helps nothing: only actual
  landing behavior raises the score. Always write the checkpoint, even early.
"#
    .to_string()
}

/// Renders the experiment log as compact bullet lines for embedding in a prompt.
pub fn format_history(history: &[AttemptRecord]) -> String {
    if history.is_empty() {
        return "(no prior attempts)".to_string();
    }
    history.iter().map(|r| r.line()).collect::<Vec<_>>().join("\n")
}

/// Ask the model for a single-sentence plan of what it will try next, before
/// writing any code. This note is recorded in the experiment log.
pub fn plan_note(eval: &Evaluation, history: &str) -> String {
    format!(
        r#"You are about to propose one improvement to an RL training program (rl_task) that trains a policy to land a floating object on a target in a fixed MuJoCo scene.

CURRENT BEST TRAINING PROGRAM:
  landed_rate: {:.4}   (fraction of fixed evaluation episodes that land on target)
  mean_len: {:.1}      (mean episode length of the evaluator; lower is better on ties)
  note: {}

PAST ATTEMPTS:
{}

In ONE short sentence (max ~30 words), state the single concrete change you will now make to the TRAINING CODE (algorithm, hyperparameters, reward shaping, architecture, parallelism) to raise landed_rate. Name the specific technique. Reply with ONLY that one sentence — no JSON, no code, no preamble.
"#,
        eval.landed_rate, eval.mean_len, eval.note, history
    )
}

pub fn improvement(source: &str, eval: &Evaluation, history: &str, plan: &str) -> String {
    format!(
        r#"Here is the current rl_task crate source, its most recent evaluation, and the log of prior attempts.

EVALUATION (of the policy this training program produced):
  compiles: {}
  trained: {}
  landed_rate: {:.4}
  mean_len: {:.1}
  train_secs: {:.1}
  eval_secs: {:.1}
  note: {}

PAST ATTEMPTS (what was already tried, in order):
{}

PLANNED FOR THIS ATTEMPT:
{}

CURRENT SOURCE:
{}

TASK: Implement the planned change (or a better one if you see a clearly superior option).
The score is the EXTERNAL landed_rate over fixed evaluation episodes; ties go to shorter
episodes. Priorities in order:
1. Landed rate — the policy must actually fly to the target and settle inside it.
2. Episode length — reach the target faster.
3. Robustness — the evaluator adds small observation noise; train for it.
4. Training speed — stay well inside the time limit; do not repeat failed approaches from
   PAST ATTEMPTS unless you can explain why this variant fixes the failure.

Rules:
- Do not change the env contract, the checkpoint format, or the dependency list.
- Honor all environment variables (especially CKPT_OUT and the time budget).
- Return the JSON object with ALL files of the crate, including unchanged files.
"#,
        eval.compiles,
        eval.trained,
        eval.landed_rate,
        eval.mean_len,
        eval.train_secs,
        eval.eval_secs,
        eval.note,
        history,
        plan,
        source,
    )
}

pub fn compile_fix(source: &str, diagnostics: &str) -> String {
    format!(
        r#"The candidate crate failed to compile.

COMPILER DIAGNOSTICS:
{}

CURRENT SOURCE:
{}

Fix the compilation errors. Keep the training behavior and the environment/checkpoint contract intact. Do not remove functionality.
Return the JSON object with ALL files of the crate, including unchanged files.
"#,
        diagnostics, source
    )
}

pub fn train_fix(source: &str, failure_note: &str) -> String {
    format!(
        r#"The candidate crate compiles, but its training run did not produce a usable policy.

FAILURE REPORT (exit output tail / timeout details):
{}

CURRENT SOURCE:
{}

Fix the training program so that it: connects to its in-process sim servers, completes its
updates, writes an RSP1 checkpoint to CKPT_OUT, and exits cleanly. Keep the environment
contract and checkpoint format intact.
Return the JSON object with ALL files of the crate, including unchanged files.
"#,
        failure_note, source
    )
}

/// The contract every booted subagent must keep intact (shared by all task prompts).
pub const HARD_CONSTRAINTS: &str = r#"Hard constraints — violating any of these scores ZERO:
- Keep the package name "rl_task"; it must build with `cargo build --release` and run
  via `cargo run --release`.
- Allowed dependencies: ONLY what Cargo.toml already declares (anyhow, sim-server,
  mujoco-client). Do NOT add or remove dependencies. Never change the sim-server or
  mujoco-client lines — they are harness-owned path dependencies. The wire protocol
  lives in the mujoco-client crate; you cannot see or edit it.
- Read configuration from these environment variables (defaults shown):
    WORKERS=4, UPDATES=200, BATCH=1024 (total env steps per update), BASE_PORT=9700,
    SCENE=<path to scene XML>, SEED=0, CKPT_OUT=<path to write the final checkpoint>.
- Start WORKERS sim servers IN-PROCESS on background threads with
  sim_server::sim_server::run_server(Some(scene.into()), port, false) for ports
  BASE_PORT..BASE_PORT+WORKERS-1, then connect with the mujoco-client crate over
  ws://127.0.0.1:PORT. Never spawn external processes or binaries.
- The environment protocol is FIXED: 16-dim observations, 3-dim actions (see src/env.rs).
  Do not change OBS_DIM, ACT_DIM, or the wire protocol.
- The checkpoint format is FIXED: write the best policy to CKPT_OUT with the exact RSP1
  save routine in src/ppo.rs (obs_dim=16, act_dim=3, hidden sizes free). Do NOT alter
  save/load in src/ppo.rs.
- The process MUST exit by itself when training is done; runs that exceed the time limit
  are killed and score zero. Always write the checkpoint, even early.
- Success is measured EXTERNALLY by a fixed evaluator (deterministic policy + small
  observation noise). Only actual landing behavior raises the score."#;

/// Task prompt for the booted subagent: it works directly in the candidate crate
/// directory (its working directory) with read/write/edit/bash tools.
pub fn boot_task(eval: &Evaluation, history: &str, plan: &str) -> String {
    format!(
        r#"Your working directory contains the crate `rl_task`: a self-contained RL TRAINING
PROGRAM. It trains a policy to land a floating object onto a target in a fixed MuJoCo
scene, run by in-process simulator servers. Improve the TRAINING CODE in-place, using
your tools (read, edit, write, grep, glob, bash, todo) directly on these files.

EVALUATION (of the policy this training program last produced):
  trained: {}
  landed_rate: {:.4}   (fraction of fixed evaluation episodes that land on target — THIS is your score)
  mean_len: {:.1}      (mean episode length; lower is better on ties)
  train_secs: {:.1}
  eval_secs: {:.1}
  note: {}

PAST ATTEMPTS (what was already tried, in order):
{}

PLAN FOR THIS ATTEMPT (from the supervisor; a better idea is acceptable, but say so):
{}

{HARD_CONSTRAINTS}

You may change anything about TRAINING: hyperparameters, network architecture, reward
shaping, exploration, advantage estimation, curriculum, batching, even the algorithm.

Before you finish: verify the crate compiles with `cargo check --release` (run it from
your working directory) and fix any errors. Do NOT run the full training (the harness
does that with its own budget).

When done, reply with a short summary (2-4 sentences) of what you changed and why.
"#,
        eval.trained,
        eval.landed_rate,
        eval.mean_len,
        eval.train_secs,
        eval.eval_secs,
        eval.note,
        history,
        plan,
    )
}

/// Task prompt for a booted fixer subagent: the candidate no longer compiles.
pub fn compile_fix_task(diagnostics: &str) -> String {
    format!(
        r#"Your working directory contains the crate `rl_task`: a self-contained RL TRAINING
PROGRAM. It FAILED TO COMPILE. Fix the errors directly in the files with your edit
tools. Keep the training behavior intact; do not remove functionality.

COMPILER DIAGNOSTICS:
{diagnostics}

{HARD_CONSTRAINTS}

Before you finish, verify with `cargo check --release` in your working directory and
fix any remaining errors. Do NOT run the training. When done, reply with a one-sentence
summary of the fix.
"#
    )
}

/// Task prompt for a booted fixer subagent: the training run did not produce a usable policy.
pub fn train_fix_task(failure_note: &str) -> String {
    format!(
        r#"Your working directory contains the crate `rl_task`: a self-contained RL TRAINING
PROGRAM. It compiles, but the last training run did NOT produce a usable policy.
The full stdout+stderr of the failed run is in `train.log` in your working directory —
read it, diagnose the failure, and fix the code in place with your edit tools.

FAILURE REPORT (tail):
{failure_note}

{HARD_CONSTRAINTS}

The fixed program must: connect to its in-process sim servers, complete its updates,
write an RSP1 checkpoint to CKPT_OUT, and exit cleanly. Verify your fix compiles with
`cargo check --release`; do NOT run the full training (you may run a very short run
with small WORKERS/UPDATES via `WORKERS=1 UPDATES=2 BATCH=128 BASE_PORT=9950 \
CKPT_OUT=./tmp/rsi-selftest.ckpt cargo run --release` if that helps, and kill it if it
hangs). When done, reply with a one-sentence summary of the fix.
"#
    )
}

pub fn repair_instruction(bad_response: &str, error: &str) -> String {
    let truncated = if bad_response.len() > 4000 {
        let mut end = 4000;
        while !bad_response.is_char_boundary(end) {
            end -= 1;
        }
        &bad_response[..end]
    } else {
        bad_response
    };
    format!(
        r#"Your previous answer could not be applied.

ERROR: {}

PREVIOUS ANSWER (truncated):
{}

Return a corrected JSON object with ALL files of the crate.
Remember: ONLY the JSON object. No markdown, no fences, no commentary.
"#,
        error, truncated
    )
}
