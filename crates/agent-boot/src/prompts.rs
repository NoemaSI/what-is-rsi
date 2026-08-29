
pub fn system() -> String {
    r#"You are an expert Rust engineer operating inside an automated code-improvement loop.

You MUST respond with ONLY a single JSON object and nothing else.
- Keys: file paths relative to the crate root (e.g. "src/main.rs", "src/sieve.rs", "Cargo.toml")
- Values: the COMPLETE new content of that file as a string
- Include EVERY file of the crate in your answer, even files you did not change.
- No markdown fences, no commentary, no text before or after the JSON.

Hard constraints on the generated code:
- The crate may use only the Rust standard library. No external crates.
- Keep the package name in Cargo.toml as "primes_task".
- The crate must build with `cargo build --release` and produce a binary named "primes_task".
- The binary must read a task input file path from argv[1] and print results to stdout.
- Input file format: line 1 is the literal word PRIMES, line 2 is the upper bound N (decimal integer).
- Output: every prime number from 2 up to and including N, one prime per line, ascending order.
- Nothing else on stdout. Errors go to stderr; exit non-zero on error.
"#
    .to_string()
}

// Renders the experiment log as compact bullet lines for embedding in a prompt.
// pub fn format_history(history: &[AttemptRecord]) -> String {
//     if history.is_empty() {
//         return "(no prior attempts)".to_string();
//     }
//     history.iter().map(|r| r.line()).collect::<Vec<_>>().join("\n")
// }
//
// /// Ask the model for a single-sentence plan of what it will try next, before
// /// writing any code. This note is recorded in the experiment log.
// pub fn plan_note(eval: &Evaluation, history: &str) -> String {
//     format!(
//         r#"You are about to propose one improvement to this crate (which finds all primes from 2 up to a bound N and prints them one per line).
//
// CURRENT BEST:
//   correct: {}
//   latency_ms: {:.2}
//   note: {}
//
// PAST ATTEMPTS:
// {}
//
// In ONE short sentence (max ~30 words), state the single concrete change you will now implement to make the program faster while keeping its output byte-identical. Name the specific technique (e.g. "replace trial division with an odd-only sieve of Eratosthenes"). Reply with ONLY that one sentence — no JSON, no code, no preamble.
// "#,
//         eval.correct, eval.latency_ms, eval.note, history
//     )
// }
//
// pub fn initial_task() -> String {
//     r#"Implement a Rust binary crate named "primes_task" that prints all prime numbers from 2 up to a given bound N.
//
// Input: a file whose path is given as the first command-line argument (argv[1]).
// File format:
//     PRIMES
//     N
// where N is a decimal integer (>= 2) on the second line. Any trailing lines are ignored.
//
// Output: every prime p with 2 <= p <= N, one per line, ascending.
// Nothing else on stdout. Errors go to stderr, exit code 1.
//
// File structure (all files required):
// - Cargo.toml
// - src/main.rs
// - src/input.rs
// - src/sieve.rs
//
// Return the JSON object with all four files.
// "#
//     .to_string()
// }
//
// pub fn improvement(source: &str, eval: &Evaluation, history: &str, plan: &str) -> String {
//     format!(
//         r#"Here is the current crate source, its most recent evaluation, and the log of prior attempts.
//
// EVALUATION:
//   compiles: {}
//   tests_passed: {}
//   correct: {}
//   task_score: {}
//   latency_ms: {:.2}
//   note: {}
//
// PAST ATTEMPTS (what was already tried, in order):
// {}
//
// PLANNED FOR THIS ATTEMPT:
// {}
//
// CURRENT SOURCE:
// {}
//
// TASK: Implement the planned change (or a better one if you see a clearly superior option). Priorities in order:
// 1. Correctness — must keep printing the exact same list of primes for any valid input.
// 2. Performance — the benchmark is wall-clock time of one release-mode run over the whole range
//    (e.g. 2..=1,000,000). Faster is better. Do not repeat an approach already shown in PAST ATTEMPTS
//    unless you can argue why it failed before and how this variant fixes it.
// 3. Code quality — cleaner structure, better naming, no dead code.
//
// Rules:
// - Do not change the CLI contract or output format.
// - Do not add external dependencies.
// - Keep `cargo test` passing; add tests if useful.
// - Return the JSON object with ALL files of the crate, including unchanged files.
// "#,
//         eval.compiles,
//         eval.tests_passed,
//         eval.correct,
//         eval.task_score,
//         eval.latency_ms,
//         eval.note,
//         history,
//         plan,
//         source,
//     )
// }
//
// pub fn compile_fix(source: &str, diagnostics: &str) -> String {
//     format!(
//         r#"The candidate crate failed to compile.
//
// COMPILER DIAGNOSTICS:
// {}
//
// CURRENT SOURCE:
// {}
//
// Fix the compilation errors. Keep the intended behavior and output format intact. Do not remove functionality.
// Return the JSON object with ALL files of the crate, including unchanged files.
// "#,
//         diagnostics, source
//     )
// }
//
// pub fn test_fix(source: &str, test_output: &str) -> String {
//     format!(
//         r#"The candidate crate compiles but its tests fail.
//
// TEST OUTPUT:
// {}
//
// CURRENT SOURCE:
// {}
//
// Fix the code so that all tests pass. The required output format is exactly:
// one prime number per line, ascending, from 2 up to and including the bound N from the input file.
// If a test encodes a wrong expectation, fix the test.
// Return the JSON object with ALL files of the crate, including unchanged files.
// "#,
//         test_output, source
//     )
// }
//
// pub fn repair_instruction(bad_response: &str, error: &str) -> String {
//     let truncated = if bad_response.len() > 4000 {
//         let mut end = 4000;
//         while !bad_response.is_char_boundary(end) {
//             end -= 1;
//         }
//         &bad_response[..end]
//     } else {
//         bad_response
//     };
//     format!(
//         r#"Your previous answer could not be applied.
//
// ERROR: {}
//
// PREVIOUS ANSWER (truncated):
// {}
//
// Return a corrected JSON object with ALL files of the crate.
// Remember: ONLY the JSON object. No markdown, no fences, no commentary.
// "#,
//         error, truncated
//     )
// }
