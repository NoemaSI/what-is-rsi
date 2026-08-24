use crate::candidate::Evaluation;

pub fn system() -> String {
    r#"You are an expert Rust engineer operating inside an automated code-improvement loop.

You MUST respond with ONLY a single JSON object and nothing else.
- Keys: file paths relative to the crate root (e.g. "src/main.rs", "src/compute.rs", "Cargo.toml")
- Values: the COMPLETE new content of that file as a string
- Include EVERY file of the crate in your answer, even files you did not change.
- No markdown fences, no commentary, no text before or after the JSON.

Hard constraints on the generated code:
- The crate may use only the Rust standard library. No external crates.
- Keep the package name in Cargo.toml as "csv_task".
- The crate must build with `cargo build --release` and produce a binary named "csv_task".
- The binary must read a CSV path from argv[1] and print results to stdout.
- Output format: one line per distinct name (sorted alphabetically): `<name>: <avg_salary>` where avg_salary is formatted with exactly 2 decimal places.
- Errors go to stderr; exit non-zero on error.
"#
    .to_string()
}

pub fn initial_task() -> String {
    r#"Implement a Rust binary crate named "csv_task" that reads a CSV file and reports the average salary per person.

Input: a CSV file whose path is given as the first command-line argument (argv[1]).
The file has a header line `name,age,salary` followed by data rows.
- name: lowercase string
- age: 32-bit unsigned integer (valid range 16-100)
- salary: floating point number in dollars

Output: for each distinct name (sorted alphabetically ascending), print one line:
    <name>: <average salary>
where average salary is formatted with exactly 2 decimal places.
Nothing else on stdout. Errors go to stderr, exit code 1.

File structure (all files required):
- Cargo.toml
- src/main.rs
- src/parser.rs
- src/compute.rs

Return the JSON object with all four files.
"#
    .to_string()
}

pub fn improvement(source: &str, eval: &Evaluation) -> String {
    format!(
        r#"Here is the current crate source and its most recent evaluation.

EVALUATION:
  compiles: {}
  tests_passed: {}
  correct: {}
  task_score: {}
  latency_ms: {:.2}
  note: {}

CURRENT SOURCE:
{}

TASK: Propose a concrete improvement to this crate. Priorities in order:
1. Correctness — must keep producing the exact expected output for any valid input.
2. Performance — faster on large inputs (better algorithm, fewer allocations, better memory layout).
3. Code quality — cleaner structure, better naming, no dead code.

Rules:
- Do not change the CLI contract or output format.
- Do not add external dependencies.
- Return the JSON object with ALL files of the crate, including unchanged files.
"#,
        eval.compiles,
        eval.tests_passed,
        eval.correct,
        eval.task_score,
        eval.latency_ms,
        eval.note,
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

Fix the compilation errors. Keep the intended behavior and output format intact. Do not remove functionality.
Return the JSON object with ALL files of the crate, including unchanged files.
"#,
        diagnostics, source
    )
}

pub fn test_fix(source: &str, test_output: &str) -> String {
    format!(
        r#"The candidate crate compiles but its tests fail.

TEST OUTPUT:
{}

CURRENT SOURCE:
{}

Fix the code so that all tests pass. The required output format is exactly:
`<name>: <avg>` where avg has 2 decimal places, one line per distinct name, sorted alphabetically.
If a test encodes a wrong expectation about the format, fix the test.
Return the JSON object with ALL files of the crate, including unchanged files.
"#,
        test_output, source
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
