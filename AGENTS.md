# AGENTS.md

## Build commands

- Always use `cargo build --release` to build this project.
- The baseline crate is built with:
  `cd workspace/baseline && cargo build --release`
- The supervisor binary is built with:
  `cargo build --release`

## Run the self-improvement loop

Run from the project root:

`cargo run --release`

Useful overrides:

- `RWSI_GENS` — max generations (default 10)
- `RWSI_FIXES` — max inner-loop fix attempts per stage (default 3)
- `RWSI_TOKENS` — total token budget (default 100000)

Example smoke test:

`RWSI_GENS=2 RWSI_FIXES=2 RWSI_TOKENS=20000 cargo run --release`
