# AGENTS.md

Supervisor for an RL self-improvement loop: the LLM rewrites the `rl_task` training
crate (baseline in `baseline/`); each candidate is trained with `cargo run --release`
against in-process sim-server instances, then scored by the fixed `rl-eval` crate
in the parent repo (landing rate on `models/demo_3ac.xml`).

## Build commands

- Always use `cargo build --release` to build this project.
- Build the baseline trainer with:
  `cd baseline && cargo build --release`

## Run the self-improvement loop

Run from this directory (crates/what-is-rsi):

```
MUJOCO_DYNAMIC_LINK_DIR=/Users/korny/Dev/MYZEL/rwrsi/sim-server \
RWSI_BASE_URL=... RWSI_API_KEY=... RWSI_MODEL=... \
cargo run --release
```

`MUJOCO_DYNAMIC_LINK_DIR` is inherited by the training and evaluation child
processes (they build against mujoco). Required LLM vars: `RWSI_BASE_URL`,
`RWSI_API_KEY`, `RWSI_MODEL`.

Useful overrides:

- `RWSI_GENS` — max generations (default 10)
- `RWSI_FIXES` — max inner-loop fix attempts per stage (default 3)
- `RWSI_TOKENS` — total token budget (default 100000)
- `RWSI_WORKSPACE` — candidate workspace dir (default `workspace`)
- `RWSI_BASELINE` — baseline trainer dir (default `baseline`)
- `RWSI_REPO_ROOT` — parent rsi repo root (default `../..`)
- `RWSI_SCENE` — scene XML (default `<repo>/models/demo_3ac.xml`)
- `RWSI_WORKERS` / `RWSI_UPDATES` / `RWSI_BATCH` — training budget passed to candidates (defaults 4 / 200 / 1024)
- `RWSI_BASE_PORT` — first WebSocket port; per-gen ports are carved out automatically (default 9700)
- `RWSI_TRAIN_TIMEOUT` / `RWSI_EVAL_TIMEOUT` — per-run timeouts in seconds (defaults 900 / 300)
- `RWSI_EVAL_EPISODES` / `RWSI_EVAL_SEED` / `RWSI_EVAL_NOISE` — fixed evaluation protocol (defaults 32 / 1234 / 0.1)

Example smoke test:

```
MUJOCO_DYNAMIC_LINK_DIR=/Users/korny/Dev/MYZEL/rwrsi/sim-server \
RWSI_GENS=2 RWSI_FIXES=1 RWSI_TOKENS=60000 \
RWSI_WORKERS=2 RWSI_UPDATES=10 RWSI_EVAL_EPISODES=8 \
RWSI_BASE_URL=... RWSI_API_KEY=... RWSI_MODEL=... \
cargo run --release
```
