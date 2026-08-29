# Learning recursive self-improvement

This repository is a hackable self improvement loop that writes rust code by using a language model given a measurable goal. It benchmarks it's attempt and improves itself up to a given iteration or token budget.

The harness can modify its own  code and tries to bring down the wall clock time for **generating prime numbers between 1 and 1 million**.

Run with:
```bash
RWSI_BASE_URL=https://openrouter.ai/api/v1 \
RWSI_API_KEY="your-api-key" \
RWSI_MODEL="qwen/qwen3.8-27b" \
RWSI_GENS=2 RWSI_FIXES=2 RWSI_TOKENS=20000 cargo run --release
```

`RWSI_BASE_URL`, `RWSI_API_KEY`, and `RWSI_MODEL` are required. Optional overrides:

- `RWSI_GENS` — max generations (default 10)
- `RWSI_FIXES` — max inner-loop fix attempts per stage (default 3)
- `RWSI_TOKENS` — total token budget (default 100000)

## Manually running a candidate

Train a materialized candidate (e.g. `workspace/gen/0001`) by hand, from
`crates/what-is-rsi/workspace/gen/0001`:

```bash
MUJOCO_DYNAMIC_LINK_DIR=/Users/korny/Dev/MYZEL/rwrsi/sim-server \
WORKERS=2 UPDATES=10 BATCH=1024 BASE_PORT=9800 \
SCENE=/Users/korny/Dev/MYZEL/rwrsi/rsi/models/demo_3ac.xml \
SEED=0 CKPT_OUT=policy.ckpt \
cargo run --release
```

Then score the produced checkpoint with the fixed evaluator, from the repo root
(`crates/what-is-rsi/../..`):

```bash
MUJOCO_DYNAMIC_LINK_DIR=/Users/korny/Dev/MYZEL/rwrsi/sim-server \
CKPT=$PWD/crates/what-is-rsi/workspace/gen/0001/policy.ckpt \
SCENE=$PWD/models/demo_3ac.xml PORT=9900 EPISODES=32 \
cargo run --release -q -p rl-eval
```

Notes:
- Always launch with `cargo run --release`, never the bare binary — cargo injects
  the mujoco dylib path (running `./target/release/rl_task` directly fails with a
  `dyld: Library not loaded: @rpath/mujoco...` error).
- Pick free `BASE_PORT` / `PORT` values that don't collide with a running loop.
- The evaluator prints one JSON line, e.g.
  `{"episodes":32,"landed":28,"landed_rate":0.875,"mean_len":41.2,"eval_secs":0.4}`.

```text
[…]

=== done ===
best score: 1
tokens used: 111609/400000

EXPERIMENT LOG:
[gen 0] plan: (baseline) naive trial division, no sieve | outcome: correct, 399.71ms
[gen 1] plan: Replace naive trial division with an odd-only Sieve of Eratosthenen using a boolean vector and step-2 marking for composite numbers up to N. | outcome: stuck at test after 2 fix attempts
[gen 2] plan: Implement an odd-only Sieve of Eratosthenes using a boolean vector, marking composites with step-2 increments, and output 2 followed by surviving odd candidates. | outcome: PROMOTED: correct, latency 311.52ms (prev best 399.71ms)
[gen 3] plan: Switch the sieve's boolean vector to a bit-packed `Vec<bool>` and process it in 64-bit chunks to reduce memory bandwidth and improve cache locality. | outcome: discarded: correct=true latency=362.17ms (best 311.52ms)
[gen 4] plan: Replace the `Vec<bool>` in the odd-only sieve with a hand-rolled `Vec<u8>` bitset to reduce memory allocation overhead and improve cache locality. | outcome: discarded: correct=true latency=331.81ms (best 311.52ms)
[gen 5] plan: Switch the output from individual `println!` calls to a single `write!` into a pre-allocated `String` buffer to reduce system call overhead. | outcome: discarded: correct=true latency=316.88ms (best 311.52ms)
[gen 6] plan: Mark composites in the odd-only sieve using the smallest prime factor to reduce redundant writes and improve cache performance. | outcome: PROMOTED: correct, latency 308.53ms (prev best 311.52ms)
[gen 7] plan: Switch the sieve's boolean vector to a bit-packed representation to reduce memory usage and improve cache locality. | outcome: discarded: correct=true latency=333.29ms (best 308.53ms)
[gen 8] plan: Use a segmented sieve that processes the range in cache-sized blocks to improve memory locality while maintaining the odd-only bitset representation. | outcome: discarded: correct=true latency=405.05ms (best 308.53ms)
[gen 9] plan: Replace `println!` with a single pre-allocated `String` buffer written via `write!` to eliminate per-line system call overhead. | outcome: discarded: correct=true latency=319.85ms (best 308.53ms)
[gen 10] plan: Switch from `Vec<bool>` to a bit-packed `Vec<u8>` odd-only sieve to reduce memory bandwidth and improve cache locality. | outcome: PROMOTED: correct, latency 147.65ms (prev best 308.53ms)
```

The outcome of the experiment shows that the agent was able to improve the runtime from 308.53 ms (naive baseline) down to 147.65 ms by optimizing for memory bandwidth and cache locality. 
