//! rl_task: train a landing policy with parallel PPO rollouts.
//!
//! This crate is the starting point of the self-improvement loop. You may
//! rewrite anything in it (algorithm, hyperparameters, reward shaping,
//! parallelism) as long as the contract holds:
//!
//!   * read the env vars below,
//!   * run WORKERS sim servers in-process (sim_server::sim_server::
//!     run_server on background threads, render=false) on ports
//!     BASE_PORT..BASE_PORT+WORKERS-1,
//!   * write the best policy as an RSP1 checkpoint to $CKPT_OUT
//!     (Ppo::save format, 16 obs / 3 act),
//!   * exit on your own before the harness timeout.
//!
//! Env:
//!   WORKERS=4            sim servers / rollout threads
//!   UPDATES=200          PPO updates
//!   BATCH=8192           total env steps per update
//!   BASE_PORT=9100       first sim-server port
//!   SCENE=...            fixed scene XML (do not change its contents)
//!   SEED=42              training seed
//!   CKPT_OUT=...         output checkpoint path (required)

use std::io::ErrorKind;
use std::net::TcpStream;
use std::path::PathBuf;
use std::sync::mpsc::{channel, Receiver, Sender};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};

mod env;
mod mlp;
mod mujoco_client;
mod ppo;

use env::{ACT_DIM, LandingEnv, OBS_DIM};
use ppo::{Ppo, PpoConfig, Transition};

const HIDDEN: usize = 64;

struct Batch {
    traj: Vec<Transition>,
    ep_returns: Vec<f32>,
    ep_lens: Vec<usize>,
    ep_landed: Vec<bool>,
}

fn main() -> Result<()> {
    let workers: usize = std::env::var("WORKERS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(4);
    let updates: u64 = std::env::var("UPDATES")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(200);
    let batch_steps: usize = std::env::var("BATCH")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8192);
    let base_port: u16 = std::env::var("BASE_PORT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(9100);
    let scene = std::env::var("SCENE").unwrap_or_else(|_| "models/demo_3ac.xml".to_string());
    let ckpt_out =
        std::env::var("CKPT_OUT").unwrap_or_else(|_| "policy_best.ckpt".to_string());
    let seed: u64 = std::env::var("SEED")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(42);

    let steps_per_worker = (batch_steps / workers).max(1);
    println!(
        "starting {workers} in-process sim servers (scene={scene}, ports {base_port}..{}), \
         {steps_per_worker} steps/worker/update",
        base_port + workers as u16 - 1
    );

    for i in 0..workers {
        let port = base_port + i as u16;
        let scene_path = PathBuf::from(&scene);
        thread::spawn(move || {
            sim_server::sim_server::run_server(Some(scene_path), port, false);
        });

        wait_for_port(port).with_context(|| format!("server on port {port} never came up"))?;
    }

    let mut snap_txs: Vec<Sender<Vec<f32>>> = Vec::new();
    let mut snap_rxs: Vec<Receiver<Vec<f32>>> = Vec::new();
    for _ in 0..workers {
        let (tx, rx) = channel();
        snap_txs.push(tx);
        snap_rxs.push(rx);
    }
    let (batch_tx, batch_rx) = channel::<Batch>();

    let mut handles: Vec<JoinHandle<Result<()>>> = Vec::new();

    for (i, rx) in snap_rxs.into_iter().enumerate() {
        let worker_seed = seed.wrapping_mul(1_000_003) + i as u64;
        handles.push(worker_thread(
            i,
            rx,
            &batch_tx,
            base_port,
            steps_per_worker,
            worker_seed,
        ));
    }
    drop(batch_tx);

    let mut ppo = Ppo::new(OBS_DIM, ACT_DIM, HIDDEN, seed, PpoConfig::default());

    let mut global_step = 0u64;
    let timer = Instant::now();
    let mut best_ret = f32::NEG_INFINITY;

    for update in 0..updates {
        let flat = ppo.flat_state();
        for tx in &snap_txs {
            tx.send(flat.clone())?;
        }

        let mut traj: Vec<Transition> = Vec::with_capacity(steps_per_worker * workers);
        let mut ep_returns: Vec<f32> = Vec::new();
        let mut ep_lens: Vec<usize> = Vec::new();
        let mut ep_landed: Vec<bool> = Vec::new();

        for _ in 0..workers {
            let b = batch_rx.recv().context("a rollout worker died")?;
            traj.extend(b.traj);
            ep_returns.extend(b.ep_returns);
            ep_lens.extend(b.ep_lens);
            ep_landed.extend(b.ep_landed);
        }

        let stats = ppo.update(&traj, 0.0);
        global_step += traj.len() as u64;

        let n_ep = ep_returns.len();
        let mean_ret = if n_ep > 0 {
            ep_returns.iter().sum::<f32>() / n_ep as f32
        } else {
            0.0
        };
        let mean_len = if n_ep > 0 {
            ep_lens.iter().sum::<usize>() as f32 / n_ep as f32
        } else {
            0.0
        };
        let landed = ep_landed.iter().filter(|&&l| l).count();

        println!(
            "update {update:4} step={global_step} eps={n_ep} mean_ret={mean_ret:7.2} mean_len={mean_len:5.0} landed={landed}/{n_ep} \
             pol={:7.3} val={:8.3} ent={:5.2} kl={:.4} clip={:.2} ev={:5.2}{} {:.0} steps/s",
            stats.pol_loss,
            stats.val_loss,
            stats.entropy,
            stats.kl,
            stats.clip_frac,
            stats.explained_var,
            if stats.early_stopped { " ES" } else { "" },
            global_step as f64 / timer.elapsed().as_secs_f64().max(1e-6),
        );

        if n_ep > 0 && mean_ret > best_ret {
            best_ret = mean_ret;
            ppo.save(&ckpt_out)?;
            println!("  -> saved best ({mean_ret:.2}) to {ckpt_out}");
        }
    }

    if best_ret == f32::NEG_INFINITY {
        ppo.save(&ckpt_out)?;
        println!("saved final policy to {ckpt_out}");
    }

    drop(snap_txs);
    for h in handles {
        h.join().expect("worker thread panicked")?;
    }

    Ok(())
}

fn worker_thread(
    id: usize,
    rx: Receiver<Vec<f32>>,
    batch_tx: &Sender<Batch>,
    base_port: u16,
    steps: usize,
    seed: u64,
) -> JoinHandle<Result<()>> {
    let tx = batch_tx.clone();
    let url = format!("ws://127.0.0.1:{}", base_port + id as u16);

    thread::spawn(move || {
        let mut env = LandingEnv::connect(&url)
            .with_context(|| format!("worker {id}: connecting to {url}"))?;
        let mut actor = Ppo::new(OBS_DIM, ACT_DIM, HIDDEN, seed, PpoConfig::default());

        let mut obs = env.reset()?;

        while let Ok(flat) = rx.recv() {
            actor.set_flat(&flat);

            let mut traj: Vec<Transition> = Vec::with_capacity(steps);
            let mut ep_returns = Vec::new();
            let mut ep_lens = Vec::new();
            let mut ep_landed = Vec::new();
            let mut ep_reward = 0.0f32;
            let mut ep_len = 0usize;

            for _ in 0..steps {
                let (action, pre, logp, value) = actor.act(&obs);
                let r = env.step(&action)?;

                let bootstrap = if r.done { Some(0.0) } else { None };

                traj.push(Transition {
                    obs,
                    action,
                    pre,
                    logp,
                    value,
                    reward: r.reward,
                    terminal: r.terminal,
                    bootstrap,
                });

                ep_reward += r.reward;
                ep_len += 1;

                if r.done {
                    ep_returns.push(ep_reward);
                    ep_lens.push(ep_len);
                    ep_landed.push(r.on_target);
                    ep_reward = 0.0;
                    ep_len = 0;
                    obs = env.reset()?;
                } else {
                    obs = r.obs;
                }
            }

            if let Some(t) = traj.last_mut() {
                if t.bootstrap.is_none() {
                    let (_, v, _) = actor.model.forward(&obs);
                    t.bootstrap = Some(v);
                }
            }

            tx.send(Batch {
                traj,
                ep_returns,
                ep_lens,
                ep_landed,
            })?;
        }

        let _ = env.finish();
        Ok(())
    })
}

fn wait_for_port(port: u16) -> Result<()> {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        match TcpStream::connect(("127.0.0.1", port)) {
            Ok(_) => return Ok(()),
            Err(e) if e.kind() == ErrorKind::ConnectionRefused => {
                if Instant::now() > deadline {
                    anyhow::bail!("timeout waiting for port {port}");
                }
                thread::sleep(Duration::from_millis(100));
            }
            Err(e) => return Err(e.into()),
        }
    }
}
