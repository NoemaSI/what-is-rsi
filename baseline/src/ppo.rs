//! PPO over the LandingEnv.
//!
//! Squashed-Gaussian policy (tanh-squashed diagonal Gaussian with exact
//! log-density via the Jacobian term, state-independent learned log_std),
//! GAE advantages, clipped surrogate + clipped value loss + entropy bonus,
//! and KL early stopping per minibatch. Squashing keeps the policy on the
//! actuator range [-1, 1] without clamping: clamped samples evaluated
//! under a plain Gaussian density give spurious probability ratios and
//! make PPO diverge.

use crate::env::{ACT_DIM, OBS_DIM};
use crate::mlp::{Adam, AdamGroup, Mlp, Rng};

const LN_2PI_HALF: f32 = 0.9189385332046727; // 0.5 * ln(2*pi)
const ENT_CONST: f32 = 1.4189385332046727; // 0.5 * ln(2*pi*e)

/// Abort the epochs of one update once the approx KL of a minibatch
/// exceeds this (prevents policy blow-up).
pub const TARGET_KL: f32 = 0.02;

/// Global L2 norm cap on the accumulated minibatch gradient.
pub const MAX_GRAD_NORM: f32 = 0.5;

#[derive(Clone, Copy, Debug)]
pub struct Transition {
    pub obs: [f32; OBS_DIM],
    /// Squashed action applied to the env: tanh(pre).
    pub action: [f32; ACT_DIM],
    /// Raw Gaussian sample before tanh.
    pub pre: [f32; ACT_DIM],
    pub logp: f32,
    pub value: f32,
    pub reward: f32,
    /// True episode end (ball at rest): bootstrap value is 0.
    pub terminal: bool,
    /// Some(v) = value bootstrap applied after this transition (episode
    /// ends score their final reward in the env, so v is 0 there).
    pub bootstrap: Option<f32>,
}

#[derive(Clone, Copy, Debug)]
pub struct PpoConfig {
    pub gamma: f32,
    pub lambda: f32,
    pub clip: f32,
    pub value_clip: f32,
    pub value_coef: f32,
    pub ent_coef: f32,
    pub lr: f32,
    pub epochs: usize,
    pub minibatches: usize,
}

impl Default for PpoConfig {
    fn default() -> Self {
        Self {
            gamma: 0.99,
            lambda: 0.95,
            clip: 0.2,
            value_clip: 0.2,
            value_coef: 0.5,
            ent_coef: 0.005,
            lr: 3e-4,
            epochs: 4,
            minibatches: 32,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PpoStats {
    pub pol_loss: f32,
    pub val_loss: f32,
    pub entropy: f32,
    pub kl: f32,
    pub clip_frac: f32,
    pub explained_var: f32,
    pub early_stopped: bool,
}

pub struct Ppo {
    pub model: Mlp,
    pub log_std: Vec<f32>,
    opt: AdamGroup,
    opt_logstd: Adam,
    rng: Rng,
    pub cfg: PpoConfig,
}

impl Ppo {
    pub fn new(obs_dim: usize, act_dim: usize, hidden: usize, seed: u64, cfg: PpoConfig) -> Self {
        let mut rng = Rng::new(seed);

        let model = Mlp::new(obs_dim, hidden, act_dim, &mut rng);
        let opt = AdamGroup::new(&model);
        let opt_logstd = Adam::new(act_dim);

        Self {
            model,
            log_std: vec![-0.5; act_dim],
            opt,
            opt_logstd,
            rng,
            cfg,
        }
    }

    /// Sample an action from the squashed Gaussian policy:
    /// x ~ N(mu, std), a = tanh(x). Returns (action, pre_tanh, logp, value).
    pub fn act(
        &mut self,
        obs: &[f32; OBS_DIM],
    ) -> ([f32; ACT_DIM], [f32; ACT_DIM], f32, f32) {
        let (mean, value, _) = self.model.forward(obs);

        let mut action = [0.0f32; ACT_DIM];
        let mut pre = [0.0f32; ACT_DIM];
        let mut lp = 0.0f32;

        for i in 0..ACT_DIM {
            let std = self.log_std[i].exp();
            let x = mean[i] + self.rng.normal() * std;
            let a = x.tanh();
            let z = (x - mean[i]) / std;

            action[i] = a;
            pre[i] = x;
            // Gaussian density of x minus the tanh Jacobian: exact
            // log-density of the squashed action.
            lp += -0.5 * z * z - self.log_std[i] - LN_2PI_HALF - (1.0 - a * a + 1e-6).ln();
        }

        (action, pre, lp, value)
    }

    /// Deterministic action (tanh of the policy mean) for evaluation.
    pub fn act_mean(&self, obs: &[f32; OBS_DIM]) -> [f32; ACT_DIM] {
        let (mean, _, _) = self.model.forward(obs);

        let mut action = [0.0f32; ACT_DIM];
        for (a, m) in action.iter_mut().zip(mean) {
            *a = m.tanh();
        }

        action
    }

    /// Checkpoint the policy (weights + log_std) to a compact binary
    /// blob: magic RSP1, dims, then f32-LE tensors.
    pub fn state_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"RSP1");
        out.extend_from_slice(&(self.model.fc1.in_dim as u32).to_le_bytes());
        out.extend_from_slice(&(self.model.fc1.out_dim as u32).to_le_bytes());
        out.extend_from_slice(&(self.model.policy_head.out_dim as u32).to_le_bytes());

        for p in self.model.params() {
            for &v in p {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        for &v in &self.log_std {
            out.extend_from_slice(&v.to_le_bytes());
        }

        out
    }

    pub fn save(&self, path: &str) -> std::io::Result<()> {
        std::fs::write(path, self.state_bytes())
    }

    /// Weights + log_std as one flat f32 vector (same tensor order as
    /// state_bytes, without the header). For broadcasting to rollout
    /// workers.
    pub fn flat_state(&self) -> Vec<f32> {
        let mut out = Vec::new();
        for p in self.model.params() {
            out.extend_from_slice(p);
        }
        out.extend_from_slice(&self.log_std);
        out
    }

    /// Overwrite the weights from a flat_state snapshot (optimizer state
    /// untouched; rollout workers never call update).
    pub fn set_flat(&mut self, flat: &[f32]) {
        let mut pos = 0usize;
        for p in self.model.params_mut() {
            let n = p.len();
            p.copy_from_slice(&flat[pos..pos + n]);
            pos += n;
        }
        let n = self.log_std.len();
        self.log_std.copy_from_slice(&flat[pos..pos + n]);
    }

    /// Load a checkpoint into a fresh Ppo (optimizer state starts clean;
    /// intended for evaluation or fine-tuning).
    pub fn load(path: &str, cfg: PpoConfig) -> anyhow::Result<Self> {
        use anyhow::{bail, Context};

        let bytes = std::fs::read(path).with_context(|| format!("reading {path}"))?;
        let b = &bytes[..];

        if b.len() < 16 || &b[..4] != b"RSP1" {
            bail!("{path}: not an RSP1 checkpoint");
        }

        let read_u32 = |sl: &[u8]| -> usize {
            u32::from_le_bytes([sl[0], sl[1], sl[2], sl[3]]) as usize
        };
        let obs_dim = read_u32(&b[4..8]);
        let hidden = read_u32(&b[8..12]);
        let act_dim = read_u32(&b[12..16]);

        let mut ppo = Self::new(obs_dim, act_dim, hidden, 0, cfg);

        let mut pos = 16usize;
        {
            let mut read_into = |vec: &mut Vec<f32>| -> anyhow::Result<()> {
                let end = pos + vec.len() * 4;
                if end > b.len() {
                    bail!("{path}: truncated checkpoint");
                }
                for (dst, c) in vec.iter_mut().zip(b[pos..end].chunks_exact(4)) {
                    *dst = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                }
                pos = end;
                Ok(())
            };

            for p in ppo.model.params_mut() {
                read_into(p)?;
            }
            read_into(&mut ppo.log_std)?;
        }

        Ok(ppo)
    }

    /// One PPO update over `traj`. `last_value` bootstraps the state
    /// following the last transition (only used when the batch ends
    /// mid-episode).
    pub fn update(&mut self, traj: &[Transition], last_value: f32) -> PpoStats {
        let n = traj.len();
        let cfg = self.cfg;

        // GAE + returns.
        let mut adv = vec![0.0f32; n];
        let mut gae = 0.0f32;
        let mut next_value = last_value;

        for i in (0..n).rev() {
            let t = traj[i];
            let alive = if t.terminal { 0.0 } else { 1.0 };
            let nx = if t.terminal {
                0.0
            } else {
                t.bootstrap.unwrap_or(next_value)
            };

            let delta = t.reward + cfg.gamma * nx - t.value;
            gae = delta + cfg.gamma * cfg.lambda * alive * gae;

            adv[i] = gae;
            next_value = t.value;
        }

        let returns: Vec<f32> = (0..n).map(|i| adv[i] + traj[i].value).collect();

        let mean = adv.iter().sum::<f32>() / n as f32;
        let std = (adv.iter().map(|a| (a - mean) * (a - mean)).sum::<f32>() / n as f32).sqrt() + 1e-6;
        for a in adv.iter_mut() {
            *a = (*a - mean) / std;
        }

        // Minibatch SGD.
        let mb = (n / cfg.minibatches).max(1);
        let scale = 1.0 / mb as f32;
        let mut order: Vec<usize> = (0..n).collect();

        let mut stats = PpoStats::default();
        let mut n_mb = 0usize;

        let mut acc_logstd = vec![0.0f32; ACT_DIM];
        let mut early_stopped = false;

        'epochs: for _epoch in 0..cfg.epochs {
            // Fisher-Yates shuffle.
            for i in (1..n).rev() {
                let j = (self.rng.next_u64() % (i as u64 + 1)) as usize;
                order.swap(i, j);
            }

            for chunk in order.chunks(mb) {
                let mut acc = self.model.grads();
                acc_logstd.iter_mut().for_each(|v| *v = 0.0);

                let mut s = PpoStats::default();

                for &idx in chunk {
                    let t = traj[idx];
                    let a = adv[idx];

                    let (mu, v, cache) = self.model.forward(&t.obs);

                    let mut lp_new = 0.0f32;
                    let mut z: [f32; ACT_DIM] = [0.0; ACT_DIM];
                    let mut entropy = 0.0f32;

                    for i in 0..ACT_DIM {
                        let stdv = self.log_std[i].exp();
                        z[i] = (t.pre[i] - mu[i]) / stdv;
                        lp_new += -0.5 * z[i] * z[i]
                            - self.log_std[i]
                            - LN_2PI_HALF
                            - (1.0 - t.action[i] * t.action[i] + 1e-6).ln();
                        entropy += ENT_CONST + self.log_std[i];
                    }

                    // Clipped surrogate: branch selection.
                    let ratio = (lp_new - t.logp).exp();
                    let clipped = ratio.clamp(1.0 - cfg.clip, 1.0 + cfg.clip);
                    let unclipped = ratio * a;
                    let clipped_obj = clipped * a;
                    let surrogate = unclipped.min(clipped_obj);
                    let clipped_active = clipped_obj < unclipped;

                    // d(-surrogate)/d lp  (0 when the clipped branch binds).
                    let dlp = if clipped_active { 0.0 } else { -ratio * a };

                    // Clipped value loss branch.
                    let v_old = t.value;
                    let r = returns[idx];
                    let v_cand = v_old + (v - v_old).clamp(-cfg.value_clip, cfg.value_clip);
                    let v_clip_active = (v_cand - r) * (v_cand - r) >= (v - r) * (v - r);
                    let dvalue = if v_clip_active {
                        0.0
                    } else {
                        cfg.value_coef * (v - r)
                    };

                    let mut dmu = [0.0f32; ACT_DIM];
                    for i in 0..ACT_DIM {
                        let stdv = self.log_std[i].exp();
                        dmu[i] = dlp * z[i] / stdv;
                        // scale = 1/mb, same averaging as the model grads.
                        acc_logstd[i] += (dlp * (z[i] * z[i] - 1.0) - cfg.ent_coef) * scale;
                    }

                    let g = self.model.backward(&cache, &dmu, dvalue);
                    acc.add_from(&g, scale);

                    s.pol_loss -= surrogate * scale;
                    s.val_loss += (v - r) * (v - r) * cfg.value_coef * scale;
                    s.entropy += entropy * scale;
                    s.kl += (t.logp - lp_new) * scale;
                    s.clip_frac += (if clipped_active { 1.0 } else { 0.0 }) * scale;
                }

                // Global gradient-norm cap over model + log_std.
                let mut gn2 = 0.0f32;
                for g in acc.as_slices() {
                    gn2 += g.iter().map(|x| x * x).sum::<f32>();
                }
                gn2 += acc_logstd.iter().map(|x| x * x).sum::<f32>();
                let gn = gn2.sqrt();
                if gn > MAX_GRAD_NORM {
                    let gscale = MAX_GRAD_NORM / gn;
                    for g in acc.as_mut_slices() {
                        for x in g.iter_mut() {
                            *x *= gscale;
                        }
                    }
                    for x in acc_logstd.iter_mut() {
                        *x *= gscale;
                    }
                }

                self.opt.step(&mut self.model, &acc, cfg.lr);
                self.opt_logstd
                    .step(&mut self.log_std, &acc_logstd, cfg.lr);

                stats.pol_loss += s.pol_loss;
                stats.val_loss += s.val_loss;
                stats.entropy += s.entropy;
                stats.kl += s.kl;
                stats.clip_frac += s.clip_frac;
                n_mb += 1;

                // KL early stop: the policy has moved enough for this batch.
                if s.kl.abs() > TARGET_KL {
                    early_stopped = true;
                    break 'epochs;
                }
            }
        }

        let k = n_mb.max(1) as f32;
        stats.pol_loss /= k;
        stats.val_loss /= k;
        stats.entropy /= k;
        stats.kl /= k;
        stats.clip_frac /= k;
        stats.early_stopped = early_stopped;

        // Explained variance of the value predictions against the targets.
        let r_mean = returns.iter().sum::<f32>() / n as f32;
        let var_r = returns.iter().map(|r| (r - r_mean) * (r - r_mean)).sum::<f32>() / n as f32;
        let mut var_res = 0.0f32;
        let mut res_mean = 0.0f32;
        let res: Vec<f32> = returns
            .iter()
            .enumerate()
            .map(|(i, r)| {
                let (_, v, _) = self.model.forward(&traj[i].obs);
                let d = r - v;
                res_mean += d;
                d
            })
            .collect();
        res_mean /= n as f32;
        for d in &res {
            var_res += (d - res_mean) * (d - res_mean);
        }
        var_res /= n as f32;
        stats.explained_var = if var_r > 1e-8 { 1.0 - var_res / var_r } else { 0.0 };

        stats
    }
}
