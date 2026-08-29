//! Minimal feedforward network with hand-written backward pass.
//!
//! Layout: `x -> tanh(fc1) -> tanh(fc2) -> {policy_head, value_head}`.
//! All buffers are flat row-major `Vec<f32>` so Adam and checkpointing
//! stay trivial. Seeded splitmix64 RNG keeps runs reproducible.

/// Splitmix64 PRNG: tiny, fast, seedable.
pub struct Rng(pub u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1).
    pub fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Standard normal via Box-Muller.
    pub fn normal(&mut self) -> f32 {
        let u1 = self.unit().max(1e-7);
        let u2 = self.unit();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
}

#[derive(Clone, Debug)]
pub struct Linear {
    pub out_dim: usize,
    pub in_dim: usize,
    /// Row-major [out_dim * in_dim].
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct LinearGrad {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

impl LinearGrad {
    pub fn zeros(out_dim: usize, in_dim: usize) -> Self {
        Self {
            weight: vec![0.0; out_dim * in_dim],
            bias: vec![0.0; out_dim],
        }
    }

    pub fn add_from(&mut self, other: &Self, scale: f32) {
        for (d, s) in self.weight.iter_mut().zip(&other.weight) {
            *d += scale * *s;
        }
        for (d, s) in self.bias.iter_mut().zip(&other.bias) {
            *d += scale * *s;
        }
    }
}

impl Linear {
    fn new(out_dim: usize, in_dim: usize, rng: &mut Rng) -> Self {
        // Xavier init.
        let std = (2.0 / (out_dim + in_dim) as f32).sqrt();

        let mut weight = vec![0.0; out_dim * in_dim];
        for w in weight.iter_mut() {
            *w = rng.normal() * std;
        }

        Self {
            out_dim,
            in_dim,
            weight,
            bias: vec![0.0; out_dim],
        }
    }

    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        let mut y = self.bias.clone();

        for o in 0..self.out_dim {
            let row = &self.weight[o * self.in_dim..(o + 1) * self.in_dim];
            let mut acc = y[o];
            for (w, xi) in row.iter().zip(x) {
                acc += w * xi;
            }
            y[o] = acc;
        }

        y
    }

    /// Given input x and upstream grad dy, return (dx, param grads).
    pub fn backward(&self, x: &[f32], dy: &[f32]) -> (Vec<f32>, LinearGrad) {
        let mut dx = vec![0.0; self.in_dim];
        let mut g = LinearGrad::zeros(self.out_dim, self.in_dim);

        for o in 0..self.out_dim {
            let dyo = dy[o];
            if dyo == 0.0 {
                continue;
            }

            g.bias[o] += dyo;

            let row = &self.weight[o * self.in_dim..(o + 1) * self.in_dim];
            let grow = &mut g.weight[o * self.in_dim..(o + 1) * self.in_dim];

            for i in 0..self.in_dim {
                grow[i] += dyo * x[i];
                dx[i] += dyo * row[i];
            }
        }

        (dx, g)
    }
}

#[derive(Clone, Debug)]
pub struct Mlp {
    pub fc1: Linear,
    pub fc2: Linear,
    pub policy_head: Linear,
    pub value_head: Linear,
}

/// Saved activations for the backward pass (single sample).
pub struct MlpCache {
    pub x: Vec<f32>,
    pub h1: Vec<f32>,
    pub h2: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct MlpGrad {
    pub fc1: LinearGrad,
    pub fc2: LinearGrad,
    pub policy_head: LinearGrad,
    pub value_head: LinearGrad,
}

impl MlpGrad {
    pub fn zeros(model: &Mlp) -> Self {
        Self {
            fc1: LinearGrad::zeros(model.fc1.out_dim, model.fc1.in_dim),
            fc2: LinearGrad::zeros(model.fc2.out_dim, model.fc2.in_dim),
            policy_head: LinearGrad::zeros(model.policy_head.out_dim, model.policy_head.in_dim),
            value_head: LinearGrad::zeros(model.value_head.out_dim, model.value_head.in_dim),
        }
    }

    pub fn add_from(&mut self, other: &Self, scale: f32) {
        self.fc1.add_from(&other.fc1, scale);
        self.fc2.add_from(&other.fc2, scale);
        self.policy_head.add_from(&other.policy_head, scale);
        self.value_head.add_from(&other.value_head, scale);
    }

    /// Grad tensors in the same order as Mlp::params().
    pub fn as_slices(&self) -> [&[f32]; 8] {
        [
            &self.fc1.weight,
            &self.fc1.bias,
            &self.fc2.weight,
            &self.fc2.bias,
            &self.policy_head.weight,
            &self.policy_head.bias,
            &self.value_head.weight,
            &self.value_head.bias,
        ]
    }

    pub fn as_mut_slices(&mut self) -> [&mut Vec<f32>; 8] {
        [
            &mut self.fc1.weight,
            &mut self.fc1.bias,
            &mut self.fc2.weight,
            &mut self.fc2.bias,
            &mut self.policy_head.weight,
            &mut self.policy_head.bias,
            &mut self.value_head.weight,
            &mut self.value_head.bias,
        ]
    }
}

impl Mlp {
    pub fn new(obs_dim: usize, hidden: usize, act_dim: usize, rng: &mut Rng) -> Self {
        Self {
            fc1: Linear::new(hidden, obs_dim, rng),
            fc2: Linear::new(hidden, hidden, rng),
            policy_head: Linear::new(act_dim, hidden, rng),
            value_head: Linear::new(1, hidden, rng),
        }
    }

    pub fn forward(&self, x: &[f32]) -> (Vec<f32>, f32, MlpCache) {
        let raw1 = self.fc1.forward(x);
        let h1: Vec<f32> = raw1.iter().map(|v| v.tanh()).collect();
        let raw2 = self.fc2.forward(&h1);
        let h2: Vec<f32> = raw2.iter().map(|v| v.tanh()).collect();

        let mean = self.policy_head.forward(&h2);
        let value = self.value_head.forward(&h2)[0];

        (
            mean,
            value,
            MlpCache {
                x: x.to_vec(),
                h1,
                h2,
            },
        )
    }

    /// Backprop a single sample given upstream grads on the heads.
    pub fn backward(&self, cache: &MlpCache, dmean: &[f32], dvalue: f32) -> MlpGrad {
        let (dh2, g_pol) = self.policy_head.backward(&cache.h2, dmean);

        let dvalue_head = self.value_head.backward(&cache.h2, &[dvalue]);
        let g_val = dvalue_head.1;

        let dh2: Vec<f32> = dh2
            .iter()
            .zip(&dvalue_head.0)
            .map(|(a, b)| a + b)
            .collect();

        // tanh backward: d/draw tanh = 1 - h^2 (h is the stored activation).
        let d_raw2: Vec<f32> = dh2
            .iter()
            .zip(&cache.h2)
            .map(|(g, h)| g * (1.0 - h * h))
            .collect();

        let (dh1, g_fc2) = self.fc2.backward(&cache.h1, &d_raw2);

        let d_raw1: Vec<f32> = dh1
            .iter()
            .zip(&cache.h1)
            .map(|(g, h)| g * (1.0 - h * h))
            .collect();

        let (_dx, g_fc1) = self.fc1.backward(&cache.x, &d_raw1);

        MlpGrad {
            fc1: g_fc1,
            fc2: g_fc2,
            policy_head: g_pol,
            value_head: g_val,
        }
    }

    pub fn params(&self) -> [&Vec<f32>; 8] {
        [
            &self.fc1.weight,
            &self.fc1.bias,
            &self.fc2.weight,
            &self.fc2.bias,
            &self.policy_head.weight,
            &self.policy_head.bias,
            &self.value_head.weight,
            &self.value_head.bias,
        ]
    }

    pub fn params_mut(&mut self) -> [&mut Vec<f32>; 8] {
        [
            &mut self.fc1.weight,
            &mut self.fc1.bias,
            &mut self.fc2.weight,
            &mut self.fc2.bias,
            &mut self.policy_head.weight,
            &mut self.policy_head.bias,
            &mut self.value_head.weight,
            &mut self.value_head.bias,
        ]
    }

    pub fn grads(&self) -> MlpGrad {
        MlpGrad::zeros(self)
    }
}

/// Adam state for one flat parameter tensor.
pub struct Adam {
    pub m: Vec<f32>,
    pub v: Vec<f32>,
    pub t: u64,
}

impl Adam {
    pub fn new(n: usize) -> Self {
        Self {
            m: vec![0.0; n],
            v: vec![0.0; n],
            t: 0,
        }
    }

    pub fn step(&mut self, p: &mut [f32], g: &[f32], lr: f32) {
        const B1: f32 = 0.9;
        const B2: f32 = 0.999;
        const EPS: f32 = 1e-8;

        self.t += 1;
        let c1 = 1.0 - B1.powi(self.t as i32);
        let c2 = 1.0 - B2.powi(self.t as i32);

        for (((m, v), p), g) in self.m.iter_mut().zip(&mut self.v).zip(p).zip(g) {
            *m = B1 * *m + (1.0 - B1) * *g;
            *v = B2 * *v + (1.0 - B2) * (*g * *g);

            let mh = *m / c1;
            let vh = *v / c2;
            *p -= lr * mh / (vh.sqrt() + EPS);
        }
    }
}

/// Adam state mirroring a whole Mlp.
pub struct AdamGroup {
    pub parts: [Adam; 8],
}

impl AdamGroup {
    pub fn new(model: &Mlp) -> Self {
        Self {
            parts: core::array::from_fn(|i| Adam::new(model.params()[i].len())),
        }
    }

    pub fn step(&mut self, model: &mut Mlp, grads: &MlpGrad, lr: f32) {
        for ((adam, p), g) in self
            .parts
            .iter_mut()
            .zip(model.params_mut())
            .zip(grads.as_slices())
        {
            adam.step(p, g, lr);
        }
    }
}
