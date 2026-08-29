//! Gym-style environment over the mujoco sim server.
//!
//! Task: the ball starts at rest near the origin; drive it with the three
//! force actuators (ctrl slots: 0 = z, 1 = x, 2 = y — flight or rolling,
//! either works) so it comes to rest inside the target disc on the floor.

use anyhow::Result;
use crate::mujoco_client::{SimulationClient, State};

/// Observation size: qpos(7: xyz + quat) ++ qvel(6: lin + ang) ++ prev_ctrl(3).
pub const OBS_DIM: usize = 16;
/// One control per actuator, each in [-1, 1].
pub const ACT_DIM: usize = 3;

/// Center of the target disc on the floor (matches demo_3ac.xml).
pub const TARGET_XY: [f64; 2] = [1.0, 0.5];
/// Radius of the target disc (matches demo_3ac.xml).
pub const TARGET_RADIUS: f64 = 0.3;

/// Sim steps per control frame (action repeat). One policy action is held
/// for this many timesteps via STEP_N, giving ~50 Hz control while the
/// GAE discount horizon stays long enough to span the flight phase.
pub const FRAME_STEPS: u32 = 10;
/// Episode cutoff in control frames (~6 s sim time).
pub const MAX_STEPS: u32 = 300;
/// Rest speed for episode end. The ball may arrive by rolling or by
/// landing; either counts as long as it comes to rest.
pub const REST_SPEED: f64 = 0.15;
pub const REST_Z: f64 = 0.16;
/// Slow frames must be this long in a row to end the episode (avoids
/// one coincidentally slow frame at a bounce apex ending it).
pub const REST_FRAMES: u32 = 3;
/// Rest checks only start after this many frames (the ball sits at rest
/// at the start position after reset).
pub const REST_GRACE: u32 = 15;

/// Reward scales. Progress is potential-based shaping with capped
/// potential Phi = min(dist, POT_CAP): the telescoped sum stays bounded
/// even if the ball escapes tens of meters (the floor is infinite).
pub const PROGRESS_SCALE: f32 = 1.0;
pub const POT_CAP: f64 = 3.0;
pub const EFFORT_SCALE: f32 = 0.002;
/// Terminal: landed inside the disc.
pub const REST_BONUS: f32 = 10.0;
/// Per-frame living cost: wandering and hovering must not be free.
pub const STEP_COST: f32 = 0.002;
/// Terminal: graded penalty = -MISS_PENALTY_SCALE * min(dist, 2).
pub const MISS_PENALTY_SCALE: f32 = 1.0;

/// Coarse observation normalization.
pub const OBS_POS_SCALE: f32 = 4.0;
const OBS_VEL_SCALE: f32 = 4.0;

pub struct StepResult {
    pub obs: [f32; OBS_DIM],
    pub reward: f32,
    pub done: bool,
    /// The ball came to rest (episode end).
    pub terminal: bool,
    /// Cut off by MAX_STEPS (episode end; scored like terminal but not
    /// eligible for the on-disc bonus).
    pub truncated: bool,
    /// Came to rest inside the target disc.
    pub on_target: bool,
}

pub struct LandingEnv {
    sim: SimulationClient,
    prev_pot: f64,
    steps: u32,
    prev_ctrl: [f64; ACT_DIM],
    rest_count: u32,
}

impl LandingEnv {
    pub fn connect(url: &str) -> Result<Self> {
        let sim = SimulationClient::connect(url)?;

        Ok(Self {
            sim,
            prev_pot: 0.0,
            steps: 0,
            prev_ctrl: [0.0; ACT_DIM],
            rest_count: 0,
        })
    }

    pub fn reset(&mut self) -> Result<[f32; OBS_DIM]> {
        let state = self.sim.reset()?;

        self.steps = 0;
        self.prev_ctrl = [0.0; ACT_DIM];
        self.rest_count = 0;
        self.prev_pot = potential(&state);

        Ok(self.observation(&state))
    }

    /// One control frame: apply the action and advance FRAME_STEPS sim
    /// steps in a single round-trip (ctrl is latched server-side).
    pub fn step(&mut self, action: &[f32; ACT_DIM]) -> Result<StepResult> {
        let ctrl = [
            action[0] as f64,
            action[1] as f64,
            action[2] as f64,
        ];

        self.sim.set_controls(&ctrl)?;
        let state = self.sim.continue_stepping(FRAME_STEPS, FRAME_STEPS)?;

        self.steps += 1;
        self.prev_ctrl = ctrl;

        let dist = dist_to_target(&state);
        let pot = potential(&state);

        let mut reward = PROGRESS_SCALE * (self.prev_pot - pot) as f32;
        let effort = (ctrl[0] * ctrl[0] + ctrl[1] * ctrl[1] + ctrl[2] * ctrl[2]) as f32;
        reward -= EFFORT_SCALE * effort + STEP_COST;

        self.prev_pot = pot;

        let speed = qvel_speed(&state);
        let slow = speed < REST_SPEED && state.qpos[2] < REST_Z;

        if slow && self.steps > REST_GRACE {
            self.rest_count += 1;
        } else {
            self.rest_count = 0;
        }

        let at_rest = self.rest_count >= REST_FRAMES;
        let on_target = at_rest && dist <= TARGET_RADIUS;

        let terminal = at_rest;
        let truncated = !terminal && self.steps >= MAX_STEPS;
        let done = terminal || truncated;

        // Grade the outcome at episode end. Truncations score too, so
        // "near the disc when time runs out" already has value before the
        // agent ever achieves a true stop.
        if terminal || truncated {
            reward -= MISS_PENALTY_SCALE * dist.min(2.0) as f32;
            if on_target {
                reward += REST_BONUS;
            }
        }

        Ok(StepResult {
            obs: self.observation(&state),
            reward,
            done,
            terminal,
            truncated,
            on_target,
        })
    }

    pub fn finish(&mut self) -> Result<()> {
        self.sim.finish()
    }

    fn observation(&self, state: &State) -> [f32; OBS_DIM] {
        let mut obs = [0.0f32; OBS_DIM];

        for i in 0..3 {
            obs[i] = (state.qpos[i] as f32) / OBS_POS_SCALE;
        }
        for i in 0..4 {
            obs[3 + i] = state.qpos[3 + i] as f32;
        }
        for i in 0..6 {
            obs[7 + i] = (state.qvel[i] as f32) / OBS_VEL_SCALE;
        }
        for i in 0..ACT_DIM {
            obs[13 + i] = self.prev_ctrl[i] as f32;
        }

        obs
    }
}

fn dist_to_target(state: &State) -> f64 {
    let dx = state.qpos[0] - TARGET_XY[0];
    let dy = state.qpos[1] - TARGET_XY[1];
    (dx * dx + dy * dy).sqrt()
}

/// Capped distance potential: bounded shaping, no matter where the ball
/// escapes to.
fn potential(state: &State) -> f64 {
    dist_to_target(state).min(POT_CAP)
}

fn qvel_speed(state: &State) -> f64 {
    let vx = state.qvel[0];
    let vy = state.qvel[1];
    let vz = state.qvel[2];
    (vx * vx + vy * vy + vz * vz).sqrt()
}
