//! Vendored client for the MuJoCo simulation server. Keep wire-compatible
//! with the harness; changes here only hurt your own training runs.

mod client;
pub mod protocol;

pub use client::SimulationClient;
pub use protocol::{C2S, ClientKind, Hello, S2C, State};
