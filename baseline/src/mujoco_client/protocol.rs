use serde::{Deserialize, Serialize};

/// Client-to-server message tags.
pub struct C2S;

impl C2S {
    pub const HELLO: u8 = 0x01;
    pub const RESET: u8 = 0x02;
    pub const PAUSE: u8 = 0x03;
    pub const RESUME: u8 = 0x04;
    pub const STEP: u8 = 0x05;
    pub const SET_CTRL: u8 = 0x06;
    pub const FINISH: u8 = 0x07;
    pub const SET_CONTROLS: u8 = 0x08;
    pub const STEP_N: u8 = 0x09;
}

/// Server-to-client message tags.
pub struct S2C;

impl S2C {
    pub const FRAME: u8 = 0x80;
    pub const STATE: u8 = 0x81;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ClientKind {
    Viewer,
    Rsi,
}

/// Hello message sent by the client on connect.
#[derive(Debug, Serialize, Deserialize)]
pub struct Hello {
    pub client: ClientKind,
}

/// Structured simulation state returned by the server.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct State {
    /// Monotonic state sequence number.
    #[serde(default)]
    pub seq: u64,
    /// Request id echoed from the command that produced this state (0 = broadcast).
    #[serde(default)]
    pub req: u32,
    pub time: f64,
    pub qpos: Vec<f64>,
    pub qvel: Vec<f64>,
    pub ctrl: Vec<f64>,
    #[serde(default)]
    pub sensordata: Vec<f64>,
}
