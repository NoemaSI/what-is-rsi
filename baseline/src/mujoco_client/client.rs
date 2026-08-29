use anyhow::{Context, Result};
use std::net::TcpStream;
use tungstenite::stream::MaybeTlsStream;
use tungstenite::{Message, WebSocket, connect};

use super::protocol::{C2S, ClientKind, Hello, S2C, State};

/// A synchronous client that drives the MuJoCo simulation server.
///
/// One `SimulationClient` owns one WebSocket connection. The candidate calls
/// [`reset`](Self::reset), [`set_ctrl`](Self::set_ctrl) /
/// [`set_controls`](Self::set_controls), and [`step`](Self::step) in a loop,
/// then [`finish`](Self::finish) when done.
pub struct SimulationClient {
    ws: WebSocket<MaybeTlsStream<TcpStream>>,
    next_req: u32,
}

impl SimulationClient {
    /// Connect to the simulation server and identify as an RSI client.
    pub fn connect(url: &str) -> Result<Self> {
        let (ws, _response) = connect(url).with_context(|| format!("connecting to {url}"))?;

        // Lockstep request/response over localhost: Nagle + delayed ACK
        // would add milliseconds per step, so disable it.
        if let MaybeTlsStream::Plain(stream) = ws.get_ref() {
            stream
                .set_nodelay(true)
                .context("setting TCP_NODELAY on simulation socket")?;
        }

        let mut client = Self { ws, next_req: 1 };
        let hello = serde_json::to_vec(&Hello {
            client: ClientKind::Rsi,
        })?;
        client.send_command(C2S::HELLO, &hello)?;
        Ok(client)
    }

    /// Reset the simulation to its initial state and return the fresh state.
    pub fn reset(&mut self) -> Result<State> {
        let req = self.take_req();
        self.send_command(C2S::RESET, &req.to_le_bytes())?;
        self.wait_for(req)
    }

    /// Set a single actuator control value.
    /// ctrl is LATCHED, it keeps beeing applied until unset.
    pub fn set_ctrl(&mut self, index: usize, value: f64) -> Result<()> {
        let mut payload = Vec::with_capacity(2 + 8);
        payload.extend_from_slice(&(index as u16).to_le_bytes());
        payload.extend_from_slice(&value.to_le_bytes());
        self.send_command(C2S::SET_CTRL, &payload)
    }

    /// Set all actuator control values at once.
    pub fn set_controls(&mut self, values: &[f64]) -> Result<()> {
        let mut payload = Vec::with_capacity(4 + values.len() * 8);
        payload.extend_from_slice(&(values.len() as u32).to_le_bytes());
        for v in values {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        self.send_command(C2S::SET_CONTROLS, &payload)
    }

    /// Advance the simulation by one timestep and return the new state.
    pub fn step(&mut self) -> Result<State> {
        let req = self.take_req();
        self.send_command(C2S::STEP, &req.to_le_bytes())?;
        self.wait_for(req)
    }

    /// Advance the simulation by `count` timesteps in one round-trip.
    ///
    /// The server steps without waiting for further commands and publishes
    /// every `stride`-th state as a broadcast (skipped here). Returns the
    /// state after the final step.
    pub fn continue_stepping(&mut self, count: u32, stride: u32) -> Result<State> {
        let req = self.take_req();
        let mut payload = Vec::with_capacity(12);
        payload.extend_from_slice(&req.to_le_bytes());
        payload.extend_from_slice(&count.to_le_bytes());
        payload.extend_from_slice(&stride.to_le_bytes());
        self.send_command(C2S::STEP_N, &payload)?;
        self.wait_for(req)
    }

    /// Read the next state message from the server without stepping.
    pub fn state(&mut self) -> Result<State> {
        let req = self.take_req();
        self.send_command(C2S::RESUME, &req.to_le_bytes())?;
        self.wait_for(req)
    }

    /// Pause stepping.
    pub fn pause(&mut self) -> Result<()> {
        self.send_command(C2S::PAUSE, b"")
    }

    /// Resume stepping.
    pub fn resume(&mut self) -> Result<()> {
        self.send_command(C2S::RESUME, b"")
    }

    /// Signal the end of an experiment.
    pub fn finish(&mut self) -> Result<()> {
        self.send_command(C2S::FINISH, b"")
    }

    fn take_req(&mut self) -> u32 {
        let req = self.next_req;
        self.next_req = self.next_req.wrapping_add(1).max(1);
        req
    }

    fn send_command(&mut self, tag: u8, payload: &[u8]) -> Result<()> {
        let mut buf = Vec::with_capacity(5 + payload.len());
        buf.push(tag);
        buf.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        buf.extend_from_slice(payload);
        self.ws
            .send(Message::Binary(buf.into()))
            .context("sending command")
    }

    /// Read messages until a STATE message tagged with `req` arrives.
    fn wait_for(&mut self, req: u32) -> Result<State> {
        loop {
            let message = self.ws.read().context("reading from server")?;
            let Message::Binary(bytes) = message else {
                continue;
            };
            let Ok((tag, payload)) = parse_frame(&bytes) else {
                continue;
            };
            if tag != S2C::STATE {
                continue;
            }
            let Ok(state) = serde_json::from_slice::<State>(payload) else {
                continue;
            };
            if state.req == req {
                return Ok(state);
            }
        }
    }
}

/// Split a framed message into (tag, payload).
fn parse_frame(bytes: &[u8]) -> Result<(u8, &[u8])> {
    anyhow::ensure!(bytes.len() >= 5, "message shorter than 5 bytes");
    let tag = bytes[0];
    let len = u32::from_le_bytes([bytes[1], bytes[2], bytes[3], bytes[4]]) as usize;
    anyhow::ensure!(bytes.len() >= 5 + len, "payload shorter than {len}");
    Ok((tag, &bytes[5..5 + len]))
}
