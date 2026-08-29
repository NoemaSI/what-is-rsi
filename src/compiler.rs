use anyhow::{Context, Result};
use serde::Deserialize;
use std::path::Path;
use std::time::Duration;
use tokio::process::Command;

const CARGO_TIMEOUT: Duration = Duration::from_secs(300);

#[derive(Debug, Clone)]
pub struct Diagnostic {
    pub level: String,
    pub message: String,
    pub children: Vec<String>,
    pub file: Option<String>,
    pub line: Option<u32>,
}

#[derive(Debug)]
pub struct CompileResult {
    pub success: bool,
    pub diagnostics: Vec<Diagnostic>,
}

pub async fn cargo_check(dir: &Path) -> Result<CompileResult> {
    let out = run_cargo(&["check", "--message-format=json"], dir).await?;
    Ok(parse_compile(&out))
}

pub fn format_diagnostics(diags: &[Diagnostic]) -> String {
    let mut s = String::new();
    for d in diags.iter().take(25) {
        let loc = match (&d.file, d.line) {
            (Some(f), Some(l)) => format!("{f}:{l}"),
            (Some(f), None) => f.clone(),
            _ => "unknown location".to_string(),
        };
        s.push_str(&format!("{} ({}): {}\n", d.level, loc, d.message));
        for child in &d.children {
            s.push_str(&format!("  {child}\n"));
        }
    }
    if s.is_empty() {
        s = "compilation failed (no structured diagnostics parsed)".into();
    }
    s
}

async fn run_cargo(args: &[&str], dir: &Path) -> Result<std::process::Output> {
    let cmd = Command::new("cargo").args(args).current_dir(dir).output();
    let output = tokio::time::timeout(CARGO_TIMEOUT, cmd)
        .await
        .map_err(|_| anyhow::anyhow!("cargo {} timed out after {CARGO_TIMEOUT:?}", args[0]))?;
    Ok(output?)
}

// ── JSON diagnostic parsing ──────────────────────────────────────────────────

#[derive(Deserialize)]
struct CargoJsonMessage {
    reason: Option<String>,
    #[serde(rename = "message")]
    message: Option<CompilerMessage>,
}

#[derive(Deserialize)]
struct CompilerMessage {
    level: Option<String>,
    message: Option<String>,
    spans: Option<Vec<Span>>,
    children: Option<Vec<Child>>,
}

#[derive(Deserialize)]
struct Span {
    file_name: Option<String>,
    line_start: Option<u32>,
}

#[derive(Deserialize)]
struct Child {
    level: Option<String>,
    message: Option<String>,
}

fn parse_compile(out: &std::process::Output) -> CompileResult {
    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut diags: Vec<Diagnostic> = Vec::new();
    for line in stdout.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let Ok(v) = serde_json::from_str::<CargoJsonMessage>(line) else {
            continue;
        };
        if v.reason.as_deref() != Some("compiler-message") {
            continue;
        }
        let Some(msg) = &v.message else {
            continue
        };
        let level = msg.level.clone().unwrap_or_default();
        if level == "note" || level == "help" {
            continue;
        }
        let text = msg.message.clone().unwrap_or_default();
        let (file, line_no) = msg
            .spans
            .as_ref()
            .and_then(|s| s.first())
            .map(|sp| (sp.file_name.clone(), sp.line_start))
            .unwrap_or((None, None));
        let children: Vec<String> = msg
            .children
            .iter()
            .flatten()
            .filter_map(|c| {
                let lv = c.level.as_deref().unwrap_or("");
                let t = c.message.as_deref().unwrap_or("");
                Some(format!("[{lv}] {t}"))
            })
            .collect();
        diags.push(Diagnostic {
            level,
            message: text,
            children,
            file,
            line: line_no,
        });
    }
    CompileResult {
        success: out.status.success(),
        diagnostics: diags,
    }
}

fn tail_chars(s: &str, max: usize) -> String {
    if s.len() <= max {
        return s.to_string();
    }
    let mut start = s.len() - max;
    while !s.is_char_boundary(start) {
        start += 1;
    }
    format!("…{}", &s[start..])
}
