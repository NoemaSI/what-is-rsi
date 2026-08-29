use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Evaluation {
    pub compiles: bool,
    pub trained: bool,
    pub landed_rate: f64,
    pub mean_len: f64,
    pub train_secs: f64,
    pub eval_secs: f64,
    pub note: String,
}

impl Evaluation {
    /// Scalar fitness: landing rate dominates, shorter episodes break ties.
    pub fn score(&self) -> f64 {
        if self.trained {
            self.landed_rate * 1000.0 - self.mean_len
        } else {
            0.0
        }
    }

    fn zeros(note: &str) -> Self {
        Self {
            compiles: true,
            trained: false,
            landed_rate: 0.0,
            mean_len: 0.0,
            train_secs: 0.0,
            eval_secs: 0.0,
            note: note.into(),
        }
    }

    pub fn stuck_at_compile() -> Self {
        Self {
            compiles: false,
            ..Self::zeros("stuck at compile stage")
        }
    }

    pub fn stuck_at_train() -> Self {
        Self::zeros("stuck at train stage")
    }

    pub fn error_note(note: &str) -> Self {
        Self {
            compiles: false,
            ..Self::zeros(note)
        }
    }
}

pub struct Candidate {
    pub id: u32,
    pub dir: PathBuf,
    pub parent_id: Option<u32>,
    pub evaluation: Option<Evaluation>,
    /// Harness-owned path dependencies (e.g. sim-server, mujoco-client) pinned to
    /// absolute paths in the candidate's Cargo.toml so it builds wherever the
    /// workspace lives. These are frozen infrastructure the agent must not edit.
    pub pinned_deps: Vec<(String, PathBuf)>,
}

/// One entry in the experiment log: what was tried and what happened.
#[derive(Debug, Clone)]
pub struct AttemptRecord {
    pub gen_id: u32,
    pub plan: String,
    pub outcome: String,
}

impl AttemptRecord {
    pub fn line(&self) -> String {
        format!("[gen {}] plan: {} | outcome: {}", self.gen_id, self.plan, self.outcome)
    }
}

impl Candidate {
    /// Copy `source_dir` into `gen_root/{id:04}/`, skipping target/ and evaluation.json.
    pub fn materialize(
        gen_root: &Path,
        id: u32,
        source_dir: &Path,
        parent_id: Option<u32>,
        pinned_deps: &[(String, PathBuf)],
    ) -> Result<Self> {
        let dir = gen_root.join(format!("{id:04}"));
        if dir.exists() {
            fs::remove_dir_all(&dir)
                .with_context(|| format!("removing stale dir {}", dir.display()))?;
        }
        fs::create_dir_all(&dir)
            .with_context(|| format!("creating dir {}", dir.display()))?;
        copy_dir(source_dir, &dir)?;
        let this = Self {
            id,
            dir,
            parent_id,
            evaluation: None,
            pinned_deps: pinned_deps.to_vec(),
        };
        this.rewrite_pinned_deps()?;
        Ok(this)
    }

    /// Force `<dep> = { path = "<absolute>" }` for every pinned dependency in the
    /// candidate's Cargo.toml.
    pub fn rewrite_pinned_deps(&self) -> Result<()> {
        let manifest = self.dir.join("Cargo.toml");
        if !manifest.exists() || self.pinned_deps.is_empty() {
            return Ok(());
        }
        let text = fs::read_to_string(&manifest)?;
        let mut changed = false;
        let lines: Vec<String> = text
            .lines()
            .map(|line| {
                let t = line.trim_start();
                for (dep, path) in &self.pinned_deps {
                    let alt = dep.replace('-', "_");
                    if t.starts_with(dep.as_str()) || t.starts_with(&alt) {
                        changed = true;
                        return format!("{dep} = {{ path = \"{}\" }}", path.display());
                    }
                }
                line.to_string()
            })
            .collect();
        if changed {
            let mut out = lines.join("\n");
            out.push('\n');
            fs::write(&manifest, out)?;
        }
        Ok(())
    }

    /// Apply an LLM JSON response that maps file paths to full file contents.
    pub fn apply_source(&mut self, response: &str) -> Result<()> {
        let json_text = extract_json(response);
        let v: serde_json::Value = serde_json::from_str(&json_text)
            .map_err(|e| anyhow::anyhow!("response is not valid JSON: {e}"))?;
        let obj = v
            .as_object()
            .ok_or_else(|| anyhow::anyhow!("expected a JSON object mapping file paths to contents"))?;
        if obj.is_empty() {
            bail!("file map is empty");
        }
        for (path, content) in obj {
            let content = content
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("content for key '{path}' is not a string"))?;
            if path.starts_with('/') {
                bail!("absolute path not allowed: {path}");
            }
            for part in path.split('/') {
                if part == ".." || part.is_empty() {
                    bail!("invalid path component in: {path}");
                }
            }
            let target = self.dir.join(path);
            if let Some(parent) = target.parent() {
                fs::create_dir_all(parent)
                    .with_context(|| format!("creating parent dir for {path}"))?;
            }
            fs::write(&target, content)
                .with_context(|| format!("writing {}", target.display()))?;
            println!("    [apply] wrote {path} ({} bytes)", content.len());
        }
        // The LLM may rewrite Cargo.toml; re-pin the frozen path dependencies.
        self.rewrite_pinned_deps()?;
        Ok(())
    }

    /// Concatenate Cargo.toml + all .rs files for use in prompts.
    pub fn source_text(&self) -> Result<String> {
        let mut out = String::new();
        let manifest = self.dir.join("Cargo.toml");
        if manifest.exists() {
            out.push_str("===== Cargo.toml =====\n");
            out.push_str(&fs::read_to_string(&manifest)?);
            out.push('\n');
        }
        let mut rs_files: Vec<PathBuf> = Vec::new();
        collect_rs(&self.dir.join("src"), &mut rs_files)?;
        rs_files.sort();
        for p in &rs_files {
            let rel = p.strip_prefix(&self.dir).unwrap_or(p);
            out.push_str(&format!("===== {} =====\n", rel.display()));
            out.push_str(&fs::read_to_string(p)?);
            out.push('\n');
        }
        Ok(out)
    }

    /// Write evaluation.json into the candidate directory.
    pub fn persist(&self, evaluation: &Evaluation) -> Result<()> {
        let mut text = serde_json::to_string_pretty(evaluation)?;
        text.push('\n');
        fs::write(self.dir.join("evaluation.json"), text)?;
        Ok(())
    }
}

fn copy_dir(src: &Path, dst: &Path) -> Result<()> {
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let name = entry.file_name();
        let name = name.to_string_lossy().to_string();
        if name == "target"
            || name == "evaluation.json"
            || name == "train.log"
            || name.ends_with(".ckpt")
        {
            continue;
        }
        let from = entry.path();
        let to = dst.join(&name);
        if from.is_dir() {
            fs::create_dir_all(&to)?;
            copy_dir(&from, &to)?;
        } else {
            fs::copy(&from, &to)?;
        }
    }
    Ok(())
}

fn collect_rs(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    if !dir.is_dir() {
        return Ok(());
    }
    for entry in fs::read_dir(dir)? {
        let p = entry?.path();
        if p.is_dir() {
            collect_rs(&p, out)?;
        } else if p.extension().map(|e| e == "rs").unwrap_or(false) {
            out.push(p);
        }
    }
    Ok(())
}

/// Strip markdown code fences and find the outermost JSON object in a response.
fn extract_json(s: &str) -> String {
    let s = s.trim();
    let inner = if s.contains("```") {
        let after = s.split("```").nth(1).unwrap_or(s);
        let after = after.trim_start();
        let after = after.strip_prefix("json").unwrap_or(after);
        let after = after.trim_start();
        match after.rsplit_once("```") {
            Some((body, _)) => body,
            None => after,
        }
    } else {
        s
    };
    let inner = inner.trim();
    if let (Some(start), Some(end)) = (inner.find('{'), inner.rfind('}')) {
        if start <= end {
            return inner[start..=end].to_string();
        }
    }
    inner.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_json_plain() {
        assert_eq!(
            extract_json(r#"{"src/main.rs": "fn main() {}"}"#),
            r#"{"src/main.rs": "fn main() {}"}"#
        );
    }

    #[test]
    fn extract_json_fenced() {
        let s = "```json\n{\"a\": 1}\n```";
        assert_eq!(extract_json(s), r#"{"a": 1}"#);
    }

    #[test]
    fn extract_json_with_prefix_text() {
        let s = "Here is the code:\n{\"x\": 1}";
        assert_eq!(extract_json(s), r#"{"x": 1}"#);
    }
}
