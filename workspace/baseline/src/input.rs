use std::fs;

/// Reads the task input file.
///
/// Expected format:
///   line 1: `PRIMES`
///   line 2: the upper bound N (decimal integer, >= 2)
///
/// Any remaining lines are ignored.
pub fn read_upper_bound(path: &str) -> Result<u64, String> {
    let raw = fs::read_to_string(path).map_err(|e| format!("failed to read {path}: {e}"))?;
    let mut lines = raw.lines().map(str::trim).filter(|l| !l.is_empty());

    let header = lines.next().ok_or("input file is empty")?;
    if header != "PRIMES" {
        return Err(format!("expected first line \"PRIMES\", got \"{header}\""));
    }

    let bound_line = lines.next().ok_or("missing upper bound line")?;
    let bound: u64 = bound_line
        .parse()
        .map_err(|e| format!("invalid upper bound \"{bound_line}\": {e}"))?;

    if bound < 2 {
        return Err(format!("upper bound must be >= 2, got {bound}"));
    }

    Ok(bound)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn tmp_file(name: &str, content: &str) -> std::path::PathBuf {
        let mut p = std::env::temp_dir();
        p.push(format!("rws_test_{name}"));
        let mut f = fs::File::create(&p).unwrap();
        f.write_all(content.as_bytes()).unwrap();
        p
    }

    #[test]
    fn parses_valid_input() {
        let p = tmp_file("ok", "PRIMES\n1000000\n");
        assert_eq!(read_upper_bound(p.to_str().unwrap()), Ok(1_000_000));
    }

    #[test]
    fn rejects_bad_header() {
        let p = tmp_file("hdr", "PRIME\n100\n");
        assert!(read_upper_bound(p.to_str().unwrap()).is_err());
    }

    #[test]
    fn rejects_small_bound() {
        let p = tmp_file("small", "PRIMES\n1\n");
        assert!(read_upper_bound(p.to_str().unwrap()).is_err());
    }
}
