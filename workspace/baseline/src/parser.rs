#[derive(Debug, Clone)]
pub struct Row {
    pub name: String,
    pub age: u32,
    pub salary: f64,
}

pub fn parse_csv(raw: &str) -> Result<Vec<Row>, String> {
    let mut rows = Vec::new();
    for (i, line) in raw.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if i == 0 && line.starts_with("name,") {
            continue;
        }
        let parts: Vec<&str> = line.split(',').collect();
        if parts.len() != 3 {
            return Err(format!("line {}: expected 3 fields, got {}", i + 1, parts.len()));
        }
        let name = parts[0].trim().to_string();
        let age = parts[1]
            .trim()
            .parse::<u32>()
            .map_err(|e| format!("line {}: bad age '{}': {e}", i + 1, parts[1]))?;
        if !(16..=100).contains(&age) {
            return Err(format!("line {}: age {age} out of valid range 16-100", i + 1));
        }
        let salary = parts[2]
            .trim()
            .parse::<f64>()
            .map_err(|e| format!("line {}: bad salary '{}': {e}", i + 1, parts[2]))?;
        rows.push(Row { name, age, salary });
    }
    if rows.is_empty() {
        return Err("no data rows found".into());
    }
    Ok(rows)
}
