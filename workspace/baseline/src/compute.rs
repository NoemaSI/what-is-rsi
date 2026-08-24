use crate::parser::Row;

/// Naive O(n^2) implementation: for each unique name, scan all rows.
/// Deliberately suboptimal — room for the self-improvement loop to optimize.
pub fn average_salary_per_name(rows: &[Row]) -> Vec<String> {
    let mut names: Vec<String> = Vec::new();
    for row in rows {
        if !names.iter().any(|n| n == &row.name) {
            names.push(row.name.clone());
        }
    }
    names.sort();

    let mut out = Vec::with_capacity(names.len());
    for name in &names {
        let mut sum = 0.0f64;
        let mut count = 0u32;
        for row in rows {
            if &row.name == name {
                sum += row.salary;
                count += 1;
            }
        }
        let avg = sum / count as f64;
        out.push(format!("{name}: {:.2}", avg));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::Row;

    fn row(name: &str, age: u32, salary: f64) -> Row {
        Row {
            name: name.into(),
            age,
            salary,
        }
    }

    #[test]
    fn single_row() {
        let rows = vec![row("alice", 30, 100.0)];
        assert_eq!(
            average_salary_per_name(&rows),
            vec!["alice: 100.00".to_string()]
        );
    }

    #[test]
    fn groups_and_sorts() {
        let rows = vec![
            row("bob", 25, 10.0),
            row("alice", 30, 30.0),
            row("bob", 28, 30.0),
        ];
        let result = average_salary_per_name(&rows);
        assert_eq!(
            result,
            vec!["alice: 30.00".to_string(), "bob: 20.00".to_string()]
        );
    }
}
