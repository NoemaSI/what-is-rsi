mod compute;
mod parser;

use std::env;
use std::fs;
use std::process::exit;

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: {} <input.csv>", args[0]);
        exit(1);
    }

    let raw = match fs::read_to_string(&args[1]) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("failed to read {}: {}", args[1], e);
            exit(1);
        }
    };

    let rows = match parser::parse_csv(&raw) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("parse error: {e}");
            exit(1);
        }
    };

    for line in compute::average_salary_per_name(&rows) {
        println!("{line}");
    }
}
