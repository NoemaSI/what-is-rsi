mod input;
mod sieve;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: {} <input-file>", args[0]);
        std::process::exit(1);
    }

    let bound = match input::read_upper_bound(&args[1]) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    };

    for p in sieve::primes_up_to(bound) {
        println!("{p}");
    }
}
