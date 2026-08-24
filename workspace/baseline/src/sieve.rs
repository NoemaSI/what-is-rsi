/// Naive baseline: trial division.
///
/// For each candidate x in 2..=n, test divisibility by odd numbers up to sqrt(x).
/// Complexity: O(n * sqrt(n)). Deliberately slow — the self-improvement loop
/// is expected to replace this with a sieve (or better).
pub fn primes_up_to(n: u64) -> Vec<u64> {
    let mut out: Vec<u64> = Vec::new();
    if n >= 2 {
        out.push(2);
    }
    let mut x: u64 = 3;
    while x <= n {
        if is_prime(x) {
            out.push(x);
        }
        x += 2;
    }
    out
}

fn is_prime(x: u64) -> bool {
    if x < 2 {
        return false;
    }
    if x < 4 {
        return true;
    }
    if x % 2 == 0 {
        return false;
    }
    let mut d: u64 = 3;
    while d * d <= x {
        if x % d == 0 {
            return false;
        }
        d += 2;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_small_range() {
        assert_eq!(
            primes_up_to(30),
            vec![2, 3, 5, 7, 11, 13, 17, 19, 23, 29]
        );
    }

    #[test]
    fn boundary_two() {
        assert_eq!(primes_up_to(2), vec![2]);
    }

    #[test]
    fn below_two_is_empty() {
        assert!(primes_up_to(1).is_empty());
    }

    #[test]
    fn count_up_to_one_million() {
        // pi(1,000,000) = 78,498
        assert_eq!(primes_up_to(1_000_000).len(), 78_498);
    }
}
