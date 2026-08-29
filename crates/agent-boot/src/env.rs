
/// reads an environment variable and provide a default if it doesnt exist. 
pub fn env_or_u32(key: &str, default: u32) -> u32 {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// reads an environment variable and raises an error if it doesnt exist. 
pub fn env_required(key: &str) -> anyhow::Result<String> {
    std::env::var(key).map_err(|_| anyhow::anyhow!("required environment variable {key} is not set"))
}

#[cfg(test)]
mod tests {
    use std::env;

    use super::*;

    #[test]
    fn it_reads_env_var_env_or() {
        unsafe {
            env::set_var("MY_VARIABLE", "42");
        }
        let my_var = env_or_u32("MY_VARIABLE", 0);
        assert_eq!(my_var, 42);
    }

    #[test]
    fn it_reads_env_var_env_required() {
        unsafe {
            env::set_var("MY_VARIABLE", "42");
        }
        let my_var = env_required("MY_VARIABLE").expect("should not raise");
        assert_eq!(my_var, "42");
    }
        #[test]
    fn env_required_returns_error_when_missing() {
        unsafe {
            std::env::remove_var("REQUIRED_VALUE");
        }

        let result = env_required("REQUIRED_VALUE");

        assert!(result.is_err());
        assert_eq!(
            result.unwrap_err().to_string(),
            "required environment variable REQUIRED_VALUE is not set"
        );
    }
    #[test]
    fn env_or_returns_default_when_missing() {
        unsafe {
            std::env::remove_var("TEST_NUMBER");
        }

        assert_eq!(env_or_u32("TEST_NUMBER", 10), 10);
    }
    #[test]
    fn env_or_returns_default_for_invalid_value() {
        unsafe {
            std::env::set_var("TEST_NUMBER", "not-a-number");
        }

        assert_eq!(env_or_u32("TEST_NUMBER", 10), 10);

        unsafe {
            std::env::remove_var("TEST_NUMBER");
        }
    }

}
