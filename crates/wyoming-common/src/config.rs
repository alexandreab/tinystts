//! Environment configuration helpers (fail fast with clear messages).

/// Read an environment variable, trimmed; empty string counts as unset.
pub fn env_opt(key: &str) -> Option<String> {
    std::env::var(key)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

pub fn env_string(key: &str, default: &str) -> String {
    env_opt(key).unwrap_or_else(|| default.to_string())
}

pub fn env_parse<T: std::str::FromStr>(key: &str, default: T) -> Result<T, String> {
    match env_opt(key) {
        None => Ok(default),
        Some(raw) => raw
            .parse::<T>()
            .map_err(|_| format!("invalid value for {key}: {raw:?}")),
    }
}

pub fn env_bool(key: &str, default: bool) -> Result<bool, String> {
    match env_opt(key) {
        None => Ok(default),
        Some(raw) => match raw.to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => Ok(true),
            "0" | "false" | "no" | "off" => Ok(false),
            _ => Err(format!("invalid boolean for {key}: {raw:?}")),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_numbers_and_bools() {
        assert_eq!(env_parse::<u32>("WLV_TEST_UNSET", 7).unwrap(), 7);
        unsafe { std::env::set_var("WLV_TEST_NUM", "42") };
        assert_eq!(env_parse::<u32>("WLV_TEST_NUM", 7).unwrap(), 42);
        unsafe { std::env::set_var("WLV_TEST_BAD", "abc") };
        assert!(env_parse::<u32>("WLV_TEST_BAD", 7).is_err());
        unsafe { std::env::set_var("WLV_TEST_BOOL", "YES") };
        assert!(env_bool("WLV_TEST_BOOL", false).unwrap());
    }
}
