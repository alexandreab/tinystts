//! Environment-driven configuration for the TinyASR STT service.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::time::Duration;
use wyoming_common::config::{env_parse, env_string};
use wyoming_common::server::bind_addr_from_env;

pub const DEFAULT_PORT: u16 = 10300;

#[derive(Debug, Clone)]
pub struct Config {
    pub bind: SocketAddr,
    pub models_dir: PathBuf,
    pub language: String,
    pub threads: u32,
    pub beam: usize,
    pub max_connections: usize,
    pub request_timeout: Duration,
    pub queue_depth: usize,
    pub queue_timeout: Duration,
    pub max_audio_seconds: u32,
}

impl Config {
    pub fn from_env() -> Result<Self, String> {
        let bind = bind_addr_from_env(DEFAULT_PORT)?;
        let threads: u32 = env_parse("THREADS", 2u32)?;
        let cfg = Config {
            bind,
            models_dir: PathBuf::from(env_string("MODELS_DIR", "/models")),
            language: env_string("LANGUAGE", "pt-BR"),
            threads: threads.max(1),
            beam: env_parse("BEAM", 4usize)?,
            max_connections: env_parse("MAX_CONNECTIONS", 4usize)?,
            request_timeout: Duration::from_secs(env_parse("REQUEST_TIMEOUT", 30u64)?),
            queue_depth: env_parse("QUEUE_DEPTH", 2usize)?,
            queue_timeout: Duration::from_secs(env_parse("QUEUE_TIMEOUT", 20u64)?),
            max_audio_seconds: env_parse("MAX_AUDIO_SECONDS", 60u32)?,
        };
        if cfg.beam == 0 {
            return Err("BEAM must be >= 1".into());
        }
        Ok(cfg)
    }
}
