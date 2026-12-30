//! Environment-driven configuration for the Paradee TTS service.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::time::Duration;
use wyoming_common::config::{env_parse, env_string};
use wyoming_common::server::bind_addr_from_env;

#[derive(Debug, Clone)]
pub struct Config {
    pub bind: SocketAddr,
    pub models_dir: PathBuf,
    pub voices: Vec<String>,
    pub default_voice: String,
    pub speed: f32,
    pub threads: u32,
    pub max_connections: usize,
    pub request_timeout: Duration,
    pub queue_depth: usize,
    pub queue_timeout: Duration,
    pub max_text_chars: usize,
    pub chunk_samples: usize,
    pub max_audio_bytes: usize,
}

pub const DEFAULT_PORT: u16 = 10200;

/// Voice name -> (model filename, human description). Canonical upstream identifiers only.
pub fn voice_spec(name: &str) -> Option<(&'static str, &'static str)> {
    match name {
        "pf_dora" => Some(("paradee_dora_int8.onnx", "Paradee-8M int8 — female voice")),
        "pm_alex" => Some(("paradee_alex_int8.onnx", "Paradee-8M int8 — male voice")),
        _ => None,
    }
}

impl Config {
    pub fn from_env() -> Result<Self, String> {
        let bind = bind_addr_from_env(DEFAULT_PORT)?;
        let models_dir = PathBuf::from(env_string("MODELS_DIR", "/models"));
        let model_name = env_string("MODEL", "paradee-8m-ptbr");
        let voices: Vec<String> = env_string("VOICES", "pf_dora,pm_alex")
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        if voices.is_empty() {
            return Err("VOICES must list at least one voice".into());
        }
        for v in &voices {
            if voice_spec(v).is_none() {
                let known: Vec<&str> = ["pf_dora", "pm_alex"].to_vec();
                return Err(format!(
                    "unknown voice {v:?} in VOICES (known voices: {})",
                    known.join(", ")
                ));
            }
        }
        let default_voice = env_string("VOICE", "pf_dora");
        if !voices.contains(&default_voice) {
            return Err(format!(
                "VOICE={default_voice:?} is not in VOICES ({})",
                voices.join(",")
            ));
        }
        let speed: f32 = env_parse("SPEED", 1.0f32)?;
        if !(0.25..=4.0).contains(&speed) {
            return Err(format!("SPEED out of range (0.25..=4.0): {speed}"));
        }
        let threads: u32 = env_parse("THREADS", 2u32)?;
        let cfg = Config {
            bind,
            models_dir,
            voices,
            default_voice,
            speed,
            threads: threads.max(1),
            max_connections: env_parse("MAX_CONNECTIONS", 4usize)?,
            request_timeout: Duration::from_secs(env_parse("REQUEST_TIMEOUT", 30u64)?),
            queue_depth: env_parse("QUEUE_DEPTH", 2usize)?,
            queue_timeout: Duration::from_secs(env_parse("QUEUE_TIMEOUT", 20u64)?),
            max_text_chars: env_parse("MAX_TEXT_CHARS", 1000usize)?,
            chunk_samples: env_parse("CHUNK_SAMPLES", 2048usize)?.max(1),
            max_audio_bytes: env_parse("MAX_AUDIO_BYTES", 4 * 1024 * 1024usize)?,
        };
        let _ = model_name;
        Ok(cfg)
    }
}
