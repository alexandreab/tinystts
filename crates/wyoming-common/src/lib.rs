//! Shared runtime helpers for the wyoming-light-voice services.

pub mod config;
pub mod healthcheck;
pub mod provision;
pub mod queue;
pub mod server;
pub mod util;

use std::time::Duration;
use wyoming_protocol::{Limits, ProtocolError};

/// Initialize logging from `LOG_LEVEL` (error|warn|info|debug|trace), default `info`.
pub fn init_logging(service: &'static str) {
    let level = std::env::var("LOG_LEVEL")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "info".to_string());
    let level = match level.to_ascii_lowercase().as_str() {
        "error" => log::LevelFilter::Error,
        "warn" | "warning" => log::LevelFilter::Warn,
        "info" => log::LevelFilter::Info,
        "debug" => log::LevelFilter::Debug,
        "trace" => log::LevelFilter::Trace,
        _ => log::LevelFilter::Info,
    };
    let _ = env_logger::Builder::new()
        .filter_level(level)
        .format_timestamp(Some(env_logger::TimestampPrecision::Millis))
        .format(move |buf, record| {
            use std::io::Write;
            writeln!(
                buf,
                "{} {} {}: {}",
                buf.timestamp_millis(),
                record.level(),
                service,
                record.args()
            )
        })
        .try_init();
}

/// Read one event with an idle timeout.
pub async fn read_event_timeout<R: tokio::io::AsyncBufRead + Unpin>(
    reader: &mut R,
    limits: &Limits,
    timeout: Duration,
) -> Result<Option<wyoming_protocol::Event>, ProtocolError> {
    match tokio::time::timeout(timeout, wyoming_protocol::read_event(reader, limits)).await {
        Ok(res) => res,
        Err(_) => Err(ProtocolError::ConnectionClosed),
    }
}
