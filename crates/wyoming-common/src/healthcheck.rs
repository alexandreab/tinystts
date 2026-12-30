//! Container healthcheck probe: connect to the service port, send `describe`, expect `info`.

use std::net::SocketAddr;
use std::time::Duration;

use tokio::net::TcpStream;
use wyoming_protocol::{Event, Limits, describe_event, read_event, write_event};

/// Probe a running service. `service_key` is `"asr"` or `"tts"`: the `info` event must advertise
/// at least one program under that key.
pub async fn probe(addr: SocketAddr, service_key: &'static str) -> Result<(), String> {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(4);
    let connect = tokio::time::timeout(Duration::from_secs(3), TcpStream::connect(addr)).await;
    let mut stream = match connect {
        Ok(Ok(s)) => s,
        Ok(Err(e)) => return Err(format!("connect to {addr} failed: {e}")),
        Err(_) => return Err(format!("connect to {addr} timed out")),
    };
    let write_deadline = deadline.saturating_duration_since(tokio::time::Instant::now());
    if write_deadline.is_zero() {
        return Err("healthcheck deadline exceeded".into());
    }
    tokio::time::timeout(write_deadline, write_event(&mut stream, &describe_event()))
        .await
        .map_err(|_| "timed out writing describe".to_string())?
        .map_err(|e| format!("write failed: {e}"))?;

    let mut buf = tokio::io::BufReader::new(stream);
    for _ in 0..8 {
        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        if remaining.is_zero() {
            break;
        }
        let event: Option<Event> =
            match tokio::time::timeout(remaining, read_event(&mut buf, &Limits::default())).await {
                Ok(Ok(ev)) => ev,
                Ok(Err(e)) => return Err(format!("read failed: {e}")),
                Err(_) => return Err("timed out waiting for info".into()),
            };
        let Some(event) = event else {
            return Err("connection closed before info".into());
        };
        if event.type_ == wyoming_protocol::TYPE_INFO {
            let programs = event
                .data
                .get(service_key)
                .and_then(|v| v.as_array())
                .map(|a| a.len())
                .unwrap_or(0);
            if programs == 0 {
                return Err(format!("info has no '{service_key}' programs"));
            }
            return Ok(());
        }
    }
    Err("no info event received".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::net::TcpListener;
    use wyoming_protocol::{AsrModel, AsrProgram, Attribution, Info, info_event};

    #[tokio::test]
    async fn probe_ok_and_error_cases() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let info = Info {
            asr: vec![AsrProgram {
                name: "x".into(),
                attribution: Attribution {
                    name: "a".into(),
                    url: "u".into(),
                },
                installed: true,
                description: None,
                version: None,
                models: vec![AsrModel {
                    name: "m".into(),
                    attribution: Attribution {
                        name: "a".into(),
                        url: "u".into(),
                    },
                    installed: true,
                    description: None,
                    version: None,
                    languages: vec!["pt-BR".into()],
                }],
                supports_transcript_streaming: false,
                requires_external_vad: true,
                prefers_auto_gain_enabled: false,
                prefers_noise_reduction_enabled: false,
            }],
            tts: vec![],
        };
        let _srv = tokio::spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                let mut buf = tokio::io::BufReader::new(&mut stream);
                if let Ok(Some(ev)) = read_event(&mut buf, &Limits::default()).await
                    && ev.type_ == "describe"
                {
                    let _ = write_event(&mut stream, &info_event(&info)).await;
                }
            }
        });
        assert!(probe(addr, "asr").await.is_ok());
        assert!(probe(addr, "tts").await.is_err());
        // Nothing listening.
        let dead = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let dead_addr = dead.local_addr().unwrap();
        drop(dead);
        assert!(probe(dead_addr, "asr").await.is_err());
    }
}
