//! Wyoming TTS request handler.

use crate::config::Config;
use crate::config::voice_spec;
use crate::engine::{EngineError, SynthOutcome, SynthRequest};
use std::sync::Arc;
use std::time::Duration;
use tokio::net::TcpStream;
use wyoming_common::queue::{InferenceQueue, QueueError};
use wyoming_common::read_event_timeout;
use wyoming_common::server::ConnectionHandler;
use wyoming_protocol::{
    Attribution, AudioChunk, AudioFormat, AudioStart, Info, Limits, ProtocolError, Synthesize,
    TYPE_DESCRIBE, TYPE_SYNTHESIZE, TtsProgram, TtsVoice, error_event, info_event, write_event,
};

pub type WorkerResult = Result<SynthOutcome, EngineError>;

#[derive(Debug, Clone)]
pub struct HandlerConfig {
    pub info: Info,
    pub chunk_samples: usize,
    pub request_timeout: Duration,
    pub queue_timeout: Duration,
    pub limits: Limits,
    pub speed: f32,
}

pub struct Handler {
    pub cfg: HandlerConfig,
    pub queue: Arc<InferenceQueue<SynthRequest, WorkerResult>>,
}

/// Build the advertised `info` payload for this service instance.
pub fn build_info(cfg: &Config) -> Info {
    const REV: &str = "413c93ca";
    let attribution = Attribution {
        name: "eraldohug/Paradee-8M-PtBr".into(),
        url: "https://huggingface.co/eraldohug/Paradee-8M-PtBr".into(),
    };
    let voices = cfg
        .voices
        .iter()
        .filter_map(|name| {
            let (_, desc) = voice_spec(name)?;
            Some(TtsVoice {
                name: name.clone(),
                attribution: attribution.clone(),
                installed: true,
                description: Some(desc.to_string()),
                version: Some(REV.to_string()),
                languages: vec!["pt-BR".to_string()],
                speakers: None,
            })
        })
        .collect();
    Info {
        asr: vec![],
        tts: vec![TtsProgram {
            name: "wyoming-paradee".into(),
            attribution,
            installed: true,
            description: Some("Paradee-8M pt-BR text-to-speech (ONNX Runtime + espeak-ng)".into()),
            version: Some(env!("CARGO_PKG_VERSION").into()),
            voices,
            supports_synthesize_streaming: false,
        }],
    }
}

fn is_pt_language(tag: &str) -> bool {
    let normalized = tag.trim().to_ascii_lowercase().replace('_', "-");
    normalized == "pt" || normalized == "pt-br"
}

impl Handler {
    pub fn connection_handler(self: &Arc<Self>) -> ConnectionHandler {
        let me = self.clone();
        Arc::new(move |stream| {
            let me = me.clone();
            Box::pin(async move {
                me.handle(stream).await;
            })
        })
    }

    async fn handle(&self, stream: TcpStream) {
        let (read_half, mut write_half) = stream.into_split();
        let mut reader = tokio::io::BufReader::new(read_half);
        loop {
            let event =
                match read_event_timeout(&mut reader, &self.cfg.limits, self.cfg.request_timeout)
                    .await
                {
                    Ok(Some(ev)) => ev,
                    Ok(None) => break,
                    Err(ProtocolError::ConnectionClosed) => break,
                    Err(ProtocolError::Io(_)) => break,
                    Err(e) => {
                        let _ = write_event(
                            &mut write_half,
                            &error_event(&format!("malformed request: {e}"), "invalid_request"),
                        )
                        .await;
                        break;
                    }
                };

            match event.type_.as_str() {
                TYPE_DESCRIBE => {
                    if write_event(&mut write_half, &info_event(&self.cfg.info))
                        .await
                        .is_err()
                    {
                        break;
                    }
                }
                TYPE_SYNTHESIZE => {
                    let syn = match Synthesize::from_event(&event) {
                        Ok(s) => s,
                        Err(e) => {
                            if write_event(
                                &mut write_half,
                                &error_event(
                                    &format!("invalid synthesize request: {e}"),
                                    "invalid_request",
                                ),
                            )
                            .await
                            .is_err()
                            {
                                break;
                            }
                            continue;
                        }
                    };
                    if let Some(fmt) = &syn.text_format
                        && !fmt.eq_ignore_ascii_case("text")
                    {
                        if write_event(
                            &mut write_half,
                            &error_event(
                                &format!(
                                    "unsupported text_format {fmt:?}; only \"text\" is supported"
                                ),
                                "unsupported_text_format",
                            ),
                        )
                        .await
                        .is_err()
                        {
                            break;
                        }
                        continue;
                    }
                    let voice = match &syn.voice {
                        Some(v) if v.name.is_some() => v.name.clone(),
                        Some(v) if v.language.is_some() => {
                            let lang = v.language.as_deref().unwrap_or_default();
                            if is_pt_language(lang) {
                                None
                            } else {
                                if write_event(
                                    &mut write_half,
                                    &error_event(
                                        &format!("unsupported language {lang:?}; this service speaks pt-BR"),
                                        "unsupported_language",
                                    ),
                                )
                                .await
                                .is_err()
                                {
                                    break;
                                }
                                continue;
                            }
                        }
                        _ => None,
                    };
                    let req = SynthRequest {
                        text: syn.text,
                        voice,
                        speed: self.cfg.speed,
                    };
                    let result = self.queue.submit(req, self.cfg.queue_timeout).await;
                    let (outcome, err) = match result {
                        Ok(Ok(outcome)) => (Some(outcome), None),
                        Ok(Err(e)) => (None, Some((e.code, e.message))),
                        Err(QueueError::Busy) => (
                            None,
                            Some(("busy", "inference queue is full; retry later".to_string())),
                        ),
                        Err(QueueError::Timeout) => (
                            None,
                            Some(("timeout", "inference did not complete in time".to_string())),
                        ),
                        Err(QueueError::Closed) => (
                            None,
                            Some(("unavailable", "inference worker unavailable".to_string())),
                        ),
                    };
                    if let Some((code, message)) = err {
                        if write_event(&mut write_half, &error_event(&message, code))
                            .await
                            .is_err()
                        {
                            break;
                        }
                        continue;
                    }
                    let outcome = outcome.expect("outcome present when no error");
                    if !self.stream_audio(&mut write_half, &outcome).await {
                        break;
                    }
                }
                // Streaming-input events are ignored (supports_synthesize_streaming = false).
                wyoming_protocol::TYPE_SYNTHESIZE_START
                | wyoming_protocol::TYPE_SYNTHESIZE_CHUNK
                | wyoming_protocol::TYPE_SYNTHESIZE_STOP
                | wyoming_protocol::TYPE_SYNTHESIZE_STOPPED => continue,
                _ => continue,
            }
        }
    }

    /// Send audio-start, audio-chunk(s), audio-stop. Returns false if the client went away.
    async fn stream_audio(
        &self,
        writer: &mut tokio::net::tcp::OwnedWriteHalf,
        outcome: &SynthOutcome,
    ) -> bool {
        let format = AudioFormat {
            rate: outcome.sample_rate,
            width: 2,
            channels: 1,
        };
        let start = AudioStart {
            format,
            timestamp: None,
        };
        if write_event(writer, &start.to_event()).await.is_err() {
            return false;
        }
        let chunk_bytes =
            self.cfg.chunk_samples.max(1) * format.width as usize * format.channels as usize;
        for slice in outcome.pcm.chunks(chunk_bytes) {
            let chunk = AudioChunk {
                format,
                audio: slice.to_vec(),
                timestamp: None,
            };
            if write_event(writer, &chunk.to_event()).await.is_err() {
                return false;
            }
        }
        write_event(writer, &wyoming_protocol::audio_stop_event(None))
            .await
            .is_ok()
    }
}
