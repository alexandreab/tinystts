//! Wyoming STT request handler (stream state machine + transcript replies).

use crate::audio::{self, Converter};
use crate::engine::{
    EngineError, Language, TranscribeOutcome, TranscribeRequest, resolve_language_in,
};
use std::sync::Arc;
use std::time::Duration;
use tokio::net::TcpStream;
use wyoming_common::queue::{InferenceQueue, QueueError};
use wyoming_common::read_event_timeout;
use wyoming_common::server::ConnectionHandler;
use wyoming_protocol::{
    AsrModel, AsrProgram, Attribution, AudioChunk, AudioFormat, AudioStart, Info, Limits,
    ProtocolError, TYPE_AUDIO_CHUNK, TYPE_AUDIO_START, TYPE_AUDIO_STOP, TYPE_DESCRIBE,
    TYPE_TRANSCRIBE, Transcribe, error_event, info_event, transcript_event, write_event,
};

pub type WorkerResult = Result<TranscribeOutcome, EngineError>;

#[derive(Debug, Clone)]
pub struct HandlerConfig {
    pub info: Info,
    pub request_timeout: Duration,
    pub queue_timeout: Duration,
    pub limits: Limits,
    pub languages: Vec<Language>,
    pub default_code: String,
    pub max_audio_samples: usize,
}

pub struct Handler {
    pub cfg: HandlerConfig,
    pub queue: Arc<InferenceQueue<TranscribeRequest, WorkerResult>>,
}

/// Build the advertised `info` payload for this service instance.
pub fn build_info(languages: &[Language]) -> Info {
    const REV: &str = "0b8ad96c";
    let program_attr = Attribution {
        name: "dkaraush/tinyasr".into(),
        url: "https://github.com/dkaraush/tinyasr".into(),
    };
    let model_attr = Attribution {
        name: "TelegramMessenger/TinyASR".into(),
        url: "https://huggingface.co/TelegramMessenger/TinyASR".into(),
    };
    let tags: Vec<String> = languages.iter().map(|l| l.tag.clone()).collect();
    Info {
        asr: vec![AsrProgram {
            name: "wyoming-tinyasr".into(),
            attribution: program_attr,
            installed: true,
            description: Some("TinyASR INT4 on-device speech recognition".into()),
            version: Some(env!("CARGO_PKG_VERSION").into()),
            models: vec![AsrModel {
                name: "tinyasr-en-es-it-pt".into(),
                attribution: model_attr,
                installed: true,
                description: Some("TinyASR multilingual en/es/it/pt (int4)".into()),
                version: Some(REV.into()),
                languages: tags,
            }],
            supports_transcript_streaming: false,
            requires_external_vad: true,
            prefers_auto_gain_enabled: false,
            prefers_noise_reduction_enabled: false,
        }],
        tts: vec![],
    }
}

enum State {
    Idle,
    AwaitStart {
        lang_code: String,
        lang_tag: String,
    },
    Receiving {
        lang_code: String,
        lang_tag: String,
        format: AudioFormat,
        converter: Converter,
        samples: Vec<f32>,
    },
}

async fn send_error(
    writer: &mut tokio::net::tcp::OwnedWriteHalf,
    message: &str,
    code: &str,
) -> bool {
    write_event(writer, &error_event(message, code))
        .await
        .is_ok()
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
        let mut state = State::Idle;

        loop {
            let event =
                match read_event_timeout(&mut reader, &self.cfg.limits, self.cfg.request_timeout)
                    .await
                {
                    Ok(Some(ev)) => ev,
                    Ok(None) => break,
                    Err(ProtocolError::ConnectionClosed) | Err(ProtocolError::Io(_)) => break,
                    Err(e) => {
                        let _ = send_error(
                            &mut write_half,
                            &format!("malformed request: {e}"),
                            "invalid_request",
                        )
                        .await;
                        break;
                    }
                };

            match event.type_.as_str() {
                TYPE_DESCRIBE => {
                    if matches!(state, State::Idle) {
                        if write_event(&mut write_half, &info_event(&self.cfg.info))
                            .await
                            .is_err()
                        {
                            break;
                        }
                    } else {
                        let _ = send_error(
                            &mut write_half,
                            "unexpected 'describe' during audio stream",
                            "unexpected_event",
                        )
                        .await;
                        break;
                    }
                }
                TYPE_TRANSCRIBE => {
                    if !matches!(state, State::Idle) {
                        let _ = send_error(
                            &mut write_half,
                            "unexpected 'transcribe' while another request is in progress",
                            "unexpected_event",
                        )
                        .await;
                        break;
                    }
                    let req = match Transcribe::from_event(&event) {
                        Ok(r) => r,
                        Err(e) => {
                            if !send_error(
                                &mut write_half,
                                &format!("invalid transcribe request: {e}"),
                                "invalid_request",
                            )
                            .await
                            {
                                break;
                            }
                            continue;
                        }
                    };
                    match resolve_language_in(
                        &self.cfg.languages,
                        &self.cfg.default_code,
                        req.language.as_deref(),
                    ) {
                        Ok((code, tag)) => {
                            state = State::AwaitStart {
                                lang_code: code,
                                lang_tag: tag,
                            };
                        }
                        Err(e) => {
                            if !send_error(&mut write_half, &e.message, e.code).await {
                                break;
                            }
                        }
                    }
                }
                TYPE_AUDIO_START => {
                    let previous = std::mem::replace(&mut state, State::Idle);
                    let State::AwaitStart {
                        lang_code,
                        lang_tag,
                    } = previous
                    else {
                        let msg = if matches!(previous, State::Receiving { .. }) {
                            "unexpected 'audio-start' during audio stream"
                        } else {
                            "received 'audio-start' without a preceding 'transcribe'"
                        };
                        let _ = send_error(&mut write_half, msg, "unexpected_event").await;
                        break;
                    };
                    let start = match AudioStart::from_event(&event) {
                        Ok(s) => s,
                        Err(e) => {
                            if !send_error(
                                &mut write_half,
                                &format!("invalid audio-start: {e}"),
                                "invalid_request",
                            )
                            .await
                            {
                                break;
                            }
                            continue;
                        }
                    };
                    if let Err(e) = audio::validate_format(start.format) {
                        if !send_error(&mut write_half, &e.message, e.code).await {
                            break;
                        }
                        continue;
                    }
                    let converter = Converter::new(start.format, self.cfg.max_audio_samples);
                    state = State::Receiving {
                        lang_code,
                        lang_tag,
                        format: start.format,
                        converter,
                        samples: Vec::new(),
                    };
                }
                TYPE_AUDIO_CHUNK => {
                    let chunk = match AudioChunk::from_event(&event) {
                        Ok(c) => c,
                        Err(e) => {
                            let _ = send_error(
                                &mut write_half,
                                &format!("invalid audio-chunk: {e}"),
                                "invalid_request",
                            )
                            .await;
                            break;
                        }
                    };
                    let State::Receiving {
                        format,
                        converter,
                        samples,
                        ..
                    } = &mut state
                    else {
                        let _ = send_error(
                            &mut write_half,
                            "received 'audio-chunk' outside of an audio stream",
                            "unexpected_event",
                        )
                        .await;
                        break;
                    };
                    if chunk.format != *format {
                        let _ = send_error(
                            &mut write_half,
                            "audio-chunk format differs from audio-start (rate/width/channels must stay constant)",
                            "format_changed",
                        )
                        .await;
                        break;
                    }
                    if let Err(e) = converter.push(&chunk.audio, samples) {
                        let _ = send_error(&mut write_half, &e.message, e.code).await;
                        break;
                    }
                }
                TYPE_AUDIO_STOP => {
                    let previous = std::mem::replace(&mut state, State::Idle);
                    let State::Receiving {
                        lang_code,
                        lang_tag,
                        converter,
                        samples,
                        ..
                    } = previous
                    else {
                        let _ = send_error(
                            &mut write_half,
                            "received 'audio-stop' outside of an audio stream",
                            "unexpected_event",
                        )
                        .await;
                        break;
                    };
                    if let Err(e) = converter.finish() {
                        if !send_error(&mut write_half, &e.message, e.code).await {
                            break;
                        }
                        continue;
                    }
                    let req = TranscribeRequest {
                        pcm: samples,
                        lang_code,
                    };
                    match self.queue.submit(req, self.cfg.queue_timeout).await {
                        Ok(Ok(outcome)) => {
                            let reply = transcript_event(&outcome.text, Some(&lang_tag));
                            if write_event(&mut write_half, &reply).await.is_err() {
                                break;
                            }
                        }
                        Ok(Err(e)) => {
                            if !send_error(&mut write_half, &e.message, e.code).await {
                                break;
                            }
                        }
                        Err(QueueError::Busy) => {
                            if !send_error(
                                &mut write_half,
                                "inference queue is full; retry later",
                                "busy",
                            )
                            .await
                            {
                                break;
                            }
                        }
                        Err(QueueError::Timeout) => {
                            if !send_error(
                                &mut write_half,
                                "inference did not complete in time",
                                "timeout",
                            )
                            .await
                            {
                                break;
                            }
                        }
                        Err(QueueError::Closed) => {
                            if !send_error(
                                &mut write_half,
                                "inference worker unavailable",
                                "unavailable",
                            )
                            .await
                            {
                                break;
                            }
                        }
                    }
                }
                _ => {
                    if !matches!(state, State::Idle) {
                        let _ = send_error(
                            &mut write_half,
                            "unexpected event during audio stream",
                            "unexpected_event",
                        )
                        .await;
                        break;
                    }
                    // Unknown/unsupported events while idle are ignored.
                }
            }
        }
    }
}
