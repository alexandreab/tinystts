//! Protocol tests for wyoming-tinyasr using a mock inference worker (no models required).

use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncWriteExt, BufReader, ReadHalf, WriteHalf};
use tokio::net::{TcpListener, TcpStream};
use wyoming_common::healthcheck;
use wyoming_common::queue::InferenceQueue;
use wyoming_common::server::{ServerConfig, serve_with_shutdown};
use wyoming_protocol::{
    AudioChunk, AudioFormat, AudioStart, Event, Limits, TYPE_ERROR, TYPE_INFO, TYPE_TRANSCRIPT,
    describe_event, read_event, write_event,
};
use wyoming_tinyasr::config::Config;
use wyoming_tinyasr::engine::{EngineError, Language, TranscribeOutcome, TranscribeRequest};
use wyoming_tinyasr::handler::{Handler, HandlerConfig, build_info};

fn test_config() -> Config {
    Config {
        bind: "127.0.0.1:0".parse().unwrap(),
        models_dir: "unused".into(),
        language: "pt-BR".into(),
        threads: 1,
        beam: 4,
        max_connections: 4,
        request_timeout: Duration::from_secs(5),
        queue_depth: 4,
        queue_timeout: Duration::from_millis(300),
        max_audio_seconds: 60,
    }
}

fn test_languages() -> Vec<Language> {
    vec![
        Language {
            code: "en".into(),
            tag: "en-US".into(),
        },
        Language {
            code: "es".into(),
            tag: "es-ES".into(),
        },
        Language {
            code: "it".into(),
            tag: "it-IT".into(),
        },
        Language {
            code: "pt".into(),
            tag: "pt-BR".into(),
        },
    ]
}

fn mock_worker(req: TranscribeRequest) -> Result<TranscribeOutcome, EngineError> {
    if req.pcm.first().is_some_and(|&x| x < -0.99) {
        return Err(EngineError::new("inference_failed", "mock failure"));
    }
    if req.pcm.len() > 50_000 {
        std::thread::sleep(Duration::from_millis(600));
    }
    Ok(TranscribeOutcome {
        text: format!("samples={} lang={}", req.pcm.len(), req.lang_code),
    })
}

struct Server {
    addr: std::net::SocketAddr,
    _task: tokio::task::JoinHandle<Result<(), std::io::Error>>,
}

async fn spawn_server_with(max_audio_samples: usize) -> Server {
    let cfg = test_config();
    let languages = test_languages();
    let info = build_info(&languages);
    let queue = Arc::new(InferenceQueue::spawn(cfg.queue_depth, mock_worker));
    let handler = Arc::new(Handler {
        cfg: HandlerConfig {
            info,
            request_timeout: cfg.request_timeout,
            queue_timeout: cfg.queue_timeout,
            limits: Limits::default(),
            languages,
            default_code: "pt".into(),
            max_audio_samples,
        },
        queue,
    });
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let task = tokio::spawn(serve_with_shutdown(
        listener,
        ServerConfig {
            max_connections: 4,
            request_timeout: cfg.request_timeout,
            shutdown_grace: Duration::from_millis(200),
        },
        handler.connection_handler(),
        std::future::pending::<()>(),
    ));
    Server { addr, _task: task }
}

async fn spawn_server() -> Server {
    spawn_server_with(16000 * 60).await
}

struct Client {
    reader: BufReader<ReadHalf<TcpStream>>,
    writer: WriteHalf<TcpStream>,
}

impl Client {
    async fn connect(addr: std::net::SocketAddr) -> Self {
        let stream = TcpStream::connect(addr).await.unwrap();
        let (r, w) = tokio::io::split(stream);
        Client {
            reader: BufReader::new(r),
            writer: w,
        }
    }

    async fn send(&mut self, event: &Event) {
        write_event(&mut self.writer, event).await.unwrap();
    }

    async fn recv(&mut self) -> Event {
        tokio::time::timeout(
            Duration::from_secs(5),
            read_event(&mut self.reader, &Limits::default()),
        )
        .await
        .expect("timeout waiting for event")
        .expect("protocol error")
        .expect("eof")
    }

    async fn recv_opt(&mut self) -> Option<Event> {
        tokio::time::timeout(
            Duration::from_secs(2),
            read_event(&mut self.reader, &Limits::default()),
        )
        .await
        .expect("timeout")
        .ok()
        .flatten()
    }
}

fn transcribe_event(language: Option<&str>) -> Event {
    let mut e = Event::new("transcribe");
    if let Some(lang) = language {
        e.data.insert("language".into(), lang.into());
    }
    e
}

fn audio_start_event(rate: u32, width: u16, channels: u16) -> Event {
    AudioStart {
        format: AudioFormat {
            rate,
            width,
            channels,
        },
        timestamp: None,
    }
    .to_event()
}

fn audio_chunk_event(rate: u32, width: u16, channels: u16, payload: &[u8]) -> Event {
    AudioChunk {
        format: AudioFormat {
            rate,
            width,
            channels,
        },
        audio: payload.to_vec(),
        timestamp: None,
    }
    .to_event()
}

fn audio_stop_event() -> Event {
    wyoming_protocol::audio_stop_event(None)
}

async fn send_audio_pipeline(c: &mut Client, language: Option<&str>, pcm: &[u8]) {
    c.send(&transcribe_event(language)).await;
    c.send(&audio_start_event(16000, 2, 1)).await;
    // split mid-sample to exercise carryover across chunks
    let split = pcm.len().min(3);
    if split > 0 {
        c.send(&audio_chunk_event(16000, 2, 1, &pcm[..split])).await;
    }
    if pcm.len() > split {
        c.send(&audio_chunk_event(16000, 2, 1, &pcm[split..])).await;
    }
    c.send(&audio_stop_event()).await;
}

#[tokio::test]
async fn describe_advertises_pt_br_model() {
    let srv = spawn_server().await;
    let mut c = Client::connect(srv.addr).await;
    c.send(&describe_event()).await;
    let ev = c.recv().await;
    assert_eq!(ev.type_, TYPE_INFO);
    let asr = ev.data.get("asr").unwrap().as_array().unwrap();
    assert_eq!(asr.len(), 1);
    assert_eq!(asr[0]["name"], "wyoming-tinyasr");
    assert_eq!(asr[0]["requires_external_vad"], true);
    assert_eq!(asr[0]["supports_transcript_streaming"], false);
    assert_eq!(asr[0]["prefers_auto_gain_enabled"], false);
    assert_eq!(asr[0]["prefers_noise_reduction_enabled"], false);
    let languages = asr[0]["models"][0]["languages"].as_array().unwrap();
    let tags: Vec<&str> = languages.iter().map(|v| v.as_str().unwrap()).collect();
    assert!(tags.contains(&"pt-BR"), "{tags:?}");
    assert_eq!(asr[0]["models"][0]["installed"], true);
    assert_eq!(ev.data["tts"], serde_json::json!([]));
    assert!(healthcheck::probe(srv.addr, "asr").await.is_ok());
    assert!(healthcheck::probe(srv.addr, "tts").await.is_err());
}

#[tokio::test]
async fn transcribe_flow_returns_transcript_with_language() {
    let srv = spawn_server().await;
    let mut c = Client::connect(srv.addr).await;
    // 1600 samples s16le = 3200 bytes
    let pcm = vec![0u8; 3200];
    send_audio_pipeline(&mut c, Some("pt-BR"), &pcm).await;
    let ev = c.recv().await;
    assert_eq!(ev.type_, TYPE_TRANSCRIPT);
    assert_eq!(ev.str_field("text"), Some("samples=1600 lang=pt"));
    assert_eq!(ev.str_field("language"), Some("pt-BR"));
}

#[tokio::test]
async fn language_mapping_variants() {
    let srv = spawn_server().await;
    let mut c = Client::connect(srv.addr).await;

    for (requested, expected_text, expected_tag) in [
        (None, "samples=2 lang=pt", "pt-BR"),
        (Some("PT_br"), "samples=2 lang=pt", "pt-BR"),
        (Some("pt"), "samples=2 lang=pt", "pt-BR"),
        (Some("en"), "samples=2 lang=en", "en-US"),
        (Some("en-GB"), "samples=2 lang=en", "en-US"),
    ] {
        send_audio_pipeline(&mut c, requested, &[0u8; 4]).await;
        let ev = c.recv().await;
        assert_eq!(ev.type_, TYPE_TRANSCRIPT, "requested {requested:?}");
        assert_eq!(ev.str_field("text"), Some(expected_text));
        assert_eq!(ev.str_field("language"), Some(expected_tag));
    }

    // Unsupported language -> error, connection stays usable.
    c.send(&transcribe_event(Some("fr-FR"))).await;
    let ev = c.recv().await;
    assert_eq!(ev.type_, TYPE_ERROR);
    assert_eq!(ev.str_field("code"), Some("unsupported_language"));
    send_audio_pipeline(&mut c, Some("pt-BR"), &[0u8; 4]).await;
    assert_eq!(c.recv().await.type_, TYPE_TRANSCRIPT);
}

#[tokio::test]
async fn empty_audio_and_u8_stereo_formats() {
    let srv = spawn_server().await;
    let mut c = Client::connect(srv.addr).await;

    c.send(&transcribe_event(None)).await;
    c.send(&audio_start_event(16000, 2, 1)).await;
    c.send(&audio_stop_event()).await;
    let ev = c.recv().await;
    assert_eq!(ev.str_field("text"), Some("samples=0 lang=pt"));

    // u8 stereo 2 frames -> 2 samples
    c.send(&transcribe_event(None)).await;
    c.send(&audio_start_event(16000, 1, 2)).await;
    c.send(&audio_chunk_event(16000, 1, 2, &[128, 128, 128, 128]))
        .await;
    c.send(&audio_stop_event()).await;
    let ev = c.recv().await;
    assert_eq!(ev.str_field("text"), Some("samples=2 lang=pt"));
}

#[tokio::test]
async fn unsupported_format_is_rejected_but_connection_survives() {
    let srv = spawn_server().await;
    let mut c = Client::connect(srv.addr).await;

    c.send(&transcribe_event(None)).await;
    c.send(&audio_start_event(48000, 2, 1)).await;
    let ev = c.recv().await;
    assert_eq!(ev.type_, TYPE_ERROR);
    assert_eq!(ev.str_field("code"), Some("unsupported_audio_format"));

    c.send(&transcribe_event(None)).await;
    c.send(&audio_start_event(16000, 4, 1)).await;
    let ev = c.recv().await;
    assert_eq!(ev.str_field("code"), Some("unsupported_audio_format"));

    send_audio_pipeline(&mut c, None, &[0u8; 4]).await;
    assert_eq!(c.recv().await.type_, TYPE_TRANSCRIPT);
}

#[tokio::test]
async fn protocol_violations_close_with_error() {
    let srv = spawn_server().await;

    // audio-start without transcribe
    let mut c = Client::connect(srv.addr).await;
    c.send(&audio_start_event(16000, 2, 1)).await;
    let ev = c.recv().await;
    assert_eq!(ev.type_, TYPE_ERROR);
    assert_eq!(ev.str_field("code"), Some("unexpected_event"));
    assert!(c.recv_opt().await.is_none());

    // format change mid-stream
    let mut c = Client::connect(srv.addr).await;
    c.send(&transcribe_event(None)).await;
    c.send(&audio_start_event(16000, 2, 1)).await;
    c.send(&audio_chunk_event(16000, 1, 1, &[1, 2])).await;
    let ev = c.recv().await;
    assert_eq!(ev.type_, TYPE_ERROR);
    assert_eq!(ev.str_field("code"), Some("format_changed"));
    assert!(c.recv_opt().await.is_none());

    // transcribe while streaming
    let mut c = Client::connect(srv.addr).await;
    c.send(&transcribe_event(None)).await;
    c.send(&audio_start_event(16000, 2, 1)).await;
    c.send(&transcribe_event(None)).await;
    let ev = c.recv().await;
    assert_eq!(ev.str_field("code"), Some("unexpected_event"));

    // audio-chunk outside stream
    let mut c = Client::connect(srv.addr).await;
    c.send(&audio_chunk_event(16000, 2, 1, &[0, 0])).await;
    let ev = c.recv().await;
    assert_eq!(ev.str_field("code"), Some("unexpected_event"));

    // malformed JSON
    let mut c = Client::connect(srv.addr).await;
    c.writer.write_all(b"not json\n").await.unwrap();
    c.writer.flush().await.unwrap();
    let ev = c.recv().await;
    assert_eq!(ev.type_, TYPE_ERROR);
    assert_eq!(ev.str_field("code"), Some("invalid_request"));
    assert!(c.recv_opt().await.is_none());

    // audio-start missing fields
    let mut c = Client::connect(srv.addr).await;
    c.send(&transcribe_event(None)).await;
    c.send(&Event::new("audio-start").with_data("rate", 16000.into()))
        .await;
    let ev = c.recv().await;
    assert_eq!(ev.type_, TYPE_ERROR);
    assert_eq!(ev.str_field("code"), Some("invalid_request"));
}

#[tokio::test]
async fn audio_cap_and_inference_failure() {
    let srv = spawn_server_with(4).await;
    let mut c = Client::connect(srv.addr).await;
    c.send(&transcribe_event(None)).await;
    c.send(&audio_start_event(16000, 2, 1)).await;
    c.send(&audio_chunk_event(16000, 2, 1, &[0u8; 20])).await;
    let ev = c.recv().await;
    assert_eq!(ev.type_, TYPE_ERROR);
    assert_eq!(ev.str_field("code"), Some("audio_too_long"));

    let srv = spawn_server().await;
    let mut c = Client::connect(srv.addr).await;
    // first sample = -32768 -> mock inference failure
    send_audio_pipeline(&mut c, None, &[0x00, 0x80, 0, 0]).await;
    let ev = c.recv().await;
    assert_eq!(ev.type_, TYPE_ERROR);
    assert_eq!(ev.str_field("code"), Some("inference_failed"));
    // Connection still usable.
    send_audio_pipeline(&mut c, None, &[0u8; 4]).await;
    assert_eq!(c.recv().await.type_, TYPE_TRANSCRIPT);
}

#[tokio::test]
async fn sequential_concurrent_and_disconnect() {
    let srv = spawn_server().await;
    let mut c = Client::connect(srv.addr).await;
    for _ in 0..3 {
        send_audio_pipeline(&mut c, Some("pt-BR"), &[0u8; 4]).await;
        assert_eq!(c.recv().await.type_, TYPE_TRANSCRIPT);
    }
    drop(c);

    let addr = srv.addr;
    let mut tasks = Vec::new();
    for _ in 0..4 {
        tasks.push(tokio::spawn(async move {
            let mut c = Client::connect(addr).await;
            send_audio_pipeline(&mut c, Some("pt-BR"), &[0u8; 8]).await;
            let ev = c.recv().await;
            assert_eq!(ev.str_field("text"), Some("samples=4 lang=pt"));
        }));
    }
    for t in tasks {
        t.await.unwrap();
    }

    // Disconnect mid-stream.
    let mut c = Client::connect(addr).await;
    c.send(&transcribe_event(None)).await;
    c.send(&audio_start_event(16000, 2, 1)).await;
    c.send(&audio_chunk_event(16000, 2, 1, &[0u8; 8])).await;
    drop(c);
    let mut c2 = Client::connect(addr).await;
    c2.send(&describe_event()).await;
    assert_eq!(c2.recv().await.type_, TYPE_INFO);
}
