//! Protocol tests for wyoming-paradee using a mock inference worker (no models required).

use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncWriteExt, BufReader, ReadHalf, WriteHalf};
use tokio::net::{TcpListener, TcpStream};
use wyoming_common::healthcheck;
use wyoming_common::queue::InferenceQueue;
use wyoming_common::server::{ServerConfig, serve_with_shutdown};
use wyoming_paradee::config::Config;
use wyoming_paradee::engine::{EngineError, SynthOutcome, SynthRequest};
use wyoming_paradee::handler::{Handler, HandlerConfig, build_info};
use wyoming_protocol::{
    AudioChunk, AudioStart, Event, Limits, TYPE_AUDIO_START, TYPE_AUDIO_STOP, TYPE_ERROR,
    TYPE_INFO, describe_event, read_event, write_event,
};

fn test_config() -> Config {
    Config {
        bind: "127.0.0.1:0".parse().unwrap(),
        models_dir: "unused".into(),
        voices: vec!["pf_dora".into(), "pm_alex".into()],
        default_voice: "pf_dora".into(),
        speed: 1.0,
        threads: 1,
        max_connections: 4,
        request_timeout: Duration::from_secs(5),
        queue_depth: 4,
        queue_timeout: Duration::from_millis(300),
        max_text_chars: 100,
        chunk_samples: 100,
        max_audio_bytes: 4 * 1024 * 1024,
    }
}

fn outcome(samples: usize) -> SynthOutcome {
    let mut pcm = Vec::with_capacity(samples * 2);
    for i in 0..samples {
        pcm.extend_from_slice(&((i % 1000) as i16).to_le_bytes());
    }
    SynthOutcome {
        pcm,
        sample_rate: 24000,
        dropped_chars: 0,
    }
}

fn mock_worker(req: SynthRequest) -> Result<SynthOutcome, EngineError> {
    match req.text.as_str() {
        "fail" => Err(EngineError::new("inference_failed", "mock failure")),
        "slow" => {
            std::thread::sleep(Duration::from_millis(600));
            Ok(outcome(1000))
        }
        _ => Ok(outcome(4096)),
    }
}

struct Server {
    addr: std::net::SocketAddr,
    _task: tokio::task::JoinHandle<Result<(), std::io::Error>>,
}

async fn spawn_server() -> Server {
    let cfg = test_config();
    let info = build_info(&cfg);
    let queue = Arc::new(InferenceQueue::spawn(cfg.queue_depth, mock_worker));
    let handler = Arc::new(Handler {
        cfg: HandlerConfig {
            info,
            chunk_samples: cfg.chunk_samples,
            request_timeout: cfg.request_timeout,
            queue_timeout: cfg.queue_timeout,
            limits: Limits::default(),
            speed: cfg.speed,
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

fn synth_event(text: &str) -> Event {
    Event::new("synthesize").with_data("text", serde_json::Value::String(text.to_string()))
}

async fn collect_synthesis(client: &mut Client) -> (AudioStart, Vec<u8>) {
    let start_ev = client.recv().await;
    assert_eq!(start_ev.type_, TYPE_AUDIO_START);
    let start = AudioStart::from_event(&start_ev).unwrap();
    let mut pcm = Vec::new();
    loop {
        let ev = client.recv().await;
        if ev.type_ == TYPE_AUDIO_STOP {
            break;
        }
        assert_eq!(ev.type_, "audio-chunk", "unexpected {ev:?}");
        let chunk = AudioChunk::from_event(&ev).unwrap();
        assert_eq!(chunk.format, start.format);
        pcm.extend_from_slice(&chunk.audio);
    }
    (start, pcm)
}

#[tokio::test]
async fn describe_advertises_tts_voices_and_pt_br() {
    let srv = spawn_server().await;
    let mut c = Client::connect(srv.addr).await;
    c.send(&describe_event()).await;
    let ev = c.recv().await;
    assert_eq!(ev.type_, TYPE_INFO);
    let tts = ev.data.get("tts").unwrap().as_array().unwrap();
    assert_eq!(tts.len(), 1);
    assert_eq!(tts[0]["name"], "wyoming-paradee");
    assert_eq!(tts[0]["supports_synthesize_streaming"], false);
    let voices = tts[0]["voices"].as_array().unwrap();
    let names: Vec<&str> = voices.iter().map(|v| v["name"].as_str().unwrap()).collect();
    assert_eq!(names, vec!["pf_dora", "pm_alex"]);
    for v in voices {
        assert_eq!(v["languages"], serde_json::json!(["pt-BR"]));
        assert_eq!(v["installed"], true);
    }
    assert_eq!(ev.data["asr"], serde_json::json!([]));
    assert!(healthcheck::probe(srv.addr, "tts").await.is_ok());
    assert!(healthcheck::probe(srv.addr, "asr").await.is_err());
}

#[tokio::test]
async fn synthesize_streams_audio_with_correct_metadata() {
    let srv = spawn_server().await;
    let mut c = Client::connect(srv.addr).await;
    c.send(
        &synth_event("Acenda a luz da sala.")
            .with_data("voice", serde_json::json!({"name": "pf_dora"})),
    )
    .await;
    let (start, pcm) = collect_synthesis(&mut c).await;
    assert_eq!(start.format.rate, 24000);
    assert_eq!(start.format.width, 2);
    assert_eq!(start.format.channels, 1);
    assert_eq!(pcm.len(), 4096 * 2);
}

#[tokio::test]
async fn sequential_requests_on_one_connection() {
    let srv = spawn_server().await;
    let mut c = Client::connect(srv.addr).await;
    for _ in 0..3 {
        c.send(&synth_event("bom dia")).await;
        let (_, pcm) = collect_synthesis(&mut c).await;
        assert_eq!(pcm.len(), 8192);
    }
    c.send(&describe_event()).await;
    assert_eq!(c.recv().await.type_, TYPE_INFO);
}

#[tokio::test]
async fn errors_keep_connection_usable() {
    let srv = spawn_server().await;
    let mut c = Client::connect(srv.addr).await;

    c.send(&synth_event("fail")).await;
    let ev = c.recv().await;
    assert_eq!(ev.type_, TYPE_ERROR);
    assert_eq!(ev.str_field("code"), Some("inference_failed"));

    c.send(
        &Event::new("synthesize")
            .with_data("text", "olá".into())
            .with_data("text_format", "ssml".into()),
    )
    .await;
    let ev = c.recv().await;
    assert_eq!(ev.type_, TYPE_ERROR);
    assert_eq!(ev.str_field("code"), Some("unsupported_text_format"));

    c.send(&synth_event("olá").with_data("voice", serde_json::json!({"language": "en-US"})))
        .await;
    let ev = c.recv().await;
    assert_eq!(ev.type_, TYPE_ERROR);
    assert_eq!(ev.str_field("code"), Some("unsupported_language"));

    c.send(&Event::new("synthesize")).await;
    let ev = c.recv().await;
    assert_eq!(ev.type_, TYPE_ERROR);
    assert_eq!(ev.str_field("code"), Some("invalid_request"));

    // Still usable after all those errors.
    c.send(&synth_event("tudo bem")).await;
    let (_, pcm) = collect_synthesis(&mut c).await;
    assert_eq!(pcm.len(), 8192);
}

#[tokio::test]
async fn inference_timeout_returns_error() {
    let srv = spawn_server().await;
    let mut c = Client::connect(srv.addr).await;
    c.send(&synth_event("slow")).await;
    let ev = c.recv().await;
    assert_eq!(ev.type_, TYPE_ERROR);
    assert_eq!(ev.str_field("code"), Some("timeout"));
}

#[tokio::test]
async fn malformed_and_oversized_requests_get_error_and_close() {
    let srv = spawn_server().await;

    let mut c = Client::connect(srv.addr).await;
    c.writer.write_all(b"{not json}\n").await.unwrap();
    c.writer.flush().await.unwrap();
    let ev = c.recv().await;
    assert_eq!(ev.type_, TYPE_ERROR);
    assert_eq!(ev.str_field("code"), Some("invalid_request"));
    assert!(
        c.recv_opt().await.is_none(),
        "connection should close after protocol error"
    );

    let mut c = Client::connect(srv.addr).await;
    c.writer
        .write_all(b"{\"type\":\"audio-chunk\",\"payload_length\":999999999}\n")
        .await
        .unwrap();
    c.writer.flush().await.unwrap();
    let ev = c.recv().await;
    assert_eq!(ev.type_, TYPE_ERROR);
    assert_eq!(ev.str_field("code"), Some("invalid_request"));
    assert!(c.recv_opt().await.is_none());
}

#[tokio::test]
async fn unknown_events_are_ignored_and_disconnect_is_harmless() {
    let srv = spawn_server().await;
    let mut c = Client::connect(srv.addr).await;
    for t in [
        "transcript-start",
        "synthesize-start",
        "synthesize-chunk",
        "synthesize-stop",
        "nope",
    ] {
        c.send(&Event::new(t)).await;
    }
    c.send(&describe_event()).await;
    assert_eq!(c.recv().await.type_, TYPE_INFO);

    // Disconnect mid-synthesis must not take the server down.
    c.send(&synth_event("olá")).await;
    let _ = c.recv().await; // audio-start
    drop(c);
    let mut c2 = Client::connect(srv.addr).await;
    c2.send(&describe_event()).await;
    assert_eq!(c2.recv().await.type_, TYPE_INFO);
}

#[tokio::test]
async fn concurrent_connections_all_succeed() {
    let srv = spawn_server().await;
    let addr = srv.addr;
    let mut tasks = Vec::new();
    for _ in 0..4 {
        tasks.push(tokio::spawn(async move {
            let mut c = Client::connect(addr).await;
            c.send(&synth_event("olá")).await;
            let (_, pcm) = collect_synthesis(&mut c).await;
            assert_eq!(pcm.len(), 8192);
        }));
    }
    for t in tasks {
        t.await.unwrap();
    }
}
