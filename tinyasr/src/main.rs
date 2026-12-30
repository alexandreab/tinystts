//! wyoming-tinyasr: Wyoming-compatible STT server using TinyASR.

use std::process::ExitCode;
use std::sync::Arc;
use wyoming_common::queue::InferenceQueue;
use wyoming_common::server::{ServerConfig, serve};
use wyoming_protocol::Limits;
use wyoming_tinyasr::config::Config;
use wyoming_tinyasr::engine::{Engine, TranscribeRequest};
use wyoming_tinyasr::handler::{Handler, HandlerConfig, build_info};

const SERVICE: &str = "tinyasr";

fn usage() -> &'static str {
    "Usage:\n  wyoming-tinyasr [--serve]\n  wyoming-tinyasr --fetch-models\n  wyoming-tinyasr --healthcheck\n  wyoming-tinyasr --probe file.wav [language]\n  wyoming-tinyasr --version"
}

/// Minimal RIFF/WAVE reader for 16 kHz mono 16-bit PCM files (probe helper).
#[allow(clippy::chunks_exact_to_as_chunks)]
fn read_wav_16k_mono_s16(path: &std::path::Path) -> Result<Vec<f32>, String> {
    let data = std::fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    if data.len() < 12 || &data[0..4] != b"RIFF" || &data[8..12] != b"WAVE" {
        return Err(format!("{} is not a RIFF/WAVE file", path.display()));
    }
    let mut pos = 12usize;
    let mut fmt: Option<(u16, u16, u32, u16)> = None; // (format, channels, rate, bits)
    let mut pcm: Option<&[u8]> = None;
    while pos + 8 <= data.len() {
        let id = &data[pos..pos + 4];
        let size = u32::from_le_bytes([data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]])
            as usize;
        let body_start = pos + 8;
        let body_end = body_start.saturating_add(size).min(data.len());
        match id {
            b"fmt " if size >= 16 => {
                let body = &data[body_start..body_end];
                let format = u16::from_le_bytes([body[0], body[1]]);
                let channels = u16::from_le_bytes([body[2], body[3]]);
                let rate = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
                let bits = u16::from_le_bytes([body[14], body[15]]);
                fmt = Some((format, channels, rate, bits));
            }
            b"data" => {
                pcm = Some(&data[body_start..body_end]);
            }
            _ => {}
        }
        pos = body_start + size + (size & 1);
        if fmt.is_some() && pcm.is_some() {
            break;
        }
    }
    let (format, channels, rate, bits) =
        fmt.ok_or_else(|| "WAV file has no fmt chunk".to_string())?;
    if format != 1 || channels != 1 || bits != 16 || rate != 16000 {
        return Err(format!(
            "unsupported WAV format in {}: format={format}, channels={channels}, rate={rate}, bits={bits} (need PCM 16 kHz mono 16-bit)",
            path.display()
        ));
    }
    let pcm = pcm.ok_or_else(|| "WAV file has no data chunk".to_string())?;
    let mut out = Vec::with_capacity(pcm.len() / 2);
    for pair in pcm.chunks_exact(2) {
        out.push(i16::from_le_bytes([pair[0], pair[1]]) as f32 / 32768.0);
    }
    Ok(out)
}

fn probe(engine: &mut Engine, path: &str, language: Option<&str>) -> Result<(), String> {
    let pcm = read_wav_16k_mono_s16(std::path::Path::new(path))?;
    let seconds = pcm.len() as f64 / 16000.0;
    let (code, _tag) = engine
        .resolve_language(language)
        .map_err(|e| format!("{}: {}", e.code, e.message))?;
    let start = std::time::Instant::now();
    let outcome = engine
        .transcribe(&pcm, &code)
        .map_err(|e| format!("transcription failed ({}): {}", e.code, e.message))?;
    let elapsed = start.elapsed().as_secs_f64();
    println!("transcript ({code}): {:?}", outcome.text);
    println!(
        "audio={seconds:.2}s inference={:.0}ms rtf={:.2}",
        elapsed * 1000.0,
        elapsed / seconds.max(1e-6)
    );
    Ok(())
}

#[tokio::main]
async fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("--version") => {
            println!("wyoming-tinyasr {}", env!("CARGO_PKG_VERSION"));
            return ExitCode::SUCCESS;
        }
        Some("--fetch-models") => {
            wyoming_common::init_logging("tinyasr");
            let models_dir = std::path::PathBuf::from(wyoming_common::config::env_string(
                "MODELS_DIR",
                "/models",
            ));
            return match wyoming_common::provision::fetch(SERVICE, &models_dir, 3) {
                Ok(results) => {
                    println!(
                        "models ready in {} ({} file(s))",
                        models_dir.display(),
                        results.len()
                    );
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("error: could not provision models: {e}");
                    ExitCode::from(1)
                }
            };
        }
        Some("--healthcheck") => {
            let port: u16 = match wyoming_common::config::env_parse("PORT", 10300u16) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("{e}");
                    return ExitCode::from(2);
                }
            };
            let addr = std::net::SocketAddr::from(([127, 0, 0, 1], port));
            return match wyoming_common::healthcheck::probe(addr, "asr").await {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("healthcheck failed: {e}");
                    ExitCode::from(1)
                }
            };
        }
        _ => {}
    }

    wyoming_common::init_logging("tinyasr");
    let cfg = match Config::from_env() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: invalid configuration: {e}");
            return ExitCode::from(2);
        }
    };

    if args.first().map(String::as_str) == Some("--probe") {
        if args.len() < 2 {
            eprintln!("{}", usage());
            return ExitCode::from(2);
        }
        let mut engine = match Engine::load(&cfg) {
            Ok(e) => e,
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::from(2);
            }
        };
        return match probe(&mut engine, &args[1], args.get(2).map(String::as_str)) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::from(1)
            }
        };
    }

    if let Some(other) = args.first()
        && other != "--serve"
    {
        eprintln!("unknown argument {other:?}\n\n{}", usage());
        return ExitCode::from(2);
    }

    // In-container bootstrap: with AUTO_DOWNLOAD enabled, ensure the pinned model assets are
    // present (zero network when they already verify). Skipped entirely when AUTO_DOWNLOAD=false.
    match wyoming_common::config::env_bool("AUTO_DOWNLOAD", true) {
        Ok(true) => {
            if let Err(e) = wyoming_common::provision::fetch(SERVICE, &cfg.models_dir, 3) {
                eprintln!("error: could not provision models: {e}");
                return ExitCode::from(1);
            }
        }
        Ok(false) => {}
        Err(e) => {
            eprintln!("error: invalid configuration: {e}");
            return ExitCode::from(2);
        }
    }

    match wyoming_common::provision::missing_or_invalid(SERVICE, &cfg.models_dir) {
        Ok(missing) if !missing.is_empty() => {
            eprintln!(
                "error: required model assets are missing or invalid in {}: {}\n\
                 Run `wyoming-tinyasr --fetch-models` (or set AUTO_DOWNLOAD=true) to provision them, \
                 or place the files manually (see models/manifest.json).",
                cfg.models_dir.display(),
                missing.join(", ")
            );
            return ExitCode::from(2);
        }
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
        Ok(_) => {}
    }

    let engine = match Engine::load(&cfg) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("error: could not load models: {e}");
            return ExitCode::from(2);
        }
    };
    let languages = engine.languages().to_vec();
    let default_code = engine.default_language().code.clone();
    let info = build_info(&languages);
    let max_audio_samples = cfg.max_audio_seconds as usize * 16000;

    // Expose language maps to the handler; Engine moves into the worker thread.
    let cfg_for_handler = HandlerConfig {
        info,
        request_timeout: cfg.request_timeout,
        queue_timeout: cfg.queue_timeout,
        limits: Limits::default(),
        languages,
        default_code,
        max_audio_samples,
    };

    let mut worker_engine = engine;
    let queue = Arc::new(InferenceQueue::spawn(
        cfg.queue_depth,
        move |req: TranscribeRequest| worker_engine.transcribe(&req.pcm, &req.lang_code),
    ));
    let handler = Arc::new(Handler {
        cfg: cfg_for_handler,
        queue,
    });

    let listener = match tokio::net::TcpListener::bind(cfg.bind).await {
        Ok(l) => l,
        Err(e) => {
            eprintln!("error: cannot bind {}: {e}", cfg.bind);
            return ExitCode::from(1);
        }
    };
    log::info!("wyoming-tinyasr listening on {} (tcp)", cfg.bind);
    let server_cfg = ServerConfig {
        max_connections: cfg.max_connections,
        request_timeout: cfg.request_timeout,
        shutdown_grace: std::time::Duration::from_secs(5),
    };
    match serve(listener, server_cfg, handler.connection_handler()).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: server terminated abnormally: {e}");
            ExitCode::from(1)
        }
    }
}
