//! wyoming-paradee: Wyoming-compatible TTS server for Paradee-8M pt-BR.

use std::process::ExitCode;
use std::sync::Arc;
use wyoming_common::queue::InferenceQueue;
use wyoming_common::server::{ServerConfig, serve};
use wyoming_paradee::config::Config;
use wyoming_paradee::engine::{Engine, SynthRequest};
use wyoming_paradee::handler::{Handler, HandlerConfig, build_info};
use wyoming_protocol::Limits;

const SERVICE: &str = "paradee";

fn usage() -> &'static str {
    "Usage:\n  wyoming-paradee [--serve]\n  wyoming-paradee --fetch-models\n  wyoming-paradee --healthcheck\n  wyoming-paradee --probe \"text\" out.wav [voice]\n  wyoming-paradee --version"
}

fn write_wav(path: &std::path::Path, pcm: &[u8], rate: u32) -> Result<(), String> {
    use std::io::Write;
    let mut file = std::fs::File::create(path)
        .map_err(|e| format!("cannot create {}: {e}", path.display()))?;
    let data_len = pcm.len() as u32;
    let header = [
        b"RIFF".to_vec(),
        (36 + data_len).to_le_bytes().to_vec(),
        b"WAVEfmt ".to_vec(),
        16u32.to_le_bytes().to_vec(),
        1u16.to_le_bytes().to_vec(), // PCM
        1u16.to_le_bytes().to_vec(), // mono
        rate.to_le_bytes().to_vec(),
        (rate * 2).to_le_bytes().to_vec(),
        2u16.to_le_bytes().to_vec(),
        16u16.to_le_bytes().to_vec(),
        b"data".to_vec(),
        data_len.to_le_bytes().to_vec(),
    ];
    for part in header {
        file.write_all(&part)
            .map_err(|e| format!("write error: {e}"))?;
    }
    file.write_all(pcm)
        .map_err(|e| format!("write error: {e}"))?;
    Ok(())
}

fn probe(
    engine: &mut Engine,
    cfg: &Config,
    text: &str,
    out: &str,
    voice: Option<String>,
) -> Result<(), String> {
    let start = std::time::Instant::now();
    let req = SynthRequest {
        text: text.to_string(),
        voice,
        speed: cfg.speed,
    };
    let outcome = engine
        .synthesize(&req)
        .map_err(|e| format!("synthesis failed ({}): {}", e.code, e.message))?;
    let elapsed = start.elapsed();
    write_wav(std::path::Path::new(out), &outcome.pcm, outcome.sample_rate)?;
    let seconds = outcome.pcm.len() as f64 / 2.0 / outcome.sample_rate as f64;
    println!(
        "wrote {out}: {seconds:.2} s @ {} Hz, {} bytes, dropped_chars={}, elapsed={:.1} ms, rtf={:.2}",
        outcome.sample_rate,
        outcome.pcm.len(),
        outcome.dropped_chars,
        elapsed.as_secs_f64() * 1000.0,
        elapsed.as_secs_f64() / seconds.max(1e-6)
    );
    Ok(())
}

#[tokio::main]
async fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("--version") => {
            println!("wyoming-paradee {}", env!("CARGO_PKG_VERSION"));
            return ExitCode::SUCCESS;
        }
        Some("--fetch-models") => {
            wyoming_common::init_logging("paradee");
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
            let port: u16 = match wyoming_common::config::env_parse("PORT", 10200u16) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("{e}");
                    return ExitCode::from(2);
                }
            };
            let addr = std::net::SocketAddr::from(([127, 0, 0, 1], port));
            return match wyoming_common::healthcheck::probe(addr, "tts").await {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("healthcheck failed: {e}");
                    ExitCode::from(1)
                }
            };
        }
        _ => {}
    }

    wyoming_common::init_logging("paradee");
    let cfg = match Config::from_env() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: invalid configuration: {e}");
            return ExitCode::from(2);
        }
    };

    if args.first().map(String::as_str) == Some("--probe") {
        if args.len() < 3 {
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
        return match probe(&mut engine, &cfg, &args[1], &args[2], args.get(3).cloned()) {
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
                 Run `wyoming-paradee --fetch-models` (or set AUTO_DOWNLOAD=true) to provision them, \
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
    log::info!(
        "loaded {} voice(s) [{}], threads={}, models={}",
        engine.voice_names().len(),
        engine.voice_names().join(","),
        cfg.threads,
        cfg.models_dir.display()
    );

    let info = build_info(&cfg);
    let mut engine = engine;
    let queue = Arc::new(InferenceQueue::spawn(
        cfg.queue_depth,
        move |req: SynthRequest| engine.synthesize(&req),
    ));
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

    let listener = match tokio::net::TcpListener::bind(cfg.bind).await {
        Ok(l) => l,
        Err(e) => {
            eprintln!("error: cannot bind {}: {e}", cfg.bind);
            return ExitCode::from(1);
        }
    };
    log::info!("wyoming-paradee listening on {} (tcp)", cfg.bind);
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
