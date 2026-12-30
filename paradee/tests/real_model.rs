//! Real-model tests for Paradee (run when the model directory is present).

use std::path::{Path, PathBuf};
use std::time::Duration;
use wyoming_paradee::config::Config;
use wyoming_paradee::engine::{Engine, SynthRequest};

fn models_dir() -> Option<PathBuf> {
    if let Ok(dir) = std::env::var("MODELS_DIR") {
        let p = PathBuf::from(dir);
        if p.join("config.json").is_file() {
            return Some(p);
        }
    }
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../models/paradee");
    if p.join("config.json").is_file() {
        return Some(p);
    }
    eprintln!("skipping real-model test: models/paradee not provisioned");
    None
}

fn test_config(models_dir: PathBuf) -> Config {
    Config {
        bind: "127.0.0.1:0".parse().unwrap(),
        models_dir,
        voices: vec!["pf_dora".into(), "pm_alex".into()],
        default_voice: "pf_dora".into(),
        speed: 1.0,
        threads: 2,
        max_connections: 4,
        request_timeout: Duration::from_secs(30),
        queue_depth: 2,
        queue_timeout: Duration::from_secs(20),
        max_text_chars: 1000,
        chunk_samples: 2048,
        max_audio_bytes: 4 * 1024 * 1024,
    }
}

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../tests/fixtures")
}

/// Minimal WAV reader (PCM 16-bit little-endian, any rate/channels collapsed to mono f32).
#[allow(clippy::chunks_exact_to_as_chunks)]
fn read_wav(path: &Path) -> (u32, Vec<f32>) {
    let data =
        std::fs::read(path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    assert_eq!(&data[0..4], b"RIFF");
    assert_eq!(&data[8..12], b"WAVE");
    let mut pos = 12usize;
    let mut rate = 0u32;
    let mut channels = 1u16;
    let mut pcm: Option<&[u8]> = None;
    while pos + 8 <= data.len() {
        let id = &data[pos..pos + 4];
        let size = u32::from_le_bytes(data[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let start = pos + 8;
        let end = (start + size).min(data.len());
        if id == b"fmt " {
            channels = u16::from_le_bytes(data[start + 2..start + 4].try_into().unwrap());
            rate = u32::from_le_bytes(data[start + 4..start + 8].try_into().unwrap());
        } else if id == b"data" {
            pcm = Some(&data[start..end]);
        }
        pos = start + size + (size & 1);
    }
    let pcm = pcm.expect("wav has no data chunk");
    let mut out = Vec::with_capacity(pcm.len() / 2);
    let frames = pcm.chunks_exact(2 * channels as usize);
    for frame in frames {
        let mut acc = 0f32;
        for c in 0..channels as usize {
            acc += i16::from_le_bytes([frame[2 * c], frame[2 * c + 1]]) as f32 / 32768.0;
        }
        out.push(acc / channels as f32);
    }
    (rate, out)
}

#[allow(clippy::chunks_exact_to_as_chunks)]
fn pcm_f32(pcm: &[u8]) -> Vec<f32> {
    pcm.chunks_exact(2)
        .map(|p| i16::from_le_bytes([p[0], p[1]]) as f32 / 32768.0)
        .collect()
}

/// RMS envelope (20 ms frames) compared by Pearson correlation.
fn envelope(samples: &[f32], frame: usize) -> Vec<f32> {
    samples
        .chunks(frame)
        .map(|f| (f.iter().map(|x| x * x).sum::<f32>() / f.len() as f32).sqrt())
        .collect()
}

fn pearson(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let ma = a.iter().sum::<f32>() / n as f32;
    let mb = b.iter().sum::<f32>() / n as f32;
    let mut num = 0f32;
    let mut da = 0f32;
    let mut db = 0f32;
    for i in 0..n {
        let x = a[i] - ma;
        let y = b[i] - mb;
        num += x * y;
        da += x * x;
        db += y * y;
    }
    num / (da.sqrt() * db.sqrt() + 1e-12)
}

fn synth(engine: &mut Engine, text: &str, voice: Option<&str>, speed: f32) -> Vec<u8> {
    engine
        .synthesize(&SynthRequest {
            text: text.to_string(),
            voice: voice.map(|s| s.to_string()),
            speed,
        })
        .unwrap_or_else(|e| panic!("synthesis of {text:?} failed: {}: {}", e.code, e.message))
        .pcm
}

#[test]
fn synthesize_matches_reference_and_formats() {
    let Some(dir) = models_dir() else { return };
    let cfg = test_config(dir);
    let mut engine = Engine::load(&cfg).unwrap();
    assert!(
        engine.espeak_version().starts_with("1.52"),
        "{}",
        engine.espeak_version()
    );
    assert_eq!(engine.sample_rate(), 24000);

    let pcm = synth(&mut engine, "Acenda a luz da sala.", Some("pf_dora"), 1.0);
    assert_eq!(pcm.len() % 2, 0);
    let got = pcm_f32(&pcm);
    let rms = (got.iter().map(|x| x * x).sum::<f32>() / got.len() as f32).sqrt();
    assert!(rms > 0.01, "output looks silent (rms={rms})");

    let (rate, reference) = read_wav(&fixtures_dir().join("tts_ref/dora_phr1.wav"));
    assert_eq!(rate, 24000);
    let dur_diff = (got.len() as f32 - reference.len() as f32).abs() / reference.len() as f32;
    assert!(
        dur_diff < 0.005,
        "duration differs from reference: got {} vs {} samples",
        got.len(),
        reference.len()
    );
    let env_got = envelope(&got, 480);
    let env_ref = envelope(&reference, 480);
    // Raw waveform cosine is not reproducible even across runs of the reference implementation
    // itself (measured 0.94), so parity is judged on duration + RMS envelope correlation here and
    // on a log-spectral cosine in the python e2e suite.
    let corr = pearson(&env_got, &env_ref);
    assert!(
        corr > 0.97,
        "envelope correlation with reference too low: {corr}"
    );
}

#[test]
fn voices_differ_and_speed_changes_duration() {
    let Some(dir) = models_dir() else { return };
    let cfg = test_config(dir);
    let mut engine = Engine::load(&cfg).unwrap();

    let dora = pcm_f32(&synth(
        &mut engine,
        "Acenda a luz da sala.",
        Some("pf_dora"),
        1.0,
    ));
    let alex = pcm_f32(&synth(
        &mut engine,
        "Acenda a luz da sala.",
        Some("pm_alex"),
        1.0,
    ));
    let (rate, alex_ref) = read_wav(&fixtures_dir().join("tts_ref/alex_phr1.wav"));
    assert_eq!(rate, 24000);
    assert!(
        (alex.len() as f32 - alex_ref.len() as f32).abs() / (alex_ref.len() as f32) < 0.005,
        "alex duration {} vs reference {}",
        alex.len(),
        alex_ref.len()
    );
    let corr = pearson(&envelope(&dora, 480), &envelope(&alex, 480));
    assert!(
        corr < 0.9,
        "dora and alex audio should differ (envelope corr {corr})"
    );

    let fast = synth(&mut engine, "Acenda a luz da sala.", Some("pf_dora"), 1.5);
    let slow = synth(&mut engine, "Acenda a luz da sala.", Some("pf_dora"), 1.0);
    assert!(
        (fast.len() as f32) < 0.95 * slow.len() as f32,
        "speed 1.5 should be shorter: {} vs {} bytes",
        fast.len(),
        slow.len()
    );
}

#[test]
fn normalization_feeds_the_model_and_errors_are_typed() {
    let Some(dir) = models_dir() else { return };
    let cfg = test_config(dir);
    let mut engine = Engine::load(&cfg).unwrap();

    // Text-normalized form must produce the same speech as the already-normalized text.
    // (Byte equality is not assumed: ONNX Runtime multi-threaded int8 matmuls were measured to be
    // bitwise non-deterministic across runs; compare duration + RMS envelope correlation instead.)
    let same_speech = |a: &[u8], b: &[u8], what: &str| {
        let (fa, fb) = (pcm_f32(a), pcm_f32(b));
        let dur_diff = (fa.len() as f32 - fb.len() as f32).abs() / (fb.len() as f32);
        assert!(
            dur_diff < 0.01,
            "{what}: duration differs ({} vs {} samples)",
            fa.len(),
            fb.len()
        );
        let corr = pearson(&envelope(&fa, 480), &envelope(&fb, 480));
        assert!(corr > 0.97, "{what}: envelope correlation too low ({corr})");
    };
    let a = synth(&mut engine, "Custou R$ 25,90.", None, 1.0);
    let b = synth(&mut engine, "Custou 25 reais e 90 centavos.", None, 1.0);
    same_speech(&a, &b, "R$ currency normalization");

    let c = synth(&mut engine, "A temperatura é de 27,5 °C.", None, 1.0);
    let d = synth(
        &mut engine,
        "A temperatura é de 27,5 graus Celsius.",
        None,
        1.0,
    );
    same_speech(&c, &d, "°C unit normalization");

    let e = synth(&mut engine, "Às 8h.", None, 1.0);
    let f = synth(&mut engine, "Às 8 horas.", None, 1.0);
    same_speech(&e, &f, "hour normalization");

    for text in [
        "Acenda a luz da sala.",
        "O consumo de energia hoje foi de 12 quilowatts-hora.",
    ] {
        let pcm = synth(&mut engine, text, None, 1.0);
        assert!(!pcm.is_empty());
    }

    let err = engine
        .synthesize(&SynthRequest {
            text: "  ".into(),
            voice: None,
            speed: 1.0,
        })
        .unwrap_err();
    assert_eq!(err.code, "empty_text");
    let err = engine
        .synthesize(&SynthRequest {
            text: "olá".into(),
            voice: Some("nope".into()),
            speed: 1.0,
        })
        .unwrap_err();
    assert_eq!(err.code, "unknown_voice");
    let long = "a".repeat(1001);
    let err = engine
        .synthesize(&SynthRequest {
            text: long,
            voice: None,
            speed: 1.0,
        })
        .unwrap_err();
    assert_eq!(err.code, "text_too_long");
}
