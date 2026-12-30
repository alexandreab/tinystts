//! Real-model tests for TinyASR (run when the model directory is present).

use serde::Deserialize;
use std::path::{Path, PathBuf};
use wyoming_tinyasr::config::Config;
use wyoming_tinyasr::engine::Engine;

fn models_dir() -> Option<PathBuf> {
    if let Ok(dir) = std::env::var("MODELS_DIR") {
        let p = PathBuf::from(dir);
        if p.join("en-es-it-pt.tzf").is_file() {
            return Some(p);
        }
    }
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../models/tinyasr");
    if p.join("en-es-it-pt.tzf").is_file() {
        return Some(p);
    }
    eprintln!("skipping real-model test: models/tinyasr not provisioned");
    None
}

fn test_config(models_dir: PathBuf) -> Config {
    Config {
        bind: "127.0.0.1:0".parse().unwrap(),
        models_dir,
        language: "pt-BR".into(),
        threads: 4,
        beam: 4,
        max_connections: 4,
        request_timeout: std::time::Duration::from_secs(30),
        queue_depth: 2,
        queue_timeout: std::time::Duration::from_secs(20),
        max_audio_seconds: 60,
    }
}

#[allow(clippy::chunks_exact_to_as_chunks)]
fn read_wav_16k(path: &Path) -> Vec<f32> {
    let data =
        std::fs::read(path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    assert_eq!(&data[0..4], b"RIFF");
    let mut pos = 12usize;
    let mut rate = 0u32;
    let mut channels = 1u16;
    let mut bits = 16u16;
    let mut pcm: Option<&[u8]> = None;
    while pos + 8 <= data.len() {
        let id = &data[pos..pos + 4];
        let size = u32::from_le_bytes(data[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let start = pos + 8;
        let end = (start + size).min(data.len());
        if id == b"fmt " {
            channels = u16::from_le_bytes(data[start + 2..start + 4].try_into().unwrap());
            rate = u32::from_le_bytes(data[start + 4..start + 8].try_into().unwrap());
            bits = u16::from_le_bytes(data[start + 14..start + 16].try_into().unwrap());
        } else if id == b"data" {
            pcm = Some(&data[start..end]);
        }
        pos = start + size + (size & 1);
    }
    assert_eq!(
        (rate, channels, bits),
        (16000, 1, 16),
        "unexpected wav format in {}",
        path.display()
    );
    let pcm = pcm.expect("no data chunk");
    pcm.chunks_exact(2)
        .map(|p| i16::from_le_bytes([p[0], p[1]]) as f32 / 32768.0)
        .collect()
}

#[derive(Deserialize)]
struct Expected {
    synthetic: Vec<Fixture>,
    human: Vec<Fixture>,
}

#[derive(Deserialize)]
struct Fixture {
    audio: String,
    expected: String,
    speaker: String,
}

/// WER normalization: lowercase, punctuation -> space, and expand common unit abbreviations the
/// model emits for spoken unit names (e.g. it writes "12 kW" for "12 quilowatts-hora").
fn normalize(text: &str) -> Vec<String> {
    let cleaned: String = text
        .to_lowercase()
        .chars()
        .map(|c| if c.is_alphanumeric() { c } else { ' ' })
        .collect();
    let mut out = Vec::new();
    for token in cleaned.split_whitespace() {
        let expanded = match token {
            "kw" => "quilowatts",
            "kwh" => "quilowatts hora",
            "kg" => "quilogramas",
            "km" => "quilometros",
            "cm" => "centimetros",
            "mm" => "milimetros",
            "ml" => "mililitros",
            other => other,
        };
        for t in expanded.split_whitespace() {
            out.push(t.to_string());
        }
    }
    out
}

fn wer(reference: &str, hypothesis: &str) -> f64 {
    let r = normalize(reference);
    let h = normalize(hypothesis);
    if r.is_empty() {
        return if h.is_empty() { 0.0 } else { 1.0 };
    }
    let mut prev: Vec<usize> = (0..=h.len()).collect();
    for (i, rw) in r.iter().enumerate() {
        let mut cur = vec![i + 1; h.len() + 1];
        for (j, hw) in h.iter().enumerate() {
            let cost = if rw == hw { 0 } else { 1 };
            cur[j + 1] = (prev[j + 1] + 1).min(cur[j] + 1).min(prev[j] + cost);
        }
        prev = cur;
    }
    prev[h.len()] as f64 / r.len() as f64
}

#[test]
fn transcribes_fixtures_below_preregistered_wer() {
    let Some(dir) = models_dir() else { return };
    let cfg = test_config(dir);
    let mut engine = Engine::load(&cfg).unwrap();
    let tags: Vec<String> = engine.languages().iter().map(|l| l.tag.clone()).collect();
    assert!(tags.contains(&"pt-BR".to_string()), "{tags:?}");
    assert_eq!(engine.resolve_language(Some("pt-BR")).unwrap().0, "pt");
    assert_eq!(engine.resolve_language(None).unwrap().0, "pt");
    assert_eq!(engine.resolve_language(Some("en-US")).unwrap().0, "en");
    assert_eq!(
        engine.resolve_language(Some("fr")).unwrap_err().code,
        "unsupported_language"
    );

    let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../tests/fixtures");
    let expected: Expected =
        serde_json::from_str(&std::fs::read_to_string(fixtures.join("expected.json")).unwrap())
            .unwrap();

    // Thresholds were fixed in the plan before measuring: synthetic <= 15 %, human <= 25 %.
    for (fixture, limit) in expected
        .synthetic
        .iter()
        .map(|f| (f, 0.15))
        .chain(expected.human.iter().map(|f| (f, 0.25)))
    {
        let pcm = read_wav_16k(&fixtures.join(&fixture.audio));
        let outcome = engine.transcribe(&pcm, "pt").unwrap();
        let score = wer(&fixture.expected, &outcome.text);
        eprintln!(
            "{}: WER={:.3} ({})\n  expected: {}\n  got:      {}",
            fixture.audio, score, fixture.speaker, fixture.expected, outcome.text
        );
        assert!(
            score <= limit,
            "{} WER {:.3} exceeds {:.2}\n expected: {}\n got: {}",
            fixture.audio,
            score,
            limit,
            fixture.expected,
            outcome.text
        );
    }

    // Empty audio yields an empty transcript.
    let outcome = engine.transcribe(&[], "pt").unwrap();
    assert_eq!(outcome.text, "");
}
