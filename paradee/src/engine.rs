//! Paradee synthesis engine: text -> text normalization -> espeak G2P -> ONNX Runtime -> PCM.

use crate::config::{Config, voice_spec};
use crate::g2p;
use crate::onnx::TtsSession;
use crate::textnorm;
use serde::Deserialize;
use std::collections::HashMap;
use unicode_normalization::UnicodeNormalization;

pub const MAX_PHONEMES: usize = 510;

#[derive(Debug, Clone)]
pub struct SynthRequest {
    pub text: String,
    /// Canonical voice name (`pf_dora` / `pm_alex`) or `None` for the configured default.
    pub voice: Option<String>,
    pub speed: f32,
}

#[derive(Debug, Clone)]
pub struct SynthOutcome {
    /// 16-bit signed little-endian mono PCM at 24 kHz.
    pub pcm: Vec<u8>,
    pub sample_rate: u32,
    pub dropped_chars: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineError {
    pub code: &'static str,
    pub message: String,
}

impl EngineError {
    pub fn new(code: &'static str, message: impl Into<String>) -> Self {
        EngineError {
            code,
            message: message.into(),
        }
    }
}

#[derive(Debug, Deserialize)]
struct ModelConfig {
    sample_rate: u32,
    vocab: HashMap<String, i64>,
}

struct Voice {
    name: String,
    session: TtsSession,
}

pub struct Engine {
    vocab: HashMap<char, i64>,
    voices: Vec<Voice>,
    default_index: usize,
    sample_rate: u32,
    max_text_chars: usize,
    max_audio_bytes: usize,
    espeak_version: String,
}

impl Engine {
    /// Load the model assets, initialize espeak-ng and create one ONNX session per voice.
    /// Must be called once on the thread that will own the engine (moved into the worker).
    pub fn load(cfg: &Config) -> Result<Engine, String> {
        let cfg_path = cfg.models_dir.join("config.json");
        let raw = std::fs::read_to_string(&cfg_path)
            .map_err(|e| format!("cannot read model config {}: {e}", cfg_path.display()))?;
        let model_cfg: ModelConfig = serde_json::from_str(&raw)
            .map_err(|e| format!("invalid {}: {e}", cfg_path.display()))?;
        if model_cfg.sample_rate != 24000 {
            return Err(format!(
                "unsupported model sample rate {} (expected 24000)",
                model_cfg.sample_rate
            ));
        }
        let mut vocab = HashMap::new();
        for (key, id) in model_cfg.vocab {
            let mut chars = key.chars();
            match (chars.next(), chars.next()) {
                (Some(c), None) => {
                    vocab.insert(c, id);
                }
                _ => return Err(format!("vocab key {key:?} is not a single character")),
            }
        }
        let espeak_version = crate::espeak::init()?;
        log::info!("espeak-ng initialized (version {espeak_version})");

        let env = ort::init()
            .with_name("wyoming-paradee")
            .build()
            .map_err(|e| format!("failed to initialize ONNX Runtime: {e}"))?;

        let mut voices = Vec::new();
        for name in &cfg.voices {
            let (file, desc) = voice_spec(name).ok_or_else(|| format!("unknown voice {name:?}"))?;
            let path = cfg.models_dir.join(file);
            let session = TtsSession::load(&env, &path, cfg.threads, name)?;
            log::info!("loaded voice {name} ({desc}) from {}", path.display());
            voices.push(Voice {
                name: name.clone(),
                session,
            });
        }
        let default_index = voices
            .iter()
            .position(|v| v.name == cfg.default_voice)
            .ok_or_else(|| format!("default voice {:?} was not loaded", cfg.default_voice))?;
        Ok(Engine {
            vocab,
            voices,
            default_index,
            sample_rate: model_cfg.sample_rate,
            max_text_chars: cfg.max_text_chars,
            max_audio_bytes: cfg.max_audio_bytes,
            espeak_version,
        })
    }

    pub fn espeak_version(&self) -> &str {
        &self.espeak_version
    }

    pub fn voice_names(&self) -> Vec<&str> {
        self.voices.iter().map(|v| v.name.as_str()).collect()
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    pub fn synthesize(&mut self, req: &SynthRequest) -> Result<SynthOutcome, EngineError> {
        let trimmed = req.text.trim();
        if trimmed.is_empty() {
            return Err(EngineError::new("empty_text", "text is empty"));
        }
        let text: String = trimmed.nfc().collect();
        if text.chars().count() > self.max_text_chars {
            return Err(EngineError::new(
                "text_too_long",
                format!("text exceeds {} characters", self.max_text_chars),
            ));
        }
        let voice_idx = self.voice_index(req.voice.as_deref())?;
        let normalized = textnorm::normalize(&text);
        let sentences = split_sentences(&normalized);
        if sentences.is_empty() {
            return Err(EngineError::new(
                "empty_text",
                "text has no speakable content",
            ));
        }
        let mut waveform: Vec<f32> = Vec::new();
        let mut dropped = 0usize;
        for sentence in &sentences {
            let ps =
                g2p::phonemize(sentence).map_err(|e| EngineError::new("inference_failed", e))?;
            if ps.is_empty() {
                continue;
            }
            for chunk in chunk_phonemes(&ps, MAX_PHONEMES) {
                let mut ids: Vec<i64> = vec![0];
                for c in chunk.chars() {
                    match self.vocab.get(&c) {
                        Some(id) => ids.push(*id),
                        None => dropped += 1,
                    }
                }
                ids.truncate(MAX_PHONEMES + 1);
                ids.push(0);
                let wav = self.voices[voice_idx]
                    .session
                    .run(&ids, req.speed)
                    .map_err(|e| EngineError::new("inference_failed", e))?;
                waveform.extend_from_slice(&wav);
            }
        }
        if dropped > 0 {
            log::warn!("{dropped} phoneme character(s) skipped: not in model vocabulary");
        }
        if waveform.is_empty() {
            return Err(EngineError::new("empty_text", "text produced no phonemes"));
        }
        let mut pcm = Vec::with_capacity(waveform.len() * 2);
        for &s in &waveform {
            let v = (s.clamp(-1.0, 1.0) * 32767.0) as i16;
            pcm.extend_from_slice(&v.to_le_bytes());
        }
        if pcm.len() > self.max_audio_bytes {
            return Err(EngineError::new(
                "audio_too_long",
                format!("synthesized audio exceeds {} bytes", self.max_audio_bytes),
            ));
        }
        Ok(SynthOutcome {
            pcm,
            sample_rate: self.sample_rate,
            dropped_chars: dropped,
        })
    }

    fn voice_index(&self, requested: Option<&str>) -> Result<usize, EngineError> {
        let Some(name) = requested else {
            return Ok(self.default_index);
        };
        self.voices
            .iter()
            .position(|v| v.name == name)
            .ok_or_else(|| {
                EngineError::new(
                    "unknown_voice",
                    format!(
                        "unknown voice {name:?}; available voices: {}",
                        self.voices
                            .iter()
                            .map(|v| v.name.as_str())
                            .collect::<Vec<_>>()
                            .join(", ")
                    ),
                )
            })
    }
}

/// Common pt-BR abbreviations whose trailing period must not end a sentence.
const ABBREVIATIONS: &[&str] = &[
    "sr", "sra", "srta", "dr", "dra", "prof", "profa", "etc", "ex", "aprox", "av", "ed", "vol",
    "fig", "pág", "pag", "nº", "n.º", "obs", "p", "pp", "min", "máx", "mín",
];

fn is_abbreviation(piece_ending_with_dot: &str) -> bool {
    let without_dot = piece_ending_with_dot.trim_end().trim_end_matches('.');
    let trimmed = without_dot.trim_end();
    let word: String = trimmed
        .chars()
        .rev()
        .take_while(|c| c.is_alphabetic() || *c == '.')
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    let lower = word.to_lowercase();
    if lower.is_empty() {
        return false;
    }
    if lower.chars().count() == 1 {
        return true;
    }
    ABBREVIATIONS.contains(&lower.as_str())
}

/// Sentence splitter mirroring upstream `(?<=[.!?…])\s+|\n+` but with pt-BR abbreviation guards.
pub fn split_sentences(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut current = String::new();
    for (i, &c) in chars.iter().enumerate() {
        if c == '\n' {
            let t = current.trim();
            if !t.is_empty() {
                out.push(t.to_string());
            }
            current.clear();
            continue;
        }
        current.push(c);
        let terminator = matches!(c, '!' | '?' | '…' | '.');
        if !terminator {
            continue;
        }
        let next_is_break = chars.get(i + 1).is_none_or(|nc| nc.is_whitespace());
        if !next_is_break {
            continue;
        }
        if c == '.' && is_abbreviation(&current) {
            continue;
        }
        let t = current.trim();
        if !t.is_empty() {
            out.push(t.to_string());
        }
        current.clear();
    }
    let t = current.trim();
    if !t.is_empty() {
        out.push(t.to_string());
    }
    out
}

/// Split a phoneme string into chunks of at most `max` characters, cutting between words when
/// possible (upstream behavior); hard-cut if a single "word" is too long.
pub fn chunk_phonemes(ps: &str, max: usize) -> Vec<String> {
    let mut chunks = Vec::new();
    let mut rest = ps;
    while rest.chars().count() > max {
        // Byte index of the last space within the first `max` characters.
        let boundary = rest
            .char_indices()
            .nth(max)
            .map(|(i, _)| i)
            .unwrap_or(rest.len());
        let head = &rest[..boundary];
        let cut = match head.rfind(' ') {
            Some(pos) if pos > 0 => pos,
            _ => boundary,
        };
        let chunk = rest[..cut].to_string();
        if !chunk.is_empty() {
            chunks.push(chunk);
        }
        rest = rest[cut..].trim_start_matches(' ');
    }
    if !rest.is_empty() {
        chunks.push(rest.to_string());
    }
    chunks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sentence_splitting_matches_upstream_for_plain_text() {
        assert_eq!(
            split_sentences("Olá. Tudo bem? Sim!"),
            vec!["Olá.", "Tudo bem?", "Sim!"]
        );
        assert_eq!(
            split_sentences("linha um\nlinha dois"),
            vec!["linha um", "linha dois"]
        );
        assert_eq!(
            split_sentences("A temperatura é de 27.5 graus."),
            vec!["A temperatura é de 27.5 graus."]
        );
        assert_eq!(
            split_sentences("Custa 25,90 reais. E outro 3,5."),
            vec!["Custa 25,90 reais.", "E outro 3,5."]
        );
        assert_eq!(
            split_sentences("Que bom… Outra frase."),
            vec!["Que bom…", "Outra frase."]
        );
    }

    #[test]
    fn abbreviation_guard() {
        assert_eq!(
            split_sentences("O Sr. Silva chegou. Foi bem recebido."),
            vec!["O Sr. Silva chegou.", "Foi bem recebido."]
        );
        assert_eq!(
            split_sentences("O Dr. João. Próxima."),
            vec!["O Dr. João.", "Próxima."]
        );
        assert_eq!(
            split_sentences("Fulano etc. e beltrano."),
            vec!["Fulano etc. e beltrano."]
        );
    }

    #[test]
    fn chunking_cuts_at_spaces() {
        let ps = "ˈa ˈb ˈc ˈd";
        let chunks = chunk_phonemes(ps, 6);
        assert!(chunks.iter().all(|c| c.chars().count() <= 6), "{chunks:?}");
        assert_eq!(chunks.join(" ").replace("  ", " "), ps);
        let long_word = "a".repeat(20);
        let chunks = chunk_phonemes(&long_word, 8);
        assert_eq!(chunks.len(), 3);
        assert!(chunks.iter().all(|c| c.chars().count() <= 8));
    }
}
