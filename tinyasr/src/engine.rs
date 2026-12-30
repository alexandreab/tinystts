//! TinyASR engine wrapper: model loading, language mapping, transcription.

use crate::config::Config;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Language {
    /// TinyASR language code (as named by the model file, e.g. `pt`).
    pub code: String,
    /// BCP-47 tag advertised to Home Assistant (e.g. `pt-BR`).
    pub tag: String,
}

/// Map a TinyASR model language code to the BCP-47 tag advertised to Home Assistant.
pub fn canonical_tag(code: &str) -> String {
    match code.to_ascii_lowercase().as_str() {
        "pt" => "pt-BR".to_string(),
        "en" => "en-US".to_string(),
        "es" => "es-ES".to_string(),
        "it" => "it-IT".to_string(),
        other => other.to_string(),
    }
}

#[derive(Debug, Clone)]
pub struct TranscribeRequest {
    /// 16 kHz mono f32 samples in [-1, 1].
    pub pcm: Vec<f32>,
    /// TinyASR language code (validated by `Engine::resolve_language` before queueing).
    pub lang_code: String,
}

#[derive(Debug, Clone)]
pub struct TranscribeOutcome {
    pub text: String,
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

/// Pure language-tag resolution (shared with tests).
pub fn resolve_language_in(
    languages: &[Language],
    default_code: &str,
    requested: Option<&str>,
) -> Result<(String, String), EngineError> {
    let requested = requested.map(str::trim).filter(|s| !s.is_empty());
    let Some(req) = requested else {
        let default = languages
            .iter()
            .find(|l| l.code == default_code)
            .or_else(|| languages.first())
            .ok_or_else(|| EngineError::new("unsupported_language", "no languages available"))?;
        return Ok((default.code.clone(), default.tag.clone()));
    };
    let norm = req.to_ascii_lowercase().replace('_', "-");
    for l in languages {
        if l.code.to_ascii_lowercase() == norm || l.tag.to_ascii_lowercase() == norm {
            return Ok((l.code.clone(), l.tag.clone()));
        }
    }
    let base = norm.split('-').next().unwrap_or_default();
    for l in languages {
        if l.code.to_ascii_lowercase() == base {
            return Ok((l.code.clone(), l.tag.clone()));
        }
    }
    Err(EngineError::new(
        "unsupported_language",
        format!(
            "unsupported language {req:?}; supported: {}",
            languages
                .iter()
                .map(|l| l.tag.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        ),
    ))
}

pub struct Engine {
    models: tinyasr::Models,
    beam: usize,
    languages: Vec<Language>,
    default_code: String,
}

impl Engine {
    /// Load the recognizer + VAD models, configure threads and map model languages.
    pub fn load(cfg: &Config) -> Result<Engine, String> {
        let asr_path = cfg.models_dir.join("en-es-it-pt.tzf");
        let vad_path = cfg.models_dir.join("silero_vad.onnx");
        for path in [&asr_path, &vad_path] {
            if !path.is_file() {
                return Err(format!("model file not found: {}", path.display()));
            }
        }
        let mut models = tinyasr::Models::load_file(&asr_path, &vad_path)
            .map_err(|e| format!("failed to load TinyASR models: {e}"))?;
        models.set_threads(cfg.threads as usize);
        let codes: Vec<String> = models.langs().into_iter().map(|s| s.to_string()).collect();
        let languages: Vec<Language> = codes
            .iter()
            .map(|code| Language {
                code: code.clone(),
                tag: canonical_tag(code),
            })
            .collect();
        if languages.is_empty() {
            return Err("TinyASR model reports no languages".to_string());
        }
        // Validate the configured default language.
        let engine = Engine {
            models,
            beam: cfg.beam,
            languages,
            default_code: String::new(),
        };
        let (default_code, default_tag) = engine
            .resolve_language(Some(&cfg.language))
            .map_err(|e| format!("invalid LANGUAGE={:?}: {}", cfg.language, e.message))?;
        let mut engine = engine;
        engine.default_code = default_code;
        log::info!(
            "TinyASR models loaded: languages=[{}], default={} ({}), threads={}, beam={}, chunk={} ms",
            engine
                .languages
                .iter()
                .map(|l| l.tag.as_str())
                .collect::<Vec<_>>()
                .join(","),
            engine.default_code,
            default_tag,
            cfg.threads,
            cfg.beam,
            engine.models.chunk_ms()
        );
        Ok(engine)
    }

    pub fn languages(&self) -> &[Language] {
        &self.languages
    }

    pub fn default_language(&self) -> &Language {
        self.languages
            .iter()
            .find(|l| l.code == self.default_code)
            .expect("default language always resolved during load")
    }

    /// Resolve a requested language tag/code to (tinyasr code, advertised BCP-47 tag).
    /// Case/separator-insensitive; supports exact tags (`pt-BR`), codes (`pt`) and base-language
    /// matches. Never substitutes an unrelated language.
    pub fn resolve_language(
        &self,
        requested: Option<&str>,
    ) -> Result<(String, String), EngineError> {
        resolve_language_in(&self.languages, &self.default_code, requested)
    }

    /// Transcribe 16 kHz mono audio in the given tinyasr language code (full-context pass).
    pub fn transcribe(
        &mut self,
        pcm: &[f32],
        lang_code: &str,
    ) -> Result<TranscribeOutcome, EngineError> {
        let mut transcription = tinyasr::Transcription::new(&self.models, lang_code, self.beam)
            .map_err(|e| EngineError::new("inference_failed", e))?;
        for chunk in pcm.chunks(16_000) {
            transcription.push(chunk);
        }
        transcription.finish();
        let mut text = String::new();
        for piece in transcription {
            for word in piece {
                if !text.is_empty() && !word.join {
                    text.push(' ');
                }
                text.push_str(&word.text);
            }
        }
        Ok(TranscribeOutcome {
            text: text.trim().to_string(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn langs() -> Vec<Language> {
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

    #[test]
    fn language_resolution() {
        let l = langs();
        assert_eq!(
            resolve_language_in(&l, "pt", None).unwrap(),
            ("pt".into(), "pt-BR".into())
        );
        assert_eq!(
            resolve_language_in(&l, "pt", Some("pt-BR")).unwrap(),
            ("pt".into(), "pt-BR".into())
        );
        assert_eq!(
            resolve_language_in(&l, "pt", Some("PT_br")).unwrap(),
            ("pt".into(), "pt-BR".into())
        );
        assert_eq!(
            resolve_language_in(&l, "pt", Some("pt")).unwrap(),
            ("pt".into(), "pt-BR".into())
        );
        assert_eq!(
            resolve_language_in(&l, "pt", Some("en")).unwrap(),
            ("en".into(), "en-US".into())
        );
        assert_eq!(
            resolve_language_in(&l, "pt", Some("en-GB")).unwrap(),
            ("en".into(), "en-US".into())
        );
        assert_eq!(
            resolve_language_in(&l, "pt", Some("fr")).unwrap_err().code,
            "unsupported_language"
        );
        assert_eq!(
            resolve_language_in(&l, "pt", Some("")).unwrap(),
            ("pt".into(), "pt-BR".into())
        );
    }

    #[test]
    fn canonical_tags() {
        assert_eq!(canonical_tag("pt"), "pt-BR");
        assert_eq!(canonical_tag("en"), "en-US");
        assert_eq!(canonical_tag("es"), "es-ES");
        assert_eq!(canonical_tag("it"), "it-IT");
        assert_eq!(canonical_tag("de"), "de");
    }
}
