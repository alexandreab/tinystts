//! Minimal, strictly validated Wyoming protocol codec and event types.
//!
//! Wire format (reference: OHF-Voice/wyoming python implementation):
//! one JSON line header `{"type", "version", "data_length", "payload_length"}` followed by
//! `data_length` bytes of JSON merged into `data` and `payload_length` bytes of binary payload.
//!
//! Deviations from the reference writer/reader are deliberate hardening: every length is bounded
//! and validated before allocation, header lines are bounded, and malformed input yields an error
//! instead of a silent EOF.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::fmt;

/// Protocol version written in outgoing event headers (pywyoming 1.12.0).
pub const WYOMING_VERSION: &str = "1.12.0";

pub const TYPE_DESCRIBE: &str = "describe";
pub const TYPE_INFO: &str = "info";
pub const TYPE_TRANSCRIBE: &str = "transcribe";
pub const TYPE_TRANSCRIPT: &str = "transcript";
pub const TYPE_TRANSCRIPT_START: &str = "transcript-start";
pub const TYPE_TRANSCRIPT_CHUNK: &str = "transcript-chunk";
pub const TYPE_TRANSCRIPT_STOP: &str = "transcript-stop";
pub const TYPE_SYNTHESIZE: &str = "synthesize";
pub const TYPE_SYNTHESIZE_START: &str = "synthesize-start";
pub const TYPE_SYNTHESIZE_CHUNK: &str = "synthesize-chunk";
pub const TYPE_SYNTHESIZE_STOP: &str = "synthesize-stop";
pub const TYPE_SYNTHESIZE_STOPPED: &str = "synthesize-stopped";
pub const TYPE_AUDIO_START: &str = "audio-start";
pub const TYPE_AUDIO_CHUNK: &str = "audio-chunk";
pub const TYPE_AUDIO_STOP: &str = "audio-stop";
pub const TYPE_ERROR: &str = "error";

/// Hard limits applied while reading.
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    /// Maximum size of the JSON header line (bytes).
    pub max_line: usize,
    /// Maximum size of the JSON `data` block (bytes).
    pub max_data: usize,
    /// Maximum size of the binary payload (bytes).
    pub max_payload: usize,
    /// Maximum number of characters accepted in the event `type` string.
    pub max_type_len: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Limits {
            max_line: 64 * 1024,
            max_data: 4 * 1024 * 1024,
            max_payload: 8 * 1024 * 1024,
            max_type_len: 64,
        }
    }
}

#[derive(Debug)]
pub enum ProtocolError {
    Io(std::io::Error),
    TooLarge(&'static str),
    Invalid(&'static str),
    Json(String),
    ConnectionClosed,
}

impl fmt::Display for ProtocolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ProtocolError::Io(e) => write!(f, "i/o error: {e}"),
            ProtocolError::TooLarge(what) => write!(f, "{what} exceeds protocol limit"),
            ProtocolError::Invalid(what) => write!(f, "invalid protocol message: {what}"),
            ProtocolError::Json(e) => write!(f, "invalid JSON: {e}"),
            ProtocolError::ConnectionClosed => write!(f, "connection closed"),
        }
    }
}

impl std::error::Error for ProtocolError {}

impl From<std::io::Error> for ProtocolError {
    fn from(e: std::io::Error) -> Self {
        ProtocolError::Io(e)
    }
}

/// A decoded or to-be-encoded Wyoming event.
#[derive(Debug, Clone, PartialEq)]
pub struct Event {
    pub type_: String,
    pub data: Map<String, Value>,
    pub payload: Option<Vec<u8>>,
}

impl Event {
    pub fn new(type_: impl Into<String>) -> Self {
        Event {
            type_: type_.into(),
            data: Map::new(),
            payload: None,
        }
    }

    pub fn with_data(mut self, key: &str, value: Value) -> Self {
        self.data.insert(key.to_string(), value);
        self
    }

    pub fn with_payload(mut self, payload: Vec<u8>) -> Self {
        self.payload = Some(payload);
        self
    }

    pub fn str_field(&self, key: &str) -> Option<&str> {
        self.data.get(key).and_then(Value::as_str)
    }

    pub fn u64_field(&self, key: &str) -> Option<u64> {
        self.data.get(key).and_then(Value::as_u64)
    }
}

fn expect_object(value: Value, what: &'static str) -> Result<Map<String, Value>, ProtocolError> {
    match value {
        Value::Object(map) => Ok(map),
        _ => Err(ProtocolError::Invalid(what)),
    }
}

fn checked_len(header: &Map<String, Value>, key: &str, max: usize) -> Result<usize, ProtocolError> {
    match header.get(key) {
        None | Some(Value::Null) => Ok(0),
        Some(v) => {
            let Some(n) = v.as_u64() else {
                return Err(ProtocolError::Invalid(
                    "length field is not a non-negative integer",
                ));
            };
            if n as usize > max {
                return Err(ProtocolError::TooLarge("data or payload"));
            }
            Ok(n as usize)
        }
    }
}

/// Read one event. Returns `Ok(None)` on clean EOF at an event boundary.
pub async fn read_event<R: tokio::io::AsyncBufRead + Unpin>(
    reader: &mut R,
    limits: &Limits,
) -> Result<Option<Event>, ProtocolError> {
    use tokio::io::AsyncBufReadExt;

    // Bounded read of the header line.
    let mut line: Vec<u8> = Vec::new();
    loop {
        let buf = reader.fill_buf().await?;
        if buf.is_empty() {
            if line.is_empty() {
                return Ok(None);
            }
            return Err(ProtocolError::Invalid("unterminated header line"));
        }
        if let Some(pos) = buf.iter().position(|&b| b == b'\n') {
            if line.len() + pos > limits.max_line {
                return Err(ProtocolError::TooLarge("header line"));
            }
            line.extend_from_slice(&buf[..pos]);
            reader.consume(pos + 1);
            break;
        }
        if line.len() + buf.len() > limits.max_line {
            return Err(ProtocolError::TooLarge("header line"));
        }
        line.extend_from_slice(buf);
        let n = buf.len();
        reader.consume(n);
    }

    if line.iter().all(|b| b.is_ascii_whitespace()) {
        return Err(ProtocolError::Invalid("empty header line"));
    }

    let parsed: Value =
        serde_json::from_slice(&line).map_err(|e| ProtocolError::Json(e.to_string()))?;
    let mut header = expect_object(parsed, "header is not a JSON object")?;
    let type_ = header
        .remove("type")
        .and_then(|v| match v {
            Value::String(s) => Some(s),
            _ => None,
        })
        .ok_or(ProtocolError::Invalid("missing string 'type'"))?;
    if type_.is_empty() || type_.len() > limits.max_type_len {
        return Err(ProtocolError::Invalid("event 'type' has invalid length"));
    }

    let data_length = checked_len(&header, "data_length", limits.max_data)?;
    let payload_length = checked_len(&header, "payload_length", limits.max_payload)?;

    let mut data = match header.remove("data") {
        None | Some(Value::Null) => Map::new(),
        Some(v) => expect_object(v, "'data' is not a JSON object")?,
    };

    if data_length > 0 {
        let mut buf = vec![0u8; data_length];
        tokio::io::AsyncReadExt::read_exact(reader, &mut buf)
            .await
            .map_err(|_| ProtocolError::Invalid("truncated data block"))?;
        let extra: Value =
            serde_json::from_slice(&buf).map_err(|e| ProtocolError::Json(e.to_string()))?;
        let extra = expect_object(extra, "data block is not a JSON object")?;
        for (k, v) in extra {
            data.insert(k, v);
        }
    }

    let payload = if payload_length > 0 {
        let mut buf = vec![0u8; payload_length];
        tokio::io::AsyncReadExt::read_exact(reader, &mut buf)
            .await
            .map_err(|_| ProtocolError::Invalid("truncated payload block"))?;
        Some(buf)
    } else {
        None
    };

    Ok(Some(Event {
        type_,
        data,
        payload,
    }))
}

/// Write one event (header line + optional data block + optional payload) and flush.
pub async fn write_event<W: tokio::io::AsyncWrite + Unpin>(
    writer: &mut W,
    event: &Event,
) -> Result<(), ProtocolError> {
    use tokio::io::AsyncWriteExt;

    let mut header = Map::new();
    header.insert("type".to_string(), Value::String(event.type_.clone()));
    header.insert(
        "version".to_string(),
        Value::String(WYOMING_VERSION.to_string()),
    );

    let data_bytes = if event.data.is_empty() {
        None
    } else {
        let bytes = serde_json::to_vec(&Value::Object(event.data.clone()))
            .map_err(|e| ProtocolError::Json(e.to_string()))?;
        header.insert("data_length".to_string(), Value::from(bytes.len() as u64));
        Some(bytes)
    };
    let payload_bytes = match &event.payload {
        Some(p) if !p.is_empty() => {
            header.insert("payload_length".to_string(), Value::from(p.len() as u64));
            Some(p.as_slice())
        }
        _ => None,
    };

    let mut header_bytes = serde_json::to_vec(&Value::Object(header))
        .map_err(|e| ProtocolError::Json(e.to_string()))?;
    header_bytes.push(b'\n');

    writer.write_all(&header_bytes).await?;
    if let Some(d) = &data_bytes {
        writer.write_all(d).await?;
    }
    if let Some(p) = payload_bytes {
        writer.write_all(p).await?;
    }
    writer.flush().await?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Typed events
// ---------------------------------------------------------------------------

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Attribution {
    pub name: String,
    pub url: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AsrModel {
    pub name: String,
    pub attribution: Attribution,
    pub installed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    pub languages: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AsrProgram {
    pub name: String,
    pub attribution: Attribution,
    pub installed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    pub models: Vec<AsrModel>,
    #[serde(default)]
    pub supports_transcript_streaming: bool,
    #[serde(default = "default_true")]
    pub requires_external_vad: bool,
    #[serde(default = "default_true")]
    pub prefers_auto_gain_enabled: bool,
    #[serde(default = "default_true")]
    pub prefers_noise_reduction_enabled: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TtsVoiceSpeaker {
    pub name: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TtsVoice {
    pub name: String,
    pub attribution: Attribution,
    pub installed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    pub languages: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speakers: Option<Vec<TtsVoiceSpeaker>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TtsProgram {
    pub name: String,
    pub attribution: Attribution,
    pub installed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    pub voices: Vec<TtsVoice>,
    #[serde(default)]
    pub supports_synthesize_streaming: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct Info {
    #[serde(default)]
    pub asr: Vec<AsrProgram>,
    #[serde(default)]
    pub tts: Vec<TtsProgram>,
}

pub fn describe_event() -> Event {
    Event::new(TYPE_DESCRIBE)
}

/// Build the `info` event with the same keys pywyoming's `Info.event()` emits.
pub fn info_event(info: &Info) -> Event {
    let value = serde_json::to_value(info).unwrap_or(Value::Null);
    let field = |key: &str| value.get(key).cloned().unwrap_or(Value::Array(vec![]));
    Event::new(TYPE_INFO)
        .with_data("asr", field("asr"))
        .with_data("tts", field("tts"))
        .with_data("handle", Value::Array(vec![]))
        .with_data("intent", Value::Array(vec![]))
        .with_data("wake", Value::Array(vec![]))
        .with_data("mic", Value::Array(vec![]))
        .with_data("snd", Value::Array(vec![]))
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Transcribe {
    pub name: Option<String>,
    pub language: Option<String>,
    pub vad_sensitivity: Option<String>,
    pub transcript_names: Vec<String>,
    pub transcript_terms: Vec<String>,
}

fn opt_string(
    data: &Map<String, Value>,
    key: &'static str,
) -> Result<Option<String>, ProtocolError> {
    match data.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(_) => Err(ProtocolError::Invalid("field must be a string")),
    }
}

fn string_list(data: &Map<String, Value>, key: &'static str) -> Result<Vec<String>, ProtocolError> {
    match data.get(key) {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    Value::String(s) => out.push(s.clone()),
                    _ => return Err(ProtocolError::Invalid("list field must contain strings")),
                }
            }
            if out.len() > 1024 {
                return Err(ProtocolError::Invalid("list field too long"));
            }
            Ok(out)
        }
        Some(_) => Err(ProtocolError::Invalid("field must be a list of strings")),
    }
}

impl Transcribe {
    pub fn from_event(event: &Event) -> Result<Self, ProtocolError> {
        Ok(Transcribe {
            name: opt_string(&event.data, "name")?,
            language: opt_string(&event.data, "language")?,
            vad_sensitivity: opt_string(&event.data, "vad_sensitivity")?,
            transcript_names: string_list(&event.data, "transcript_names")?,
            transcript_terms: string_list(&event.data, "transcript_terms")?,
        })
    }
}

pub fn transcript_event(text: &str, language: Option<&str>) -> Event {
    let mut event = Event::new(TYPE_TRANSCRIPT).with_data("text", Value::String(text.to_string()));
    if let Some(language) = language {
        event = event.with_data("language", Value::String(language.to_string()));
    }
    event
}

pub fn error_event(text: &str, code: &str) -> Event {
    Event::new(TYPE_ERROR)
        .with_data("text", Value::String(text.to_string()))
        .with_data("code", Value::String(code.to_string()))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioFormat {
    pub rate: u32,
    pub width: u16,
    pub channels: u16,
}

impl AudioFormat {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        if !(1000..=384_000).contains(&self.rate) {
            return Err(ProtocolError::Invalid("audio rate out of range"));
        }
        if !(1..=4).contains(&self.width) {
            return Err(ProtocolError::Invalid("audio width out of range"));
        }
        if !(1..=8).contains(&self.channels) {
            return Err(ProtocolError::Invalid("audio channels out of range"));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioStart {
    pub format: AudioFormat,
    pub timestamp: Option<u64>,
}

impl AudioStart {
    pub fn from_event(event: &Event) -> Result<Self, ProtocolError> {
        let get = |key: &str| -> Result<Option<u64>, ProtocolError> {
            match event.data.get(key) {
                None | Some(Value::Null) => Ok(None),
                Some(Value::Number(n)) => n.as_u64().map(Some).ok_or(ProtocolError::Invalid(
                    "audio field must be a non-negative integer",
                )),
                Some(_) => Err(ProtocolError::Invalid("audio field must be an integer")),
            }
        };
        let rate = get("rate")?.ok_or(ProtocolError::Invalid("audio-start missing rate"))?;
        let width = get("width")?.ok_or(ProtocolError::Invalid("audio-start missing width"))?;
        let channels =
            get("channels")?.ok_or(ProtocolError::Invalid("audio-start missing channels"))?;
        let format = AudioFormat {
            rate: rate
                .try_into()
                .map_err(|_| ProtocolError::Invalid("rate out of range"))?,
            width: width
                .try_into()
                .map_err(|_| ProtocolError::Invalid("width out of range"))?,
            channels: channels
                .try_into()
                .map_err(|_| ProtocolError::Invalid("channels out of range"))?,
        };
        format.validate()?;
        Ok(AudioStart {
            format,
            timestamp: get("timestamp")?,
        })
    }

    pub fn to_event(&self) -> Event {
        let mut event = Event::new(TYPE_AUDIO_START)
            .with_data("rate", Value::from(self.format.rate))
            .with_data("width", Value::from(self.format.width))
            .with_data("channels", Value::from(self.format.channels));
        if let Some(ts) = self.timestamp {
            event = event.with_data("timestamp", Value::from(ts));
        }
        event
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioChunk {
    pub format: AudioFormat,
    pub audio: Vec<u8>,
    pub timestamp: Option<u64>,
}

impl AudioChunk {
    pub fn from_event(event: &Event) -> Result<Self, ProtocolError> {
        let start = AudioStart::from_event(event)?;
        Ok(AudioChunk {
            format: start.format,
            audio: event.payload.clone().unwrap_or_default(),
            timestamp: start.timestamp,
        })
    }

    pub fn to_event(&self) -> Event {
        Event::new(TYPE_AUDIO_CHUNK)
            .with_data("rate", Value::from(self.format.rate))
            .with_data("width", Value::from(self.format.width))
            .with_data("channels", Value::from(self.format.channels))
            .with_data(
                "timestamp",
                self.timestamp.map(Value::from).unwrap_or(Value::Null),
            )
            .with_payload(self.audio.clone())
    }
}

pub fn audio_stop_event(timestamp: Option<u64>) -> Event {
    Event::new(TYPE_AUDIO_STOP).with_data(
        "timestamp",
        timestamp.map(Value::from).unwrap_or(Value::Null),
    )
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SynthesizeVoice {
    pub name: Option<String>,
    pub language: Option<String>,
    pub speaker: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Synthesize {
    pub text: String,
    pub voice: Option<SynthesizeVoice>,
    pub text_format: Option<String>,
}

impl Synthesize {
    pub fn from_event(event: &Event) -> Result<Self, ProtocolError> {
        let text = match event.data.get("text") {
            Some(Value::String(s)) => s.clone(),
            _ => return Err(ProtocolError::Invalid("synthesize missing string 'text'")),
        };
        let voice = match event.data.get("voice") {
            None | Some(Value::Null) => None,
            Some(Value::Object(obj)) => Some(SynthesizeVoice {
                name: opt_string(obj, "name")?,
                language: opt_string(obj, "language")?,
                speaker: opt_string(obj, "speaker")?,
            }),
            Some(_) => return Err(ProtocolError::Invalid("'voice' must be an object")),
        };
        let text_format = opt_string(&event.data, "text_format")?;
        Ok(Synthesize {
            text,
            voice,
            text_format,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn roundtrip_event_with_data_and_payload() {
        let mut data = Map::new();
        data.insert("rate".into(), Value::from(16000u32));
        data.insert("width".into(), Value::from(2u16));
        data.insert("channels".into(), Value::from(1u16));
        data.insert("timestamp".into(), Value::Null);
        let event = Event {
            type_: TYPE_AUDIO_CHUNK.into(),
            data,
            payload: Some(vec![1, 2, 3, 4]),
        };
        let mut buf = Vec::new();
        write_event(&mut buf, &event).await.unwrap();
        let mut cursor = tokio::io::BufReader::new(buf.as_slice());
        let back = read_event(&mut cursor, &Limits::default())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(back, event);
        assert!(
            read_event(&mut cursor, &Limits::default())
                .await
                .unwrap()
                .is_none()
        );
    }

    #[tokio::test]
    async fn reads_reference_writer_frames() {
        // Frame exactly as written by pywyoming's `write_event`: data block carries the full data,
        // header carries data_length + payload_length.
        let mut raw = Vec::new();
        raw.extend_from_slice(
            b"{\"type\": \"synthesize\", \"version\": \"1.12.0\", \"data_length\": 36}",
        );
        raw.push(b'\n');
        raw.extend_from_slice("{\"text\": \"Olá, mundo!\", \"extra\": 1}".as_bytes());
        raw.extend_from_slice(b"{\"type\":\"audio-chunk\",\"version\":\"1.12.0\",\"data_length\":54,\"payload_length\":3}\n");
        raw.extend_from_slice(b"{\"rate\":24000,\"width\":2,\"channels\":1,\"timestamp\":null}");
        raw.extend_from_slice(&[9, 8, 7]);
        let mut cursor = tokio::io::BufReader::new(raw.as_slice());
        let e1 = read_event(&mut cursor, &Limits::default())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(e1.type_, "synthesize");
        assert_eq!(e1.str_field("text"), Some("Olá, mundo!"));
        assert_eq!(e1.u64_field("extra"), Some(1));
        let e2 = read_event(&mut cursor, &Limits::default())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(e2.type_, "audio-chunk");
        assert_eq!(e2.payload, Some(vec![9, 8, 7]));
    }

    #[tokio::test]
    async fn rejects_oversized_and_malformed() {
        // Oversized header line.
        let big = vec![b'x'; Limits::default().max_line + 10];
        let mut cur = tokio::io::BufReader::new(big.as_slice());
        assert!(matches!(
            read_event(&mut cur, &Limits::default()).await,
            Err(ProtocolError::TooLarge(_))
        ));

        // Oversized payload declaration.
        let raw = b"{\"type\":\"audio-chunk\",\"payload_length\":999999999}\n";
        let mut cur = tokio::io::BufReader::new(&raw[..]);
        assert!(matches!(
            read_event(&mut cur, &Limits::default()).await,
            Err(ProtocolError::TooLarge(_))
        ));

        // Negative length.
        let raw = b"{\"type\":\"audio-chunk\",\"data_length\":-1}\n";
        let mut cur = tokio::io::BufReader::new(&raw[..]);
        assert!(matches!(
            read_event(&mut cur, &Limits::default()).await,
            Err(ProtocolError::Invalid(_))
        ));

        // Truncated data block.
        let raw = b"{\"type\":\"x\",\"data_length\":50}\n{}";
        let mut cur = tokio::io::BufReader::new(&raw[..]);
        assert!(read_event(&mut cur, &Limits::default()).await.is_err());

        // Missing type.
        let raw = b"{\"version\":\"1.12.0\"}\n";
        let mut cur = tokio::io::BufReader::new(&raw[..]);
        assert!(read_event(&mut cur, &Limits::default()).await.is_err());
    }

    #[test]
    fn info_serializes_expected_shape() {
        let info = Info {
            asr: vec![AsrProgram {
                name: "wyoming-tinyasr".into(),
                attribution: Attribution {
                    name: "tinyasr".into(),
                    url: "https://example.invalid".into(),
                },
                installed: true,
                description: None,
                version: Some("0.1.0".into()),
                models: vec![AsrModel {
                    name: "m".into(),
                    attribution: Attribution {
                        name: "a".into(),
                        url: "u".into(),
                    },
                    installed: true,
                    description: None,
                    version: None,
                    languages: vec!["pt-BR".into()],
                }],
                supports_transcript_streaming: false,
                requires_external_vad: true,
                prefers_auto_gain_enabled: false,
                prefers_noise_reduction_enabled: false,
            }],
            tts: vec![],
        };
        let event = info_event(&info);
        let asr = event.data.get("asr").unwrap().as_array().unwrap();
        assert_eq!(asr[0]["models"][0]["languages"][0], "pt-BR");
        assert_eq!(asr[0]["requires_external_vad"], true);
        assert!(event.data.contains_key("tts"));
        assert!(event.data.contains_key("snd"));
    }

    #[test]
    fn transcribe_parses_optional_fields_strictly() {
        let mut e = Event::new(TYPE_TRANSCRIBE);
        e.data
            .insert("language".into(), Value::String("pt-BR".into()));
        e.data
            .insert("transcript_names".into(), serde_json::json!(["Casa"]));
        let t = Transcribe::from_event(&e).unwrap();
        assert_eq!(t.language.as_deref(), Some("pt-BR"));
        assert_eq!(t.transcript_names, vec!["Casa".to_string()]);

        let mut bad = Event::new(TYPE_TRANSCRIBE);
        bad.data.insert("language".into(), Value::from(5));
        assert!(Transcribe::from_event(&bad).is_err());
    }

    #[test]
    fn synthesize_parses_voice_and_rejects_missing_text() {
        let e = Event::new(TYPE_SYNTHESIZE)
            .with_data("text", Value::String("Olá".into()))
            .with_data("voice", serde_json::json!({"name": "pf_dora"}));
        let s = Synthesize::from_event(&e).unwrap();
        assert_eq!(s.text, "Olá");
        assert_eq!(s.voice.unwrap().name.as_deref(), Some("pf_dora"));
        assert!(Synthesize::from_event(&Event::new(TYPE_SYNTHESIZE)).is_err());
    }

    #[test]
    fn audio_start_validation() {
        let mut e = Event::new(TYPE_AUDIO_START);
        e.data.insert("rate".into(), Value::from(16000));
        e.data.insert("width".into(), Value::from(2));
        e.data.insert("channels".into(), Value::from(1));
        let s = AudioStart::from_event(&e).unwrap();
        assert_eq!(
            s.format,
            AudioFormat {
                rate: 16000,
                width: 2,
                channels: 1
            }
        );
        e.data.insert("rate".into(), Value::from(1));
        assert!(AudioStart::from_event(&e).is_err());
    }
}
