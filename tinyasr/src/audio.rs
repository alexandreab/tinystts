//! Audio conversion for Wyoming audio streams -> 16 kHz mono f32 expected by TinyASR.
//!
//! Supported input: 16 kHz, width 1 (u8) or 2 (s16le), 1 or 2 channels. No resampling is
//! performed; anything else is rejected with `unsupported_audio_format`. HA always sends
//! 16 kHz / s16le / mono.

use wyoming_protocol::AudioFormat;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioError {
    pub code: &'static str,
    pub message: String,
}

fn err(code: &'static str, message: impl Into<String>) -> AudioError {
    AudioError {
        code,
        message: message.into(),
    }
}

pub const RATE: u32 = 16_000;

pub fn validate_format(fmt: AudioFormat) -> Result<(), AudioError> {
    if fmt.rate != RATE {
        return Err(err(
            "unsupported_audio_format",
            format!(
                "unsupported sample rate {} Hz: this service accepts 16 kHz audio (no resampling)",
                fmt.rate
            ),
        ));
    }
    if fmt.width != 1 && fmt.width != 2 {
        return Err(err(
            "unsupported_audio_format",
            format!(
                "unsupported sample width {}: only 8-bit and 16-bit PCM are accepted",
                fmt.width
            ),
        ));
    }
    if fmt.channels != 1 && fmt.channels != 2 {
        return Err(err(
            "unsupported_audio_format",
            format!(
                "unsupported channel count {}: only mono and stereo are accepted",
                fmt.channels
            ),
        ));
    }
    Ok(())
}

/// Streaming converter: keeps partial-frame carryover bytes between chunks.
pub struct Converter {
    fmt: AudioFormat,
    pending: Vec<u8>,
    max_samples: usize,
}

impl Converter {
    pub fn new(fmt: AudioFormat, max_samples: usize) -> Self {
        Converter {
            fmt,
            pending: Vec::new(),
            max_samples,
        }
    }

    /// Append raw PCM bytes (from an audio-chunk payload) and return converted f32 samples.
    pub fn push(&mut self, bytes: &[u8], out: &mut Vec<f32>) -> Result<(), AudioError> {
        self.pending.extend_from_slice(bytes);
        let frame_bytes = self.fmt.width as usize * self.fmt.channels as usize;
        if frame_bytes == 0 {
            return Err(err("unsupported_audio_format", "invalid frame size"));
        }
        let complete = self.pending.len() - (self.pending.len() % frame_bytes);
        self.convert_frames(&self.pending[..complete], out)?;
        // Avoid an immutable borrow clash: convert first into a local then drain.
        let remaining = self.pending.split_off(complete);
        self.pending = remaining;
        if out.len() > self.max_samples {
            return Err(err(
                "audio_too_long",
                format!(
                    "audio exceeds the maximum of {} seconds",
                    self.max_samples / RATE as usize
                ),
            ));
        }
        Ok(())
    }

    #[allow(clippy::chunks_exact_to_as_chunks)]
    fn convert_frames(&self, frames: &[u8], out: &mut Vec<f32>) -> Result<(), AudioError> {
        match (self.fmt.width, self.fmt.channels) {
            (2, 1) => {
                for pair in frames.chunks_exact(2) {
                    let s = i16::from_le_bytes([pair[0], pair[1]]);
                    out.push(s as f32 / 32768.0);
                }
            }
            (1, 1) => {
                for &b in frames {
                    out.push((b as f32 - 128.0) / 128.0);
                }
            }
            (2, 2) => {
                for quad in frames.chunks_exact(4) {
                    let l = i16::from_le_bytes([quad[0], quad[1]]) as f32;
                    let r = i16::from_le_bytes([quad[2], quad[3]]) as f32;
                    out.push((l + r) / 2.0 / 32768.0);
                }
            }
            (1, 2) => {
                for pair in frames.chunks_exact(2) {
                    let l = pair[0] as f32 - 128.0;
                    let r = pair[1] as f32 - 128.0;
                    out.push((l + r) / 2.0 / 128.0);
                }
            }
            _ => return Err(err("unsupported_audio_format", "unsupported format")),
        }
        Ok(())
    }

    /// Finish the stream: any leftover partial frame is an error.
    pub fn finish(self) -> Result<(), AudioError> {
        if self.pending.is_empty() {
            Ok(())
        } else {
            Err(err(
                "invalid_audio",
                format!(
                    "audio stream ended with {} trailing byte(s) of a partial frame",
                    self.pending.len()
                ),
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fmt(rate: u32, width: u16, channels: u16) -> AudioFormat {
        AudioFormat {
            rate,
            width,
            channels,
        }
    }

    #[test]
    fn validates_formats() {
        assert!(validate_format(fmt(16000, 2, 1)).is_ok());
        assert!(validate_format(fmt(16000, 1, 2)).is_ok());
        assert_eq!(
            validate_format(fmt(48000, 2, 1)).unwrap_err().code,
            "unsupported_audio_format"
        );
        assert_eq!(
            validate_format(fmt(16000, 4, 1)).unwrap_err().code,
            "unsupported_audio_format"
        );
        assert_eq!(
            validate_format(fmt(16000, 2, 3)).unwrap_err().code,
            "unsupported_audio_format"
        );
    }

    #[test]
    fn converts_s16le_mono() {
        let mut c = Converter::new(fmt(16000, 2, 1), 1000);
        let mut out = Vec::new();
        c.push(&[0x00, 0x00, 0x00, 0x40], &mut out).unwrap(); // 0, +16384
        assert_eq!(out, vec![0.0, 0.5]);
        c.finish().unwrap();
    }

    #[test]
    fn converts_u8_mono_and_stereo_downmix() {
        let mut c = Converter::new(fmt(16000, 1, 1), 1000);
        let mut out = Vec::new();
        c.push(&[128, 0, 255], &mut out).unwrap();
        assert!((out[0]).abs() < 1e-6);
        assert!((out[1] + 1.0).abs() < 1e-6);
        assert!((out[2] - 127.0 / 128.0).abs() < 1e-6);

        let mut c = Converter::new(fmt(16000, 2, 2), 1000);
        let mut out = Vec::new();
        // L=16384 (+0.5), R=0 -> average 0.25
        c.push(&[0x00, 0x40, 0x00, 0x00], &mut out).unwrap();
        assert!((out[0] - 0.25).abs() < 1e-6);
        c.finish().unwrap();
    }

    #[test]
    fn carries_partial_frames_across_chunks() {
        let mut c = Converter::new(fmt(16000, 2, 1), 1000);
        let mut out = Vec::new();
        c.push(&[0x00], &mut out).unwrap();
        assert!(out.is_empty());
        c.push(&[0x40], &mut out).unwrap();
        assert_eq!(out, vec![0.5]);
        c.finish().unwrap();
    }

    #[test]
    fn rejects_trailing_partial_frame_and_overflow() {
        let mut c = Converter::new(fmt(16000, 2, 1), 2);
        let mut out = Vec::new();
        c.push(&[0x00], &mut out).unwrap();
        assert_eq!(c.finish().unwrap_err().code, "invalid_audio");

        let mut c = Converter::new(fmt(16000, 2, 1), 2);
        let mut out = Vec::new();
        let res = c.push(&[0u8; 8], &mut out);
        assert_eq!(res.unwrap_err().code, "audio_too_long");
    }
}
