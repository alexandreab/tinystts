//! ONNX Runtime session wrapper for the per-voice Paradee models.

use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::Tensor;
use std::path::Path;

/// One loaded Paradee voice session. Created once at startup and reused for every request.
pub struct TtsSession {
    session: Session,
    voice: String,
}

impl TtsSession {
    pub fn load(
        env: &ort::environment::Environment,
        path: &Path,
        threads: u32,
        voice: &str,
    ) -> Result<Self, String> {
        if !path.is_file() {
            return Err(format!("model file not found: {}", path.display()));
        }
        let builder = Session::builder(env)
            .map_err(|e| format!("failed to create ORT session builder: {e}"))?;
        let mut builder = builder
            .with_intra_threads(threads.max(1) as usize)
            .map_err(|e| format!("failed to set intra-op threads: {e}"))?
            .with_inter_threads(1)
            .map_err(|e| format!("failed to set inter-op threads: {e}"))?
            .with_optimization_level(GraphOptimizationLevel::All)
            .map_err(|e| format!("failed to set optimization level: {e}"))?;
        let session = builder
            .commit_from_file(path)
            .map_err(|e| format!("failed to load ONNX model {}: {e}", path.display()))?;
        Ok(TtsSession {
            session,
            voice: voice.to_string(),
        })
    }

    pub fn voice(&self) -> &str {
        &self.voice
    }

    /// Run one chunk: `input_ids` is already padded with 0 at both ends (len <= 512).
    pub fn run(&mut self, input_ids: &[i64], speed: f32) -> Result<Vec<f32>, String> {
        let ids = Tensor::from_array((vec![1i64, input_ids.len() as i64], input_ids.to_vec()))
            .map_err(|e| format!("failed to create input_ids tensor: {e}"))?;
        let speed_t = Tensor::from_array((vec![1i64], vec![speed]))
            .map_err(|e| format!("failed to create speed tensor: {e}"))?;
        let outputs = self
            .session
            .run(ort::inputs!["input_ids" => ids, "speed" => speed_t])
            .map_err(|e| format!("ONNX inference failed: {e}"))?;
        let value = outputs
            .get("waveform")
            .ok_or_else(|| "ONNX model output 'waveform' missing".to_string())?;
        let (_shape, data) = value
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("failed to extract waveform tensor: {e}"))?;
        Ok(data.to_vec())
    }
}
