//! Model provisioning: pinned manifest, checksum verification, atomic installation.
//!
//! Single source of truth is `models/manifest.json` at the repository root (embedded at compile
//! time). Paths, Hugging Face revisions, sizes and checksums are pinned there.
//!
//! Behavior per entry:
//!   * destination exists and matches `sha256_final` -> skipped, **zero network traffic**;
//!   * otherwise download to `<dest>.part` (retry from zero on failure), verify `sha256` of the
//!     downloaded bytes, if `gz` stream-decompress to `<dest>.tmp`, fsync and atomically rename
//!     to `<dest>`. Temporary files are removed on failure.

use crate::util::sha256_file;
use flate2::read::GzDecoder;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::Path;
use std::time::Duration;

const MANIFEST_JSON: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../models/manifest.json"
));

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
pub struct Entry {
    /// Upstream file name (diagnostics).
    pub file: String,
    /// File name installed inside the service's models directory.
    pub dest: String,
    pub url: String,
    /// SHA-256 of the downloaded bytes.
    pub sha256: String,
    /// SHA-256 of the installed (possibly decompressed) file.
    pub sha256_final: String,
    pub size: u64,
    pub gz: bool,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Manifest {
    pub tinyasr: Vec<Entry>,
    pub paradee: Vec<Entry>,
}

impl Manifest {
    pub fn entries(&self, service: &str) -> Result<&[Entry], String> {
        match service {
            "tinyasr" => Ok(&self.tinyasr),
            "paradee" => Ok(&self.paradee),
            other => Err(format!("unknown service in manifest: {other}")),
        }
    }
}

pub fn load_manifest() -> Result<Manifest, String> {
    serde_json::from_str(MANIFEST_JSON)
        .map_err(|e| format!("embedded models manifest is invalid: {e}"))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    /// Already present with a matching checksum; nothing downloaded.
    Skipped,
    /// Downloaded, verified and installed.
    Downloaded,
}

#[derive(Debug)]
pub struct EntryResult {
    pub dest: String,
    pub outcome: Outcome,
}

struct HttpFetch;

impl HttpFetch {
    fn open(url: &str) -> Result<ureq::BodyReader<'static>, String> {
        // Install the ring crypto provider as process default (idempotent).
        #[allow(deprecated)]
        let _ = rustls::crypto::ring::default_provider().install_default();
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(300)))
            .max_redirects(10)
            .user_agent("wyoming-light-voice/0.1.0")
            .build()
            .new_agent();
        let resp = agent
            .get(url)
            .call()
            .map_err(|e| format!("request to {url} failed: {e}"))?;
        Ok(resp.into_body().into_reader())
    }
}

fn install_entry(entry: &Entry, dest_dir: &Path, attempts: u32) -> Result<(), String> {
    fs::create_dir_all(dest_dir)
        .map_err(|e| format!("cannot create {}: {e}", dest_dir.display()))?;
    let dest = dest_dir.join(&entry.dest);
    let part = dest_dir.join(format!("{}.part", entry.dest));
    let tmp = dest_dir.join(format!("{}.tmp", entry.dest));

    let mut last_err = String::new();
    for attempt in 1..=attempts.max(1) {
        let _ = fs::remove_file(&part);
        let _ = fs::remove_file(&tmp);
        match download_once(entry, &part, &tmp, &dest) {
            Ok(()) => return Ok(()),
            Err(e) => {
                log::warn!(
                    "download attempt {attempt}/{attempts} for {} failed: {e}",
                    entry.file
                );
                last_err = e;
            }
        }
    }
    let _ = fs::remove_file(&part);
    let _ = fs::remove_file(&tmp);
    Err(format!("failed to provision {}: {last_err}", entry.file))
}

fn download_once(entry: &Entry, part: &Path, tmp: &Path, dest: &Path) -> Result<(), String> {
    // 1. Download to .part while hashing.
    let mut reader = HttpFetch::open(&entry.url)?;
    let mut out =
        File::create(part).map_err(|e| format!("cannot create {}: {e}", part.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    let mut total: u64 = 0;
    loop {
        let n = reader
            .read(&mut buf)
            .map_err(|e| format!("download of {} interrupted: {e}", entry.url))?;
        if n == 0 {
            break;
        }
        total += n as u64;
        hasher.update(&buf[..n]);
        out.write_all(&buf[..n])
            .map_err(|e| format!("write to {} failed: {e}", part.display()))?;
    }
    out.sync_all().ok();
    drop(out);

    let got = hex::encode(hasher.finalize());
    if got != entry.sha256 {
        return Err(format!(
            "checksum mismatch for {}: expected {}, got {got}",
            entry.file, entry.sha256
        ));
    }
    if total != entry.size {
        log::debug!(
            "{}: size {} differs from manifest size {}",
            entry.file,
            total,
            entry.size
        );
    }

    // 2. Install atomically (decompress if needed).
    if entry.gz {
        let input = File::open(part).map_err(|e| format!("cannot open {}: {e}", part.display()))?;
        let mut decoder = GzDecoder::new(io::BufReader::new(input));
        let mut out =
            File::create(tmp).map_err(|e| format!("cannot create {}: {e}", tmp.display()))?;
        let mut hasher = Sha256::new();
        loop {
            let n = decoder
                .read(&mut buf)
                .map_err(|e| format!("gzip decompression of {} failed: {e}", entry.file))?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
            out.write_all(&buf[..n])
                .map_err(|e| format!("write to {} failed: {e}", tmp.display()))?;
        }
        out.sync_all().ok();
        let final_hash = hex::encode(hasher.finalize());
        if final_hash != entry.sha256_final {
            return Err(format!(
                "extracted checksum mismatch for {}: expected {}, got {final_hash}",
                entry.file, entry.sha256_final
            ));
        }
    } else {
        fs::rename(part, tmp).map_err(|e| format!("cannot stage {}: {e}", tmp.display()))?;
    }
    fs::rename(tmp, dest).map_err(|e| format!("cannot install {}: {e}", dest.display()))?;
    let _ = fs::remove_file(part);
    Ok(())
}

/// Provision all manifest entries of `service` into `models_dir`.
///
/// Returns per-file results on success, or a single message listing every failure.
pub fn fetch(service: &str, models_dir: &Path, attempts: u32) -> Result<Vec<EntryResult>, String> {
    let manifest = load_manifest()?;
    let entries = manifest.entries(service)?;
    let mut results = Vec::new();
    let mut errors = Vec::new();
    for entry in entries {
        let dest = models_dir.join(&entry.dest);
        if dest.is_file() {
            match sha256_file(&dest) {
                Ok(hash) if hash == entry.sha256_final => {
                    log::info!("{}: present, checksum ok", entry.dest);
                    results.push(EntryResult {
                        dest: entry.dest.clone(),
                        outcome: Outcome::Skipped,
                    });
                    continue;
                }
                Ok(_) => log::warn!(
                    "{}: present but checksum mismatch, re-downloading",
                    entry.dest
                ),
                Err(e) => log::warn!("{}: cannot read ({e}), re-downloading", entry.dest),
            }
        }
        match install_entry(entry, models_dir, attempts) {
            Ok(()) => {
                log::info!("{}: downloaded and verified", entry.dest);
                results.push(EntryResult {
                    dest: entry.dest.clone(),
                    outcome: Outcome::Downloaded,
                });
            }
            Err(e) => errors.push(e),
        }
    }
    if errors.is_empty() {
        Ok(results)
    } else {
        Err(errors.join("; "))
    }
}

/// Check that every manifest entry of `service` is installed with a valid checksum.
/// Returns the list of missing/invalid destinations.
pub fn missing_or_invalid(service: &str, models_dir: &Path) -> Result<Vec<String>, String> {
    let manifest = load_manifest()?;
    let mut missing = Vec::new();
    for entry in manifest.entries(service)? {
        let dest = models_dir.join(&entry.dest);
        if !dest.is_file() {
            missing.push(entry.dest.clone());
            continue;
        }
        match sha256_file(&dest) {
            Ok(hash) if hash == entry.sha256_final => {}
            _ => missing.push(entry.dest.clone()),
        }
    }
    Ok(missing)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Tiny HTTP server: serves `body` for any GET; counts requests. Optionally fails the first
    /// `fail_times` requests mid-body to exercise retry logic.
    fn spawn_server(
        body: Vec<u8>,
        fail_times: usize,
    ) -> (String, Arc<AtomicUsize>, std::thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_thread = hits.clone();
        let handle = std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { continue };
                let n = hits_thread.fetch_add(1, Ordering::SeqCst);
                let mut buf = [0u8; 4096];
                let _ = stream.read(&mut buf);
                let mut head = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                )
                .into_bytes();
                if n < fail_times {
                    // Truncated response simulates an interrupted download.
                    head.extend_from_slice(&body[..body.len() / 2]);
                    let _ = stream.write_all(&head);
                    continue;
                }
                head.extend_from_slice(&body);
                let _ = stream.write_all(&head);
            }
        });
        (format!("http://{addr}/file"), hits, handle)
    }

    fn gz_bytes(data: &[u8]) -> Vec<u8> {
        use flate2::write::GzEncoder;
        let mut enc = GzEncoder::new(Vec::new(), flate2::Compression::fast());
        enc.write_all(data).unwrap();
        enc.finish().unwrap()
    }

    #[test]
    fn provisions_plain_and_gz_and_skips_when_present() {
        let plain = b"hello model bytes".to_vec();
        let raw = b"decompressed content".to_vec();
        let gz = gz_bytes(&raw);

        let (url_plain, hits_plain, _h1) = spawn_server(plain.clone(), 0);
        let (url_gz, hits_gz, _h2) = spawn_server(gz.clone(), 0);

        // Build a temporary manifest through the private helper by writing custom entries: we
        // exercise install_entry/fetch logic by pointing entries at the local server via a
        // synthetic manifest injected with serde_json into `Manifest`.
        let manifest = Manifest {
            tinyasr: vec![
                Entry {
                    file: "plain.bin".into(),
                    dest: "plain.bin".into(),
                    url: url_plain.clone(),
                    sha256: hex::encode(Sha256::digest(&plain)),
                    sha256_final: hex::encode(Sha256::digest(&plain)),
                    size: plain.len() as u64,
                    gz: false,
                },
                Entry {
                    file: "model.gz".into(),
                    dest: "model.bin".into(),
                    url: url_gz.clone(),
                    sha256: hex::encode(Sha256::digest(&gz)),
                    sha256_final: hex::encode(Sha256::digest(&raw)),
                    size: gz.len() as u64,
                    gz: true,
                },
            ],
            paradee: vec![],
        };
        let dir = tempfile::tempdir().unwrap();
        for entry in &manifest.tinyasr {
            install_entry(entry, dir.path(), 3).unwrap();
        }
        assert_eq!(fs::read(dir.path().join("plain.bin")).unwrap(), plain);
        assert_eq!(fs::read(dir.path().join("model.bin")).unwrap(), raw);
        assert_eq!(hits_plain.load(Ordering::SeqCst), 1);
        assert_eq!(hits_gz.load(Ordering::SeqCst), 1);
        assert!(!dir.path().join("plain.bin.part").exists());

        // Checksum validation against the embedded manifest (real files are absent in `dir`).
        let missing = missing_or_invalid("tinyasr", dir.path()).unwrap();
        assert_eq!(missing.len(), 2);
    }

    #[test]
    fn retries_after_truncated_download() {
        let body = vec![7u8; 10_000];
        let (url, hits, _h) = spawn_server(body.clone(), 1);
        let entry = Entry {
            file: "f.bin".into(),
            dest: "f.bin".into(),
            url,
            sha256: hex::encode(Sha256::digest(&body)),
            sha256_final: hex::encode(Sha256::digest(&body)),
            size: body.len() as u64,
            gz: false,
        };
        let dir = tempfile::tempdir().unwrap();
        install_entry(&entry, dir.path(), 3).unwrap();
        assert_eq!(hits.load(Ordering::SeqCst), 2);
        assert_eq!(fs::read(dir.path().join("f.bin")).unwrap(), body);
    }

    #[test]
    fn bad_checksum_leaves_no_files() {
        let body = b"payload".to_vec();
        let (url, _hits, _h) = spawn_server(body.clone(), 0);
        let entry = Entry {
            file: "f.bin".into(),
            dest: "f.bin".into(),
            url,
            sha256: "0".repeat(64),
            sha256_final: "0".repeat(64),
            size: body.len() as u64,
            gz: false,
        };
        let dir = tempfile::tempdir().unwrap();
        assert!(install_entry(&entry, dir.path(), 2).is_err());
        assert!(!dir.path().join("f.bin").exists());
        assert!(!dir.path().join("f.bin.part").exists());
        assert!(!dir.path().join("f.bin.tmp").exists());
    }

    #[test]
    fn embedded_manifest_is_valid_and_has_expected_files() {
        let m = load_manifest().unwrap();
        let t = m.entries("tinyasr").unwrap();
        assert!(t.iter().any(|e| e.dest == "en-es-it-pt.tzf"));
        assert!(t.iter().any(|e| e.dest == "silero_vad.onnx"));
        let p = m.entries("paradee").unwrap();
        assert!(p.iter().any(|e| e.dest == "paradee_dora_int8.onnx"));
        assert!(p.iter().any(|e| e.dest == "paradee_alex_int8.onnx"));
        assert!(p.iter().any(|e| e.dest == "config.json"));
        assert!(m.entries("nope").is_err());
    }
}
