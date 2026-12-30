//! Minimal FFI wrapper around the system `libespeak-ng` (GPL-3.0-or-later).
//!
//! Only the calls required for grapheme-to-phoneme conversion are exposed. espeak-ng keeps
//! process-global state and is not thread-safe, so every call into this module happens on the
//! single inference worker thread (or the main thread in `--probe` mode).

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::sync::Mutex;

// espeak-ng constants (speak_lib.h)
const AUDIO_OUTPUT_SYNCHRONOUS: c_int = 2;
const ESPEAK_CHARS_UTF8: c_int = 1;
const ESPEAK_PHONEMES_IPA: c_int = 0x02;
const ESPEAK_PHONEMES_TIE: c_int = 0x80;
const ESPEAK_INITIALIZE_DONT_EXIT: c_int = 0x8000;
/// Tie character U+0361 placed in the high byte of `phonememode` (phonemizer does the same).
const ESPEAK_TIE_CHAR: i32 = 0x0361;

unsafe extern "C" {
    fn espeak_Initialize(
        output: c_int,
        buflength: c_int,
        path: *const c_char,
        options: c_int,
    ) -> c_int;
    fn espeak_SetVoiceByName(name: *const c_char) -> c_int;
    fn espeak_TextToPhonemes(
        textptr: *mut *const c_void,
        textmode: c_int,
        phonememode: c_int,
    ) -> *const c_char;
    fn espeak_Info(path: *mut *const c_char) -> *const c_char;
    fn espeak_Terminate() -> c_int;
}

/// Prevents concurrent use of the global espeak state.
static ESPEAK_LOCK: Mutex<()> = Mutex::new(());

fn find_data_dir() -> Option<std::path::PathBuf> {
    let mut candidates: Vec<std::path::PathBuf> = Vec::new();
    if let Ok(p) = std::env::var("ESPEAK_DATA_PATH")
        && !p.trim().is_empty()
    {
        candidates.push(std::path::PathBuf::from(p));
    }
    for dir in [
        "/usr/lib/x86_64-linux-gnu/espeak-ng-data",
        "/usr/lib/aarch64-linux-gnu/espeak-ng-data",
        "/usr/lib/espeak-ng-data",
        "/usr/share/espeak-ng-data",
    ] {
        candidates.push(std::path::PathBuf::from(dir));
    }
    candidates.into_iter().find(|p| p.is_dir())
}

/// Initialize espeak-ng and select the `pt-br` voice. Idempotent; called implicitly by
/// `text_to_phonemes` as well.
pub fn init() -> Result<String, String> {
    static INIT: std::sync::OnceLock<Result<String, String>> = std::sync::OnceLock::new();
    INIT.get_or_init(init_inner).clone()
}

fn init_inner() -> Result<String, String> {
    let _guard = ESPEAK_LOCK
        .lock()
        .map_err(|_| "espeak lock poisoned".to_string())?;
    let data_dir = find_data_dir();
    let data_cstr = data_dir
        .as_ref()
        .and_then(|p| CString::new(p.to_string_lossy().as_bytes()).ok());
    let (ptr, display) = match &data_cstr {
        Some(c) => (c.as_ptr(), data_dir.as_ref().unwrap().display().to_string()),
        None => (std::ptr::null(), "<espeak default>".to_string()),
    };
    let rate = unsafe {
        espeak_Initialize(
            AUDIO_OUTPUT_SYNCHRONOUS,
            0,
            ptr,
            ESPEAK_INITIALIZE_DONT_EXIT,
        )
    };
    if rate <= 0 {
        return Err(format!(
            "espeak-ng failed to initialize (code {rate}); data dir attempted: {display}"
        ));
    }
    let voice = CString::new("pt-br").unwrap();
    let rc = unsafe { espeak_SetVoiceByName(voice.as_ptr()) };
    if rc != 0 {
        return Err(format!(
            "espeak-ng could not select voice 'pt-br' (code {rc})"
        ));
    }
    let mut path_out: *const c_char = std::ptr::null();
    let version = unsafe {
        let p = espeak_Info(&mut path_out);
        if p.is_null() {
            "unknown".to_string()
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    };
    Ok(version)
}

/// Convert text to IPA phonemes (pt-br voice, tie chars as `^`, clauses joined with a space).
/// Mirrors `phonemizer`'s `EspeakBackend.text_to_phonemes` as used by misaki.
pub fn text_to_phonemes(text: &str) -> Result<String, String> {
    init()?;
    let _guard = ESPEAK_LOCK
        .lock()
        .map_err(|_| "espeak lock poisoned".to_string())?;
    let c_text = CString::new(text).map_err(|_| "text contains NUL byte".to_string())?;
    let mut ptr: *const c_void = c_text.as_ptr() as *const c_void;
    let mut clauses: Vec<String> = Vec::new();
    loop {
        let res = unsafe {
            espeak_TextToPhonemes(
                &mut ptr,
                ESPEAK_CHARS_UTF8,
                ESPEAK_PHONEMES_IPA | ESPEAK_PHONEMES_TIE | (ESPEAK_TIE_CHAR << 8),
            )
        };
        if res.is_null() {
            break;
        }
        let clause = unsafe { CStr::from_ptr(res) }
            .to_string_lossy()
            .into_owned();
        clauses.push(clause);
        if ptr.is_null() {
            break;
        }
    }
    let joined = clauses.join(" ");
    // Tie characters become '^' (phonemizer's tie='^' post-processing).
    Ok(joined.replace('͡', "^"))
}

/// Terminate the espeak library (process exit path / tests).
pub fn terminate() {
    let _guard = ESPEAK_LOCK.lock();
    unsafe {
        espeak_Terminate();
    }
}
