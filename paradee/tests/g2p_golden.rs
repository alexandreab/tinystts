//! Golden G2P tests: phoneme strings captured from python misaki 0.9.4 EspeakG2P("pt-br")
//! linked against espeak-ng 1.52.

use serde::Deserialize;
use std::path::PathBuf;
use wyoming_paradee::espeak;
use wyoming_paradee::g2p;

#[derive(Deserialize)]
struct Golden {
    espeak_version: String,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    text: String,
    phonemes: String,
}

#[test]
fn phonemes_match_misaki_golden() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../tests/fixtures/g2p_golden.json");
    let raw = std::fs::read_to_string(&path).expect("run scripts/gen-fixtures.sh first");
    let golden: Golden = serde_json::from_str(&raw).unwrap();
    let version = espeak::init().expect("espeak init");
    assert!(
        version.starts_with(&golden.espeak_version),
        "espeak-ng version drift: goldens were recorded with {} but the linked library reports {}",
        golden.espeak_version,
        version
    );
    let mut failures = Vec::new();
    for case in &golden.cases {
        let got = g2p::phonemize(&case.text).unwrap();
        if got != case.phonemes {
            failures.push(format!(
                "{:?}: expected {:?}, got {:?}",
                case.text, case.phonemes, got
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "g2p mismatches:\n{}",
        failures.join("\n")
    );
}
