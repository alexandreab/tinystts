//! Port of misaki's `EspeakG2P(language="pt-br")` post-processing.
//!
//! Replicates the `phonemizer` pipeline misaki uses (EspeakBackend with
//! `preserve_punctuation=True`, `with_stress=True`, `tie='^'`, default separator word=' ')
//! followed by misaki's phoneme replacements.

use crate::espeak;

/// Default punctuation marks of the `phonemizer` library (`Punctuation.default_marks()`).
const PUNCTUATION_MARKS: &str = ";:,.!?¡¿—…\"«»“”(){}[]";

/// Diphthong / affricate / fricative merges applied to espeak's tie-marked IPA output.
const E2M: &[(&str, &str)] = &[
    ("a^ɪ", "I"),
    ("a^ʊ", "W"),
    ("d^z", "ʣ"),
    ("d^ʒ", "ʤ"),
    ("e^ɪ", "A"),
    ("o^ʊ", "O"),
    ("ə^ʊ", "Q"),
    ("s^s", "S"),
    ("t^s", "ʦ"),
    ("t^ʃ", "ʧ"),
    ("ɔ^ɪ", "Y"),
];

#[derive(Debug, PartialEq, Eq)]
enum Part<'a> {
    Chunk(&'a str),
    Mark(&'a str),
}

fn char_before(text: &str, byte_idx: usize) -> Option<char> {
    text[..byte_idx].chars().next_back()
}

fn char_at(text: &str, byte_idx: usize) -> Option<(char, usize)> {
    text[byte_idx..].chars().next().map(|c| (c, c.len_utf8()))
}

/// Is there a punctuation mark at `i`? Decimal separators (`,` / `.`) between two digits are
/// excluded, mirroring phonemizer's `Punctuation` regex.
fn is_mark_at(text: &str, i: usize) -> Option<usize> {
    let (c, len) = char_at(text, i)?;
    if !PUNCTUATION_MARKS.contains(c) {
        return None;
    }
    if c == ',' || c == '.' {
        let prev_digit = char_before(text, i).is_some_and(|p| p.is_ascii_digit());
        let next_digit = char_at(text, i + len).is_some_and(|(n, _)| n.is_ascii_digit());
        if prev_digit && next_digit {
            return None;
        }
    }
    Some(len)
}

/// Split text into chunks and punctuation marks (phonemizer `Punctuation.preserve`).
fn split_parts(text: &str) -> Vec<Part<'_>> {
    let mut parts = Vec::new();
    let mut chunk_start = 0usize;
    let mut i = 0usize;
    while i < text.len() {
        if is_mark_at(text, i).is_some() {
            // Extend the mark token backwards over directly preceding whitespace.
            let mut mark_start = i;
            while mark_start > chunk_start {
                let Some(prev_char) = char_before(text, mark_start) else {
                    break;
                };
                if prev_char.is_whitespace() && mark_start >= prev_char.len_utf8() {
                    mark_start -= prev_char.len_utf8();
                } else {
                    break;
                }
            }
            let chunk = &text[chunk_start..mark_start];
            if !chunk.is_empty() {
                parts.push(Part::Chunk(chunk));
            }
            // Consume the mark token: whitespace and marks, at least one mark.
            let mut j = i;
            while j < text.len() {
                let Some((c, len)) = char_at(text, j) else {
                    break;
                };
                if c.is_whitespace() || is_mark_at(text, j).is_some() {
                    j += len;
                } else {
                    break;
                }
            }
            parts.push(Part::Mark(&text[i..j]));
            chunk_start = j;
            i = j;
        } else {
            let (_, len) = char_at(text, i).unwrap();
            i += len;
        }
    }
    if chunk_start < text.len() {
        parts.push(Part::Chunk(&text[chunk_start..]));
    }
    parts
}

fn apply_misaki_replacements(input: &str) -> String {
    let mut ps = input.to_string();
    for (old, new) in E2M {
        ps = ps.replace(old, new);
    }
    ps = ps.replace('^', "");
    ps = ps.replace('-', "");
    ps.replace('«', "(").replace('»', ")")
}

/// Phonemize text exactly like `misaki.espeak.EspeakG2P("pt-br")`.
pub fn phonemize(text: &str) -> Result<String, String> {
    // misaki pre-processing: angles to curly quotes, parentheses to guillemets.
    let prepared = text
        .replace('«', "“")
        .replace('»', "”")
        .replace('(', "«")
        .replace(')', "»");

    let parts = split_parts(&prepared);
    if parts.is_empty() {
        return Ok(String::new());
    }

    let mut out = String::new();
    for part in &parts {
        match part {
            Part::Chunk(chunk) => {
                let phonemes = espeak::text_to_phonemes(chunk)?;
                let phonemes = phonemes.trim();
                if !phonemes.is_empty() {
                    out.push_str(phonemes);
                    // phonemizer's post-process keeps a trailing word separator (strip=False);
                    // it is dropped again by the final `.strip()`.
                    out.push(' ');
                }
            }
            Part::Mark(mark) => {
                if out.ends_with(' ') {
                    out.pop();
                }
                out.push_str(mark);
            }
        }
    }
    let out = apply_misaki_replacements(out.trim());
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basic_diphthong_mapping() {
        let ps = phonemize("Acenda a luz da sala.").unwrap();
        assert_eq!(ps, "ˌasˈAŋdæ a lˈuz da sˈalæ.");
    }

    #[test]
    fn parentheses_roundtrip() {
        let ps = phonemize("(teste)").unwrap();
        assert!(ps.contains('(') && ps.contains(')'), "got {ps:?}");
    }

    #[test]
    fn punctuation_only() {
        assert_eq!(phonemize("!!!").unwrap(), "!!!");
    }

    #[test]
    fn decimal_comma_not_split() {
        let parts = split_parts("A temperatura é de 27,5 graus.");
        assert_eq!(
            parts,
            vec![
                Part::Chunk("A temperatura é de 27,5 graus"),
                Part::Mark(".")
            ]
        );
    }
}
