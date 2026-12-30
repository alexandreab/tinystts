//! Rule-based pt-BR text normalization applied before G2P.
//!
//! Single pass over the original text; ordered rules; every rule is token-anchored (a number must
//! be adjacent, never inside a word) and unmatched text passes through untouched. Rules never
//! re-scan inserted text, so normalization is structurally idempotent for already-normal text.
//!
//! What is handled here (documented gaps of espeak-ng's pt-BR translation rules):
//!   1. `R$ 1.234,56` -> `1234 reais e 56 centavos`
//!   2. hours: `14h30` -> `14 horas e 30 minutos`, `8h` -> `8 horas`
//!   3. number-attached units: kg/g/mg/km/cm/mm/mL/L/kW-h/kWh/W/V/Hz/°C/°F (see `UNITS`)
//!
//! Everything else (percentages, dates `29/12/2026`, ordinals, abbreviations, decimal comma and
//! thousands separators) is delegated to espeak-ng. The ambiguous `m` (metros vs minutos) is
//! intentionally left untouched.

/// (unit, singular, plural); ordered longest-unit-first, matched only directly after a number.
const UNITS: &[(&str, &str, &str)] = &[
    ("kW-h", "quilowatt-hora", "quilowatts-hora"),
    ("kWh", "quilowatt-hora", "quilowatts-hora"),
    ("kwh", "quilowatt-hora", "quilowatts-hora"),
    ("kg", "quilograma", "quilogramas"),
    ("mg", "miligrama", "miligramas"),
    ("km", "quilômetro", "quilômetros"),
    ("cm", "centímetro", "centímetros"),
    ("mm", "milímetro", "milímetros"),
    ("mL", "mililitro", "mililitros"),
    ("ml", "mililitro", "mililitros"),
    ("Hz", "hertz", "hertz"),
    ("°C", "grau Celsius", "graus Celsius"),
    ("°F", "grau Fahrenheit", "graus Fahrenheit"),
    ("L", "litro", "litros"),
    ("l", "litro", "litros"),
    ("g", "grama", "gramas"),
    ("W", "watt", "watts"),
    ("V", "volt", "volts"),
];

fn prev_char(input: &str, i: usize) -> Option<char> {
    input[..i].chars().next_back()
}

/// Parse an ASCII number starting at `start`: digits with optional `.` thousands groups and one
/// `,` decimal part. Returns (canonical text with thousands dots stripped, end byte index).
fn parse_number(input: &str, start: usize) -> Option<(String, usize)> {
    let b = input.as_bytes();
    if start >= b.len() || !b[start].is_ascii_digit() {
        return None;
    }
    let mut i = start;
    let mut text = String::new();
    while i < b.len() && b[i].is_ascii_digit() {
        text.push(b[i] as char);
        i += 1;
    }
    // Thousands groups: '.' followed by exactly 3 digits (group may repeat).
    loop {
        if i + 3 < b.len()
            && b[i] == b'.'
            && b[i + 1].is_ascii_digit()
            && b[i + 2].is_ascii_digit()
            && b[i + 3].is_ascii_digit()
            && !(i + 4 < b.len() && b[i + 4].is_ascii_digit())
        {
            text.push(b[i + 1] as char);
            text.push(b[i + 2] as char);
            text.push(b[i + 3] as char);
            i += 4;
            continue;
        }
        break;
    }
    // Decimal comma with up to 6 digits (avoid swallowing sentence commas followed by digits
    // such as "1,2" handled fine; "1, 2" not matched because of the space).
    if i + 1 < b.len() && b[i] == b',' && b[i + 1].is_ascii_digit() {
        let mut j = i + 1;
        let mut frac = String::new();
        while j < b.len() && b[j].is_ascii_digit() && frac.len() < 6 {
            frac.push(b[j] as char);
            j += 1;
        }
        // Not a decimal if followed by another digit or letter.
        if !(j < b.len() && (b[j].is_ascii_digit() || b[j].is_ascii_alphabetic())) {
            text.push(',');
            text.push_str(&frac);
            i = j;
        }
    }
    Some((text, i))
}

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

fn boundary_ok(input: &str, end: usize) -> bool {
    match input[end..].chars().next() {
        None => true,
        Some(c) => !is_word_char(c) && c != 'º' && c != 'ª' && c != '°',
    }
}

fn number_value(number: &str) -> Option<u64> {
    if number.contains(',') {
        return None;
    }
    number.parse::<u64>().ok()
}

fn try_currency(input: &str, start: usize) -> Option<(String, usize)> {
    let rest = &input[start..];
    if !rest.starts_with("R$") {
        return None;
    }
    let mut i = start + 2;
    let b = input.as_bytes();
    let mut skipped = 0;
    while i < b.len() && (b[i] == b' ' || input[i..].starts_with('\u{a0}')) && skipped < 1 {
        if b[i] == b' ' {
            i += 1;
        } else {
            i += '\u{a0}'.len_utf8();
        }
        skipped += 1;
    }
    let (number, num_end) = parse_number(input, i)?;
    let (int_part, cents_part) = match number.split_once(',') {
        Some((a, b)) => (a.to_string(), b.to_string()),
        None => (number.clone(), String::new()),
    };
    let int_val: u64 = if int_part.is_empty() {
        0
    } else {
        int_part.parse().ok()?
    };
    let cents_val: u64 = if cents_part.is_empty() {
        0
    } else {
        let mut c = cents_part.clone();
        if c.len() == 1 {
            c.push('0');
        }
        c.parse().ok()?
    };
    let mut phrase = String::new();
    if int_val > 0 {
        if int_val == 1 {
            phrase.push_str("1 real");
        } else {
            phrase.push_str(&format!("{int_val} reais"));
        }
    }
    if cents_val > 0 {
        if !phrase.is_empty() {
            phrase.push_str(" e ");
        }
        if cents_val == 1 {
            phrase.push_str("1 centavo");
        } else {
            phrase.push_str(&format!("{cents_val} centavos"));
        }
    }
    if phrase.is_empty() {
        phrase.push_str("0 reais");
    }
    Some((phrase, num_end))
}

fn try_hour(input: &str, num_end: usize, number: &str) -> Option<(String, usize)> {
    let b = input.as_bytes();
    if num_end >= b.len() || b[num_end] != b'h' {
        return None;
    }
    let hours_val = number_value(number)?;
    let mut i = num_end + 1;
    let mut minutes: Option<u64> = None;
    if i < b.len() && b[i].is_ascii_digit() {
        let mut digits = String::new();
        while i < b.len() && b[i].is_ascii_digit() && digits.len() < 3 {
            digits.push(b[i] as char);
            i += 1;
        }
        if digits.len() > 2 {
            return None;
        }
        minutes = digits.parse::<u64>().ok();
    }
    if !boundary_ok(input, i) {
        return None;
    }
    let mut out = if hours_val == 1 {
        "1 hora".to_string()
    } else {
        format!("{hours_val} horas")
    };
    if let Some(m) = minutes
        && m != 0
    {
        out.push_str(&format!(" e {m} minutos"));
    }
    Some((out, i))
}

fn try_unit(input: &str, num_end: usize, number: &str) -> Option<(String, usize)> {
    let mut i = num_end;
    // Allow one separating space between number and unit.
    if input[i..].starts_with(' ') {
        i += 1;
    } else if input[i..].starts_with('\u{a0}') {
        i += '\u{a0}'.len_utf8();
    }
    let value = number_value(number);
    for (unit, singular, plural) in UNITS {
        if input[i..].starts_with(unit) {
            let end = i + unit.len();
            if !boundary_ok(input, end) {
                continue;
            }
            let word = match value {
                Some(1) => *singular,
                _ => *plural,
            };
            return Some((format!("{number} {word}"), end));
        }
    }
    None
}

/// Normalize pt-BR text for espeak-ng phonemization.
pub fn normalize(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 16);
    let bytes = input.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let prev = prev_char(input, i);
        let prev_blocks_number = prev.is_some_and(|c| is_word_char(c) || c == ',' || c == '.');
        if input[i..].starts_with("R$")
            && !prev.is_some_and(is_word_char)
            && let Some((text, end)) = try_currency(input, i)
        {
            out.push_str(&text);
            i = end;
            continue;
        }
        let c = input[i..].chars().next().unwrap();
        if c.is_ascii_digit()
            && !prev_blocks_number
            && let Some((number, num_end)) = parse_number(input, i)
        {
            if let Some((text, end)) = try_hour(input, num_end, &number) {
                out.push_str(&text);
                i = end;
                continue;
            }
            if let Some((text, end)) = try_unit(input, num_end, &number) {
                out.push_str(&text);
                i = end;
                continue;
            }
        }
        out.push(c);
        i += c.len_utf8();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::normalize;

    #[test]
    fn plain_text_unchanged() {
        for text in [
            "Acenda a luz da sala.",
            "Desligue o ar-condicionado.",
            "Qual é a temperatura do quarto?",
            "Aumentou 45%.",
            "Hoje é 29/12/2026.",
            "Ligue a TV às oito.",
            "Ele disse: «tudo bem» (eu acho).",
            "Palavras com hífen como guarda-chuva.",
            "5m",
            "1º andar, 2ª vez.",
            "Dr. Silva e Sra. Souza chegaram.",
        ] {
            assert_eq!(normalize(text), text, "input: {text}");
        }
    }

    #[test]
    fn currency() {
        assert_eq!(normalize("R$ 25,90"), "25 reais e 90 centavos");
        assert_eq!(
            normalize("Custou R$1.234,56."),
            "Custou 1234 reais e 56 centavos."
        );
        assert_eq!(normalize("R$ 1,00"), "1 real");
        assert_eq!(normalize("R$ 0,50"), "50 centavos");
        assert_eq!(normalize("R$ 100"), "100 reais");
        assert_eq!(normalize("R$ 0,00"), "0 reais");
        assert_eq!(normalize("R$ 1,5"), "1 real e 50 centavos");
        assert_eq!(
            normalize("total de R$ 12,01 hoje"),
            "total de 12 reais e 1 centavo hoje"
        );
        assert_eq!(normalize("OR$ 5"), "OR$ 5"); // not a token boundary
    }

    #[test]
    fn hours() {
        assert_eq!(normalize("São 14h30."), "São 14 horas e 30 minutos.");
        assert_eq!(normalize("Às 8h."), "Às 8 horas.");
        assert_eq!(normalize("Às 1h"), "Às 1 hora");
        assert_eq!(normalize("Às 7h05"), "Às 7 horas e 5 minutos");
        assert_eq!(normalize("18h"), "18 horas");
        assert_eq!(normalize("14h00"), "14 horas");
        assert_eq!(
            normalize("às 8h30 da manhã"),
            "às 8 horas e 30 minutos da manhã"
        );
        assert_eq!(normalize("8hora"), "8hora"); // no boundary
        assert_eq!(normalize("as 8 h"), "as 8 h"); // space form not treated as hour
    }

    #[test]
    fn units() {
        assert_eq!(normalize("Peso: 3,5 kg."), "Peso: 3,5 quilogramas.");
        assert_eq!(normalize("500g"), "500 gramas");
        assert_eq!(normalize("1 kg"), "1 quilograma");
        assert_eq!(normalize("2 L"), "2 litros");
        assert_eq!(normalize("250mL"), "250 mililitros");
        assert_eq!(
            normalize("O consumo foi de 12 kWh."),
            "O consumo foi de 12 quilowatts-hora."
        );
        assert_eq!(normalize("12kW-h"), "12 quilowatts-hora");
        assert_eq!(
            normalize("A temperatura é de 27,5 °C."),
            "A temperatura é de 27,5 graus Celsius."
        );
        assert_eq!(normalize("100 W"), "100 watts");
        assert_eq!(normalize("1 W"), "1 watt");
        assert_eq!(normalize("220 V"), "220 volts");
        assert_eq!(normalize("60 Hz"), "60 hertz");
        assert_eq!(normalize("15 km"), "15 quilômetros");
        assert_eq!(normalize("3 cm"), "3 centímetros");
        assert_eq!(normalize("5 mm"), "5 milímetros");
        assert_eq!(normalize("5 kgx"), "5 kgx"); // no boundary
        assert_eq!(normalize("5g de sal"), "5 gramas de sal");
        // Ambiguous 'm' is not rewritten.
        assert_eq!(normalize("5 m"), "5 m");
    }

    #[test]
    fn idempotent_on_normalized_output() {
        for text in ["R$ 25,90", "Às 14h30", "12 kWh", "3,5 kg", "27,5 °C"] {
            let once = normalize(text);
            let twice = normalize(&once);
            // "25 reais..." contains no numbers followed by units; safe to re-run.
            assert_eq!(once, twice, "input {text}");
        }
    }
}
