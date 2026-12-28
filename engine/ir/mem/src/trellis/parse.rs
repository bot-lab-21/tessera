//! Trellis form names, parsed for GPU decoders.

/// Book 4 of `parse_form_half`: pmul1x, every value E4M3.
const PMUL1X_BOOK: u32 = 4;

/// Book 5 of `parse_form_half`: mul1-f16.
pub const MUL1_F16_BOOK: u32 = 5;

/// Book 6 of `parse_form_any`: q7x quad codebook.
pub const Q7X_BOOK: u32 = 6;

/// Parses `trellis_k{2,3,4}[_{mul1,pmcgx,pmul1x}]` for whole-width E4M3 decoders.
pub fn parse_form(name: &str) -> Option<(u32, u32)> {
    let (k2, book) = parse_form_half(name)?;
    (k2 % 2 == 0 && (book <= 2 || book == PMUL1X_BOOK)).then_some((k2 / 2, book))
}

/// Parses `trellis_kK[_{mul1,pmcgx,pmul1x_f16,pmul1x,mul1_f16}]` as `(2*k, book)`.
pub fn parse_form_half(name: &str) -> Option<(u32, u32)> {
    let rest = name.strip_prefix("trellis_k")?;
    // Longer suffixes first: _pmul1x_f16, _mul1_f16 end in others.
    let books = [
        ("_pmul1x_f16", 3),
        ("_mul1_f16", MUL1_F16_BOOK),
        ("_pmul1x", PMUL1X_BOOK),
        ("_pmcgx", 2),
        ("_mul1", 1),
    ];
    let (k, book) = books
        .into_iter()
        .find_map(|(s, b)| rest.strip_suffix(s).map(|k| (k, b)))
        .unwrap_or((rest, 0));
    let widths = [
        ("1p5", 3),
        ("2", 4),
        ("2p5", 5),
        ("3", 6),
        ("4", 8),
        ("4p5", 9),
        ("5", 10),
        ("6", 12),
    ];
    let fits = |v: u32| match book {
        MUL1_F16_BOOK => v.is_multiple_of(2),
        3 => v <= 9,
        2 | PMUL1X_BOOK => v <= 8,
        _ => v.is_multiple_of(2) && v <= 8,
    };
    let k2 = widths
        .into_iter()
        .find_map(|(s, v)| (s == k && fits(v)).then_some(v))?;
    Some((k2, book))
}

/// Parses `trellis_k{0p75,1,1p25}_q7x` as `(4*k, Q7X_BOOK)`.
fn parse_form_q7x(name: &str) -> Option<(u32, u32)> {
    match name {
        "trellis_k0p75_q7x" => Some((3, Q7X_BOOK)),
        "trellis_k1_q7x" => Some((4, Q7X_BOOK)),
        "trellis_k1p25_q7x" => Some((5, Q7X_BOOK)),
        _ => None,
    }
}

/// Parses half-bit forms as `(2*k, book)`, q7x as `(4*k, 6)`.
pub fn parse_form_any(name: &str) -> Option<(u32, u32)> {
    parse_form_half(name).or_else(|| parse_form_q7x(name))
}

/// Parses `trellis_mix[_{mul1,pmcgx,pmul1x}]` for E4M3 GPU decoders.
pub fn parse_mix_form(name: &str) -> Option<u32> {
    match name.strip_prefix("trellis_mix")? {
        "" => Some(0),
        "_mul1" => Some(1),
        "_pmcgx" => Some(2),
        "_pmul1x" => Some(PMUL1X_BOOK),
        _ => None,
    }
}

/// Parses `trellis_rows_mul1` as its book.
pub fn parse_rows(name: &str) -> Option<u32> {
    (name == "trellis_rows_mul1").then_some(1)
}

/// Parses `trellis_mix[_{mul1,pmcgx,pmul1x_f16,pmul1x}]` as its book.
pub fn parse_mix_half(name: &str) -> Option<u32> {
    match name {
        "trellis_mix_pmul1x_f16" => Some(3),
        _ => parse_mix_form(name),
    }
}
