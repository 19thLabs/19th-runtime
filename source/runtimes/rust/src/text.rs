//! Raw cell values and Python-compatible text rules from tfp/predict.py: str.strip() whitespace, float(text),
//! canon() (one string per categorical level) and _num() (one number per raw value).

use std::borrow::Cow;

/// One raw cell, borrowed. A CSV gives `Str` (an empty cell is `Str("")`, which every rule treats as missing).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Cell<'a> {
    Missing,
    Str(&'a str),
    Num(f64),
    Int(i64),
    Bool(bool),
}

/// One raw cell, owned (for in-memory rows).
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Missing,
    Str(String),
    Num(f64),
    Int(i64),
    Bool(bool),
}

impl Value {
    pub fn cell(&self) -> Cell<'_> {
        match self {
            Value::Missing => Cell::Missing,
            Value::Str(s) => Cell::Str(s),
            Value::Num(x) => Cell::Num(*x),
            Value::Int(i) => Cell::Int(*i),
            Value::Bool(b) => Cell::Bool(*b),
        }
    }
}

impl From<&str> for Value {
    fn from(s: &str) -> Self {
        Value::Str(s.to_string())
    }
}
impl From<String> for Value {
    fn from(s: String) -> Self {
        Value::Str(s)
    }
}
impl From<f64> for Value {
    fn from(x: f64) -> Self {
        Value::Num(x)
    }
}
impl From<i64> for Value {
    fn from(x: i64) -> Self {
        Value::Int(x)
    }
}
impl From<bool> for Value {
    fn from(x: bool) -> Self {
        Value::Bool(x)
    }
}
impl<T: Into<Value>> From<Option<T>> for Value {
    fn from(x: Option<T>) -> Self {
        x.map(Into::into).unwrap_or(Value::Missing)
    }
}

/// Python str.isspace() for the characters str.strip() removes.
#[inline]
pub fn py_is_space(c: char) -> bool {
    matches!(c, '\t' | '\n' | '\x0b' | '\x0c' | '\r' | '\x1c'..='\x1f' | ' ' | '\u{85}' | '\u{a0}' | '\u{1680}'
        | '\u{2000}'..='\u{200a}' | '\u{2028}' | '\u{2029}' | '\u{202f}' | '\u{205f}' | '\u{3000}')
}

#[inline]
pub fn py_strip(s: &str) -> &str {
    s.trim_matches(py_is_space)
}

fn scan_digits(b: &[u8], mut i: usize) -> Option<usize> {
    // \d(_?\d)*  -> index after the run, or None if no digit at i
    if i >= b.len() || !b[i].is_ascii_digit() {
        return None;
    }
    i += 1;
    loop {
        if i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        } else if i + 1 < b.len() && b[i] == b'_' && b[i + 1].is_ascii_digit() {
            i += 2;
        } else {
            return Some(i);
        }
    }
}

const POW10_F64: [f64; 16] = [
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7,
    1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
];

/// Fast single-pass ASCII decimal parser for standard numbers (`-?digits(.digits)?`, <= 15 digits,
/// exact IEEE-754 f64 via integer mantissa / exact power of 10). Returns `None` to fall back.
#[inline(always)]
fn fast_ascii_float(b: &[u8]) -> Option<f64> {
    let n = b.len();
    if n == 0 || n > 18 {
        return None;
    }
    let mut i = 0;
    let neg = if b[0] == b'-' {
        i = 1;
        true
    } else if b[0] == b'+' {
        i = 1;
        false
    } else {
        false
    };
    if i >= n {
        return None;
    }
    let mut mant: u64 = 0;
    let mut digits = 0usize;
    let mut frac_digits = 0usize;
    let mut saw_dot = false;
    while i < n {
        let c = b[i];
        if c.is_ascii_digit() {
            mant = mant * 10 + (c - b'0') as u64;
            digits += 1;
            if saw_dot {
                frac_digits += 1;
            }
            if digits > 15 {
                return None;
            }
        } else if c == b'.' && !saw_dot {
            saw_dot = true;
        } else {
            return None;
        }
        i += 1;
    }
    if digits == 0 {
        return None;
    }
    let val = if frac_digits == 0 {
        mant as f64
    } else {
        (mant as f64) / POW10_F64[frac_digits]
    };
    Some(if neg { -val } else { val })
}

/// float(text) as Python reads it (decimal, exponent, '_' between digits); non-finite and unparseable -> NaN.
pub fn py_float(s: &str) -> f64 {
    let b0 = s.as_bytes();
    if !b0.is_empty() && b0[0] > b' ' && b0[b0.len() - 1] > b' ' && b0[0] < 0x80 && b0[b0.len() - 1] < 0x80 {
        if let Some(v) = fast_ascii_float(b0) {
            return v;
        }
    }
    let t = py_strip(s);
    let b = t.as_bytes();
    if let Some(v) = fast_ascii_float(b) {
        return v;
    }
    let mut i = 0;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        i += 1;
    }
    if let Some(j) = scan_digits(b, i) {
        i = j;
        if i < b.len() && b[i] == b'.' {
            i += 1;
            if let Some(j) = scan_digits(b, i) {
                i = j;
            }
        }
    } else if i < b.len() && b[i] == b'.' {
        match scan_digits(b, i + 1) {
            Some(j) => i = j,
            None => return f64::NAN,
        }
    } else {
        return f64::NAN; // includes inf / nan words: predict.py turns them into NaN as well
    }
    if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
        let mut j = i + 1;
        if j < b.len() && (b[j] == b'+' || b[j] == b'-') {
            j += 1;
        }
        match scan_digits(b, j) {
            Some(k) => i = k,
            None => return f64::NAN,
        }
    }
    if i != b.len() {
        return f64::NAN;
    }
    let clean: Cow<str> = if t.contains('_') { Cow::Owned(t.replace('_', "")) } else { Cow::Borrowed(t) };
    let clean = clean.strip_prefix('+').unwrap_or(&clean);
    match clean.parse::<f64>() {
        Ok(f) if f.is_finite() => f,
        _ => f64::NAN,
    }
}

/// repr(float) for a finite double: shortest round-trip digits, exponent form below 1e-4 and from 1e16.
pub fn py_repr_f64(x: f64) -> String {
    let e = format!("{:e}", x);
    let (mant, exp) = e.split_once('e').unwrap_or((&e, "0"));
    let exp: i32 = exp.parse().unwrap_or(0);
    if !(-4..16).contains(&exp) {
        format!("{}e{}{:02}", mant, if exp < 0 { '-' } else { '+' }, exp.abs())
    } else {
        format!("{}", x)
    }
}

/// canon() for a float: NaN -> None; integral -> integer text ("3"); otherwise repr.
pub fn canon_f64(f: f64) -> Option<String> {
    if f.is_nan() {
        return None;
    }
    if f.is_infinite() {
        return Some(if f > 0.0 { "inf".into() } else { "-inf".into() });
    }
    if f.fract() == 0.0 {
        return Some(if f == 0.0 { "0".into() } else { format!("{:.0}", f) });
    }
    Some(py_repr_f64(f))
}

/// canon(): one string per categorical value; missing (None, NaN, empty or blank text) -> None.
pub fn canon<'a>(c: Cell<'a>) -> Option<Cow<'a, str>> {
    match c {
        Cell::Missing => None,
        Cell::Str(s) => {
            let t = py_strip(s);
            if t.is_empty() {
                None
            } else {
                Some(Cow::Borrowed(t))
            }
        }
        Cell::Bool(b) => Some(Cow::Borrowed(if b { "True" } else { "False" })),
        Cell::Int(i) => Some(Cow::Owned(i.to_string())),
        Cell::Num(f) => canon_f64(f).map(Cow::Owned),
    }
}

/// Letter case folded for level matching: ASCII A-Z to a-z only, so every runtime (Rust, JavaScript, Python, Go)
/// folds the same text the same way. Borrowed when there is nothing to fold.
#[inline]
pub fn fold_case(s: &str) -> Cow<'_, str> {
    if s.bytes().any(|b| b.is_ascii_uppercase()) {
        Cow::Owned(s.to_ascii_lowercase())
    } else {
        Cow::Borrowed(s)
    }
}

/// The texts true / false (stripped, any ASCII case) as 1 / 0; None for any other text.
#[inline]
pub fn bool_text(s: &str) -> Option<f64> {
    let t = py_strip(s);
    if t.eq_ignore_ascii_case("true") {
        Some(1.0)
    } else if t.eq_ignore_ascii_case("false") {
        Some(0.0)
    } else {
        None
    }
}

/// One raw value of a number column -> f64, as predict.py's numeric_values reads it: NaN for missing / unparseable /
/// infinite, and the texts true / false (stripped, any ASCII case) as 1 / 0, as JSON true / false.
#[inline]
pub fn num(c: Cell) -> f64 {
    match c {
        Cell::Missing => f64::NAN,
        Cell::Bool(b) => b as u8 as f64,
        Cell::Int(i) => i as f64,
        Cell::Num(f) => {
            if f.is_finite() {
                f
            } else {
                f64::NAN
            }
        }
        Cell::Str(s) => {
            let f = py_float(s);
            if f.is_nan() {
                bool_text(s).unwrap_or(f)
            } else {
                f
            }
        }
    }
}

/// '%.6g' as Python prints it (for the CLI's default CSV output).
pub fn fmt_g(x: f64, prec: usize) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf".into() } else { "-inf".into() };
    }
    if x == 0.0 {
        return if x.is_sign_negative() { "-0".into() } else { "0".into() };
    }
    let e = format!("{:.*e}", prec - 1, x);
    let (mant, exp) = e.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    if exp < -4 || exp >= prec as i32 {
        let mut m = mant.to_string();
        if m.contains('.') {
            while m.ends_with('0') {
                m.pop();
            }
            if m.ends_with('.') {
                m.pop();
            }
        }
        format!("{}e{}{:02}", m, if exp < 0 { '-' } else { '+' }, exp.abs())
    } else {
        let d = (prec as i32 - 1 - exp).max(0) as usize;
        let mut s = format!("{:.*}", d, x);
        if s.contains('.') {
            while s.ends_with('0') {
                s.pop();
            }
            if s.ends_with('.') {
                s.pop();
            }
        }
        s
    }
}
