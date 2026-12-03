//! Dates as tfp/predict.py reads them: strptime with the stored formats (CPython's regexes, backtracking and the
//! "unconverted data remains" rule), then NumPy's ISO 8601 parser; seconds since 1970-01-01 (naive UTC); date parts.

use crate::text::{py_is_space, py_strip, Cell};

pub const DATE_FORMATS: [&str; 17] = [
    "%Y-%m-%d", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M", "%Y/%m/%d",
    "%Y/%m/%d %H:%M:%S", "%m/%d/%Y", "%m/%d/%Y %H:%M", "%m/%d/%Y %H:%M:%S", "%d/%m/%Y", "%d/%m/%Y %H:%M", "%d.%m.%Y",
    "%d-%m-%Y", "%m-%d-%Y", "%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S.%f",
];

pub fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2).div_euclid(5) + d - 1;
    let doe = yoe * 365 + yoe.div_euclid(4) - yoe.div_euclid(100) + doy;
    era * 146097 + doe - 719468
}

pub fn civil_from_days(z: i64) -> (i64, i64, i64) {
    let z = z + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe.div_euclid(1460) + doe.div_euclid(36524) - doe.div_euclid(146096)).div_euclid(365);
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe.div_euclid(4) - yoe.div_euclid(100));
    let mp = (5 * doy + 2).div_euclid(153);
    let d = doy - (153 * mp + 2).div_euclid(5) + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (if m <= 2 { y + 1 } else { y }, m, d)
}

fn is_leap(y: i64) -> bool {
    (y % 4 == 0 && y % 100 != 0) || y % 400 == 0
}

fn days_in_month(y: i64, m: i64) -> i64 {
    [31, if is_leap(y) { 29 } else { 28 }, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][(m - 1) as usize]
}

// ------------------------------------------------------------------------------------------ strptime
#[derive(Clone, Debug)]
enum Tok {
    Lit(char),
    Ws,
    Dir(char),
}

fn compile(fmt: &str) -> Option<Vec<Tok>> {
    let c: Vec<char> = fmt.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < c.len() {
        let ch = c[i];
        if ch == '%' {
            let d = *c.get(i + 1)?; // stray % -> ValueError in Python
            if d == '%' {
                out.push(Tok::Lit('%'));
            } else if "dfHmMSY".contains(d) {
                out.push(Tok::Dir(d));
            } else {
                return None; // a directive this runtime does not implement (predict.py's formats use only these)
            }
            i += 2;
        } else if py_is_space(ch) {
            while i < c.len() && py_is_space(c[i]) {
                i += 1;
            }
            out.push(Tok::Ws);
        } else {
            out.push(Tok::Lit(ch));
            i += 1;
        }
    }
    Some(out)
}

#[inline]
fn dig(s: &[char], i: usize) -> bool {
    i < s.len() && s[i].is_ascii_digit()
}
#[inline]
fn in_set(s: &[char], i: usize, lo: char, hi: char) -> bool {
    i < s.len() && s[i] >= lo && s[i] <= hi
}

/// Candidate match lengths of a directive at s[i], in CPython regex alternation order.
fn alternatives(d: char, s: &[char], i: usize, out: &mut Vec<usize>) {
    out.clear();
    match d {
        'd' => {
            if in_set(s, i, '3', '3') && in_set(s, i + 1, '0', '1') {
                out.push(2);
            }
            if in_set(s, i, '1', '2') && dig(s, i + 1) {
                out.push(2);
            }
            if in_set(s, i, '0', '0') && in_set(s, i + 1, '1', '9') {
                out.push(2);
            }
            if in_set(s, i, '1', '9') {
                out.push(1);
            }
            if i < s.len() && s[i] == ' ' && in_set(s, i + 1, '1', '9') {
                out.push(2);
            }
        }
        'f' => {
            let mut n = 0;
            while n < 6 && dig(s, i + n) {
                n += 1;
            }
            for k in (1..=n).rev() {
                out.push(k);
            }
        }
        'H' => {
            if in_set(s, i, '2', '2') && in_set(s, i + 1, '0', '3') {
                out.push(2);
            }
            if in_set(s, i, '0', '1') && dig(s, i + 1) {
                out.push(2);
            }
            if dig(s, i) {
                out.push(1);
            }
        }
        'm' => {
            if in_set(s, i, '1', '1') && in_set(s, i + 1, '0', '2') {
                out.push(2);
            }
            if in_set(s, i, '0', '0') && in_set(s, i + 1, '1', '9') {
                out.push(2);
            }
            if in_set(s, i, '1', '9') {
                out.push(1);
            }
        }
        'M' => {
            if in_set(s, i, '0', '5') && dig(s, i + 1) {
                out.push(2);
            }
            if dig(s, i) {
                out.push(1);
            }
        }
        'S' => {
            if in_set(s, i, '6', '6') && in_set(s, i + 1, '0', '1') {
                out.push(2);
            }
            if in_set(s, i, '0', '5') && dig(s, i + 1) {
                out.push(2);
            }
            if dig(s, i) {
                out.push(1);
            }
        }
        'Y' => {
            if dig(s, i) && dig(s, i + 1) && dig(s, i + 2) && dig(s, i + 3) {
                out.push(4);
            }
        }
        _ => {}
    }
}

fn lit_eq(a: char, b: char) -> bool {
    a == b || (a.is_alphabetic() && a.to_lowercase().eq(b.to_lowercase()))
}

/// First successful match in regex backtracking order (the pattern need not reach the end of s).
fn match_from(toks: &[Tok], ti: usize, s: &[char], si: usize, caps: &mut [(usize, usize); 8]) -> Option<usize> {
    if ti == toks.len() {
        return Some(si);
    }
    match &toks[ti] {
        Tok::Lit(c) => {
            if si < s.len() && lit_eq(*c, s[si]) {
                match_from(toks, ti + 1, s, si + 1, caps)
            } else {
                None
            }
        }
        Tok::Ws => {
            let mut n = 0;
            while si + n < s.len() && py_is_space(s[si + n]) {
                n += 1;
            }
            for k in (1..=n).rev() {
                if let Some(e) = match_from(toks, ti + 1, s, si + k, caps) {
                    return Some(e);
                }
            }
            None
        }
        Tok::Dir(d) => {
            let mut alts = Vec::with_capacity(6);
            alternatives(*d, s, si, &mut alts);
            let slot = "dfHmMSY".find(*d).unwrap();
            for k in alts {
                let saved = caps[slot];
                caps[slot] = (si, si + k);
                if let Some(e) = match_from(toks, ti + 1, s, si + k, caps) {
                    return Some(e);
                }
                caps[slot] = saved;
            }
            None
        }
    }
}

fn int_of(s: &[char], a: usize, b: usize) -> i64 {
    s[a..b].iter().filter(|c| c.is_ascii_digit()).fold(0i64, |v, c| v * 10 + (*c as i64 - '0' as i64))
}

/// datetime.strptime(s, fmt) - EPOCH in seconds, or None when Python raises ValueError.
pub fn strptime_seconds(s: &[char], fmt: &str) -> Option<f64> {
    let toks = compile(fmt)?;
    let mut caps = [(usize::MAX, 0usize); 8];
    let end = match_from(&toks, 0, s, 0, &mut caps)?;
    if end != s.len() {
        return None; // unconverted data remains
    }
    let get = |d: char| {
        let (a, b) = caps["dfHmMSY".find(d).unwrap()];
        if a == usize::MAX {
            None
        } else {
            Some((a, b))
        }
    };
    let y = get('Y').map(|(a, b)| int_of(s, a, b)).unwrap_or(1900);
    let mo = get('m').map(|(a, b)| int_of(s, a, b)).unwrap_or(1);
    let d = get('d').map(|(a, b)| int_of(s, a, b)).unwrap_or(1);
    let hh = get('H').map(|(a, b)| int_of(s, a, b)).unwrap_or(0);
    let mi = get('M').map(|(a, b)| int_of(s, a, b)).unwrap_or(0);
    let ss = get('S').map(|(a, b)| int_of(s, a, b)).unwrap_or(0);
    let us = get('f')
        .map(|(a, b)| {
            let mut v = int_of(s, a, b);
            for _ in (b - a)..6 {
                v *= 10;
            }
            v
        })
        .unwrap_or(0);
    if y < 1 || d > days_in_month(y, mo) || ss > 59 {
        return None;
    }
    let whole = days_from_civil(y, mo, d) * 86400 + hh * 3600 + mi * 60 + ss;
    Some(if us != 0 { micros_to_seconds(whole as i128 * 1_000_000 + us as i128) } else { whole as f64 })
}

/// n microseconds -> seconds, correctly rounded (half to even), as Python's int / int true division in
/// timedelta.total_seconds(). One rounding: n / 10^6 = (n / 5^6) / 2^6, and the power of two is exact. (0.4.6: before,
/// `n as f64 / 1e6` rounded twice once |n| > 2^53, one ulp off for %f dates before about 1685 or after about 2255.)
pub fn micros_to_seconds(n: i128) -> f64 {
    let a = n.unsigned_abs();
    if a < (1u128 << 53) || a >= (1u128 << 63) {
        // Below 2^53 the numerator is exact, so this is one IEEE rounding; at 2^63 and above no date this parser
        // produces reaches it.
        return n as f64 / 1e6;
    }
    let num = a << 64;
    let (q, r) = (num / 15625, num % 15625);
    let bits = 128 - q.leading_zeros();
    let shift = bits - 53; // q >= 2^103 here, so shift > 0
    let mut m = q >> shift;
    let rem = q & ((1u128 << shift) - 1);
    let half = 1u128 << (shift - 1);
    if rem > half || (rem == half && (r != 0 || m & 1 == 1)) {
        m += 1;
    }
    let v = (m as f64) * 2f64.powi(shift as i32 - 64 - 6);
    if n < 0 {
        -v
    } else {
        v
    }
}

// ------------------------------------------------------------------------------------------ NumPy ISO 8601
fn two(s: &[char], i: usize) -> Option<i64> {
    if dig(s, i) && dig(s, i + 1) {
        Some(int_of(s, i, i + 2))
    } else {
        None
    }
}

/// np.datetime64(text, "us") seconds for [+-]Y+[-MM[-DD[THH[:MM[:SS[.f]]][Z|+-hh[[:]mm]]\s*]]]; NaN otherwise.
pub fn numpy_iso_seconds(t: &[char]) -> f64 {
    let low: String = t.iter().collect::<String>().to_lowercase();
    if low == "nat" {
        return f64::NAN; // NaT is missing, as in predict.py since 0.2.1
    }
    let now = || std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0);
    if low == "now" {
        return now().floor();
    }
    if low == "today" {
        return (now() / 86400.0).floor() * 86400.0;
    }
    let n = t.len();
    let mut i = 0;
    let neg = if i < n && (t[i] == '+' || t[i] == '-') {
        i += 1;
        t[0] == '-'
    } else {
        false
    };
    let ys = i;
    while dig(t, i) {
        i += 1;
    }
    if i == ys || i - ys > 18 {
        return f64::NAN;
    }
    let mut y = int_of(t, ys, i);
    if neg {
        y = -y;
    }
    let (mut mo, mut d, mut hh, mut mi, mut ss, mut us, mut off) = (1i64, 1i64, 0i64, 0i64, 0i64, 0i64, 0i64);
    if i < n && t[i] == '-' {
        let Some(m) = two(t, i + 1) else { return f64::NAN };
        mo = m;
        i += 3;
        if i < n && t[i] == '-' {
            let Some(dd) = two(t, i + 1) else { return f64::NAN };
            d = dd;
            i += 3;
            if i < n && t[i] == 'T' {
                let Some(h) = two(t, i + 1) else { return f64::NAN };
                hh = h;
                i += 3;
                if i < n && t[i] == ':' {
                    if let Some(m2) = two(t, i + 1) {
                        mi = m2;
                        i += 3;
                        if i < n && t[i] == ':' {
                            if let Some(s2) = two(t, i + 1) {
                                ss = s2;
                                i += 3;
                                if i < n && t[i] == '.' {
                                    i += 1;
                                    let fs = i;
                                    while dig(t, i) {
                                        i += 1;
                                    }
                                    let mut v = 0i64;
                                    for k in 0..6 {
                                        v = v * 10 + if fs + k < i { t[fs + k] as i64 - '0' as i64 } else { 0 };
                                    }
                                    us = v;
                                }
                            }
                        }
                    }
                }
                if i < n && t[i] == 'Z' {
                    i += 1;
                } else if i < n && (t[i] == '+' || t[i] == '-') {
                    if let Some(oh) = two(t, i + 1) {
                        let sg = if t[i] == '-' { -1 } else { 1 };
                        let mut j = i + 3;
                        let mut om = 0;
                        if j < n && t[j] == ':' {
                            if let Some(v) = two(t, j + 1) {
                                om = v;
                                j += 3;
                            }
                        } else if let Some(v) = two(t, j) {
                            om = v;
                            j += 2;
                        }
                        off = sg * (oh * 60 + om) * 60;
                        i = j;
                    }
                }
                while i < n && py_is_space(t[i]) {
                    i += 1;
                }
            }
        }
    }
    if i != n {
        return f64::NAN;
    }
    if !(1..=12).contains(&mo) || d < 1 || d > days_in_month(y, mo) || hh > 23 || mi > 59 || ss > 59 {
        return f64::NAN;
    }
    let days = days_from_civil(y, mo, d);
    let secs = hh * 3600 + mi * 60 + ss - off;
    if days.abs() < 100000 {
        return (((days * 86400 + secs) as f64) * 1e6 + us as f64) / 1e6;
    }
    let tot = (days as i128) * 86_400_000_000 + (secs as i128) * 1_000_000 + us as i128;
    (tot as i64) as f64 / 1e6 // wraps around int64 as NumPy does
}

/// predict.MISSING_DATE_TEXT: date text read as missing after strip, in any case (pandas writes "NaT").
pub fn is_missing_date_text(s: &str) -> bool {
    matches!(s.to_lowercase().as_str(), "nat" | "nan" | "none" | "null")
}

/// parse_datetime(): one value -> seconds since 1970-01-01 (naive UTC) or NaN.
pub fn parse_datetime<S: AsRef<str>>(c: Cell, formats: &[S]) -> f64 {
    let s = match c {
        Cell::Str(s) => py_strip(s),
        _ => return f64::NAN,
    };
    if s.is_empty() || is_missing_date_text(s) {
        return f64::NAN;
    }
    let chars: Vec<char> = s.chars().collect();
    for f in formats {
        if let Some(v) = strptime_seconds(&chars, f.as_ref()) {
            return v;
        }
    }
    let mut t = chars;
    if let Some(p) = t.iter().position(|&c| c == ' ') {
        t[p] = 'T';
    }
    if t.last() == Some(&'Z') {
        t.pop();
    }
    let n = t.len();
    if n > 19 && (t[n - 6] == '+' || t[n - 6] == '-') && t[n - 3] == ':' {
        t.truncate(n - 6);
    }
    numpy_iso_seconds(&t)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    EpochDays,
    Year,
    Month,
    Day,
    DayOfWeek,
    DayOfYear,
    Hour,
}

impl Part {
    pub fn parse(s: &str) -> Option<Part> {
        Some(match s {
            "epoch_days" => Part::EpochDays,
            "year" => Part::Year,
            "month" => Part::Month,
            "day" => Part::Day,
            "dayofweek" => Part::DayOfWeek,
            "dayofyear" => Part::DayOfYear,
            "hour" => Part::Hour,
            _ => return None,
        })
    }
}

/// date_parts() for one value; NaN stays NaN.
pub fn date_part(sec: f64, p: Part) -> f64 {
    if !sec.is_finite() {
        return f64::NAN;
    }
    let days = (sec / 86400.0).floor();
    let di = days as i64;
    match p {
        Part::EpochDays => sec / 86400.0,
        Part::Year => civil_from_days(di).0 as f64,
        Part::Month => civil_from_days(di).1 as f64,
        Part::Day => civil_from_days(di).2 as f64,
        Part::DayOfWeek => (di + 3).rem_euclid(7) as f64,
        Part::Hour => (sec - days * 86400.0) / 3600.0,
        Part::DayOfYear => (di - days_from_civil(civil_from_days(di).0, 1, 1) + 1) as f64,
    }
}

// ------------------------------------------------------------------------------------------ tfp-datetime/1
// Serving rule of tfp-serving/2 date inputs (reference datetime_v1 rule, byte copy in
// packages/table-runtime/conformance/datetime/): the parser above behind four admission rules, in this order:
// missing text, a non-zero numeric UTC offset (a request error), now/today, then the 0001-9999 year range.

/// 0001-01-01T00:00:00, the first valid instant.
pub const MIN_SECONDS: f64 = -62135596800.0;
/// 10000-01-01T00:00:00, exclusive.
pub const MAX_SECONDS: f64 = 253402300800.0;

/// One date cell under tfp-datetime/1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DateStatus {
    /// Missing: null, NaN, blank text or nat/nan/none/null (any case).
    Missing,
    /// Seconds since 1970-01-01 (naive UTC).
    Valid(f64),
    /// Unreadable text, now/today, a year outside 0001-9999, or a JSON number or boolean.
    Invalid,
    /// A non-zero numeric UTC offset after a clock time or an ISO hour: the whole request is refused.
    Offset,
}

/// datetime_v1.NUMERIC_OFFSET whitespace: [\t\n\x0b\x0c\r\x1c-\x1f ] (re.ASCII).
fn offset_space(c: u8) -> bool {
    matches!(c, b'\t' | b'\n' | 0x0b | 0x0c | b'\r' | 0x1c..=0x1f | b' ')
}

/// datetime_v1.NUMERIC_OFFSET.search(s) on stripped text, true when it matches with a non-zero offset:
/// `(?:[0-9]{2}:[0-9]{2}(?::[0-9.]+)?|[Tt][0-9]{2})WS*([+-])([0-9]{2})(?::?([0-9]{2}))?$`. The pattern is anchored at
/// the end, so it is matched right to left: at most one of the three tail forms fits, and the whitespace run before
/// the sign is maximal because neither prefix ends in whitespace.
pub fn numeric_offset(s: &str) -> bool {
    let b = s.as_bytes();
    let n = b.len();
    let d = |i: usize| i < n && b[i].is_ascii_digit();
    let sign = |i: usize| i < n && (b[i] == b'+' || b[i] == b'-');
    // ([+-])([0-9]{2})(?::?([0-9]{2}))?$
    let (at, hh, mm) = if n >= 6 && sign(n - 6) && d(n - 5) && d(n - 4) && b[n - 3] == b':' && d(n - 2) && d(n - 1) {
        (n - 6, [b[n - 5], b[n - 4]], Some([b[n - 2], b[n - 1]]))
    } else if n >= 5 && sign(n - 5) && d(n - 4) && d(n - 3) && d(n - 2) && d(n - 1) {
        (n - 5, [b[n - 4], b[n - 3]], Some([b[n - 2], b[n - 1]]))
    } else if n >= 3 && sign(n - 3) && d(n - 2) && d(n - 1) {
        (n - 3, [b[n - 2], b[n - 1]], None)
    } else {
        return false;
    };
    let mut p = at;
    while p > 0 && offset_space(b[p - 1]) {
        p -= 1;
    }
    // [Tt][0-9]{2} ending at p
    let hour_only = p >= 3 && (b[p - 3] == b'T' || b[p - 3] == b't') && d(p - 2) && d(p - 1);
    // [0-9]{2}:[0-9]{2} ending at e
    let clock = |e: usize| e >= 5 && d(e - 5) && d(e - 4) && b[e - 3] == b':' && d(e - 2) && d(e - 1);
    // [0-9]{2}:[0-9]{2}:[0-9.]+ ending at p: the maximal [0-9.] run, then ':'
    let mut q = p;
    while q > 0 && (b[q - 1].is_ascii_digit() || b[q - 1] == b'.') {
        q -= 1;
    }
    let seconds = q < p && q >= 1 && b[q - 1] == b':' && clock(q - 1);
    (hour_only || clock(p) || seconds) && (&hh != b"00" || mm.map_or(false, |m| &m != b"00"))
}

/// True when the cell is text with a non-zero numeric offset (classify_v1 would answer Offset), without parsing.
pub fn offset_v1(c: Cell) -> bool {
    match c {
        Cell::Str(s) => numeric_offset(py_strip(s)),
        _ => false,
    }
}

/// datetime_v1.classify(): one cell under tfp-datetime/1 with the column's fitted formats.
pub fn classify_v1<S: AsRef<str>>(c: Cell, formats: &[S]) -> DateStatus {
    let s = match c {
        Cell::Missing => return DateStatus::Missing,
        Cell::Num(x) if x.is_nan() => return DateStatus::Missing, // pandas reads blank text as NaN
        Cell::Str(s) => py_strip(s),
        _ => return DateStatus::Invalid, // a number or a boolean (accepted_types: ["string"])
    };
    if s.is_empty() || is_missing_date_text(s) {
        return DateStatus::Missing;
    }
    if numeric_offset(s) {
        return DateStatus::Offset;
    }
    if matches!(s.to_lowercase().as_str(), "now" | "today") {
        return DateStatus::Invalid;
    }
    let sec = parse_datetime(Cell::Str(s), formats);
    if !sec.is_finite() || !(MIN_SECONDS..MAX_SECONDS).contains(&sec) {
        return DateStatus::Invalid;
    }
    DateStatus::Valid(sec)
}

/// The seconds a tfp-datetime/1 column reads: NaN (missing) unless the cell is valid.
pub fn parse_datetime_v1<S: AsRef<str>>(c: Cell, formats: &[S]) -> f64 {
    match classify_v1(c, formats) {
        DateStatus::Valid(sec) => sec,
        _ => f64::NAN,
    }
}
