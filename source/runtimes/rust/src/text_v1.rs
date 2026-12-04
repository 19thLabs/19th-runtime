//! The tfp-text-v1 reader (unchanged hashes): a text's tagged FNV-1a fragments
//! and their bucket counts. Tool 0.12.0's native text section (`native_text.rs`) reads with it; `read_buckets` takes
//! the reader's own bucket count (16,384 in October; a parameter of each stored reader).
//! Also tfp-text-v2 (`Reader::V2`, `read_buckets_with`): v1 except that every Chinese / Japanese character
//! (`is_cjk`) is a word on its own; text without such a character reads the same under both.
//! `Option<&str>` guarantees valid UTF-8. JSON/CSV adapters must refuse nonstrings
//! and malformed encodings before calling this API; only None and "" are missing.
//! Casing comes entirely from frozen data, never the Rust/host lowercase tables.

use std::collections::BTreeMap;
include!("text_lower_v1_data.rs");

pub const SPEC: &str = "tfp-text-v1-candidate";
pub const LOWER_SPEC: &str = "tfp-lower-v1-candidate";
pub const READ_LIMIT: usize = 2000;
pub const SEGMENT_LIMIT: usize = 1000;
pub const BUCKETS: u32 = 16384;

/// The text readers a native text section may name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reader {
    /// `tfp-text-v1`: words are runs of non-separators.
    V1,
    /// `tfp-text-v2`: v1, with each code point of `CJK_RANGES` a word on its own.
    V2,
}

impl Reader {
    /// The reader a file names (`tfp-text-v1` / `tfp-text-v2`); None for any other name.
    pub fn from_name(name: &str) -> Option<Reader> {
        match name {
            "tfp-text-v1" => Some(Reader::V1),
            "tfp-text-v2" => Some(Reader::V2),
            _ => None,
        }
    }
}

/// tfp-text-v2's own-word code points (closed ranges, ascending): the iteration mark U+3005, Hiragana, Katakana,
/// Katakana Phonetic Extensions, CJK Extension A, CJK Unified Ideographs, CJK Compatibility Ideographs, Halfwidth
/// Katakana, CJK Extensions B-F.
pub const CJK_RANGES: &[(u32, u32)] = &[
    (0x3005, 0x3005),
    (0x3040, 0x309f),
    (0x30a0, 0x30ff),
    (0x31f0, 0x31ff),
    (0x3400, 0x4dbf),
    (0x4e00, 0x9fff),
    (0xf900, 0xfaff),
    (0xff66, 0xff9f),
    (0x20000, 0x2ebef),
];

/// tfp-text-v2's own-word rule, independent of host Unicode properties.
pub fn is_cjk(cp: u32) -> bool {
    in_ranges(cp, CJK_RANGES)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextFeatures {
    pub original_codepoints: usize,
    pub read_codepoints: usize,
    pub missing: bool,
    pub cut: bool,
    pub hashes: Vec<u32>,
    pub counts: Vec<(u32, u32)>,
}

fn in_ranges(cp: u32, ranges: &[(u32, u32)]) -> bool {
    let (mut low, mut high) = (0, ranges.len());
    while low < high {
        let mid = low + (high - low) / 2;
        let (start, end) = ranges[mid];
        if cp < start {
            high = mid;
        } else if cp > end {
            low = mid + 1;
        } else {
            return true;
        }
    }
    false
}

fn lower_points(points: &[u32]) -> Vec<u32> {
    // Original-scalar context; Case_Ignorable takes precedence over Cased.
    // Forward/backward sweeps avoid repeatedly rescanning combining-mark runs.
    let mut before = vec![false; points.len()];
    let mut after = vec![false; points.len()];
    let mut cased = false;
    for (i, &cp) in points.iter().enumerate() {
        before[i] = cased;
        if !in_ranges(cp, CASE_IGNORABLE) {
            cased = in_ranges(cp, CASED);
        }
    }
    cased = false;
    for i in (0..points.len()).rev() {
        after[i] = cased;
        if !in_ranges(points[i], CASE_IGNORABLE) {
            cased = in_ranges(points[i], CASED);
        }
    }
    let mut result = Vec::with_capacity(points.len());
    for (i, &cp) in points.iter().enumerate() {
        if cp == 0x03a3 {
            result.push(if before[i] && !after[i] {
                0x03c2
            } else {
                0x03c3
            });
        } else {
            match LOWER.binary_search_by_key(&cp, |&(source, _)| source) {
                Ok(index) => result.extend_from_slice(LOWER[index].1),
                Err(_) => result.push(cp),
            }
        }
    }
    result
}

fn points_string(points: &[u32]) -> String {
    points
        .iter()
        .map(|&cp| char::from_u32(cp).expect("frozen mappings contain Unicode scalars"))
        .collect()
}

pub fn frozen_lower(text: &str) -> String {
    let points: Vec<u32> = text.chars().map(|character| character as u32).collect();
    points_string(&lower_points(&points))
}

pub fn is_sep(cp: u32) -> bool {
    if cp < 0x80 {
        return !((0x41..=0x5a).contains(&cp)
            || (0x61..=0x7a).contains(&cp)
            || (0x30..=0x39).contains(&cp));
    }
    (0x80..=0xbf).contains(&cp)
        || cp == 0xd7
        || cp == 0xf7
        || (0x2000..=0x206f).contains(&cp)
        || (0x3000..=0x3003).contains(&cp)
        || (0xfe10..=0xfe1f).contains(&cp)
        || (0xfe30..=0xfe4f).contains(&cp)
        || (0xff01..=0xff0f).contains(&cp)
        || (0xff1a..=0xff20).contains(&cp)
        || cp == 0xfeff
}

pub fn fragment_hash(tag: u8, payload: &[u8]) -> u32 {
    let mut hash = (0x811c9dc5_u32 ^ tag as u32).wrapping_mul(0x01000193);
    for &byte in payload {
        hash = (hash ^ byte as u32).wrapping_mul(0x01000193);
    }
    hash
}

/// FNV-1a over the UTF-8 bytes of code points, continuing from `hash` (no allocation).
#[inline]
fn feed(mut hash: u32, points: &[u32]) -> u32 {
    let mut buf = [0u8; 4];
    for &cp in points {
        let c = char::from_u32(cp).expect("frozen mappings contain Unicode scalars");
        for &byte in c.encode_utf8(&mut buf).as_bytes() {
            hash = (hash ^ byte as u32).wrapping_mul(0x01000193);
        }
    }
    hash
}

#[inline]
fn start(tag: u8) -> u32 {
    (0x811c9dc5_u32 ^ tag as u32).wrapping_mul(0x01000193)
}

fn emit_word(word: &[u32], previous: Option<&[u32]>, hashes: &mut Vec<u32>, padded: &mut Vec<u32>) {
    hashes.push(feed(start(1), word));
    if let Some(previous) = previous {
        let h = feed(start(2), previous);
        let h = (h ^ 0x20).wrapping_mul(0x01000193);
        hashes.push(feed(h, word));
    }
    padded.clear();
    padded.push(0x3c);
    padded.extend_from_slice(word);
    padded.push(0x3e);
    for n in 3..=5 {
        for fragment in padded.windows(n) {
            hashes.push(feed(start(3), fragment));
        }
    }
}

fn segment_hashes(points: &[u32], hashes: &mut Vec<u32>, cjk: bool) {
    let lowered = lower_points(points);
    let mut padded = Vec::new();
    let mut prev_range: Option<(usize, usize)> = None;
    let alone = |cp: u32| cjk && is_cjk(cp);
    let mut i = 0;
    while i < lowered.len() {
        if is_sep(lowered[i]) { i += 1; continue; }
        let s = i;
        if alone(lowered[i]) {
            i += 1;
        } else {
            while i < lowered.len() && !is_sep(lowered[i]) && !alone(lowered[i]) { i += 1; }
        }
        emit_word(&lowered[s..i], prev_range.map(|(a, b)| &lowered[a..b]), hashes, &mut padded);
        prev_range = Some((s, i));
    }
}

/// Bucket counts (ascending bucket), read code points and missing for one cell's text, with `buckets` buckets
/// (tfp-text-v1).
pub fn read_buckets(value: Option<&str>, buckets: u32) -> (Vec<(u32, u32)>, usize, bool) {
    read_buckets_with(value, buckets, Reader::V1)
}

/// `read_buckets` with the reader a file names.
pub fn read_buckets_with(value: Option<&str>, buckets: u32, reader: Reader) -> (Vec<(u32, u32)>, usize, bool) {
    let f = read_hashes(value, reader);
    let mut b: Vec<u32> = f.hashes.iter().map(|&h| ((h as u64 * buckets as u64) >> 32) as u32).collect();
    b.sort_unstable();
    let mut counts: Vec<(u32, u32)> = Vec::new();
    for x in b {
        match counts.last_mut() {
            Some((y, n)) if *y == x => *n += 1,
            _ => counts.push((x, 1)),
        }
    }
    (counts, f.read_codepoints, f.missing)
}

/// tfp-text-v1's features at `BUCKETS` buckets.
pub fn read_text(value: Option<&str>) -> TextFeatures {
    read_text_with(value, Reader::V1)
}

/// `read_text` with the given reader.
pub fn read_text_with(value: Option<&str>, reader: Reader) -> TextFeatures {
    let mut f = read_hashes(value, reader);
    let mut counts = BTreeMap::new();
    for &hash in &f.hashes {
        let bucket = ((hash as u64 * BUCKETS as u64) >> 32) as u32;
        *counts.entry(bucket).or_insert(0_u32) += 1;
    }
    f.counts = counts.into_iter().collect();
    f
}

fn read_hashes(value: Option<&str>, reader: Reader) -> TextFeatures {
    let cjk = reader == Reader::V2;
    let text = value.unwrap_or("");
    if text.is_empty() {
        return TextFeatures {
            original_codepoints: 0,
            read_codepoints: 0,
            missing: true,
            cut: false,
            hashes: Vec::new(),
            counts: Vec::new(),
        };
    }
    // Counting needs no scalar buffer; only the selected segments are collected.
    let original_codepoints = text.chars().count();
    let cut = original_codepoints > READ_LIMIT;
    let mut hashes = Vec::new();
    if cut {
        let first: Vec<u32> = text
            .chars()
            .take(SEGMENT_LIMIT)
            .map(|character| character as u32)
            .collect();
        let mut last: Vec<u32> = text
            .chars()
            .rev()
            .take(SEGMENT_LIMIT)
            .map(|character| character as u32)
            .collect();
        last.reverse();
        segment_hashes(&first, &mut hashes, cjk);
        segment_hashes(&last, &mut hashes, cjk);
    } else {
        let points: Vec<u32> = text.chars().map(|character| character as u32).collect();
        segment_hashes(&points, &mut hashes, cjk);
    }
    TextFeatures {
        original_codepoints,
        read_codepoints: original_codepoints.min(READ_LIMIT),
        missing: false,
        cut,
        hashes,
        counts: Vec::new(),
    }
}
