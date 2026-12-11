//! Zero-dependency pure-Rust BPE tokenizer (`TBPE1`, `TBPE2`, and HuggingFace `tokenizer.json`).
//!
//! Supports BOTH:
//!   1. English ModernBERT Byte-Level BPE (`TBPE1`, `294 KiB`, GPT-2 pre-tokenizer + 2..24 space-run
//!      `added_tokens` + `[CLS]`/`[SEP]`)
//!   2. Multilingual `mmBERT` / Gemma2 SentencePiece-BPE (`TBPE2`, `u32` IDs up to 256k or language-pack pruned,
//!      `▁` Metaspace + guaranteed `<0x00>..<0xFF>` UTF-8 byte fallback so `<unk>` never occurs on any script!)
//!
//! Zero external regex/C++/tokenizers crates: compiles cleanly to Rust, Python, C, WASM, iOS, and Android.

use crate::{err, Result};
use serde_json::Value as Json;
use std::collections::HashMap;

pub const DEFAULT_CLS_ID: u32 = 50281;
pub const DEFAULT_SEP_ID: u32 = 50282;
const MODERNBERT_SPACE_BYTE_ID: u32 = 209;
const MODERNBERT_SPACE_RUN_MAX: usize = 24;
const MODERNBERT_SPACE_RUN_MIN_ID: u32 = 50254;
const MODERNBERT_SPACE_RUN_MAX_ID: u32 = 50276;
/// Magic header for 19th's compact zero-string English binary BPE (`294 KiB` vs `3.4 MiB` JSON).
pub const TBPE1_MAGIC: &[u8; 8] = b"TBPE1\0\0\0";
/// Magic header for 19th's V8 multilingual `u32` SentencePiece/BPE binary format (supports pruned language packs).
pub const TBPE2_MAGIC: &[u8; 8] = b"TBPE2\0\0\0";

/// TBPE2 flags bitmask.
pub const TBPE2_FLAG_SPM_METASPACE: u32 = 1 << 0;
pub const TBPE2_FLAG_ADD_PREFIX_SPACE: u32 = 1 << 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TokKind {
    Gpt2ByteLevel,
    SpmMetaspace { add_prefix_space: bool },
}

pub struct ModernBertTokenizer {
    kind: TokKind,
    byte_ids: [u32; 256],
    /// Single-char token lookup for SentencePiece-BPE (`TBPE2` / `mmBERT`). Empty for `TBPE1`.
    char_ids: HashMap<char, u32>,
    /// `(left_id, right_id) -> (merge_rank, merged_id)` — zero String allocations during tokenization!
    merges: HashMap<(u32, u32), (u32, u32)>,
    /// Non-special ASCII space-run `added_tokens` indexed by run length `2..=24` (`u32::MAX` = absent).
    /// HF `tokenizers` splits these greedy longest-first BEFORE `ByteLevel` pre-tokenization.
    space_run_ids: [u32; MODERNBERT_SPACE_RUN_MAX + 1],
    has_space_runs: bool,
    cls_id: u32,
    sep_id: u32,
}

fn build_byte_to_char() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut is_direct = [false; 256];
    for b in 33usize..=126 {
        is_direct[b] = true;
    }
    for b in 161usize..=172 {
        is_direct[b] = true;
    }
    for b in 174usize..=255 {
        is_direct[b] = true;
    }
    let mut n = 0u32;
    for b in 0usize..256 {
        if is_direct[b] {
            table[b] = char::from_u32(b as u32).unwrap();
        } else {
            table[b] = char::from_u32(256 + n).unwrap();
            n += 1;
        }
    }
    table
}

/// Exact GPT-2 ByteLevel regex pre-tokenizer in pure zero-dependency Rust:
/// `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`
fn gpt2_pretokenize(text: &str) -> Vec<&str> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let mut out = Vec::new();
    let mut i = 0;

    let byte_at = |idx: usize| -> usize {
        if idx < n { chars[idx].0 } else { text.len() }
    };
    let is_letter = |c: char| c.is_alphabetic();
    let is_number = |c: char| c.is_numeric();
    let is_other = |c: char| !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric();

    while i < n {
        let start = byte_at(i);
        let c0 = chars[i].1;

        // 1. Contractions: 's|'t|'re|'ve|'m|'ll|'d
        if c0 == '\'' && i + 1 < n {
            let c1 = chars[i + 1].1;
            if matches!(c1, 's' | 't' | 'm' | 'd') {
                i += 2;
                out.push(&text[start..byte_at(i)]);
                continue;
            }
            if i + 2 < n {
                let c2 = chars[i + 2].1;
                if (c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l') {
                    i += 3;
                    out.push(&text[start..byte_at(i)]);
                    continue;
                }
            }
        }

        // 2. Optional leading ASCII space + letters / numbers / symbols
        let has_sp = c0 == ' ';
        let j = if has_sp { i + 1 } else { i };
        if j < n {
            let cj = chars[j].1;
            if is_letter(cj) {
                let mut k = j + 1;
                while k < n && is_letter(chars[k].1) {
                    k += 1;
                }
                i = k;
                out.push(&text[start..byte_at(i)]);
                continue;
            }
            if is_number(cj) {
                let mut k = j + 1;
                while k < n && is_number(chars[k].1) {
                    k += 1;
                }
                i = k;
                out.push(&text[start..byte_at(i)]);
                continue;
            }
            if is_other(cj) {
                let mut k = j + 1;
                while k < n && is_other(chars[k].1) {
                    k += 1;
                }
                i = k;
                out.push(&text[start..byte_at(i)]);
                continue;
            }
        }

        // 3. Whitespace: `\s+(?!\S)` or `\s+`
        if c0.is_whitespace() {
            let mut k = i + 1;
            while k < n && chars[k].1.is_whitespace() {
                k += 1;
            }
            if k < n && k - i > 1 {
                i = k - 1;
            } else {
                i = k;
            }
            out.push(&text[start..byte_at(i)]);
            continue;
        }

        i += 1;
        out.push(&text[start..byte_at(i)]);
    }
    out
}

fn parse_byte_token_hex(s: &str) -> Option<u8> {
    // Matches Gemma2 / SentencePiece `<0x00>` .. `<0xFF>` byte fallback tokens.
    let inner = s.strip_prefix("<0x")?.strip_suffix('>')?;
    if inner.len() != 2 {
        return None;
    }
    u8::from_str_radix(inner, 16).ok()
}

impl ModernBertTokenizer {
    /// Load compact `TBPE1` (`294 KiB` English), `TBPE2` (multilingual `u32` SPM-BPE), or HuggingFace `tokenizer.json`.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.starts_with(TBPE1_MAGIC) {
            return Self::from_tbpe1_bytes(bytes);
        }
        if bytes.starts_with(TBPE2_MAGIC) {
            return Self::from_tbpe2_bytes(bytes);
        }
        let root: Json = serde_json::from_slice(bytes).map_err(|e| err(format!("bad tokenizer JSON: {e}")))?;
        let model = root.get("model").ok_or_else(|| err("tokenizer JSON lacks model"))?;
        let vocab_obj = model.get("vocab").and_then(Json::as_object).ok_or_else(|| err("tokenizer lacks model.vocab"))?;
        let mut vocab = HashMap::with_capacity(vocab_obj.len());
        for (k, v) in vocab_obj {
            let id = v.as_u64().ok_or_else(|| err("non-integer token id"))? as u32;
            vocab.insert(k.as_str(), id);
        }

        // Detect Gemma2 / mmBERT SentencePiece Metaspace BPE (`▁` U+2581 + `<0xXX>` byte fallback) vs GPT-2 ByteLevel
        let is_spm = vocab.contains_key("<0x0A>") || vocab.contains_key("\u{2581}the") || vocab.contains_key("\u{2581}");
        let mut byte_ids = [u32::MAX; 256];
        let mut char_ids = HashMap::new();

        if is_spm {
            for (&tok_s, &id) in &vocab {
                if let Some(b) = parse_byte_token_hex(tok_s) {
                    byte_ids[b as usize] = id;
                } else {
                    let mut it = tok_s.chars();
                    if let (Some(ch), None) = (it.next(), it.next()) {
                        char_ids.insert(ch, id);
                    }
                }
            }
        } else {
            let b2c = build_byte_to_char();
            let mut tmp = [0u8; 4];
            for b in 0usize..256 {
                let s = b2c[b].encode_utf8(&mut tmp);
                if let Some(&id) = vocab.get(s) {
                    byte_ids[b] = id;
                }
            }
        }

        let merges_arr = model.get("merges").and_then(Json::as_array).ok_or_else(|| err("tokenizer lacks model.merges"))?;
        let mut merges = HashMap::with_capacity(merges_arr.len());
        let mut cat = String::with_capacity(64);
        for (rank, entry) in merges_arr.iter().enumerate() {
            let pair = match entry {
                Json::String(s) => s.split_once(' '),
                Json::Array(arr) if arr.len() == 2 => arr[0].as_str().zip(arr[1].as_str()),
                _ => None,
            };
            if let Some((a, b)) = pair {
                if let (Some(&la), Some(&rb)) = (vocab.get(a), vocab.get(b)) {
                    cat.clear();
                    cat.push_str(a);
                    cat.push_str(b);
                    if let Some(&mid) = vocab.get(cat.as_str()) {
                        merges.insert((la, rb), (rank as u32, mid));
                    }
                }
            }
        }

        let mut cls_id = if is_spm { 2 } else { DEFAULT_CLS_ID };
        let mut sep_id = if is_spm { 1 } else { DEFAULT_SEP_ID };
        let mut space_run_ids = [u32::MAX; MODERNBERT_SPACE_RUN_MAX + 1];
        if let Some(added) = root.get("added_tokens").and_then(Json::as_array) {
            for t in added {
                if let (Some(c), Some(id)) = (
                    t.get("content").and_then(Json::as_str),
                    t.get("id").and_then(Json::as_u64),
                ) {
                    if c == "[CLS]" || (is_spm && c == "<bos>") {
                        cls_id = id as u32;
                    } else if c == "[SEP]" || (is_spm && c == "<eos>") {
                        sep_id = id as u32;
                    } else if !is_spm
                        && !t.get("special").and_then(Json::as_bool).unwrap_or(false)
                        && !t.get("single_word").and_then(Json::as_bool).unwrap_or(false)
                        && !t.get("lstrip").and_then(Json::as_bool).unwrap_or(false)
                        && !t.get("rstrip").and_then(Json::as_bool).unwrap_or(false)
                        && (2..=MODERNBERT_SPACE_RUN_MAX).contains(&c.len())
                        && c.bytes().all(|b| b == b' ')
                    {
                        space_run_ids[c.len()] = id as u32;
                    }
                }
            }
        }
        let has_space_runs = space_run_ids.iter().any(|&id| id != u32::MAX);
        let kind = if is_spm {
            TokKind::SpmMetaspace { add_prefix_space: false }
        } else {
            TokKind::Gpt2ByteLevel
        };
        Ok(Self { kind, byte_ids, char_ids, merges, space_run_ids, has_space_runs, cls_id, sep_id })
    }

    /// Load compact binary `TBPE1`:
    /// `[magic: 8B][n_merges: u32][cls_id: u32][sep_id: u32][byte_ids: 256 * u32][merges: n_merges * (u16, u16, u16)]`
    pub fn from_tbpe1_bytes(bytes: &[u8]) -> Result<Self> {
        const HDR: usize = 8 + 12 + 256 * 4;
        if bytes.len() < HDR || !bytes.starts_with(TBPE1_MAGIC) {
            return Err(err("invalid TBPE1 header"));
        }
        let r32 = |off: usize| u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
        let n_merges = r32(8) as usize;
        let cls_id = r32(12);
        let sep_id = r32(16);
        let expected = HDR
            .checked_add(n_merges.checked_mul(6).ok_or_else(|| err("TBPE1 merge count overflow"))?)
            .ok_or_else(|| err("TBPE1 size overflow"))?;
        if bytes.len() != expected {
            return Err(err("TBPE1 byte length mismatch"));
        }
        let mut byte_ids = [u32::MAX; 256];
        for b in 0..256 {
            byte_ids[b] = r32(20 + b * 4);
        }
        let mut merges = HashMap::with_capacity(n_merges);
        let mut off = HDR;
        for rank in 0..n_merges {
            let l = u16::from_le_bytes([bytes[off], bytes[off + 1]]) as u32;
            let r = u16::from_le_bytes([bytes[off + 2], bytes[off + 3]]) as u32;
            let m = u16::from_le_bytes([bytes[off + 4], bytes[off + 5]]) as u32;
            merges.insert((l, r), (rank as u32, m));
            off += 6;
        }
        // Standard ModernBERT TBPE1 (cls=50281, sep=50282, byte_ids[' ']=209) carries 23 non-special
        // space-run added_tokens: len 2..=24 -> id = 50278 - len (50276 down to 50254).
        let mut space_run_ids = [u32::MAX; MODERNBERT_SPACE_RUN_MAX + 1];
        if cls_id == DEFAULT_CLS_ID
            && sep_id == DEFAULT_SEP_ID
            && byte_ids[b' ' as usize] == MODERNBERT_SPACE_BYTE_ID
            && !byte_ids
                .iter()
                .any(|&id| (MODERNBERT_SPACE_RUN_MIN_ID..=MODERNBERT_SPACE_RUN_MAX_ID).contains(&id))
            && !merges
                .values()
                .any(|&(_, mid)| (MODERNBERT_SPACE_RUN_MIN_ID..=MODERNBERT_SPACE_RUN_MAX_ID).contains(&mid))
        {
            for len in 2usize..=MODERNBERT_SPACE_RUN_MAX {
                space_run_ids[len] = (50278 - len) as u32;
            }
        }
        let has_space_runs = space_run_ids.iter().any(|&id| id != u32::MAX);
        Ok(Self {
            kind: TokKind::Gpt2ByteLevel,
            byte_ids,
            char_ids: HashMap::new(),
            merges,
            space_run_ids,
            has_space_runs,
            cls_id,
            sep_id,
        })
    }

    /// Load V8 multilingual compact binary `TBPE2`:
    /// `[magic: 8B][flags: u32][n_chars: u32][n_merges: u32][cls_id: u32][sep_id: u32]`
    /// `[byte_ids: 256 * u32][chars: n_chars * (u32 codepoint, u32 id)][merges: n_merges * (u32 l, u32 r, u32 m)]`
    pub fn from_tbpe2_bytes(bytes: &[u8]) -> Result<Self> {
        const HDR: usize = 8 + 20 + 256 * 4;
        if bytes.len() < HDR || !bytes.starts_with(TBPE2_MAGIC) {
            return Err(err("invalid TBPE2 header"));
        }
        let r32 = |off: usize| u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
        let flags = r32(8);
        let n_chars = r32(12) as usize;
        let n_merges = r32(16) as usize;
        let cls_id = r32(20);
        let sep_id = r32(24);
        let char_bytes = n_chars.checked_mul(8).ok_or_else(|| err("TBPE2 char count overflow"))?;
        let merge_bytes = n_merges.checked_mul(12).ok_or_else(|| err("TBPE2 merge count overflow"))?;
        let expected = HDR
            .checked_add(char_bytes)
            .and_then(|v| v.checked_add(merge_bytes))
            .ok_or_else(|| err("TBPE2 size overflow"))?;
        if bytes.len() != expected {
            return Err(err("TBPE2 byte length mismatch"));
        }
        let mut byte_ids = [u32::MAX; 256];
        for b in 0..256 {
            byte_ids[b] = r32(28 + b * 4);
        }
        let mut char_ids = HashMap::with_capacity(n_chars);
        let mut off = HDR;
        for _ in 0..n_chars {
            let cp = r32(off);
            let tid = r32(off + 4);
            if let Some(ch) = char::from_u32(cp) {
                char_ids.insert(ch, tid);
            }
            off += 8;
        }
        let mut merges = HashMap::with_capacity(n_merges);
        for rank in 0..n_merges {
            let l = r32(off);
            let r = r32(off + 4);
            let m = r32(off + 8);
            merges.insert((l, r), (rank as u32, m));
            off += 12;
        }
        let kind = if (flags & TBPE2_FLAG_SPM_METASPACE) != 0 {
            TokKind::SpmMetaspace { add_prefix_space: (flags & TBPE2_FLAG_ADD_PREFIX_SPACE) != 0 }
        } else {
            TokKind::Gpt2ByteLevel
        };
        Ok(Self {
            kind,
            byte_ids,
            char_ids,
            merges,
            space_run_ids: [u32::MAX; MODERNBERT_SPACE_RUN_MAX + 1],
            has_space_runs: false,
            cls_id,
            sep_id,
        })
    }

    pub fn cls_id(&self) -> u32 {
        self.cls_id
    }

    pub fn sep_id(&self) -> u32 {
        self.sep_id
    }

    fn run_bpe_merges(&self, tokens: &mut Vec<u32>) {
        while tokens.len() >= 2 {
            let mut best_rank = u32::MAX;
            let mut best_idx = usize::MAX;
            let mut best_merged = 0u32;
            for i in 0..tokens.len() - 1 {
                if let Some(&(rank, mid)) = self.merges.get(&(tokens[i], tokens[i + 1])) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_idx = i;
                        best_merged = mid;
                    }
                }
            }
            if best_idx == usize::MAX {
                break;
            }
            tokens[best_idx] = best_merged;
            tokens.remove(best_idx + 1);
        }
    }

    fn bpe_piece_gpt2(&self, piece: &str, out_ids: &mut Vec<u32>) {
        let mut tokens: Vec<u32> = piece
            .as_bytes()
            .iter()
            .filter_map(|&b| {
                let id = self.byte_ids[b as usize];
                (id != u32::MAX).then_some(id)
            })
            .collect();
        self.run_bpe_merges(&mut tokens);
        out_ids.extend_from_slice(&tokens);
    }

    /// Encode a non-added-token GPT-2 slice via pre-tokenization + BPE merges.
    /// Returns `true` if `ids` reached `max_inner`.
    fn encode_segment_gpt2(&self, seg: &str, max_inner: usize, ids: &mut Vec<u32>) -> bool {
        for piece in gpt2_pretokenize(seg) {
            self.bpe_piece_gpt2(piece, ids);
            if ids.len() >= max_inner {
                ids.truncate(max_inner);
                return true;
            }
        }
        false
    }

    fn bpe_piece_spm(&self, piece: &str, leading_space: bool, out_ids: &mut Vec<u32>) {
        let mut tokens: Vec<u32> = Vec::with_capacity(piece.len() + 1);
        if leading_space {
            if let Some(&id) = self.char_ids.get(&'\u{2581}') {
                tokens.push(id);
            } else {
                for &b in "\u{2581}".as_bytes() {
                    let id = self.byte_ids[b as usize];
                    if id != u32::MAX {
                        tokens.push(id);
                    }
                }
            }
        }
        let mut utf8_buf = [0u8; 4];
        for ch in piece.chars() {
            let mapped = if ch == ' ' { '\u{2581}' } else { ch };
            if let Some(&id) = self.char_ids.get(&mapped) {
                tokens.push(id);
            } else {
                // Guaranteed UTF-8 byte fallback (`<0x00>..<0xFF>`) — zero `<unk>` on any Unicode script!
                let s = ch.encode_utf8(&mut utf8_buf);
                for &b in s.as_bytes() {
                    let id = self.byte_ids[b as usize];
                    if id != u32::MAX {
                        tokens.push(id);
                    }
                }
            }
        }
        self.run_bpe_merges(&mut tokens);
        out_ids.extend_from_slice(&tokens);
    }

    /// Encode raw text into inner BPE token IDs (without `[CLS]`/`[SEP]`, capped at `max_inner` tokens).
    pub fn encode_inner(&self, text: &str, max_inner: usize) -> Vec<u32> {
        if max_inner == 0 {
            return Vec::new();
        }
        let mut ids = Vec::with_capacity((text.len() / 3 + 4).min(max_inner));
        match self.kind {
            TokKind::Gpt2ByteLevel => {
                if !self.has_space_runs {
                    self.encode_segment_gpt2(text, max_inner, &mut ids);
                } else {
                    // Match HF `tokenizers`: split non-special space-run `added_tokens` (2..=24 ASCII spaces)
                    // greedy longest-first BEFORE `ByteLevel` pre-tokenization. Any leftover single space
                    // (e.g. run of 25 = 24 + 1) stays attached to the following segment (" b" -> "Ġb").
                    let bytes = text.as_bytes();
                    let mut seg_start = 0usize;
                    let mut i = 0usize;
                    let mut truncated = false;
                    while i < bytes.len() {
                        if bytes[i] == b' ' {
                            let mut j = i + 1;
                            while j < bytes.len() && bytes[j] == b' ' {
                                j += 1;
                            }
                            if j - i >= 2 {
                                let first_k = (2..=(j - i).min(MODERNBERT_SPACE_RUN_MAX))
                                    .rev()
                                    .find(|&k| self.space_run_ids[k] != u32::MAX);
                                if let Some(mut k) = first_k {
                                    if i > seg_start
                                        && self.encode_segment_gpt2(&text[seg_start..i], max_inner, &mut ids)
                                    {
                                        truncated = true;
                                        break;
                                    }
                                    loop {
                                        ids.push(self.space_run_ids[k]);
                                        i += k;
                                        if ids.len() >= max_inner {
                                            truncated = true;
                                            break;
                                        }
                                        match (2..=(j - i).min(MODERNBERT_SPACE_RUN_MAX))
                                            .rev()
                                            .find(|&next_k| self.space_run_ids[next_k] != u32::MAX)
                                        {
                                            Some(next_k) => k = next_k,
                                            None => break,
                                        }
                                    }
                                    if truncated {
                                        break;
                                    }
                                    seg_start = i;
                                    i = j;
                                    continue;
                                }
                            }
                            i = j;
                        } else {
                            i += 1;
                        }
                    }
                    if !truncated && seg_start < bytes.len() {
                        self.encode_segment_gpt2(&text[seg_start..], max_inner, &mut ids);
                    }
                }
            }
            TokKind::SpmMetaspace { add_prefix_space } => {
                // Split on ASCII space boundaries while preserving exact `▁` prefix semantics (O(N) bounded piece length!).
                let mut first = true;
                for seg in text.split(' ') {
                    let lead = if first { add_prefix_space } else { true };
                    first = false;
                    if seg.is_empty() {
                        if lead {
                            self.bpe_piece_spm("", true, &mut ids);
                        }
                    } else {
                        // Also split very long CJK/no-space runs into 32-char chunks so BPE merge loop stays O(L)!
                        let mut chunk_start = 0usize;
                        let mut char_cnt = 0usize;
                        let mut is_first_sub = true;
                        for (bi, _) in seg.char_indices() {
                            if char_cnt == 32 {
                                self.bpe_piece_spm(&seg[chunk_start..bi], lead && is_first_sub, &mut ids);
                                chunk_start = bi;
                                char_cnt = 0;
                                is_first_sub = false;
                                if ids.len() >= max_inner {
                                    ids.truncate(max_inner);
                                    return ids;
                                }
                            }
                            char_cnt += 1;
                        }
                        self.bpe_piece_spm(&seg[chunk_start..], lead && is_first_sub, &mut ids);
                    }
                    if ids.len() >= max_inner {
                        ids.truncate(max_inner);
                        break;
                    }
                }
            }
        }
        ids
    }

    /// Encode raw text -> `[CLS, ...bpe_ids..., SEP]` truncated to `max_len` (min 2).
    pub fn encode(&self, text: &str, max_len: usize) -> Vec<u32> {
        let cap = max_len.max(2);
        let mut ids = Vec::with_capacity((text.len() / 3 + 4).min(cap));
        ids.push(self.cls_id);
        let inner = self.encode_inner(text, cap - 2);
        ids.extend_from_slice(&inner);
        ids.push(self.sep_id);
        ids
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tbpe2_multilingual_roundtrip_and_byte_fallback() {
        // Construct a minimal TBPE2 binary with `▁`, `日`, `本`, merged `日本`, plus byte fallback 0..255!
        let flags = TBPE2_FLAG_SPM_METASPACE;
        let chars: Vec<(u32, u32)> = vec![
            ('\u{2581}' as u32, 300),
            ('h' as u32, 301),
            ('i' as u32, 302),
            ('日' as u32, 303),
            ('本' as u32, 304),
        ];
        let merges: Vec<(u32, u32, u32)> = vec![
            (301, 302, 400), // "hi"
            (303, 304, 401), // "日本"
        ];
        let mut buf = Vec::new();
        buf.extend_from_slice(TBPE2_MAGIC);
        buf.extend_from_slice(&flags.to_le_bytes());
        buf.extend_from_slice(&(chars.len() as u32).to_le_bytes());
        buf.extend_from_slice(&(merges.len() as u32).to_le_bytes());
        buf.extend_from_slice(&2u32.to_le_bytes()); // cls_id
        buf.extend_from_slice(&1u32.to_le_bytes()); // sep_id
        for b in 0u32..256 {
            buf.extend_from_slice(&(10 + b).to_le_bytes()); // byte fallback IDs 10..265
        }
        for (cp, tid) in &chars {
            buf.extend_from_slice(&cp.to_le_bytes());
            buf.extend_from_slice(&tid.to_le_bytes());
        }
        for (l, r, m) in &merges {
            buf.extend_from_slice(&l.to_le_bytes());
            buf.extend_from_slice(&r.to_le_bytes());
            buf.extend_from_slice(&m.to_le_bytes());
        }

        let tok = ModernBertTokenizer::from_json_bytes(&buf).expect("load TBPE2");
        let ids = tok.encode("hi 日本語", 32);
        // Expected: [CLS=2, "hi"=400, "▁"=300, "日本"=401, UTF-8 bytes of '語' (3 bytes: 0xE8, 0xAA, 0x9E -> +10), SEP=1]
        assert_eq!(ids[0], 2);
        assert_eq!(ids[1], 400);
        assert_eq!(ids[2], 300);
        assert_eq!(ids[3], 401);
        let go_bytes = "語".as_bytes();
        assert_eq!(ids[4], 10 + go_bytes[0] as u32);
        assert_eq!(ids[5], 10 + go_bytes[1] as u32);
        assert_eq!(ids[6], 10 + go_bytes[2] as u32);
        assert_eq!(*ids.last().unwrap(), 1);
    }
}
