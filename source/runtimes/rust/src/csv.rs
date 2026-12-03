//! CSV with Python csv (excel dialect) behaviour, as runtimes/tfp_predict.js: RFC 4180 quoting with "" escapes,
//! quoted newlines, empty lines skipped, a leading UTF-8 BOM dropped. Every cell is text; a short row has missing
//! values at the end (csv.DictReader gives None there); cells beyond the header are ignored.

use crate::prep::Records;
use crate::text::Value;

pub fn parse(text: &str) -> Vec<Vec<String>> {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let b = text.as_bytes();
    let mut rows = Vec::new();
    let mut row: Vec<String> = Vec::new();
    let mut field: Vec<u8> = Vec::new();
    let (mut in_q, mut started) = (false, false);
    let mut i = 0;
    let push_field = |row: &mut Vec<String>, f: &mut Vec<u8>| {
        row.push(String::from_utf8(std::mem::take(f)).unwrap_or_default());
    };
    while i < b.len() {
        let ch = b[i];
        if in_q {
            if ch == b'"' {
                if i + 1 < b.len() && b[i + 1] == b'"' {
                    field.push(b'"');
                    i += 2;
                    continue;
                }
                in_q = false;
                i += 1;
                continue;
            }
            field.push(ch);
            i += 1;
            continue;
        }
        if ch == b'"' && field.is_empty() {
            in_q = true;
            started = true;
            i += 1;
            continue;
        }
        if ch == b',' {
            push_field(&mut row, &mut field);
            started = true;
            i += 1;
            continue;
        }
        if ch == b'\r' || ch == b'\n' {
            if started || !field.is_empty() || !row.is_empty() {
                push_field(&mut row, &mut field);
                rows.push(std::mem::take(&mut row));
            }
            field.clear();
            started = false;
            i += if ch == b'\r' && i + 1 < b.len() && b[i + 1] == b'\n' { 2 } else { 1 };
            continue;
        }
        field.push(ch);
        started = true;
        i += 1;
    }
    if started || !field.is_empty() || !row.is_empty() {
        push_field(&mut row, &mut field);
        rows.push(row);
    }
    rows
}

/// CSV text (header row first) -> Records of text cells.
pub fn records(text: &str) -> Records {
    let mut t = parse(text);
    if t.is_empty() {
        return Records::default();
    }
    let header = t.remove(0);
    let n = header.len();
    let rows = t
        .into_iter()
        .map(|mut r| {
            r.truncate(n);
            r.into_iter().map(Value::Str).collect()
        })
        .collect();
    Records { header, rows }
}

/// RFC 4180 encoder shared by CLI headers and values.
pub fn field(s: &str) -> String {
    if s.contains([',', '"', '\r', '\n']) { format!("\"{}\"", s.replace('"', "\"\"")) } else { s.to_owned() }
}

#[cfg(test)]
mod tests {
    #[test]
    fn field_roundtrip() {
        let values = ["plain", "no,thanks", "say \"yes\"", "a\rb", "a\nb", "", "東京"];
        let line = values.iter().map(|v| super::field(v)).collect::<Vec<_>>().join(",") + "\r\n";
        assert_eq!(super::parse(&line), vec![values.map(String::from).to_vec()]);
    }
}
