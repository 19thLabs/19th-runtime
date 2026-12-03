//! `tfp_predict_request` / `Session::predict_request`: a hosted request body answered from its text, against
//! `predict_columns` fed the packet the hosting service builds from the same rows today (support/go_packer.rs).
#[path = "support/go_packer.rs"]
mod go_packer;
use go_packer::Packed;
use serde_json::{json, Value as J};
use sha2::{Digest, Sha256};
use tfp_sdk::ffi::*;
use tfp_sdk::Session;

fn hex(v: &J) -> Vec<u8> {
    v.as_str()
        .unwrap()
        .as_bytes()
        .chunks(2)
        .map(|c| u8::from_str_radix(std::str::from_utf8(c).unwrap(), 16).unwrap())
        .collect()
}
fn receipt(b: &[u8]) -> Vec<u8> {
    serde_json::to_vec(&json!({"format":"tfp-bundle-v1","runtime_api":"tfp-runtime-0.6",
        "model":{"format":"tfpb-v1","bytes":b.len(),"sha256":format!("{:x}",Sha256::digest(b))}}))
    .unwrap()
}
/// Every fixture model with its rows: one numeric input under a serving contract, and the three-column
/// multiclass and regression models (plain and folded).
fn models() -> Vec<(String, Vec<u8>, J)> {
    let one: J = serde_json::from_str(include_str!("fixtures/serving-v1.json")).unwrap();
    let mut out = vec![("serving-v1".to_string(), hex(&one["tfpb_hex"]), one["rows"].clone())];
    for file in [include_str!("fixtures/serving-multi-v1.json"), include_str!("fixtures/serving-fold-v1.json")] {
        let f: J = serde_json::from_str(file).unwrap();
        for c in f["cases"].as_array().unwrap() {
            out.push((c["name"].as_str().unwrap().to_string(), hex(&c["tfpb_hex"]), c["rows"].clone()));
        }
    }
    out
}
fn header(s: &Session) -> Vec<String> {
    s.info()["columns"].as_array().unwrap().iter().map(|c| c.as_str().unwrap().to_string()).collect()
}
/// The fixture rows as request rows, with each cell written as `spell` says (a raw JSON token).
fn rows(rows: &J, header: &[String], spell: impl Fn(usize, usize, &J) -> String) -> Vec<String> {
    rows.as_array()
        .unwrap()
        .iter()
        .enumerate()
        .map(|(r, row)| {
            let cells: Vec<String> = header
                .iter()
                .enumerate()
                .map(|(c, name)| format!("{}:{}", serde_json::to_string(name).unwrap(), spell(r, c, &row[name.as_str()])))
                .collect();
            format!("{{{}}}", cells.join(","))
        })
        .collect()
}
/// A string cell holding a number becomes that number's token; an empty string becomes null.
fn as_number(v: &J) -> String {
    match v.as_str() {
        Some("") => "null".into(),
        Some(s) if s.parse::<f64>().is_ok() => s.into(),
        _ => v.to_string(),
    }
}
/// What `predict_columns` says for the packet of this body's rows, and what `predict_request` says for the body.
fn both(s: &mut Session, body: &[u8]) -> (Result<Vec<u8>, String>, Result<Option<(Vec<u8>, usize)>, String>, usize) {
    let header = header(s);
    let records = go_packer::records(body, "m1").expect("the envelope is accepted today");
    let Packed::Packet(packet) = go_packer::pack(&header, &records) else {
        panic!("no packet today for {}", String::from_utf8_lossy(body));
    };
    (
        s.predict_columns(&packet, None).map_err(|e| e.0),
        s.predict_request(body, Some(b"m1"), go_packer::MAX_RECORDS, None).map_err(|e| e.0),
        records.len(),
    )
}
/// The body is handled, and its answer (or refusal) is the packet's, byte for byte.
fn same(s: &mut Session, body: &str, at: &str) {
    match both(s, body.as_bytes()) {
        (Ok(want), Ok(Some((got, n))), rows) => {
            assert_eq!(String::from_utf8(got).unwrap(), String::from_utf8(want).unwrap(), "{at}: {body}");
            assert_eq!(n, rows, "{at}");
        }
        (Err(want), Err(got), _) => assert_eq!(got, want, "{at}: {body}"),
        (want, got, _) => panic!("{at}: {body}\npacket {want:?}\nrequest {got:?}"),
    }
}

#[test]
fn fixture_models_answer_requests_as_they_answer_packets() {
    for (name, bytes, fixture_rows) in models() {
        let mut s = Session::load(&bytes, &receipt(&bytes)).unwrap_or_else(|e| panic!("{name}: {}", e.0));
        assert_eq!(s.info()["request_versions"], json!([1]), "{name}");
        let h = header(&s);
        let spellings: Vec<(&str, Box<dyn Fn(usize, usize, &J) -> String>)> = vec![
            ("as written", Box::new(|_, _, v| v.to_string())),
            ("numbers", Box::new(|_, _, v| as_number(v))),
            // Columns that mix numbers, text, booleans and nulls from row to row.
            ("mixed", Box::new(|r, c, v| match (r + c) % 5 {
                0 => as_number(v),
                1 => "null".into(),
                2 => ["true", "false"][r % 2].into(),
                3 => ["-0", "0", "17", "-3", "123456789012345678"][r % 5].into(),
                _ => v.to_string(),
            })),
            ("floats", Box::new(|r, c, _| ["0.1", "-0.0", "1e-7", "2.5E3", "1e300", "-123.456", "5e-324"][(r * 3 + c) % 7].into())),
            ("nulls", Box::new(|_, _, _| "null".into())),
        ];
        for (spelling, spell) in &spellings {
            let list = rows(&fixture_rows, &h, spell);
            let at = format!("{name}/{spelling}");
            same(&mut s, &format!("{{\"records\":[{}]}}", list.join(",")), &at);
            same(&mut s, &format!("{{\"model\":\"m1\",\"input\":[{}]}}", list.join(",")), &at);
            same(&mut s, &format!("{{\"input\":{}}}", list[0]), &at);
            // One row at a time, in reverse: the key order learned from one request does not leak into the next.
            for row in list.iter().rev() {
                same(&mut s, &format!("{{\"records\":[{row}]}}"), &at);
            }
            let mut child = s.fork();
            same(&mut child, &format!("{{\"records\":[{}]}}", list.join(" , ")), &at);
        }
        // The same answer as the JSON rows of the request.
        let list = rows(&fixture_rows, &h, |_, _, v| as_number(v));
        let by_rows = s.predict_json(format!("[{}]", list.join(",")).as_bytes(), None).map_err(|e| e.0);
        let by_request = s
            .predict_request(format!("{{\"records\":[{}]}}", list.join(",")).as_bytes(), None, 0, None)
            .map(|a| a.unwrap().0)
            .map_err(|e| e.0);
        assert_eq!(by_request, by_rows, "{name}: rows");
    }
}

#[test]
fn requests_outside_the_fast_path_predict_nothing() {
    let (_, bytes, fixture_rows) = models().remove(1);
    let mut s = Session::load(&bytes, &receipt(&bytes)).unwrap();
    let h = header(&s);
    let list = rows(&fixture_rows, &h, |_, _, v| v.to_string());
    let row = &list[0];
    for body in [
        format!("{{\"records\":[{row}]"),
        format!("{{\"records\":[{row}]}} {{}}"),
        format!("{{\"records\":[{row}],\"metadata\":{{}}}}"),
        format!("{{\"model\":\"m1\",\"input\":[{row}],\"metadata\":{{\"trace\":\"t\"}}}}"),
        format!("{{\"model\":\"other\",\"input\":[{row}]}}"),
        format!("{{\"input\":[{row}],\"input\":[{row}]}}"),
        format!("{{\"records\":[{}]}}", row.replacen('{', "{\"unknown\":1,", 1)),
        format!("{{\"records\":[{}]}}", row.replacen(&format!("\"{}\"", h[0]), "\"renamed\"", 1)),
        format!("{{\"records\":[{{\"{}\":1}}]}}", h[0]),
        format!("{{\"records\":[{}]}}", row.replacen('{', &format!("{{\"{}\":1,", h[0]), 1)),
        format!("{{\"records\":[{{\"{}\":[1],\"{}\":1,\"{}\":1}}]}}", h[0], h[1], h[2]),
        format!("{{\"records\":[{{\"{}\":\"a\\tb\",\"{}\":1,\"{}\":1}}]}}", h[0], h[1], h[2]),
        format!("{{\"records\":[{{\"{}\":1234567890123456789,\"{}\":1,\"{}\":1}}]}}", h[0], h[1], h[2]),
        format!("{{\"records\":[{{\"{}\":1e999,\"{}\":1,\"{}\":1}}]}}", h[0], h[1], h[2]),
        "{\"records\":[]}".to_string(),
        String::new(),
    ] {
        assert_eq!(s.predict_request(body.as_bytes(), Some(b"m1"), 1000, None).map_err(|e| e.0), Ok(None), "{body}");
    }
    // The caller's row bound and the SDK's own.
    let many = |n: usize| format!("{{\"records\":[{}]}}", vec![row.as_str(); n].join(","));
    assert_eq!(s.predict_request(many(5).as_bytes(), None, 4, None).unwrap(), None);
    assert_eq!(s.predict_request(many(4).as_bytes(), None, 4, None).unwrap().unwrap().1, 4);
    assert_eq!(s.predict_request(many(4097).as_bytes(), None, 0, None).unwrap(), None);
    assert_eq!(s.predict_request(many(4096).as_bytes(), None, 0, None).unwrap().unwrap().1, 4096);
}

unsafe fn text(out: &Buffer) -> String {
    String::from_utf8(std::slice::from_raw_parts(out.data, out.len).to_vec()).unwrap()
}
unsafe fn release(out: &mut Buffer) {
    tfp_buffer_free(std::mem::replace(out, Buffer { data: std::ptr::null_mut(), len: 0 }));
}
#[test]
fn ffi_statuses_buffers_and_row_count() {
    let (_, bytes, fixture_rows) = models().remove(1);
    let bundle = receipt(&bytes);
    let mut s = Session::load(&bytes, &bundle).unwrap();
    let h = header(&s);
    let list = rows(&fixture_rows, &h, |_, _, v| as_number(v));
    let body = format!("{{\"model\":\"m1\",\"input\":[{}]}}", list.join(","));
    let Packed::Packet(packet) = go_packer::pack(&h, &go_packer::records(body.as_bytes(), "m1").unwrap()) else {
        panic!("no packet")
    };
    let want = String::from_utf8(s.predict_columns(&packet, None).unwrap()).unwrap();
    unsafe {
        let mut handle = std::ptr::null_mut();
        let mut out = Buffer { data: std::ptr::null_mut(), len: 0 };
        assert_eq!(tfp_create(bytes.as_ptr(), bytes.len(), bundle.as_ptr(), bundle.len(), &mut handle, &mut out), 0);
        let call = |body: &[u8], id: &[u8], max_rows: u32, point: u32, out: &mut Buffer, rows: &mut u32| {
            let id_ptr = if id.is_empty() { std::ptr::null() } else { id.as_ptr() };
            tfp_predict_request(handle, body.as_ptr(), body.len(), id_ptr, id.len(), max_rows, point, out, rows)
        };
        let mut n = 99u32;
        // Answered: the packet's answer and the row count.
        assert_eq!(call(body.as_bytes(), b"m1", 1000, 0, &mut out, &mut n), 0);
        assert_eq!(text(&out), want);
        assert_eq!(n as usize, list.len());
        release(&mut out);
        // Not handled: no buffer, no text, no rows; the handle answers the next call.
        for (body, id, max_rows) in [
            (body.as_bytes(), &b"m2"[..], 1000),
            (body.as_bytes(), &b""[..], 1000),
            (body.as_bytes(), &b"m1"[..], 1),
            (&body.as_bytes()[..body.len() - 1], &b"m1"[..], 1000),
            (&b"not json"[..], &b"m1"[..], 1000),
            (&b""[..], &b""[..], 0),
        ] {
            n = 99;
            out = Buffer { data: 1 as *mut u8, len: 7 };
            assert_eq!(call(body, id, max_rows, 0, &mut out, &mut n), 2);
            assert!(out.data.is_null() && out.len == 0 && n == 0);
        }
        // A body over the SDK's byte bound is not handled either (tfp_predict_columns would answer with an error).
        let big = format!("{{\"records\":[{}{}]}}", list[0], " ".repeat(4 << 20));
        assert_eq!(call(big.as_bytes(), b"", 0, 0, &mut out, &mut n), 2);
        assert!(out.data.is_null());
        // Errors: an invalid call, with text.
        assert_eq!(call(body.as_bytes(), b"m1", 1000, 9, &mut out, &mut n), 1);
        assert_eq!(text(&out), "unknown point enum");
        assert_eq!(n, 0);
        release(&mut out);
        assert_eq!(tfp_predict_request(std::ptr::null_mut(), body.as_ptr(), body.len(), std::ptr::null(), 0, 0, 0, &mut out, &mut n), 1);
        assert_eq!(text(&out), "null model handle");
        release(&mut out);
        assert_eq!(tfp_predict_request(handle, std::ptr::null(), 5, std::ptr::null(), 0, 0, 0, &mut out, &mut n), 1);
        release(&mut out);
        assert_eq!(tfp_predict_request(handle, body.as_ptr(), body.len(), std::ptr::null(), 2, 0, 0, &mut out, &mut n), 1);
        release(&mut out);
        assert_eq!(tfp_predict_request(handle, body.as_ptr(), body.len(), std::ptr::null(), 0, 0, 0, std::ptr::null_mut(), &mut n), 1);
        assert_eq!(tfp_predict_request(handle, body.as_ptr(), body.len(), std::ptr::null(), 0, 0, 0, &mut out, std::ptr::null_mut()), 1);
        assert_eq!(call(body.as_bytes(), b"m1", 1000, 0, &mut out, &mut n), 0);
        assert_eq!(text(&out), want);
        release(&mut out);
        // The capability, per model.
        assert_eq!(tfp_info(handle, &mut out), 0);
        let info: J = serde_json::from_str(&text(&out)).unwrap();
        assert_eq!(info["request_versions"], json!([1]));
        release(&mut out);
        tfp_destroy(handle);
    }
}

/// The one-input fixture with its serving contract changed (as tests/serving.rs does).
fn changed_contract(change: impl FnOnce(&mut J)) -> Session {
    let (_, b, _) = models().remove(0);
    let len = u32::from_le_bytes(b[8..12].try_into().unwrap()) as usize;
    let data = u32::from_le_bytes(b[12..16].try_into().unwrap()) as usize;
    let mut h: J = serde_json::from_slice(&b[16..16 + len]).unwrap();
    change(&mut h["manifest"]["serving"]["preprocessing"]["columns"][0]);
    let text = serde_json::to_vec(&h).unwrap();
    let offset = (16 + text.len()).div_ceil(64) * 64;
    let mut out = b"TFPB".to_vec();
    out.extend(1u32.to_le_bytes());
    out.extend((text.len() as u32).to_le_bytes());
    out.extend((offset as u32).to_le_bytes());
    out.extend(text);
    out.resize(offset, 0);
    out.extend(&b[data..]);
    Session::load(&out, &receipt(&out)).unwrap()
}
/// A model's contract refusal reaches the caller as the packet's refusal (an error with its text), never as
/// "not handled" and never as an answer.
#[test]
fn contract_refusals_are_the_packets() {
    let mut refused = 0;
    for mut s in [
        changed_contract(|c| c["null"] = json!("error")),
        changed_contract(|c| c["invalid"] = json!("error")),
        changed_contract(|c| c["accepted_types"] = json!(["number"])),
    ] {
        for cell in ["false", "\"bad\"", "true", "null", "0.5", "\"0.25\"", "7", "-0"] {
            let body = format!("{{\"records\":[{{\"reading\":0.5}},{{\"reading\":{cell}}}]}}");
            let (packet, request, _) = both(&mut s, body.as_bytes());
            if let Err(text) = packet {
                assert_eq!(request, Err(text), "{cell}");
                refused += 1;
            }
            same(&mut s, &body, cell);
        }
    }
    assert!(refused >= 2, "{refused} refusals");
}

/// Local models and request bodies that are not in the repository. `TFP_REQUEST_LOCAL` names directories that each
/// hold `model.tfpb`, `receipt.json` and request bodies `*.json` (other files are ignored by prefix); optional
/// `TFP_REQUEST_MODEL_ID` is the id public bodies name. Every body must be answered as its packet or not at all.
#[test]
#[ignore = "needs TFP_REQUEST_LOCAL"]
fn local_models_and_bodies() {
    let dirs = std::env::var("TFP_REQUEST_LOCAL").expect("TFP_REQUEST_LOCAL");
    let id = std::env::var("TFP_REQUEST_MODEL_ID").unwrap_or_default();
    for dir in dirs.split(':') {
        let dir = std::path::Path::new(dir);
        let model = std::fs::read(dir.join("model.tfpb")).unwrap();
        let mut s = Session::load(&model, &std::fs::read(dir.join("receipt.json")).unwrap()).unwrap();
        let h = header(&s);
        let bodies = std::env::var("TFP_REQUEST_BODIES").map_or(dir.to_path_buf(), std::path::PathBuf::from);
        let mut names: Vec<_> = std::fs::read_dir(&bodies).unwrap().map(|e| e.unwrap().path()).collect();
        names.sort();
        let (mut answered, mut refused_alike, mut left, mut left_with_packet) = (0, 0, 0, 0);
        for path in names {
            let name = path.file_name().unwrap().to_string_lossy().to_string();
            if !name.ends_with(".json") || ["answer", "meta", "receipt", "rows", "manifest"].iter().any(|p| name.starts_with(p)) {
                continue;
            }
            let body = std::fs::read(&path).unwrap();
            let records = go_packer::records(&body, &id);
            let packet = records.as_ref().map(|records| (go_packer::pack(&h, records), records.len()));
            let model_id = (!id.is_empty()).then_some(id.as_bytes());
            let got = s.predict_request(&body, model_id, go_packer::MAX_RECORDS, None);
            match (packet, got) {
                (Some((Packed::Packet(packet), rows)), Ok(Some((got, n)))) => {
                    let want = s.predict_columns(&packet, None).unwrap_or_else(|e| panic!("{name}: {}", e.0));
                    assert!(got == want, "{name}: answers differ");
                    assert_eq!(n, rows, "{name}");
                    answered += 1;
                    // Median call times (run with --release): the request text, the ready packet, the JSON rows.
                    let mut median = |call: &mut dyn FnMut(&mut Session)| {
                        let mut times: Vec<f64> = (0..21)
                            .map(|_| {
                                let start = std::time::Instant::now();
                                call(&mut s);
                                start.elapsed().as_secs_f64() * 1e3
                            })
                            .collect();
                        times.sort_by(f64::total_cmp);
                        times[times.len() / 2]
                    };
                    let rows_json = [b"[".as_slice(), &records.unwrap().join(&b","[..]), b"]"].concat();
                    let request = median(&mut |s| drop(s.predict_request(&body, model_id, go_packer::MAX_RECORDS, None)));
                    let columns = median(&mut |s| drop(s.predict_columns(&packet, None)));
                    let json = median(&mut |s| drop(s.predict_json(&rows_json, None)));
                    println!("{name}: {rows} rows x {} columns, {} bytes: request {request:.3} ms, ready packet {columns:.3} ms, JSON rows {json:.3} ms", h.len(), body.len());
                }
                (Some((Packed::Packet(packet), _)), Err(e)) => {
                    assert_eq!(s.predict_columns(&packet, None).unwrap_err().0, e.0, "{name}");
                    refused_alike += 1;
                }
                (packet, Ok(None)) => {
                    left += 1;
                    left_with_packet += matches!(packet, Some((Packed::Packet(_), _))) as usize;
                }
                (packet, got) => panic!("{name}: handled without a packet today: {:?} / {:?}", packet.map(|p| p.1), got.map(|g| g.map(|g| g.1)).map_err(|e| e.0)),
            }
        }
        println!("{}: {answered} answered as their packets, {refused_alike} refused alike, {left} left to the existing path ({left_with_packet} of them have a packet today)", dir.display());
        assert!(answered + refused_alike + left > 0);
    }
}
