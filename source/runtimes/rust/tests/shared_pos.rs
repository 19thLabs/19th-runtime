//! 0.4.5 runtime freebies (followups_2026-10-02/compress_build):
//!   - a tfp-model-v3 file's networks share their encoder, so each row's knot intervals and table rows are found once
//!     per block for all of them (Model::shared_pos, Net::positions / forward_pos), as v3.1 files already did. The
//!     answers must be the per-network path's (0.4.4: Net::forward) bit for bit, in every mode, on one and all
//!     threads;
//!   - the .tfpb exporter --trim-manifest: the serving manifest leaves out keys no reader uses; a file without them must load
//!     and answer bit for bit as the full one.
//! On the committed fixtures runtimes/quant/fixtures/multi.json (2 to 8 networks, every task type) and fold.json.

use serde_json::{json, Value as J};
use std::path::PathBuf;
use tfp_rt::{csv, Mode, Model, Threads};

fn fixture(name: &str) -> J {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().join("quant/fixtures").join(name);
    serde_json::from_str(&std::fs::read_to_string(&p).unwrap_or_else(|_| panic!("{} missing", p.display()))).unwrap()
}

fn unhex(s: &str) -> Vec<u8> {
    let v = |c: u8| match c {
        b'0'..=b'9' => c - b'0',
        b'a'..=b'f' => c - b'a' + 10,
        _ => panic!("not hex: {c}"),
    };
    s.as_bytes().chunks(2).map(|p| (v(p[0]) << 4) | v(p[1])).collect()
}

fn crc(data: &[u8]) -> u32 {
    let mut c = !0u32;
    for &b in data {
        c ^= b as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 { (c >> 1) ^ 0xedb88320 } else { c >> 1 };
        }
    }
    !c
}

/// A .tfpb with its header changed by f (tests/multi.rs's helper).
fn alter(bytes: &[u8], f: impl FnOnce(&mut J)) -> Vec<u8> {
    let hlen = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    let doff = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let mut h: J = serde_json::from_slice(&bytes[16..16 + hlen]).unwrap();
    let data = bytes[doff..].to_vec();
    f(&mut h);
    h["data_crc32"] = json!(crc(&data));
    let hj = serde_json::to_vec(&h).unwrap();
    let off = (16 + hj.len()).div_ceil(64) * 64;
    let mut b = b"TFPB".to_vec();
    b.extend(1u32.to_le_bytes());
    b.extend((hj.len() as u32).to_le_bytes());
    b.extend((off as u32).to_le_bytes());
    b.extend(hj);
    b.resize(off, 0);
    b.extend(data);
    b
}

/// the .tfpb exporter's trim_manifest (TRIM_TOP, TRIM_STUDENT).
fn trim(h: &mut J) {
    let m = h["manifest"].as_object_mut().unwrap();
    for k in ["feature_kinds", "teacher", "construction", "created", "dropped"] {
        m.remove(k);
    }
    if let Some(st) = m.get_mut("student").and_then(|s| s.as_object_mut()) {
        for k in ["kinds", "training", "t1_student_sha256", "schedule", "export_coefficients", "preset"] {
            st.remove(k);
        }
    }
    h["manifest_trimmed"] = json!(["feature_kinds", "teacher", "construction"]);
}

fn bits(a: &[f32]) -> Vec<u32> {
    a.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn shared_positions_equal_per_network_bit_for_bit() {
    let doc = fixture("multi.json");
    let mut n = 0;
    for c in doc["cases"].as_array().unwrap() {
        let name = c["name"].as_str().unwrap();
        let nets = c["networks"].as_u64().unwrap() as usize;
        let rows = csv::records(c["csv"].as_str().unwrap());
        for (mode, key) in [(Mode::F32, "f32_hex"), (Mode::Int8Unpacked, "int8_hex"), (Mode::Int8Computed, "int8_hex")] {
            let bytes = unhex(c[key].as_str().unwrap());
            let mut m = Model::from_bytes(&bytes, mode).unwrap();
            assert_eq!(m.shared_pos, nets > 1, "{name}: a v3 file's networks share their positions");
            let shared = m.predict(&rows, Threads::All).unwrap().logits;
            let shared1 = m.predict(&rows, Threads::One).unwrap().logits;
            m.shared_pos = false;
            let per = m.predict(&rows, Threads::All).unwrap().logits;
            let per1 = m.predict(&rows, Threads::One).unwrap().logits;
            assert_eq!(bits(&shared), bits(&per), "{name}/{}: shared positions changed the answers", mode.name());
            assert_eq!(bits(&shared1), bits(&per1), "{name}/{}: one thread", mode.name());
            assert_eq!(bits(&shared), bits(&shared1), "{name}/{}: threads", mode.name());
            n += 1;
        }
    }
    assert_eq!(n, 33, "eleven models in three modes");
}

#[test]
fn trimmed_serving_manifest_answers_the_same() {
    let mut n = 0;
    for (file, hexes) in [("multi.json", ["f32_hex", "int8_hex"])] {
        let doc = fixture(file);
        for c in doc["cases"].as_array().unwrap() {
            let name = c["name"].as_str().unwrap();
            let rows = csv::records(c["csv"].as_str().unwrap());
            for key in hexes {
                let b = unhex(c[key].as_str().unwrap());
                let t = alter(&b, trim);
                assert!(t.len() <= b.len(), "{name}: trimming grew the file");
                for mode in [Mode::F32, Mode::Int8Computed] {
                    let full = Model::from_bytes(&b, mode).unwrap().predict(&rows, Threads::All).unwrap();
                    let cut = Model::from_bytes(&t, mode).unwrap().predict(&rows, Threads::All).unwrap();
                    assert_eq!(bits(&full.logits), bits(&cut.logits), "{name}/{key}: trimmed manifest");
                    assert_eq!(full.label, cut.label, "{name}/{key}: labels");
                    n += 1;
                }
            }
        }
    }
    assert!(n >= 40, "expected every multi.json case, f32 and int8 files, two modes ({n})");
}

#[test]
fn folded_files_keep_sharing() {
    let doc = fixture("fold.json");
    let mut n = 0;
    for c in doc["cases"].as_array().unwrap() {
        for (k, v) in c.as_object().unwrap() {
            if !k.ends_with("_hex") {
                continue;
            }
            let b = unhex(v.as_str().unwrap());
            let Ok(m) = Model::from_bytes(&b, Mode::F32) else { continue };
            if m.net.folded {
                assert!(m.shared_pos, "a folded file always finds its positions once");
                n += 1;
            }
        }
    }
    assert!(n > 0, "fold.json holds folded files");
}
