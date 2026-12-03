//! `tfp_set_answer_options` / `Session::set_answer_options` : with ANSWER_OMIT_SERVING_CONTRACT a handle's
//! answers leave out the `serving_contract` member and are otherwise the default answer byte for byte, on every
//! prediction path and every committed conformance and fixture model; the default answers carry the contract `tfp_info`
//! returns; forks copy the option; unknown bits are refused.
#[path = "support/go_packer.rs"]
mod go_packer;
use go_packer::Packed;
use serde_json::{json, Value as J};
use sha2::{Digest, Sha256};
use std::path::Path;
use tfp_sdk::ffi::*;
use tfp_sdk::{Session, ANSWER_OMIT_SERVING_CONTRACT as OMIT};

fn hex(v: &J) -> Vec<u8> {
    v.as_str()
        .unwrap()
        .as_bytes()
        .chunks(2)
        .map(|c| u8::from_str_radix(std::str::from_utf8(c).unwrap(), 16).unwrap())
        .collect()
}
fn receipt(b: &[u8], api: &str) -> Vec<u8> {
    serde_json::to_vec(&json!({"format":"tfp-bundle-v1","runtime_api":api,
        "model":{"format":"tfpb-v1","bytes":b.len(),"sha256":format!("{:x}",Sha256::digest(b))}}))
    .unwrap()
}
struct Model {
    name: String,
    bytes: Vec<u8>,
    receipt: Vec<u8>,
    rows: J,
}
/// Every committed conformance model (binary, multiclass, ordinal, multi-label, ranking, regression, count; categorical,
/// datetime and raw vector inputs), the serving fixtures, and one legacy model without a contract.
fn models() -> Vec<Model> {
    let mut out = Vec::new();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../conformance");
    for set in ["tfp-serving-2", "tfp-serving-3", "tfp-sections-011", "tfp-sections-012"] {
        let mut cases: Vec<_> = std::fs::read_dir(root.join(set)).unwrap().map(|e| e.unwrap().path()).collect();
        cases.sort();
        for dir in cases.into_iter().filter(|d| d.join("model.tfpb").exists()) {
            out.push(Model {
                name: format!("{set}/{}", dir.file_name().unwrap().to_str().unwrap()),
                bytes: std::fs::read(dir.join("model.tfpb")).unwrap(),
                receipt: std::fs::read(dir.join("bundle.json")).unwrap(),
                rows: serde_json::from_slice(&std::fs::read(dir.join("rows.json")).unwrap()).unwrap(),
            });
        }
    }
    let one: J = serde_json::from_str(include_str!("fixtures/serving-v1.json")).unwrap();
    let mut fixtures = vec![("serving-v1".to_string(), hex(&one["tfpb_hex"]), one["rows"].clone())];
    for file in [include_str!("fixtures/serving-multi-v1.json"), include_str!("fixtures/serving-fold-v1.json")] {
        let f: J = serde_json::from_str(file).unwrap();
        for c in f["cases"].as_array().unwrap() {
            fixtures.push((c["name"].as_str().unwrap().to_string(), hex(&c["tfpb_hex"]), c["rows"].clone()));
        }
    }
    let mini: J = serde_json::from_str(include_str!("../../../source/runtimes/quant/fixtures/mini.json")).unwrap();
    let legacy = hex(&mini["cases"][0]["int8_hex"]);
    out.extend(fixtures.into_iter().map(|(name, bytes, rows)| Model { receipt: receipt(&bytes, "tfp-runtime-0.6"), name, bytes, rows }));
    out.push(Model { name: "legacy-0.3".into(), receipt: receipt(&legacy, "tfp-runtime-0.3"), bytes: legacy, rows: json!([{}, {}]) });
    out
}
fn model(name: &str) -> Model {
    models().into_iter().find(|m| m.name == name).unwrap()
}
impl Model {
    fn load(&self) -> Session {
        Session::load(&self.bytes, &self.receipt).unwrap_or_else(|e| panic!("{}: {}", self.name, e.0))
    }
}
/// What a lean JSON answer must be: the default answer without its last member, `"serving_contract":<the contract
/// tfp_info returns>`, which must be there whenever the model is self-contained.
fn without_contract(default: &[u8], info: &J, at: &str) -> Vec<u8> {
    if info["self_contained"] != true {
        assert!(info["serving_contract"].is_null(), "{at}");
        let parsed: J = serde_json::from_slice(default).unwrap();
        assert!(parsed.get("serving_contract").is_none() && parsed.get("self_contained").is_none(), "{at}");
        return default.to_vec();
    }
    let tail = [&b",\"serving_contract\":"[..], &serde_json::to_vec(&info["serving_contract"]).unwrap(), b"}"].concat();
    assert!(default.ends_with(&tail), "{at}: the default answer ends with the contract tfp_info returns");
    let lean = [&default[..default.len() - tail.len()], b"}"].concat();
    let parsed: J = serde_json::from_slice(&lean).unwrap();
    assert!(parsed.get("serving_contract").is_none(), "{at}");
    assert_eq!(parsed["self_contained"], true, "{at}");
    lean
}
type Answers = Vec<(&'static str, Result<Vec<u8>, String>)>;
/// A TPA1 packet's JSON header text (without its space padding) and its data section.
fn tpa1(b: &[u8]) -> (&[u8], &[u8]) {
    assert_eq!(&b[..4], b"TPA1");
    let n = u32::from_le_bytes(b[4..8].try_into().unwrap()) as usize;
    let header = &b[8..8 + n];
    (&header[..header.iter().rposition(|&c| c != b' ').map_or(0, |i| i + 1)], &b[8 + n..])
}
/// Every prediction path's answers of this handle: rows, and when the model takes them, request text, a column packet
/// of the same rows (the hosting service's packer) and its TPA1 answer.
fn answers(s: &mut Session, m: &Model) -> Answers {
    let rows = serde_json::to_vec(&m.rows).unwrap();
    let mut out = vec![("rows", s.predict_json(&rows, None).map_err(|e| e.0))];
    let body = [&b"{\"records\":"[..], &rows, b"}"].concat();
    if let Some(answer) = s.predict_request(&body, None, 0, None).map_err(|e| e.0).transpose() {
        out.push(("request", answer.map(|(a, _)| a)));
    }
    let header: Vec<String> = s.info()["columns"].as_array().unwrap().iter().map(|c| c.as_str().unwrap().into()).collect();
    if let Some(Packed::Packet(packet)) = go_packer::records(&body, "m1").map(|r| go_packer::pack(&header, &r)) {
        out.push(("columns", s.predict_columns(&packet, None).map_err(|e| e.0)));
        out.push(("arrays", s.predict_arrays(&packet, None).map_err(|e| e.0)));
    }
    out
}
fn check(default: &Answers, lean: &Answers, info: &J, at: &str) {
    assert_eq!(default.len(), lean.len(), "{at}");
    for ((path, d), (lean_path, l)) in default.iter().zip(lean) {
        let at = format!("{at} {path}");
        assert_eq!(path, lean_path);
        let (d, l) = (d.as_ref().unwrap_or_else(|e| panic!("{at}: {e}")), l.as_ref().unwrap());
        if *path == "arrays" {
            // The header text without the metadata member `"serving_contract":<the contract tfp_info returns>`.
            let ((dh, dd), (lh, ld)) = (tpa1(d), tpa1(l));
            let want = if info["self_contained"] == true {
                let cut = [&b",\"serving_contract\":"[..], &serde_json::to_vec(&info["serving_contract"]).unwrap()].concat();
                let at_cut = dh.windows(cut.len()).position(|w| w == cut.as_slice()).unwrap_or_else(|| panic!("{at}: no contract"));
                [&dh[..at_cut], &dh[at_cut + cut.len()..]].concat()
            } else {
                dh.to_vec()
            };
            assert_eq!(String::from_utf8_lossy(lh), String::from_utf8_lossy(&want), "{at}");
            assert!(serde_json::from_slice::<J>(lh).unwrap()["metadata"].get("serving_contract").is_none(), "{at}");
            assert_eq!(ld, dd, "{at}");
        } else {
            assert_eq!(String::from_utf8_lossy(l), String::from_utf8_lossy(&without_contract(d, info, &at)), "{at}");
        }
    }
}

#[test]
fn lean_answers_are_the_default_answers_without_the_contract() {
    let (mut paths, mut unseen, mut dates, mut absent) = (std::collections::BTreeSet::new(), 0, 0, 0);
    let models = models();
    for m in &models {
        let mut s = m.load();
        let info = s.info();
        let default = answers(&mut s, m);
        let mut lean = m.load();
        lean.set_answer_options(OMIT).unwrap();
        assert_eq!(lean.info(), info, "{}: tfp_info keeps the contract", m.name);
        check(&default, &answers(&mut lean, m), &info, &m.name);
        // The option is read per call: the same handle answers by default again after 0.
        lean.set_answer_options(0).unwrap();
        assert_eq!(answers(&mut lean, m), default, "{}", m.name);
        paths.extend(default.iter().map(|(p, _)| *p));
        let rows: J = serde_json::from_slice(default[0].1.as_ref().unwrap()).unwrap();
        let d = &rows["diagnostics"];
        unseen += usize::from(d["unseen_category_counts"].as_object().map_or(false, |c| !c.is_empty()));
        dates += usize::from(d["invalid_datetime_counts"].as_object().map_or(false, |c| !c.is_empty()));
        absent += usize::from(d["absent_columns"].as_array().map_or(false, |c| !c.is_empty()));
    }
    // What the comparison covered: every path, and answers whose diagnostics are not empty.
    assert!(models.len() >= 30, "{}", models.len());
    assert_eq!(paths.into_iter().collect::<Vec<_>>(), ["arrays", "columns", "request", "rows"]);
    assert!(unseen > 0 && dates > 0 && absent > 0, "unseen {unseen}, dates {dates}, absent {absent}");
}

#[test]
fn errors_and_not_handled_requests_are_unchanged() {
    for m in models() {
        let (mut s, mut lean) = (m.load(), m.load());
        lean.set_answer_options(OMIT).unwrap();
        for bad in [&b"not json"[..], b"{}", b"[1]"] {
            assert_eq!(lean.predict_json(bad, None).unwrap_err().0, s.predict_json(bad, None).unwrap_err().0, "{}", m.name);
        }
        let body = br#"{"records":[{"a":[1]}]}"#;
        assert!(lean.predict_request(body, None, 0, None).unwrap().is_none(), "{}", m.name);
    }
}

#[test]
fn forks_copy_the_option_and_then_keep_their_own() {
    let m = model("tfp-serving-2/binary_datetime_event");
    let mut base = m.load();
    let info = base.info();
    let default = answers(&mut base, &m);
    base.set_answer_options(OMIT).unwrap();
    let mut lean_fork = base.fork();
    base.set_answer_options(0).unwrap();
    let mut default_fork = base.fork();
    check(&default, &answers(&mut lean_fork, &m), &info, "fork of a lean handle");
    assert_eq!(answers(&mut default_fork, &m), default, "fork made after the reset");
    assert_eq!(answers(&mut base, &m), default, "base after the reset");
    // A fork's own setting leaves its source alone.
    default_fork.set_answer_options(OMIT).unwrap();
    assert_eq!(answers(&mut base, &m), default);
    check(&default, &answers(&mut default_fork, &m), &info, "fork set after forking");
}

#[test]
fn unknown_bits_are_refused_and_change_nothing() {
    let m = model("serving-v1");
    let mut s = m.load();
    let default = answers(&mut s, &m);
    for (flags, unknown) in [(2u32, "0x00000002"), (3, "0x00000002"), (u32::MAX, "0xfffffffe"), (1 << 31, "0x80000000")] {
        assert_eq!(s.set_answer_options(flags).unwrap_err().0, format!("unknown answer option bits {unknown}"));
        assert_eq!(answers(&mut s, &m), default, "{flags:#x}");
    }
    s.set_answer_options(OMIT).unwrap();
    assert!(s.set_answer_options(2).is_err());
    check(&default, &answers(&mut s, &m), &s.info(), "lean after a refused change");
}

unsafe fn take(out: &mut Buffer) -> Vec<u8> {
    let v = if out.data.is_null() { Vec::new() } else { std::slice::from_raw_parts(out.data, out.len).to_vec() };
    tfp_buffer_free(std::mem::replace(out, Buffer { data: std::ptr::null_mut(), len: 0 }));
    v
}

#[test]
fn c_abi_sets_options_per_handle() {
    let m = model("tfp-serving-2/multiclass_datetime_iso");
    let rows = serde_json::to_vec(&m.rows).unwrap();
    let body = [&b"{\"records\":"[..], &rows, b"}"].concat();
    unsafe {
        let mut out = Buffer { data: std::ptr::null_mut(), len: 0 };
        let mut base = std::ptr::null_mut();
        assert_eq!(tfp_create(m.bytes.as_ptr(), m.bytes.len(), m.receipt.as_ptr(), m.receipt.len(), &mut base, &mut out), 0);
        take(&mut out);
        let predict = |h: *mut Session, out: &mut Buffer| {
            assert_eq!(tfp_predict(h, rows.as_ptr(), rows.len(), 0, out), 0);
            take(out)
        };
        let request = |h: *mut Session, out: &mut Buffer| {
            let mut n = 0u32;
            assert_eq!(tfp_predict_request(h, body.as_ptr(), body.len(), std::ptr::null(), 0, 0, 0, out, &mut n), 0);
            assert_eq!(n as usize, m.rows.as_array().unwrap().len());
            take(out)
        };
        assert_eq!(tfp_info(base, &mut out), 0);
        let info_bytes = take(&mut out);
        let info: J = serde_json::from_slice(&info_bytes).unwrap();
        let (rows_default, request_default) = (predict(base, &mut out), request(base, &mut out));
        // Refusals: no error buffer (nothing written), a null handle, unknown bits.
        assert_eq!(tfp_set_answer_options(base, OMIT, std::ptr::null_mut()), 1);
        assert_eq!(tfp_set_answer_options(std::ptr::null_mut(), OMIT, &mut out), 1);
        assert_eq!(take(&mut out), b"null model handle");
        assert_eq!(tfp_set_answer_options(base, 6, &mut out), 1);
        assert_eq!(take(&mut out), b"unknown answer option bits 0x00000006");
        assert_eq!(predict(base, &mut out), rows_default);
        // Applied: the error buffer is left empty.
        out = Buffer { data: 1 as *mut u8, len: 7 };
        assert_eq!(tfp_set_answer_options(base, OMIT, &mut out), 0);
        assert!(out.data.is_null() && out.len == 0);
        assert_eq!(predict(base, &mut out), without_contract(&rows_default, &info, "rows"));
        assert_eq!(request(base, &mut out), without_contract(&request_default, &info, "request"));
        assert_eq!(tfp_info(base, &mut out), 0);
        assert_eq!(take(&mut out), info_bytes, "tfp_info is unchanged");
        // The runner's pattern: forks of the base inherit; one fork chooses per request.
        let mut fork = std::ptr::null_mut();
        assert_eq!(tfp_fork(base, &mut fork, &mut out), 0);
        take(&mut out);
        assert_eq!(predict(fork, &mut out), without_contract(&rows_default, &info, "fork"));
        assert_eq!(tfp_set_answer_options(fork, 0, &mut out), 0);
        assert_eq!(predict(fork, &mut out), rows_default);
        assert_eq!(predict(base, &mut out), without_contract(&rows_default, &info, "base"));
        // Errors keep their text under the option.
        assert_eq!(tfp_predict(base, rows.as_ptr(), rows.len(), 99, &mut out), 1);
        assert_eq!(take(&mut out), b"unknown point enum");
        tfp_destroy(fork);
        tfp_destroy(base);
    }
}
