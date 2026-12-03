use serde_json::{json, Value as J};
use sha2::{Digest, Sha256};
use tfp_sdk::Session;

fn fixture() -> J {
    serde_json::from_str(include_str!("fixtures/serving-v1.json")).unwrap()
}
fn fold_fixture() -> J {
    serde_json::from_str(include_str!("fixtures/serving-fold-v1.json")).unwrap()
}
fn hex(v: &J) -> Vec<u8> {
    v.as_str()
        .unwrap()
        .as_bytes()
        .chunks(2)
        .map(|c| u8::from_str_radix(std::str::from_utf8(c).unwrap(), 16).unwrap())
        .collect()
}
fn bytes(f: &J) -> Vec<u8> {
    hex(&f["tfpb_hex"])
}
fn load(b: &[u8]) -> tfp_rt::Result<Session> {
    let receipt = serde_json::to_vec(
        &json!({"format":"tfp-bundle-v1","runtime_api":"tfp-runtime-0.6",
        "model":{"format":"tfpb-v1","bytes":b.len(),"sha256":format!("{:x}",Sha256::digest(b))}}),
    )
    .unwrap();
    Session::load(b, &receipt)
}
fn rebuild_text(text: &[u8], data: &[u8]) -> Vec<u8> {
    let offset = (16 + text.len() + 63) / 64 * 64;
    let mut out = b"TFPB".to_vec();
    out.extend(1u32.to_le_bytes());
    out.extend((text.len() as u32).to_le_bytes());
    out.extend((offset as u32).to_le_bytes());
    out.extend(text);
    out.resize(offset, 0);
    out.extend(data);
    out
}
fn parts(b: &[u8]) -> (J, Vec<u8>) {
    let len = u32::from_le_bytes(b[8..12].try_into().unwrap()) as usize;
    let off = u32::from_le_bytes(b[12..16].try_into().unwrap()) as usize;
    (
        serde_json::from_slice(&b[16..16 + len]).unwrap(),
        b[off..].to_vec(),
    )
}
fn modified(change: impl FnOnce(&mut J)) -> Vec<u8> {
    let (mut h, data) = parts(&bytes(&fixture()));
    change(&mut h);
    rebuild_text(&serde_json::to_vec(&h).unwrap(), &data)
}
fn columns(values: J, present: Vec<u8>) -> Vec<u8> {
    let data = serde_json::to_vec(&values).unwrap();
    let h = serde_json::to_vec(
        &json!({"rows":present.len(),"columns":[{"name":"reading","kind":"json",
        "data":[0,data.len()],"present":[data.len(),present.len()]}]}),
    )
    .unwrap();
    let mut out = b"TPC1".to_vec();
    out.extend((h.len() as u32).to_le_bytes());
    out.extend(h);
    out.extend(data);
    out.extend(present);
    out
}
fn packet(rows: &J, names: &J) -> Vec<u8> {
    let (mut data, mut descriptors) = (Vec::new(), Vec::new());
    for name in names.as_array().unwrap() {
        let values: Vec<J> = rows
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r[name.as_str().unwrap()].clone())
            .collect();
        let start = data.len();
        data.extend(serde_json::to_vec(&values).unwrap());
        descriptors.push(json!({"name":name,"kind":"json","data":[start,data.len()-start]}));
    }
    let h =
        serde_json::to_vec(&json!({"rows":rows.as_array().unwrap().len(),"columns":descriptors}))
            .unwrap();
    let mut out = b"TPC1".to_vec();
    out.extend((h.len() as u32).to_le_bytes());
    out.extend(h);
    out.extend(data);
    out
}
fn answer(b: Vec<u8>) -> J {
    serde_json::from_slice(&b).unwrap()
}
fn array_answer(b: &[u8]) -> J {
    let len = u32::from_le_bytes(b[4..8].try_into().unwrap()) as usize;
    let h: J = serde_json::from_slice(&b[8..8 + len]).unwrap();
    let data = &b[8 + len..];
    let n = h["rows"].as_u64().unwrap() as usize;
    let mut rows = vec![json!({}); n];
    for (name, field) in h["fields"].as_object().unwrap() {
        let start = field["data"][0].as_u64().unwrap() as usize;
        let width = field["shape"][1].as_u64().unwrap() as usize;
        for r in 0..n {
            let mut values = Vec::new();
            for c in 0..width {
                let index = r * width + c;
                values.push(if field["kind"] == "f64" {
                    json!(f64::from_le_bytes(
                        data[start + index * 8..start + (index + 1) * 8]
                            .try_into()
                            .unwrap()
                    ))
                } else {
                    let index = u32::from_le_bytes(
                        data[start + index * 4..start + (index + 1) * 4]
                            .try_into()
                            .unwrap(),
                    ) as usize;
                    h["metadata"]["classes"][index].clone()
                });
            }
            rows[r][name] = if field["vector"] == true {
                json!(values)
            } else {
                values.remove(0)
            };
        }
    }
    let mut out = h["metadata"].clone();
    out["predictions"] = json!(rows);
    out
}

#[test]
fn producer_fixture_has_exact_typed_rows_columns_arrays_and_forks() {
    let f = fixture();
    let mut m = load(&bytes(&f)).unwrap();
    assert_eq!(m.info()["runtime_api"], "tfp-runtime-0.6");
    assert_eq!(m.info()["self_contained"], true);
    assert_eq!(
        m.info()["serving_contract"],
        f["header"]["manifest"]["serving"]
    );
    let out = answer(
        m.predict_json(&serde_json::to_vec(&f["rows"]).unwrap(), None)
            .unwrap(),
    );
    for (r, row) in out["predictions"].as_array().unwrap().iter().enumerate() {
        for (actual, expected) in row["probabilities"]
            .as_array()
            .unwrap()
            .iter()
            .zip(f["probabilities"][r].as_array().unwrap())
        {
            assert!((actual.as_f64().unwrap() - expected.as_f64().unwrap()).abs() <= 1e-7);
        }
        assert_eq!(row["label"], f["class_label"][r]);
        assert!(row["label"].is_boolean());
        assert_eq!(row["event_probability"], row["probabilities"][0]);
        assert!(
            (row["event_probability"].as_f64().unwrap()
                - f["event_probability"][r].as_f64().unwrap())
            .abs()
                <= 1e-7
        );
    }
    let values = f["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["reading"].clone())
        .collect::<Vec<_>>();
    let packet = columns(json!(values), vec![1; 5]);
    assert_eq!(out, answer(m.predict_columns(&packet, None).unwrap()));
    assert_eq!(out, array_answer(&m.predict_arrays(&packet, None).unwrap()));
    let mut child = m.fork();
    drop(m);
    assert_eq!(out, answer(child.predict_columns(&packet, None).unwrap()));
    assert!(
        answer(child.predict_json(b"[]", None).unwrap())["predictions"]
            .as_array()
            .unwrap()
            .is_empty()
    );
}
#[test]
fn presence_null_and_invalid_policies_apply_to_each_transport_cell() {
    let mut m = load(&bytes(&fixture())).unwrap();
    assert!(m.predict_json(br#"[{}]"#, None).is_err());
    let masked = columns(json!([0.1, null, 1]), vec![1, 0, 1]);
    assert!(m.predict_columns(&masked, None).is_err());
    assert!(m.predict_arrays(&masked, None).is_err());
    let mut m = load(&modified(|h| {
        h["manifest"]["serving"]["preprocessing"]["columns"][0]["null"] = json!("error")
    }))
    .unwrap();
    assert!(m.predict_json(br#"[{"reading":null}]"#, None).is_err());
    assert!(m
        .predict_columns(&columns(json!([null]), vec![1]), None)
        .is_err());
    let mut m = load(&modified(|h| {
        h["manifest"]["serving"]["preprocessing"]["columns"][0]["accepted_types"] =
            json!(["number"]);
    }))
    .unwrap();
    let missing = answer(m.predict_json(br#"[{"reading":null}]"#, None).unwrap());
    assert_eq!(
        missing,
        answer(m.predict_json(br#"[{"reading":false}]"#, None).unwrap())
    );
    assert_eq!(
        missing,
        answer(
            m.predict_columns(&columns(json!([false]), vec![1]), None)
                .unwrap()
        )
    );
    let mut m = load(&modified(|h| {
        h["manifest"]["serving"]["preprocessing"]["columns"][0]["invalid"] = json!("error")
    }))
    .unwrap();
    assert!(m.predict_json(br#"[{"reading":"bad"}]"#, None).is_err());
    assert!(m
        .predict_columns(&columns(json!(["bad"]), vec![1]), None)
        .is_err());
}
#[test]
fn mismatched_contracts_and_unconsumed_payloads_are_rejected() {
    let changes: Vec<Box<dyn Fn(&mut J)>> = vec![
        Box::new(|h| h["manifest"]["serving"]["runtime_api"] = json!("tfp-runtime-0.5")),
        Box::new(|h| h["manifest"]["serving"]["schema"] = json!("tfp-serving/2")),
        Box::new(|h| h["manifest"]["serving"]["positive_class_index"] = json!(2)),
        Box::new(|h| h["manifest"]["serving"]["classes"][0]["canonical"] = json!("mismatch")),
        Box::new(|h| h["manifest"]["serving"]["classes"][0]["index"] = json!(1)),
        Box::new(|h| {
            h["manifest"]["serving"]["classes"][0]["label"] =
                json!({"type":"integer","value":9007199254740992u64})
        }),
        Box::new(|h| h["manifest"]["student"]["n_classes"] = json!({"private":"opaque"})),
        Box::new(|h| h["manifest"]["point"] = json!({"private":"opaque"})),
        Box::new(|h| h["manifest"]["target_transform"] = json!({"private":"opaque"})),
        Box::new(|h| h["manifest"]["precision"] = json!({"private":"opaque"})),
        Box::new(|h| {
            h["manifest"]["classes"][0] = json!({"private":"opaque"});
            h["manifest"]["serving"]["classes"][0]["canonical"] =
                h["manifest"]["classes"][0].clone();
        }),
        Box::new(|h| {
            h["manifest"]["columns"][0] =
                json!({"name":"reading","kind":"categorical","vocab":["same","same"]});
        }),
        Box::new(|h| h["manifest"]["serving"]["input_columns"] = json!(["different"])),
        Box::new(|h| {
            h["manifest"]["serving"]["preprocessing"]["columns"][0]["datetime_parser"] =
                json!("tfp-datetime/1")
        }),
        Box::new(|h| h["manifest"]["format"] = json!("tfp-model-v3.1")),
        Box::new(|h| h["arrays"]["unused"] = h["arrays"]["head.bias"].clone()),
        Box::new(|h| h["arrays"]["knots"]["scale"] = h["arrays"]["head.weight"]["scale"].clone()),
        Box::new(|h| h["arrays"]["head.weight"]["scale"]["dtype"] = json!("i32")),
        Box::new(|h| h["arrays"]["head.bias"]["offset"] = json!(0)),
    ];
    for (i, change) in changes.iter().enumerate() {
        assert!(
            load(&modified(|h| change(h))).is_err(),
            "accepted malformed variant {i}"
        );
    }
    let b = bytes(&fixture());
    let (mut h, mut data) = parts(&b);
    data[16] = 1;
    h["data_crc32"] = json!(tfp_rt::format::crc32(&data));
    assert!(load(&rebuild_text(&serde_json::to_vec(&h).unwrap(), &data)).is_err());
    let mut padding = b.clone();
    let len = u32::from_le_bytes(b[8..12].try_into().unwrap()) as usize;
    padding[16 + len] = 1;
    assert!(load(&padding).is_err());
}
#[test]
fn raw_integer_tokens_and_duplicate_keys_cannot_hide_a_contract() {
    let (h, data) = parts(&bytes(&fixture()));
    let text = serde_json::to_string(&h).unwrap();
    for value in ["9007199254740992", "1180591620717411303424"] {
        let changed = text.replacen(
            "\"type\":\"boolean\",\"value\":false",
            &format!("\"type\":\"number\",\"value\":{value}"),
            1,
        );
        assert_ne!(changed, text);
        assert!(load(&rebuild_text(changed.as_bytes(), &data)).is_err());
    }
    let mut legacy = h["manifest"].clone();
    legacy.as_object_mut().unwrap().remove("serving");
    let mut duplicate = text.clone();
    duplicate.pop();
    duplicate.push_str(&format!(",\"manifest\":{legacy}}}"));
    assert!(load(&rebuild_text(duplicate.as_bytes(), &data)).is_err());
}
#[test]
fn legacy_and_unfolded_v3_preserve_the_stored_probability_bits() {
    let f = fixture();
    let mut legacy = load(&modified(|h| {
        h["manifest"].as_object_mut().unwrap().remove("serving");
    }))
    .unwrap();
    assert_eq!(legacy.info()["self_contained"], false);
    assert_eq!(legacy.info()["runtime_api"], "tfp-runtime-0.4");
    let mut v3 = load(&modified(|h| {
        h["manifest"]["format"] = json!("tfp-model-v3");
        h["manifest"]["networks"] = json!({"count":1});
    }))
    .unwrap();
    let input = serde_json::to_vec(&f["rows"]).unwrap();
    let a = answer(legacy.predict_json(&input, None).unwrap());
    let b = answer(v3.predict_json(&input, None).unwrap());
    for r in 0..5 {
        assert_eq!(
            a["predictions"][r]["probabilities"],
            b["predictions"][r]["probabilities"]
        );
        assert!(a["predictions"][r]["label"].is_string());
        assert!(b["predictions"][r]["label"].is_boolean());
    }
}

#[test]
fn typed_labels_preserve_safe_boundaries_and_string_representations() {
    let f = fixture();
    for (kind, values) in [
        (
            "integer",
            json!([-9007199254740991i64, 9007199254740991i64]),
        ),
        ("number", json!([-0.125, 1.25])),
        ("string", json!(["False", "True"])),
        (
            "decimal",
            json!(["0.00000000000000000001", "100000000000000000000.0"]),
        ),
        ("date", json!(["2026-10-06", "2026-10-07"])),
        ("time", json!(["01:02:03", "04:05:06"])),
        (
            "timestamp",
            json!(["2026-10-06T01:02:03Z", "2026-10-07T04:05:06Z"]),
        ),
    ] {
        let b = modified(|h| {
            for i in 0..2 {
                h["manifest"]["serving"]["classes"][i]["label"] =
                    json!({"type":kind, "value":values[i]});
            }
        });
        let mut m = load(&b).unwrap();
        let result = answer(
            m.predict_json(&serde_json::to_vec(&f["rows"]).unwrap(), None)
                .unwrap(),
        );
        for r in 0..5 {
            let index = usize::from(f["class_label"][r].as_bool().unwrap());
            assert_eq!(result["predictions"][r]["label"], values[index]);
        }
        let packet = columns(json!([0.1, 1, null, ".25", false]), vec![1; 5]);
        assert_eq!(
            result,
            array_answer(&m.predict_arrays(&packet, None).unwrap())
        );
    }
}

fn numbers(v: &J) -> Vec<f64> {
    match v.as_array() {
        Some(a) => a.iter().map(|x| x.as_f64().unwrap()).collect(),
        None => vec![v.as_f64().unwrap()],
    }
}
fn refusal(b: &[u8]) -> String {
    match load(b) {
        Ok(_) => String::new(),
        Err(e) => e.0,
    }
}

#[test]
fn folded_v31_exports_match_legacy_and_reference() {
    let f = fold_fixture();
    assert_eq!(f["schema"], "tfp-serving-fixtures/1");
    let cases = f["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 6);
    for c in cases {
        let name = c["name"].as_str().unwrap();
        let (b, original) = (hex(&c["tfpb_hex"]), hex(&c["original_hex"]));
        assert_eq!(c["sha256"], format!("{:x}", Sha256::digest(&b)));
        assert_eq!(
            c["original_sha256"],
            format!("{:x}", Sha256::digest(&original))
        );
        let (h, data) = parts(&b);
        assert_eq!(data, parts(&original).1, "{name}: payload changed");
        assert_eq!(h["manifest"]["layer1"], json!({"factored": c["factored"]}));
        let mut m = load(&b).unwrap_or_else(|e| panic!("{name}: {}", e.0));
        let info = m.info();
        assert_eq!(info["runtime_api"], "tfp-runtime-0.6");
        assert_eq!(info["self_contained"], true);
        assert_eq!(info["manifest_format"], "tfp-model-v3.1");
        assert_eq!(info["networks"], c["networks"]);
        let mut legacy = load(&original).unwrap();
        assert_eq!(legacy.info()["runtime_api"], "tfp-runtime-0.4");
        let input = serde_json::to_vec(&c["rows"]).unwrap();
        let out = answer(m.predict_json(&input, None).unwrap());
        let old = answer(legacy.predict_json(&input, None).unwrap());
        let (e, classes) = (&c["expected"], &c["request"]["classes"]);
        let rows = out["predictions"].as_array().unwrap();
        assert_eq!(rows.len(), c["rows"].as_array().unwrap().len());
        let mut worst = 0f64;
        for (r, row) in rows.iter().enumerate() {
            let before = &old["predictions"][r];
            if c["task"] == "regression" {
                for k in ["prediction", "mean", "median", "q9", "range80"] {
                    assert_eq!(row[k], before[k], "{name} row {r} {k} differs from legacy");
                    for (a, x) in numbers(&row[k]).into_iter().zip(numbers(&e[k][r])) {
                        assert!(
                            (a - x).abs() <= 1e-6 * x.abs().max(1.0),
                            "{name} row {r} {k}"
                        );
                        worst = worst.max((a - x).abs() / x.abs().max(1.0));
                    }
                }
                continue;
            }
            assert_eq!(
                row["probabilities"], before["probabilities"],
                "{name} row {r}"
            );
            // The reference sums the folded rows in float32 in another order: a few ulps.
            for (a, x) in numbers(&row["probabilities"])
                .into_iter()
                .zip(numbers(&e["probabilities"][r]))
            {
                assert!(
                    (a - x).abs() <= 3e-7,
                    "{name} row {r} probability {a} vs {x}"
                );
                worst = worst.max((a - x).abs());
            }
            assert_eq!(before["label"], e["label"][r]);
            let index = classes
                .as_array()
                .unwrap()
                .iter()
                .position(|k| k["canonical"] == before["label"])
                .unwrap();
            assert_eq!(row["label"], classes[index]["label"]["value"]);
            if c["task"] == "binary" {
                assert_eq!(row["event_probability"], row["probabilities"][1]);
            }
        }
        println!("{name}: largest difference from the reference {worst:.2e}");
        let batch = packet(&c["rows"], &info["columns"]);
        assert_eq!(out, answer(m.predict_columns(&batch, None).unwrap()));
        let arrays = array_answer(&m.predict_arrays(&batch, None).unwrap());
        if c["task"] == "regression" {
            // array_answer does not rebuild the per-row quantile levels; compare the answer fields.
            for (r, row) in rows.iter().enumerate() {
                for k in ["prediction", "mean", "median", "q9", "range80"] {
                    assert_eq!(row[k], arrays["predictions"][r][k], "{name} row {r} {k}");
                }
            }
        } else {
            assert_eq!(out, arrays);
        }
        let mut child = m.fork();
        drop(m);
        assert_eq!(out, answer(child.predict_json(&input, None).unwrap()));
        let inputs = h["manifest"]["student"]["continuous"]
            .as_array()
            .unwrap()
            .len()
            + h["manifest"]["student"]["coded"].as_array().unwrap().len();
        // No layer1, layer1 on v3, v3.1 arrays as v3, private or missing layer1 keys,
        // non-integer, out-of-range, unsorted or repeated factored inputs, folded depth 0,
        // knots instead of knot_list, a missing fold, and fold stored as integers or 8-bit.
        let changes: Vec<Box<dyn Fn(&mut J)>> = vec![
            Box::new(|h| drop(h["manifest"].as_object_mut().unwrap().remove("layer1"))),
            Box::new(|h| h["manifest"]["format"] = json!("tfp-model-v3")),
            Box::new(|h| {
                h["manifest"]["format"] = json!("tfp-model-v3");
                h["manifest"].as_object_mut().unwrap().remove("layer1");
            }),
            Box::new(|h| h["manifest"]["layer1"] = J::Null),
            Box::new(|h| h["manifest"]["layer1"]["choose"] = json!("bytes")),
            Box::new(|h| h["manifest"]["layer1"] = json!({})),
            Box::new(|h| h["manifest"]["layer1"]["factored"] = json!({"x":1})),
            Box::new(|h| h["manifest"]["layer1"]["factored"] = json!([0.5])),
            Box::new(move |h| h["manifest"]["layer1"]["factored"] = json!([inputs])),
            Box::new(|h| h["manifest"]["layer1"]["factored"] = json!([1, 0])),
            Box::new(|h| h["manifest"]["layer1"]["factored"] = json!([0, 0])),
            Box::new(|h| h["manifest"]["student"]["depth"] = json!(0)),
            Box::new(|h| {
                let a = h["arrays"].as_object_mut().unwrap();
                let v = a.remove("knot_list").unwrap();
                a.insert("knots".into(), v);
            }),
            Box::new(|h| drop(h["arrays"].as_object_mut().unwrap().remove("fold"))),
            Box::new(|h| {
                let a = h["arrays"].as_object_mut().unwrap();
                let last = a.keys().filter(|k| k.ends_with(".fold")).max().cloned();
                a.remove(&last.unwrap());
            }),
            Box::new(|h| h["arrays"]["fold"]["dtype"] = json!("i32")),
            Box::new(|h| {
                let rows = h["arrays"]["fold"]["shape"][0].as_u64().unwrap();
                h["arrays"]["fold"]["dtype"] = json!("i8");
                h["arrays"]["fold"]["scale"] =
                    json!({"dtype":"f32","shape":[rows],"offset":0,"nbytes":rows*4});
            }),
        ];
        assert!(load(&rebuild_text(&serde_json::to_vec(&h).unwrap(), &data)).is_ok());
        for (i, change) in changes.iter().enumerate() {
            let mut changed = h.clone();
            change(&mut changed);
            let b = rebuild_text(&serde_json::to_vec(&changed).unwrap(), &data);
            assert!(load(&b).is_err(), "{name}: accepted malformed variant {i}");
        }
    }
}

// The builder caps folded rows at 65536 today, but a folded file sums knot_list, spline, table and fold rows over
// the inputs; readers accept those row counts up to MAX_FOLDED_ROWS and keep 65536 for every other dimension.
fn folded_numeric(knots: &[f32], median: f64) -> Vec<u8> {
    let f32s = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let arrays: [(&str, &str, Vec<usize>, Vec<u8>); 8] = [
        (
            "counts",
            "i32",
            vec![1],
            (knots.len() as i32).to_le_bytes().to_vec(),
        ),
        ("knot_list", "f32", vec![knots.len()], f32s(knots)),
        ("spline", "f32", vec![0, 1], Vec::new()),
        // Row k of the fold is knot k + 1 (row 0 is implicit zeros): the first layer sees x itself.
        ("fold", "f32", vec![knots.len() - 1, 1], f32s(&knots[1..])),
        ("hidden0.weight", "f32", vec![1, 0], Vec::new()),
        ("hidden0.bias", "f32", vec![1], f32s(&[0.0])),
        ("head.weight", "f32", vec![2, 1], f32s(&[-1e-5, 1e-5])),
        ("head.bias", "f32", vec![2], f32s(&[0.0, 0.0])),
    ];
    let (mut data, mut entries) = (Vec::new(), serde_json::Map::new());
    for (name, dtype, shape, bytes) in arrays {
        data.resize(data.len().div_ceil(64) * 64, 0);
        entries.insert(
            name.into(),
            json!({"dtype":dtype,"shape":shape,"offset":data.len(),"nbytes":bytes.len()}),
        );
        data.extend(bytes);
    }
    let label = |v: &str| json!({"type":"string","value":v});
    let manifest = json!({"format":"tfp-model-v3.1","task":"binary","classes":["no","yes"],
        "target_transform":"none","point":"mean","quantiles_trained":false,
        "columns":[{"name":"x","kind":"numeric"}],
        "impute":{"numeric":[0],"median":[median],"indicators":[]},
        "student":{"n_classes":2,"depth":1,"continuous":[0],"coded":[],"target_mean":0.0,"target_scale":1.0},
        "networks":{"count":1},"layer1":{"factored":[]},
        "serving":{"schema":"tfp-serving/1","runtime_api":"tfp-runtime-0.6","input_columns":["x"],
            "task":"binary","output_kind":"event_probability","positive_class_index":1,
            "classes":[{"index":0,"canonical":"no","label":label("no")},
                       {"index":1,"canonical":"yes","label":label("yes")}],
            "preprocessing":{"schema":"tfp-preprocess/1","extra_columns":"ignore",
                "columns":[{"name":"x","accepted_types":["number"],"absent":"error",
                            "null":"as_missing","invalid":"as_missing"}]}}});
    let h = json!({"format":"tfpb-v1","manifest":manifest,"arrays":entries,
        "data_bytes":data.len(),"data_crc32":tfp_rt::format::crc32(&data)});
    rebuild_text(&serde_json::to_vec(&h).unwrap(), &data)
}
#[test]
fn folded_row_dimensions_above_65536_load_within_the_other_limits() {
    let knots: Vec<f32> = (0..70_000).map(|k| k as f32).collect();
    let wide = folded_numeric(&knots, 50_000.25);
    let (h, data) = parts(&wide);
    assert_eq!(h["arrays"]["knot_list"]["shape"], json!([70_000]));
    assert_eq!(h["arrays"]["fold"]["shape"], json!([69_999, 1]));
    // Two knots spanning the same range give the same first layer up to float rounding.
    let narrow = folded_numeric(&[0.0, 69_999.0], 50_000.25);
    let rows = br#"[{"x":0.5},{"x":31000.25},{"x":68000.75},{"x":69998.5},{"x":null}]"#;
    let mut m = load(&wide).unwrap_or_else(|e| panic!("{}", e.0));
    assert_eq!(m.info()["self_contained"], true);
    let a = answer(m.predict_json(rows, None).unwrap());
    let b = answer(load(&narrow).unwrap().predict_json(rows, None).unwrap());
    for r in 0..5 {
        for (x, y) in numbers(&a["predictions"][r]["probabilities"])
            .into_iter()
            .zip(numbers(&b["predictions"][r]["probabilities"]))
        {
            assert!((x - y).abs() <= 1e-6, "row {r}: {x} vs {y}");
        }
    }
    let p = |r: usize| a["predictions"][r]["event_probability"].as_f64().unwrap();
    assert!(p(0) < 0.51 && p(2) > 0.75 && p(3) > p(2));
    let mut legacy = h.clone();
    legacy["manifest"]
        .as_object_mut()
        .unwrap()
        .remove("serving");
    let legacy = rebuild_text(&serde_json::to_vec(&legacy).unwrap(), &data);
    assert_eq!(
        answer(load(&legacy).unwrap().predict_json(rows, None).unwrap())["predictions"][3]
            ["probabilities"],
        a["predictions"][3]["probabilities"]
    );
    // Every other dimension, and every dimension of an unfolded file, keeps the 65536 limit.
    let mut over: Vec<Vec<u8>> = Vec::new();
    for (header, data) in [(h.clone(), data.clone()), (parts(&legacy).0, data.clone())] {
        let mut wide_column = header.clone();
        wide_column["arrays"]["spline"]["shape"] = json!([0, 65_537]);
        let mut beyond = header;
        beyond["arrays"]["knot_list"]["shape"] = json!([16 * 1024 * 1024 + 1]);
        for changed in [wide_column, beyond] {
            over.push(rebuild_text(&serde_json::to_vec(&changed).unwrap(), &data));
        }
    }
    over.push(modified(|h| {
        h["arrays"]["spline"]["shape"][0] = json!(65_537)
    }));
    over.push(modified(|h| {
        h["manifest"].as_object_mut().unwrap().remove("serving");
        h["arrays"]["spline"]["shape"][0] = json!(65_537);
    }));
    for (i, b) in over.iter().enumerate() {
        assert!(
            refusal(b).contains("dimension exceeds limit"),
            "variant {i}: {}",
            refusal(b)
        );
    }
}

fn spellings() -> J {
    serde_json::from_str(include_str!(
        "../../../source/runtimes/quant/fixtures/input_spellings.json"
    ))
    .unwrap()
}
/// The fixture model with column 0 replaced, and its one spline's knots at (0, top) in place of (0, 1), so every
/// code or value from 0 to top gives its own prediction.
fn reading_model(column: J, top: f32) -> Session {
    let (mut h, mut data) = parts(&bytes(&fixture()));
    let categorical = column["kind"] == "categorical";
    h["manifest"]["columns"][0] = column;
    if categorical {
        h["manifest"]["serving"]["preprocessing"]["columns"][0]["unseen"] = json!("as_unseen");
    }
    data[4..8].copy_from_slice(&top.to_le_bytes());
    h["data_crc32"] = json!(tfp_rt::format::crc32(&data));
    load(&rebuild_text(&serde_json::to_vec(&h).unwrap(), &data)).unwrap()
}
fn json_rows(cells: &[J]) -> Vec<u8> {
    serde_json::to_vec(&cells.iter().map(|v| json!({ "reading": v })).collect::<Vec<_>>()).unwrap()
}
/// Each spelling against the cell that names its expected input exactly: the level text itself, null for missing,
/// a text no level has for unseen, the number itself for a numeric column. Every read path (JSON rows, columns packet,
/// typed arrays) answers the same, and the unseen counts name exactly the unseen spellings.
#[test]
fn input_spellings_code_as_the_runtime_rule() {
    let fx = spellings();
    let mut cases: Vec<(J, Vec<J>, Vec<J>, usize, f32)> = Vec::new();
    for case in fx["categorical"].as_array().unwrap() {
        let vocab = case["vocab"].as_array().unwrap();
        let unseen = vocab.len() + 1;
        let (mut cells, mut exact, mut n_unseen) = (Vec::new(), Vec::new(), 0);
        for c in case["cells"].as_array().unwrap() {
            let code = c[1].as_u64().unwrap() as usize;
            cells.push(c[0].clone());
            exact.push(match code {
                0 => J::Null,
                k if k == unseen => json!("\u{1}not a level"),
                k => vocab[k - 1].clone(),
            });
            n_unseen += (code == unseen) as usize;
        }
        let column = json!({"name":"reading","kind":"categorical","vocab":vocab});
        cases.push((column, cells, exact, n_unseen, unseen as f32));
    }
    let numeric = fx["numeric"].as_array().unwrap();
    cases.push((
        json!({"name":"reading","kind":"numeric"}),
        numeric.iter().map(|c| c[0].clone()).collect(),
        numeric.iter().map(|c| c[1].clone()).collect(),
        0,
        3.0,
    ));
    for (column, cells, exact, n_unseen, top) in cases {
        let what = column.to_string();
        let mut m = reading_model(column, top);
        let out = answer(m.predict_json(&json_rows(&cells), None).unwrap());
        let want = answer(m.predict_json(&json_rows(&exact), None).unwrap());
        assert_eq!(out["predictions"], want["predictions"], "{what}");
        let unseen = &out["diagnostics"]["unseen_category_counts"];
        if n_unseen == 0 {
            assert_eq!(unseen, &json!({}), "{what}");
        } else {
            assert_eq!(unseen, &json!({ "reading": n_unseen }), "{what}");
        }
        // The model tells the expected inputs apart, so equal predictions above mean equal coding.
        let p = want["predictions"].as_array().unwrap();
        for i in 0..exact.len() {
            for j in 0..i {
                let same = exact[i] == exact[j];
                assert_eq!(p[i] == p[j], same, "{what}: {} / {}", exact[i], exact[j]);
            }
        }
        let packet = columns(J::Array(cells.clone()), vec![1; cells.len()]);
        assert_eq!(out, answer(m.predict_columns(&packet, None).unwrap()), "{what}");
        assert_eq!(
            array_answer(&m.predict_arrays(&packet, None).unwrap())["predictions"],
            out["predictions"],
            "{what}"
        );
    }
}

// ------------------------------------------------------------------------------------------ serving/1 snapshot
// SDK 0.7.0 reads tfp-serving/2 beside tfp-serving/1. Every serving/1 answer (bytes, through rows, columns and
// arrays) and every refusal message stays exactly as SDK 0.6.1 gave it: the sha256 of each answer and the text of
// each refusal were recorded with 0.6.1 (main 42088b4) in fixtures/serving-v1-snapshot.json.
// TFP_RECORD_SERVING1_SNAPSHOT=1 rewrites that file instead of comparing (only ever against 0.6.1 code).
// Float arithmetic differs in the last bits between platforms (kernels, FMA), in 0.6.1 as now, so the bytes are
// compared on the recording platform (macOS arm64, also a CI job); every platform compares each answer's shape: its
// JSON (for arrays, the packet header) with every float replaced by a marker, so keys, order, types, labels, ranks,
// flags and messages must all be unchanged. Float values are checked against references by the tests above.
fn sha(b: &[u8]) -> String {
    format!("{:x}", Sha256::digest(b))
}
fn mask(v: &mut J) {
    match v {
        J::Number(n) if n.is_f64() => *v = json!("<f64>"),
        J::Array(a) => a.iter_mut().for_each(mask),
        J::Object(o) => o.values_mut().for_each(mask),
        _ => {}
    }
}
fn shape(b: &[u8]) -> String {
    let mut v: J = if b.starts_with(b"TPA1") {
        let len = u32::from_le_bytes(b[4..8].try_into().unwrap()) as usize;
        serde_json::from_slice(&b[8..8 + len]).unwrap()
    } else {
        serde_json::from_slice(b).unwrap()
    };
    mask(&mut v);
    sha(&serde_json::to_vec(&v).unwrap())
}
fn outcome(r: tfp_rt::Result<Vec<u8>>) -> J {
    match r {
        Ok(b) => json!({"sha256": sha(&b), "shape": shape(&b)}),
        Err(e) => json!({ "error": e.0 }),
    }
}
fn load_outcome(b: &[u8], api: &str) -> Option<String> {
    let receipt = serde_json::to_vec(
        &json!({"format":"tfp-bundle-v1","runtime_api":api,
        "model":{"format":"tfpb-v1","bytes":b.len(),"sha256":sha(b)}}),
    )
    .unwrap();
    Session::load(b, &receipt).err().map(|e| e.0)
}
fn transports(out: &mut serde_json::Map<String, J>, name: &str, b: &[u8], rows: &J) {
    let mut m = load(b).unwrap_or_else(|e| panic!("{name}: {}", e.0));
    let names = m.info()["columns"].clone();
    let input = serde_json::to_vec(rows).unwrap();
    let batch = packet(rows, &names);
    let regression = m.info()["task"] == "regression";
    let points: &[(&str, Option<tfp_rt::Point>)] = if regression {
        &[
            ("default", None),
            ("mean", Some(tfp_rt::Point::Mean)),
            ("median", Some(tfp_rt::Point::Median)),
        ]
    } else {
        &[("default", None)]
    };
    for (label, point) in points {
        out.insert(format!("{name}/{label}/rows"), outcome(m.predict_json(&input, *point)));
        out.insert(format!("{name}/{label}/columns"), outcome(m.predict_columns(&batch, *point)));
        out.insert(format!("{name}/{label}/arrays"), outcome(m.predict_arrays(&batch, *point)));
    }
    for (r, row) in rows.as_array().unwrap().iter().enumerate() {
        out.insert(
            format!("{name}/row{r}"),
            outcome(m.predict_json(&serde_json::to_vec(&json!([row])).unwrap(), None)),
        );
    }
}
fn serving1_snapshot() -> J {
    let mut out = serde_json::Map::new();
    let f = fixture();
    transports(&mut out, "serving-v1", &bytes(&f), &f["rows"]);
    let neg = &f["negative_cases"];
    let mut m = load(&bytes(&f)).unwrap();
    for (key, request) in [
        ("absent_row", json!([neg["absent_row"]])),
        ("non_scalar_row", json!([neg["non_scalar_row"]])),
        ("not_object", json!([1])),
    ] {
        out.insert(
            format!("serving-v1/request/{key}"),
            outcome(m.predict_json(&serde_json::to_vec(&request).unwrap(), None)),
        );
    }
    out.insert("serving-v1/request/not_array".into(), outcome(m.predict_json(b"{}", None)));
    let masked = columns(json!([0.1, null, 1]), vec![1, 0, 1]);
    out.insert("serving-v1/request/masked_columns".into(), outcome(m.predict_columns(&masked, None)));
    out.insert("serving-v1/request/masked_arrays".into(), outcome(m.predict_arrays(&masked, None)));
    for (key, policy, value, request) in [
        ("null_error", "null", json!("error"), json!([{"reading": null}])),
        ("invalid_error", "invalid", json!("error"), json!([{"reading": "bad"}])),
        ("number_only", "accepted_types", json!(["number"]), json!([{"reading": false}, {"reading": "0.5"}])),
    ] {
        let b = modified(|h| h["manifest"]["serving"]["preprocessing"]["columns"][0][policy] = value.clone());
        let mut m = load(&b).unwrap();
        out.insert(
            format!("serving-v1/policy/{key}"),
            outcome(m.predict_json(&serde_json::to_vec(&request).unwrap(), None)),
        );
    }
    for (kind, values) in [
        ("integer", json!([-9007199254740991i64, 9007199254740991i64])),
        ("number", json!([-0.125, 1.25])),
        ("string", json!(["False", "True"])),
        ("decimal", json!(["0.00000000000000000001", "100000000000000000000.0"])),
        ("date", json!(["2026-10-06", "2026-10-07"])),
        ("time", json!(["01:02:03", "04:05:06"])),
        ("timestamp", json!(["2026-10-06T01:02:03Z", "2026-10-07T04:05:06Z"])),
    ] {
        let b = modified(|h| {
            for i in 0..2 {
                h["manifest"]["serving"]["classes"][i]["label"] = json!({"type":kind, "value":values[i]});
            }
        });
        transports(&mut out, &format!("serving-v1/label-{kind}"), &b, &f["rows"]);
    }
    for c in fold_fixture()["cases"].as_array().unwrap() {
        transports(&mut out, c["name"].as_str().unwrap(), &hex(&c["tfpb_hex"]), &c["rows"]);
    }
    let multi: J = serde_json::from_str(include_str!("fixtures/serving-multi-v1.json")).unwrap();
    for c in multi["cases"].as_array().unwrap() {
        transports(&mut out, c["name"].as_str().unwrap(), &hex(&c["tfpb_hex"]), &c["rows"]);
    }
    // Refusals at load: the receipt, and each header change (the mutation list above, the datetime-related
    // serving/2 lookalikes, and the new serving/2 manifest blocks on a serving/1 file).
    let b = bytes(&f);
    for api in ["tfp-runtime-0.5", "tfp-runtime-0.7", "tfp-runtime-0.8"] {
        out.insert(format!("load/receipt/{api}"), json!(load_outcome(&b, api)));
    }
    let changes: Vec<(&str, Box<dyn Fn(&mut J)>)> = vec![
        ("runtime_api_05", Box::new(|h| h["manifest"]["serving"]["runtime_api"] = json!("tfp-runtime-0.5"))),
        ("runtime_api_07", Box::new(|h| h["manifest"]["serving"]["runtime_api"] = json!("tfp-runtime-0.7"))),
        ("schema_2", Box::new(|h| h["manifest"]["serving"]["schema"] = json!("tfp-serving/2"))),
        ("schema_2_runtime_07", Box::new(|h| {
            h["manifest"]["serving"]["schema"] = json!("tfp-serving/2");
            h["manifest"]["serving"]["runtime_api"] = json!("tfp-runtime-0.7");
        })),
        ("positive_2", Box::new(|h| h["manifest"]["serving"]["positive_class_index"] = json!(2))),
        ("canonical", Box::new(|h| h["manifest"]["serving"]["classes"][0]["canonical"] = json!("mismatch"))),
        ("index", Box::new(|h| h["manifest"]["serving"]["classes"][0]["index"] = json!(1))),
        ("unsafe_integer", Box::new(|h| {
            h["manifest"]["serving"]["classes"][0]["label"] = json!({"type":"integer","value":9007199254740992u64})
        })),
        ("n_classes_object", Box::new(|h| h["manifest"]["student"]["n_classes"] = json!({"private":"opaque"}))),
        ("point_object", Box::new(|h| h["manifest"]["point"] = json!({"private":"opaque"}))),
        ("vocab_duplicate", Box::new(|h| {
            h["manifest"]["columns"][0] = json!({"name":"reading","kind":"categorical","vocab":["same","same"]});
        })),
        ("input_columns", Box::new(|h| h["manifest"]["serving"]["input_columns"] = json!(["different"]))),
        ("datetime_parser", Box::new(|h| {
            h["manifest"]["serving"]["preprocessing"]["columns"][0]["datetime_parser"] = json!("tfp-datetime/1")
        })),
        ("numeric_offset", Box::new(|h| {
            h["manifest"]["serving"]["preprocessing"]["columns"][0]["numeric_offset"] = json!("error")
        })),
        ("datetime_column", Box::new(|h| {
            h["manifest"]["columns"][0] = json!({"name":"reading","kind":"datetime","formats":[],
                "parts":["epoch_days","year","month","day","dayofweek"]});
        })),
        ("datetime_column_bare", Box::new(|h| {
            h["manifest"]["columns"][0] = json!({"name":"reading","kind":"datetime"});
        })),
        ("task_ordinal", Box::new(|h| {
            h["manifest"]["task"] = json!("ordinal");
            h["manifest"]["serving"]["task"] = json!("ordinal");
        })),
        ("block_ordinal", Box::new(|h| h["manifest"]["ordinal"] = json!({"values":[1.0, 2.0]}))),
        ("block_count", Box::new(|h| h["manifest"]["count"] = json!({"target":"raw","mean_from":"mean"}))),
        ("block_labels", Box::new(|h| h["manifest"]["labels"] = json!(["a", "b"]))),
        ("block_temperatures", Box::new(|h| h["manifest"]["temperatures"] = json!([1.0, 1.0]))),
        ("block_ranking", Box::new(|h| h["manifest"]["ranking"] = json!({"group":"g","candidate_id":null}))),
        ("serving_values", Box::new(|h| h["manifest"]["serving"]["values"] = json!([1.0, 2.0]))),
        ("serving_target_columns", Box::new(|h| h["manifest"]["serving"]["target_columns"] = json!(["a"]))),
        ("serving_group_column", Box::new(|h| h["manifest"]["serving"]["group_column"] = json!("g"))),
        ("format_v31", Box::new(|h| h["manifest"]["format"] = json!("tfp-model-v3.1"))),
        ("unused_array", Box::new(|h| h["arrays"]["unused"] = h["arrays"]["head.bias"].clone())),
        ("offset_0", Box::new(|h| h["arrays"]["head.bias"]["offset"] = json!(0))),
    ];
    for (key, change) in changes {
        out.insert(format!("load/header/{key}"), json!(load_outcome(&modified(|h| change(h)), "tfp-runtime-0.6")));
    }
    J::Object(out)
}
#[test]
fn serving1_answers_and_refusals_are_unchanged_from_sdk_061() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/serving-v1-snapshot.json");
    let got = serving1_snapshot();
    if std::env::var_os("TFP_RECORD_SERVING1_SNAPSHOT").is_some() {
        let doc = json!({"schema":"tfp-sdk-serving1-snapshot/1","recorded_with":"SDK 0.6.1 (reference runtime baseline)",
            "meaning":"each answer's sha256 (bytes, recording platform macOS arm64) and shape (sha256 of its JSON with floats masked), or {error: message}, or a load refusal message (null when the file loads)",
            "outcomes":got});
        std::fs::write(&path, serde_json::to_string_pretty(&doc).unwrap() + "\n").unwrap();
        return;
    }
    let want: J = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let want = want["outcomes"].as_object().unwrap();
    let got = got.as_object().unwrap();
    assert_eq!(want.len(), got.len());
    let exact = cfg!(all(target_os = "macos", target_arch = "aarch64"));
    for (k, v) in want {
        let g = got.get(k).unwrap_or_else(|| panic!("{k} missing"));
        if v.get("shape").is_some() && !exact {
            assert_eq!(g["shape"], v["shape"], "{k} changed shape from SDK 0.6.1");
        } else {
            assert_eq!(g, v, "{k} changed from SDK 0.6.1");
        }
    }
}
