//! issue: valid models are admitted independently of the developer's memory budget.
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use tfp_sdk::Session;

fn fixture() -> Value {
    serde_json::from_str(include_str!("fixtures/serving-v1.json")).unwrap()
}
fn container(mut header: Value, data: Vec<u8>) -> Vec<u8> {
    header["data_bytes"] = json!(data.len());
    header["data_crc32"] = json!(tfp_rt::format::crc32(&data));
    let text = serde_json::to_vec(&header).unwrap();
    let offset = (16 + text.len()).div_ceil(64) * 64;
    let mut raw = b"TFPB".to_vec();
    raw.extend(1u32.to_le_bytes());
    raw.extend(u32::try_from(text.len()).unwrap().to_le_bytes());
    raw.extend(u32::try_from(offset).unwrap().to_le_bytes());
    raw.extend(text);
    raw.resize(offset, 0);
    raw.extend(data);
    raw
}
fn large_model(quantized: bool) -> Vec<u8> {
    // One genuine dense hidden layer exceeds the former per-array limit as well
    // as the expanded limit. The f32 variant also exceeds the old file limit.
    let width = 4097usize;
    let mut header = fixture()["header"].clone();
    header["manifest"]["student"]["depth"] = json!(1);
    let mut arrays = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, dtype, shape) in [
        ("knots", "f32", vec![1, 2]),
        ("counts", "i32", vec![1]),
        ("spline", "f32", vec![1, 2, width]),
        (
            "hidden0.weight",
            if quantized { "i8" } else { "f32" },
            vec![width, width],
        ),
        ("hidden0.bias", "f32", vec![width]),
        ("head.weight", "f32", vec![2, width]),
        ("head.bias", "f32", vec![2]),
    ] {
        let n = shape.iter().product::<usize>();
        let size = n * if dtype == "i8" { 1 } else { 4 };
        let offset = data.len();
        let mut entry = json!({"dtype":dtype,"shape":shape,"offset":offset,"nbytes":size});
        data.resize(offset + size, 0);
        if name == "knots" {
            data[offset + 4..offset + 8].copy_from_slice(&1f32.to_le_bytes());
        } else if name == "counts" {
            data[offset..offset + 4].copy_from_slice(&2i32.to_le_bytes());
        }
        if dtype == "i8" {
            entry["scale"] =
                json!({"dtype":"f32","shape":[width],"offset":data.len(),"nbytes":width*4});
            data.resize(data.len() + width * 4, 0);
        }
        arrays.insert(name.into(), entry);
    }
    header["arrays"] = json!(arrays);
    header["quantization"]["arrays"] = if quantized {
        json!(["hidden0.weight"])
    } else {
        json!([])
    };
    header["quantization"]["kept"] = json!(arrays
        .keys()
        .filter(|&n| !quantized || n != "hidden0.weight")
        .collect::<Vec<_>>());
    container(header, data)
}
fn receipt(raw: &[u8]) -> Vec<u8> {
    serde_json::to_vec(&json!({"format":"tfp-bundle-v1","runtime_api":"tfp-runtime-0.6",
        "model":{"format":"tfpb-v1","bytes":raw.len(),"sha256":format!("{:x}", Sha256::digest(raw))}})).unwrap()
}
#[test]
fn large_fitted_models_load_and_predict_without_a_universal_budget() {
    for quantized in [true, false] {
        let raw = large_model(quantized);
        assert_eq!(raw.len() > 64 * 1024 * 1024, !quantized);
        let mut model = Session::load(&raw, &receipt(&raw)).unwrap();
        // an int8 matrix stays int8 in memory (one byte per weight plus panel padding), not dequantised to float32
        let info = model.info();
        assert_eq!(info["mode"], if quantized { "int8-resident" } else { "f32" });
        let weights = info["weight_bytes"].as_u64().unwrap() as usize;
        if quantized {
            // hidden0: int8 panels of 4112 (4097 padded to 16) x 4097 and 4112 f32 scales; head: one f32 panel
            assert_eq!(weights, 4112 * 4097 + 4112 * 4 + 16 * 4097 * 4);
        } else {
            assert!(weights >= 4097 * 4097 * 4);
        }
        let answer: Value =
            serde_json::from_slice(&model.predict_json(br#"[{"reading":0.25}]"#, None).unwrap())
                .unwrap();
        assert_eq!(answer["predictions"][0]["probabilities"], json!([0.5, 0.5]));
        assert_eq!(answer["predictions"][0]["event_probability"], 0.5);
        assert_eq!(answer["predictions"][0]["label"], false);
    }
}
#[test]
fn structural_failures_still_precede_numeric_array_allocation() {
    for shape in [json!([65536, 65536, 65536, 65536]), json!([4097, 4097])] {
        let mut header = fixture()["header"].clone();
        header["arrays"]["head.weight"]["shape"] = shape;
        header["arrays"]["head.weight"]["nbytes"] = json!(67_141_636usize);
        // The claimed large array has no backing bytes. Overflow/range/size
        // checks must reject it rather than trusting the shape and allocating.
        let raw = container(header, vec![0; 64]);
        assert!(Session::load(&raw, &receipt(&raw)).is_err());
    }
}

/// The receipt's SHA-256 covers every byte, so a create does not recompute the data CRC32 (it must still be
/// present); the runtime's own reader, without a receipt, still checks it.
#[test]
fn the_receipt_hash_replaces_the_data_crc() {
    let raw = large_model(true);
    let text_len = u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize;
    let offset = u32::from_le_bytes(raw[12..16].try_into().unwrap()) as usize;
    let mut header: Value = serde_json::from_slice(&raw[16..16 + text_len]).unwrap();
    let data = raw[offset..].to_vec();
    header["data_crc32"] = json!(header["data_crc32"].as_u64().unwrap() ^ 1);
    let wrong = container_keeping_crc(header.clone(), data.clone());
    assert!(Session::load(&wrong, &receipt(&wrong)).is_ok());
    assert!(tfp_rt::Model::from_bytes(&wrong, tfp_rt::Mode::Int8Resident).is_err());
    header.as_object_mut().unwrap().remove("data_crc32");
    let absent = container_keeping_crc(header, data);
    assert!(Session::load(&absent, &receipt(&absent)).is_err());
}
fn container_keeping_crc(header: Value, data: Vec<u8>) -> Vec<u8> {
    let text = serde_json::to_vec(&header).unwrap();
    let offset = (16 + text.len()).div_ceil(64) * 64;
    let mut raw = b"TFPB".to_vec();
    raw.extend(1u32.to_le_bytes());
    raw.extend(u32::try_from(text.len()).unwrap().to_le_bytes());
    raw.extend(u32::try_from(offset).unwrap().to_le_bytes());
    raw.extend(text);
    raw.resize(offset, 0);
    raw.extend(data);
    raw
}
