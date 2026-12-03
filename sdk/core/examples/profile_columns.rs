//! Maintainer stage measurement on private generated inputs, not customer data.
use std::{hint::black_box, time::Instant};
use tfp_sdk::{Session, MAX_CELLS, MAX_REQUEST_BYTES, MAX_ROWS};
#[path = "../src/columns.rs"]
mod columns;
fn measure(mut f: impl FnMut(), count: usize) -> (f64, f64) {
    for _ in 0..8 {
        f();
    }
    let mut times = Vec::new();
    for _ in 0..count {
        let s = Instant::now();
        f();
        times.push(s.elapsed().as_secs_f64() * 1e6);
    }
    times.sort_by(f64::total_cmp);
    (times[count / 2], times[(count - 1) * 95 / 100])
}
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let bytes = std::fs::read(&args[1]).unwrap();
    let packet = std::fs::read(&args[2]).unwrap();
    use sha2::{Digest, Sha256};
    let h: serde_json::Value = serde_json::from_slice(
        &bytes[16..16 + u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize],
    )
    .unwrap();
    let receipt=serde_json::to_vec(&serde_json::json!({"format":"tfp-bundle-v1","runtime_api":"tfp-runtime-0.4","model":{"format":h["format"],"bytes":bytes.len(),"sha256":format!("{:x}",Sha256::digest(&bytes))}})).unwrap();
    let mut session = Session::load(&bytes, &receipt).unwrap();
    let info = session.info();
    let header: Vec<String> = serde_json::from_value(info["columns"].clone()).unwrap();
    let vector_names: Vec<&str> = info["vector_fields"].as_array().into_iter().flatten()
        .filter(|field| field["kind"] == "vector")
        .filter_map(|field| field["name"].as_str()).collect();
    let unique = header
        .iter()
        .collect::<std::collections::HashSet<_>>()
        .len()
        == header.len();
    let parse = measure(
        || {
            black_box(columns::Columns::parse_with_vectors(&packet, &header, unique, &vector_names).unwrap());
        },
        100,
    );
    let full = measure(
        || {
            black_box(session.predict_columns(&packet, None).unwrap());
        },
        100,
    );
    println!(
        "{}",
        serde_json::json!({"parse_p50_us":parse.0,"parse_p95_us":parse.1,"full_p50_us":full.0,"full_p95_us":full.1,"parse_fraction":parse.0/full.0})
    );
}
