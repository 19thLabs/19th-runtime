//! End-to-end verifier for a signed `tfp-runtime-0.16` all-in-one `.tfpb` bundle with an embedded text encoder.
use serde_json::Value as J;
use std::{env, fs, time::Instant};
use tfp_sdk::Session;

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 4 {
        eprintln!("Usage: verify_all_in_one_sdk <all_in_one.tfpb> <receipt.json> <ref.json>");
        std::process::exit(1);
    }
    let bundle = fs::read(&args[1]).expect("read bundle");
    let receipt = fs::read(&args[2]).expect("read receipt");
    let refs: Vec<J> = serde_json::from_str(&fs::read_to_string(&args[3]).unwrap()).unwrap();

    let t0 = Instant::now();
    let mut session = Session::load(&bundle, &receipt).expect("signed tfp-runtime-0.16 Session::load");
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let info = session.info();
    println!(
        "[tfp-sdk] Loaded {} ({:.2} MiB, load {:.1} ms) | runtime_api={} | self_contained={}",
        args[1],
        bundle.len() as f64 / 1_048_576.0,
        load_ms,
        info["runtime_api"],
        info["self_contained"]
    );

    let raw_rows: Vec<J> = refs
        .iter()
        .map(|c| serde_json::json!({"review": c["text"]}))
        .chain(std::iter::once(serde_json::json!({"review": null})))
        .collect();
    let pre_rows: Vec<J> = refs
        .iter()
        .map(|c| serde_json::json!({"review__emb": c.get("dense").or_else(|| c.get("dense_ref")).unwrap()}))
        .chain(std::iter::once(serde_json::json!({"review__emb": null})))
        .collect();

    let t_raw = Instant::now();
    let raw_ans: J = serde_json::from_slice(&session.predict_json(&serde_json::to_vec(&raw_rows).unwrap(), None).unwrap()).unwrap();
    let raw_ms = t_raw.elapsed().as_secs_f64() * 1000.0;
    let pre_ans: J = serde_json::from_slice(&session.predict_json(&serde_json::to_vec(&pre_rows).unwrap(), None).unwrap()).unwrap();

    let mut max_diff = 0.0f64;
    for r in 0..raw_rows.len() {
        let a = raw_ans["predictions"][r]["probabilities"].as_array().unwrap();
        let b = pre_ans["predictions"][r]["probabilities"].as_array().unwrap();
        for c in 0..a.len() {
            let d = (a[c].as_f64().unwrap() - b[c].as_f64().unwrap()).abs();
            if d > max_diff {
                max_diff = d;
            }
        }
        println!("  [row {r}] raw_prob={:.6} vs precomputed_prob={:.6}", a[1].as_f64().unwrap(), b[1].as_f64().unwrap());
    }
    println!("[tfp-sdk] E2E Python->TFPB->Rust parity: max_prob_diff={max_diff:.2e} | {} rows in {:.2} ms", raw_rows.len(), raw_ms);
    assert!(max_diff <= 1e-6, "Python->Rust all-in-one parity mismatch: {max_diff}");
}
