//! End-to-end verifier & benchmark for official `tfp-text-enc-v1` `.tfpb` bundles inside `tfp-rt`.
use serde_json::Value as Json;
use std::env;
use std::fs;
use std::time::Instant;
use tfp_rt::text_enc::{gated_maxsim, EncExecMode, TextEncoder};

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    dot / (na * nb).max(1e-9)
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: verify_text_enc <model.tfpb> [ref.json]");
        std::process::exit(1);
    }
    let mb = fs::metadata(&args[1]).unwrap().len() as f64 / (1024.0 * 1024.0);
    let refs: Vec<Json> = if args.len() >= 3 {
        serde_json::from_str(&fs::read_to_string(&args[2]).unwrap()).unwrap()
    } else {
        Vec::new()
    };

    for (mode, label) in [
        (EncExecMode::Int8Resident, "Int8Resident (W8A32 exact)"),
        (EncExecMode::Int8Fast, "Int8Fast (Hybrid SDOT + W8A32 mlp.Wo)"),
        (EncExecMode::Int8Sdot, "Int8Sdot (Full W8A8 SDOT)"),
    ] {
        let t0 = Instant::now();
        let enc = TextEncoder::load(&args[1], mode).expect("load tfp-text-enc-v1");
        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!(
            "[tfp-rt] {} ({:.2} MB, load {:.1} ms) | {} | L={} d={} svd={}",
            args[1], mb, load_ms, label, enc.cfg.num_hidden_layers, enc.cfg.hidden_size, enc.cfg.has_svd_vocab
        );
        let mut outs = Vec::new();
        for (i, c) in refs.iter().enumerate() {
            let txt = c["text"].as_str().unwrap();
            let d_ref: Vec<f32> = c.get("dense_ref").or_else(|| c.get("dense")).unwrap().as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
            let out = enc.encode_dual_text(txt, 512).unwrap();
            let dc = cosine(&out.dense, &d_ref);
            if enc.cfg.colbert_dim > 0 {
                let cb_ref: Vec<f32> = c["colbert0_ref"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
                let g_ref = c["gate0_ref"].as_f64().unwrap() as f32;
                let cc = cosine(&out.colbert[0..cb_ref.len()], &cb_ref);
                let ge = (out.gates[0] - g_ref).abs();
                println!("  [case {}] Dense cos={:.6} | ColBERT[0] cos={:.6} | Gate[0] err={:.6}", i, dc, cc, ge);
            } else {
                println!("  [case {}] Dense cos={:.6} (dense-only task encoder)", i, dc);
            }
            outs.push(out);
        }
        if outs.len() >= 3 && enc.cfg.colbert_dim > 0 {
            println!(
                "  [OpCheck] Dense cos(loss,neg)={:.4} vs cos(loss,pos)={:.4} | GatedMaxSim={:.4} vs {:.4}",
                cosine(&outs[0].dense, &outs[1].dense),
                cosine(&outs[0].dense, &outs[2].dense),
                gated_maxsim(&outs[0], &outs[1]),
                gated_maxsim(&outs[0], &outs[2]),
            );
        }
        for &seq_len in &[32usize, 64] {
            let ids: Vec<u32> = (0..seq_len).map(|i| (100 + (i * 37) % 10000) as u32).collect();
            for _ in 0..3 {
                let _ = enc.encode_ids_dense(&ids, mode);
            }
            let n_it = 40;
            let tb = Instant::now();
            for _ in 0..n_it {
                let _ = enc.encode_ids_dense(&ids, mode);
            }
            let ms = tb.elapsed().as_secs_f64() * 1000.0 / (n_it as f64);
            println!("  [Bench dense] L={:2} -> {:6.2} ms/doc ({:5.0} docs/sec, 1 thread)", seq_len, ms, 1000.0 / ms);
        }
    }
}
