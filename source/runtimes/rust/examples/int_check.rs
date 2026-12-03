//! Integer-only files: scores for the cross-runtime hash check, and timings against the float file.
//!   cargo run --release --example int_check -- enc   MODEL.int.tfpb X_ENC.f32 OUT.i32     (encoded rows, NumPy's)
//!   cargo run --release --example int_check -- rows  MODEL.int.tfpb ROWS.csv OUT.i32 [1|all] (raw rows, Rust's prep)
//!   cargo run --release --example int_check -- bench MODEL.int.tfpb MODEL.f32.tfpb ROWS.csv OUT.json
//! enc / rows write the scores as int32 little-endian (row-major) and print their FNV-1a 64.
//! bench: load (median of 20), one row (median of 3,000 calls with a reused one-row scratch: scores + host
//! probabilities; float: outputs + softmax), 1,000 rows on one thread and on all threads (median of 21: full
//! answers), the one-row working memory, and the same for the float file (Mode::F32, the shipped default).
use std::time::Instant;
use tfp_rt::intonly::{fnv1a64, IntModel};
use tfp_rt::{csv, Mode, Model, Records, Threads};

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

fn write_i32(path: &str, v: &[i32]) {
    let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    std::fs::write(path, b).expect("write scores");
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    match a[0].as_str() {
        "enc" => {
            let m = IntModel::load(&a[1]).expect("load");
            let raw = std::fs::read(&a[2]).expect("x_enc");
            let x: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let n = x.len() / m.width();
            let s = m.scores_enc(&x, n);
            write_i32(&a[3], &s);
            println!("{} rows {:016x}", n, fnv1a64(&s));
        }
        "rows" => {
            let m = IntModel::load(&a[1]).expect("load");
            let rows = csv::records(&std::fs::read_to_string(&a[2]).expect("rows"));
            let th = if a.get(4).map(|s| s.as_str()) == Some("1") { Threads::One } else { Threads::All };
            let s = m.scores(&rows, th);
            write_i32(&a[3], &s);
            println!("{} rows {:016x}", rows.rows.len(), fnv1a64(&s));
        }
        "bench" => {
            let rows = csv::records(&std::fs::read_to_string(&a[3]).expect("rows"));
            let r1k = Records { header: rows.header.clone(), rows: (0..1000).map(|i| rows.rows[i % rows.rows.len()].clone()).collect() };
            let n = rows.rows.len();
            // integer file
            let load_i = median((0..20).map(|_| { let t = Instant::now(); let m = IntModel::load(&a[1]).unwrap(); std::hint::black_box(&m); t.elapsed().as_secs_f64() * 1e3 }).collect());
            let mi = IntModel::load(&a[1]).unwrap();
            let plan = mi.plan(&rows.header);
            let mut s1 = mi.scratch_one();
            let no = mi.n_out();
            let mut sc = vec![0i32; no];
            let mut p = vec![0f32; no];
            let class = mi.task().is_class();
            for k in 0..200 { mi.scores_block(&plan, &rows, k % n, 1, &mut s1, &mut sc); }
            let one_i = median((0..3000).map(|k| {
                let t = Instant::now();
                mi.scores_block(&plan, &rows, k % n, 1, &mut s1, &mut sc);
                let z = mi.logits_equiv(&sc);
                if class { tfp_rt::softmax_into(&z, None, &mut p); }
                std::hint::black_box(&p);
                t.elapsed().as_secs_f64() * 1e6
            }).collect());
            let bi = |th: Threads| { let _ = mi.predict(&r1k, Threads::One).unwrap(); median((0..21).map(|_| { let t = Instant::now(); let o = mi.predict(&r1k, match th { Threads::One => Threads::One, Threads::All => Threads::All }).unwrap(); std::hint::black_box(&o); t.elapsed().as_secs_f64() * 1e3 }).collect()) };
            let (k1_i, ka_i) = (bi(Threads::One), bi(Threads::All));
            let ram_i = s1.int.bytes() + mi.width() * 4;
            // float file
            let load_f = median((0..20).map(|_| { let t = Instant::now(); let m = Model::load(&a[2], Mode::F32).unwrap(); std::hint::black_box(&m); t.elapsed().as_secs_f64() * 1e3 }).collect());
            let mf = Model::load(&a[2], Mode::F32).unwrap();
            let planf = mf.plan(&rows.header);
            let mut sf = mf.scratch();
            let mut z = vec![0f32; mf.n_out()];
            for k in 0..200 { mf.logits_block(&planf, &rows, k % n, 1, &mut sf, &mut z); }
            let one_f = median((0..3000).map(|k| {
                let t = Instant::now();
                mf.logits_block(&planf, &rows, k % n, 1, &mut sf, &mut z);
                if class { tfp_rt::softmax_into(&z, mf.temperature, &mut p); }
                std::hint::black_box(&p);
                t.elapsed().as_secs_f64() * 1e6
            }).collect());
            let bf = |th: Threads| { let _ = mf.predict(&r1k, Threads::One).unwrap(); median((0..21).map(|_| { let t = Instant::now(); let o = mf.predict(&r1k, match th { Threads::One => Threads::One, Threads::All => Threads::All }).unwrap(); std::hint::black_box(&o); t.elapsed().as_secs_f64() * 1e3 }).collect()) };
            let (k1_f, ka_f) = (bf(Threads::One), bf(Threads::All));
            // float one-row working set: two activation rows of the widest layer (f32) per network pass, the int8
            // row buffer and the encoded row
            let ram_f = 2 * mf.net.ld * 4 + mf.net.ld + 4 + mf.prep.width * 4 + if mf.networks() > 1 { 4 * mf.n_out() } else { 0 };
            let j = serde_json::json!({
                "int": {"file_bytes": mi.file_bytes, "weights_bytes": mi.memory_bytes(), "stored_bytes": mi.weight_bytes(), "load_ms": load_i, "one_row_us": one_i,
                        "rows_1k_ms_1thread": k1_i, "rows_1k_ms_all": ka_i, "one_row_working_bytes": ram_i},
                "f32": {"file_bytes": mf.file_bytes, "weights_bytes": mf.weight_bytes(), "load_ms": load_f, "one_row_us": one_f,
                        "rows_1k_ms_1thread": k1_f, "rows_1k_ms_all": ka_f, "one_row_working_bytes": ram_f},
                "threads": rayon::current_num_threads(), "networks": mi.networks(),
            });
            std::fs::write(&a[4], serde_json::to_string_pretty(&j).unwrap()).unwrap();
            println!("{j}");
        }
        _ => panic!("enc | rows | bench"),
    }
}
