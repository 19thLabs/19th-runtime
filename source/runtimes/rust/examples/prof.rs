//! prof: one model, one mode, one thread: ms per 1000 rows (median) and the raw network outputs for answer checks.
//!
//!   cargo run --release --example prof -- MODEL.tfpb ROWS.csv MODE [SECONDS] [--dump OUT.bin] [--block N]
//!
//! Runs logits_block over 1000 rows (ROWS.csv repeated) on this thread until SECONDS (default 3) have passed, and
//! prints the median ms. --dump writes the 1000 x n_out float32 outputs (little-endian) for a bit-for-bit compare.
use std::time::Instant;
use tfp_rt::{csv, Mode, Model, Records};

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let (model, rows, mode) = (&a[0], &a[1], Mode::parse(&a[2]).expect("mode"));
    let secs: f64 = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(3.0);
    let dump = a.iter().position(|s| s == "--dump").map(|i| a[i + 1].clone());
    let r = csv::records(&std::fs::read_to_string(rows).expect("rows"));
    let r1k = Records { header: r.header.clone(), rows: (0..1000).map(|i| r.rows[i % r.rows.len()].clone()).collect() };
    let m = Model::load(model, mode).expect("load");
    let plan = m.plan(&r1k.header);
    let mut s = m.scratch();
    let no = m.n_out();
    let mut z = vec![0f32; 1000 * no];
    m.logits_block(&plan, &r1k, 0, 1000, &mut s, &mut z);
    let mut v = vec![];
    let t0 = Instant::now();
    while t0.elapsed().as_secs_f64() < secs || v.len() < 5 {
        let t = Instant::now();
        m.logits_block(&plan, &r1k, 0, 1000, &mut s, &mut z);
        std::hint::black_box(&z);
        v.push(t.elapsed().as_secs_f64() * 1e3);
    }
    v.sort_by(|a, b| a.total_cmp(b));
    println!("{}\t{}\t{:.2}\t{:.2}\t{}", model, mode.name(), v[v.len() / 2], v[0], m.net.kernel.name());
    if let Some(p) = dump {
        let bytes: Vec<u8> = z.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(p, bytes).unwrap();
    }
}
