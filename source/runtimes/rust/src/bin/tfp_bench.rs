//! tfp-bench: timings for one model in each mode, from raw text rows in memory to answers.
//!
//!   tfp-bench MODEL.tfpb ROWS.csv [--int8 MODEL.int8.tfpb] [--modes f32,int8-unpacked,int8] [--big 100000]
//!             [--json OUT.json] [--label NAME] [--exact-gelu]
//!
//! Per mode: load (read + parse + pack the file; median of 20), one row (median of 3,000 single-row calls with a
//! reused scratch, as a server would), 1,000 rows and --big rows (100,000) on one thread and on all threads (rayon).
//! ROWS.csv is repeated to reach the batch sizes. With --int8, the int8 modes load that file and f32 loads MODEL;
//! without it every mode loads MODEL (an int8 file in f32 mode runs its dequantised weights).

use std::time::Instant;
use tfp_rt::{csv, Mode, Model, Records, Threads};

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

fn repeat(r: &Records, n: usize) -> Records {
    Records { header: r.header.clone(), rows: (0..n).map(|i| r.rows[i % r.rows.len()].clone()).collect() }
}

fn time_batch(m: &Model, rows: &Records, th: Threads, reps: usize) -> f64 {
    let _ = m.predict(rows, th).unwrap(); // warm
    median((0..reps).map(|_| {
        let t = Instant::now();
        let o = m.predict(rows, th).unwrap();
        std::hint::black_box(&o);
        t.elapsed().as_secs_f64() * 1e3
    }).collect())
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let mut pos = vec![];
    let (mut modes, mut big, mut json, mut label) = ("f32,int8-unpacked,int8".to_string(), 100_000usize, None, None);
    let (mut int8_file, mut exact) = (None::<String>, false);
    let mut i = 0;
    while i < a.len() {
        match a[i].as_str() {
            "--modes" => {
                modes = a[i + 1].clone();
                i += 1
            }
            "--big" => {
                big = a[i + 1].parse().expect("--big N");
                i += 1
            }
            "--json" => {
                json = Some(a[i + 1].clone());
                i += 1
            }
            "--int8" => {
                int8_file = Some(a[i + 1].clone());
                i += 1
            }
            "--exact-gelu" => exact = true,
            "--label" => {
                label = Some(a[i + 1].clone());
                i += 1
            }
            s => pos.push(s.to_string()),
        }
        i += 1;
    }
    if pos.len() != 2 {
        eprintln!("usage: tfp-bench MODEL.tfpb ROWS.csv [--modes f32,int8-unpacked,int8] [--big N] [--json OUT] [--label NAME]");
        std::process::exit(2);
    }
    let rows = csv::records(&std::fs::read_to_string(&pos[1]).expect("rows"));
    let r1k = repeat(&rows, 1000);
    let rbig = repeat(&rows, big);
    let nthreads = rayon::current_num_threads();
    let name = label.unwrap_or_else(|| std::path::Path::new(&pos[0]).file_name().unwrap().to_string_lossy().to_string());
    let mut results = vec![];
    println!("model {name}; threads (rayon) {nthreads}; rows file {} ({} rows repeated)", pos[1], rows.rows.len());
    println!("| mode | load ms | 1 row us | 1k rows ms (1 thr / all) | {big} rows ms (1 thr / all) | rows/s all threads |");
    println!("|---|---:|---:|---:|---:|---:|");
    for ms in modes.split(',') {
        let mode = Mode::parse(ms).expect("mode");
        let file = if mode == Mode::F32 { pos[0].clone() } else { int8_file.clone().unwrap_or_else(|| pos[0].clone()) };
        let load = median((0..20).map(|_| {
            let t = Instant::now();
            let m = Model::load(&file, mode).expect("load");
            std::hint::black_box(&m);
            t.elapsed().as_secs_f64() * 1e3
        }).collect());
        let mut m = Model::load(&file, mode).unwrap();
        m.set_exact_gelu(exact);
        let plan = m.plan(&rows.header);
        let mut s = m.scratch();
        let mut z = vec![0f32; m.n_out()];
        let mut p = vec![0f32; m.n_out()];
        let n = rows.rows.len();
        // a file with the rate-trees section: its trees and the blend are part of every row's answer
        let rplan = m.rate.as_ref().map(|rt| rt.plan(&rows.header));
        let mut rs = m.rate.as_ref().map(|rt| rt.scratch());
        let mut tz = vec![0f64; m.rate.as_ref().map_or(0, |rt| rt.outputs)];
        // a file with pattern sections: their outputs are part of every row's answer too
        let pplan = m.patterns.as_ref().map(|ps| ps.plan(&rows.header));
        let mut pscr = m.patterns.as_ref().map(|ps| ps.scratch());
        let mut po = vec![0f64; m.patterns.as_ref().map_or(0, |ps| ps.sections.len())];
        // a file with the linear base: each row's base is part of its answer
        let bplan = m.base.as_ref().map(|lb| lb.plan(&rows.header));
        for k in 0..200 {
            m.logits_block(&plan, &rows, k % n, 1, &mut s, &mut z);
        }
        let one = median((0..3000).map(|k| {
            let t = Instant::now();
            m.logits_block(&plan, &rows, k % n, 1, &mut s, &mut z);
            if let (Some(rt), Some(rp), Some(rsc)) = (&m.rate, &rplan, &mut rs) {
                rt.outputs_block(rp, &rows, k % n, 1, rsc, &mut tz).unwrap();
                if m.task != tfp_rt::Task::Regression {
                    tfp_rt::rate_trees::blend_classes(&z, m.temperature, &tz, rt.weight, &mut p);
                }
            } else if m.task != tfp_rt::Task::Regression {
                tfp_rt::softmax_into(&z, m.temperature, &mut p);
            }
            if let (Some(ps), Some(pp), Some(psc)) = (&m.patterns, &pplan, &mut pscr) {
                ps.outputs_block(pp, &rows, k % n, 1, psc, &mut po).unwrap();
                std::hint::black_box(&po);
            }
            if let (Some(lb), Some(bp)) = (&m.base, &bplan) {
                std::hint::black_box(lb.row(bp, &rows, k % n).unwrap());
            }
            std::hint::black_box(&p);
            t.elapsed().as_secs_f64() * 1e6
        }).collect());
        let k1 = time_batch(&m, &r1k, Threads::One, 21);
        let k1a = time_batch(&m, &r1k, Threads::All, 21);
        let b1 = time_batch(&m, &rbig, Threads::One, 3);
        let ba = time_batch(&m, &rbig, Threads::All, 5);
        println!(
            "| {} | {:.3} | {:.2} | {:.2} / {:.2} | {:.1} / {:.1} | {:.2}M |",
            mode.name(), load, one, k1, k1a, b1, ba, big as f64 / ba * 1e3 / 1e6
        );
        results.push(serde_json::json!({
            "model": name, "mode": mode.name(), "load_ms": load, "one_row_us": one,
            "rows_1k_ms_1thread": k1, "rows_1k_ms_all": k1a, "rows_big": big,
            "rows_big_ms_1thread": b1, "rows_big_ms_all": ba, "threads": nthreads,
            "int8_kernel": m.net.kernel.name(), "exact_gelu": exact, "file": file, "weights_bytes": m.weight_bytes(), "networks": m.networks(), "file_bytes": m.file_bytes,
        }));
    }
    if let Some(j) = json {
        std::fs::write(j, serde_json::to_string_pretty(&results).unwrap()).expect("write json");
    }
}
