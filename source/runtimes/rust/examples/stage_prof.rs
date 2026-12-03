//! Fine-grained stage profiler + numerical parity checker against predict.py ref64_f32.npy.
use std::time::Instant;
use tfp_rt::{csv, Mode, Model, Records, Threads};

fn load_npy_f32(path: &str) -> Vec<f32> {
    let b = std::fs::read(path).expect("read npy");
    assert!(&b[0..6] == b"\x93NUMPY", "not npy");
    let hlen = u16::from_le_bytes([b[8], b[9]]) as usize;
    let data = &b[10 + hlen..];
    data.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 3 {
        eprintln!("usage: stage_prof MODEL.tfpb ROWS.csv MODE [REF64.npy]");
        std::process::exit(2);
    }
    let model_path = &args[0];
    let rows_path = &args[1];
    let mode = Mode::parse(&args[2]).expect("mode");
    let ref_path = args.get(3);

    let r = csv::records(&std::fs::read_to_string(rows_path).expect("rows"));
    let r1k = Records {
        header: r.header.clone(),
        rows: (0..1000).map(|i| r.rows[i % r.rows.len()].clone()).collect(),
    };
    let m = Model::load(model_path, mode).expect("load");

    // 1. Parity check on first 64 rows
    if let Some(rp) = ref_path {
        let ref_f32 = load_npy_f32(rp);
        let r64 = Records { header: r.header.clone(), rows: r.rows[..64].to_vec() };
        let got_1t = m.try_logits(&r64, Threads::One).expect("logits 1t");
        let got_8t = m.try_logits(&r64, Threads::All).expect("logits 8t");
        assert_eq!(got_1t.len(), ref_f32.len());
        let mut max_err_1t = 0f64;
        let mut max_err_8t = 0f64;
        let mut max_diff_1t_8t = 0f64;
        let mut sq_err = 0f64;
        for i in 0..ref_f32.len() {
            let e1 = (got_1t[i] as f64 - ref_f32[i] as f64).abs();
            let e8 = (got_8t[i] as f64 - ref_f32[i] as f64).abs();
            let d = (got_1t[i] as f64 - got_8t[i] as f64).abs();
            max_err_1t = max_err_1t.max(e1);
            max_err_8t = max_err_8t.max(e8);
            max_diff_1t_8t = max_diff_1t_8t.max(d);
            sq_err += e1 * e1;
        }
        let rmse = (sq_err / ref_f32.len() as f64).sqrt();
        println!(
            "PARITY {} [{}]: max_abs_err(1t)={:.3e}  max_abs_err(8t)={:.3e}  rmse={:.3e}  1t_vs_8t={:.3e}",
            model_path, mode.name(), max_err_1t, max_err_8t, rmse, max_diff_1t_8t
        );
    }

    // 2. End-to-end 1k rows timing (1t and 8t) + 1-row latency
    let _ = m.predict(&r1k, Threads::One).unwrap();
    let _ = m.predict(&r1k, Threads::All).unwrap();
    let t_1t = median((0..15).map(|_| {
        let t = Instant::now();
        let o = m.predict(&r1k, Threads::One).unwrap();
        std::hint::black_box(&o);
        t.elapsed().as_secs_f64() * 1e3
    }).collect());
    let t_8t = median((0..31).map(|_| {
        let t = Instant::now();
        let o = m.predict(&r1k, Threads::All).unwrap();
        std::hint::black_box(&o);
        t.elapsed().as_secs_f64() * 1e3
    }).collect());

    // Logits-only (excluding answer postproc)
    let t_logits_8t = median((0..31).map(|_| {
        let t = Instant::now();
        let o = m.try_logits(&r1k, Threads::All).unwrap();
        std::hint::black_box(&o);
        t.elapsed().as_secs_f64() * 1e3
    }).collect());

    // 1-row latency
    let plan = m.plan(&r1k.header);
    let mut s = m.scratch();
    let mut z = vec![0f32; m.n_out()];
    for k in 0..200 {
        m.logits_block(&plan, &r1k, k % 1000, 1, &mut s, &mut z);
    }
    let t_1row = median((0..2000).map(|k| {
        let t = Instant::now();
        m.logits_block(&plan, &r1k, k % 1000, 1, &mut s, &mut z);
        std::hint::black_box(&z);
        t.elapsed().as_secs_f64() * 1e6
    }).collect());

    // Prep-only timing (1000 rows, 1t)
    let mut ps = m.prep.scratch();
    let mut xbuf = vec![0f32; 1000 * m.prep.width];
    let t_prep_1t = median((0..15).map(|_| {
        let t = Instant::now();
        for i in 0..1000 {
            m.prep.try_row(&plan, &r1k, i, &mut ps, &mut xbuf[i * m.prep.width..(i + 1) * m.prep.width]).unwrap();
        }
        std::hint::black_box(&xbuf);
        t.elapsed().as_secs_f64() * 1e3
    }).collect());

    // Positions-only timing (1000 rows, 1t)
    let mut fpos = vec![0u32; 1000 * (m.net.cont.len() + m.net.coded.len())];
    let mut ffrac = vec![0f32; 1000 * m.net.cont.len()];
    let t_pos_1t = median((0..15).map(|_| {
        let t = Instant::now();
        m.net.positions(&xbuf, m.prep.width, 1000, &mut fpos, &mut ffrac);
        std::hint::black_box(&fpos);
        t.elapsed().as_secs_f64() * 1e3
    }).collect());

    // Detailed per-stage breakdown across all nets over 1000 rows (BLOCK=128 chunks, 1t)
    let mut ns = m.net.scratch_shared(128, &m.more_nets);
    let mut out_tmp = vec![0f32; 128 * m.n_out()];
    let mut pbld_v_buf = vec![0f32; 128 * m.net.cont.len()];
    let first_pbld = std::iter::once(&m.net).chain(m.more_nets.iter()).find(|n| n.has_pbld());
    let mut st_acc = [0.0f64; 5];
    let reps_st = 5;
    for _ in 0..reps_st {
        let mut done = 0;
        while done < 1000 {
            let b = (1000 - done).min(128);
            let f = m.net.cont.len();
            let nc = m.net.coded.len();
            let xb = &xbuf[done * m.prep.width..(done + b) * m.prep.width];
            let pb = &fpos[done * (f + nc)..(done + b) * (f + nc)];
            let fb = &ffrac[done * f..(done + b) * f];
            let pv_opt = if let Some(pn) = first_pbld {
                pn.pbld_values(xb, m.prep.width, b, &mut pbld_v_buf);
                Some(&pbld_v_buf[..b * f])
            } else {
                None
            };
            for net in std::iter::once(&m.net).chain(m.more_nets.iter()) {
                let st = net.forward_pos_profiled(xb, m.prep.width, pb, fb, pv_opt, b, &mut ns, &mut out_tmp[..b * m.n_out()]);
                for k in 0..5 { st_acc[k] += st[k]; }
            }
            done += b;
        }
    }
    for v in &mut st_acc { *v /= reps_st as f64; }
    let sum_stages = t_prep_1t + t_pos_1t + st_acc.iter().sum::<f64>();

    println!(
        "BENCH {} [{}] ({}): 1row={:.1}us | 1k_1t={:.2}ms | 1k_8t={:.2}ms (logits={:.2}ms) | scale={:.2}x",
        model_path, mode.name(), m.net.kernel.name(), t_1row, t_1t, t_8t, t_logits_8t, t_1t / t_8t,
    );
    println!(
        "  STAGES(1t, sum={:.2}ms): prep={:.2}ms ({:.1}%) | pos={:.2}ms ({:.1}%) | enc(spl+pbld)={:.2}ms ({:.1}%) | L0={:.2}ms ({:.1}%) | H1..3={:.2}ms ({:.1}%) | GELU={:.2}ms ({:.1}%) | head={:.2}ms ({:.1}%)",
        sum_stages,
        t_prep_1t, 100.0 * t_prep_1t / sum_stages,
        t_pos_1t, 100.0 * t_pos_1t / sum_stages,
        st_acc[0], 100.0 * st_acc[0] / sum_stages,
        st_acc[1], 100.0 * st_acc[1] / sum_stages,
        st_acc[2], 100.0 * st_acc[2] / sum_stages,
        st_acc[3], 100.0 * st_acc[3] / sum_stages,
        st_acc[4], 100.0 * st_acc[4] / sum_stages,
    );
}
