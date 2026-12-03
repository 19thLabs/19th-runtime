//! Tool 0.4.6 thread split: a multi-thread call cuts its rows into one task per pool thread (task_rows: at least 16,
//! at most TASK_ROWS = 256 rows). Each row's answer must not depend on the cut: on pools of 1, 3, 8 and 13 threads, and
//! on row counts that do not divide evenly, Threads::All must give Threads::One's outputs bit for bit, for floating
//! files (f32, int8 unpacked, int8 computed; fold.json) and integer-only files (int_only.json).
#![cfg(feature = "parallel")]

use serde_json::Value as J;
use std::path::PathBuf;
use tfp_rt::{csv, intonly::IntModel, task_rows, Mode, Model, Threads, TASK_ROWS};

fn fixture(name: &str) -> J {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().join("quant/fixtures").join(name);
    serde_json::from_str(&std::fs::read_to_string(&p).unwrap_or_else(|_| panic!("{} missing", p.display()))).unwrap()
}

fn unhex(s: &str) -> Vec<u8> {
    let v = |c: u8| match c {
        b'0'..=b'9' => c - b'0',
        b'a'..=b'f' => c - b'a' + 10,
        _ => panic!("not hex: {c}"),
    };
    s.as_bytes().chunks(2).map(|p| (v(p[0]) << 4) | v(p[1])).collect()
}

/// The fixture's rows repeated to n.
fn repeated(text: &str, n: usize) -> tfp_rt::Records {
    let mut r = csv::records(text);
    let k = r.rows.len();
    r.rows = (0..n).map(|i| r.rows[i % k].clone()).collect();
    r
}

const POOLS: [usize; 5] = [1, 3, 8, 13, 32];
const ROWS: [usize; 4] = [1, 37, 1000, 1500];

fn pool(t: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new().num_threads(t).build().unwrap()
}

#[test]
fn task_rows_fills_the_pool_within_bounds() {
    for t in POOLS {
        pool(t).install(|| {
            for n in [0, 1, 15, 16, 100, 125, 1000, 2048, 4096, 100_000] {
                let tr = task_rows(n);
                assert!((16..=TASK_ROWS).contains(&tr), "{t} threads, {n} rows: {tr}");
                if n > TASK_ROWS * t {
                    assert_eq!(tr, TASK_ROWS, "{t} threads, {n} rows: large calls keep 256-row tasks");
                } else {
                    let tasks = n.div_ceil(tr);
                    assert!(tasks <= t && tasks >= t.min(n / 16), "{t} threads, {n} rows: {tasks} tasks");
                }
            }
        });
    }
    pool(8).install(|| assert_eq!(task_rows(1000), 125));
}

#[test]
fn float_answers_do_not_depend_on_the_split() {
    let doc = fixture("fold.json");
    for c in doc["cases"].as_array().unwrap() {
        let name = c["name"].as_str().unwrap();
        let f32b = unhex(c["f32_hex"].as_str().unwrap());
        let i8b = unhex(c["int8_hex"].as_str().unwrap());
        for (mode, bytes) in [(Mode::F32, &f32b), (Mode::Int8Unpacked, &i8b), (Mode::Int8Computed, &i8b)] {
            let m = Model::from_bytes(bytes, mode).unwrap();
            for n in ROWS {
                let rows = repeated(c["csv"].as_str().unwrap(), n);
                let one = m.predict(&rows, Threads::One).unwrap().logits;
                for t in POOLS {
                    let all = pool(t).install(|| m.predict(&rows, Threads::All).unwrap().logits);
                    assert!(
                        one.iter().zip(&all).all(|(a, b)| a.to_bits() == b.to_bits()) && one.len() == all.len(),
                        "{name}/{}: {n} rows on {t} threads change the outputs",
                        mode.name()
                    );
                }
            }
        }
    }
}

#[test]
fn integer_answers_do_not_depend_on_the_split() {
    let doc = fixture("int_only.json");
    for c in doc["cases"].as_array().unwrap() {
        let name = c["name"].as_str().unwrap();
        let m = IntModel::from_bytes(&unhex(c["int_hex"].as_str().unwrap())).unwrap();
        for n in ROWS {
            let rows = repeated(c["csv"].as_str().unwrap(), n);
            let one = m.scores(&rows, Threads::One);
            for t in POOLS {
                assert_eq!(pool(t).install(|| m.scores(&rows, Threads::All)), one, "{name}: {n} rows on {t} threads");
            }
        }
    }
}
