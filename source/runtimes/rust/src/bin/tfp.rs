//! tfp: answer a CSV of raw rows with a .tfpb model.
//!
//!   tfp MODEL.tfpb ROWS.csv [--mode f32|int8-unpacked|int8-resident|int8] [--out FILE] [--point mean|median]
//!                           [--logits] [--precise] [--exact-gelu] [--threads N] [--info]
//!
//! Output (CSV, like `python predict.py model.npz rows.csv`, predict.answer_table):
//!   classes: label,p_<class>...  (ordinal: + expected_grade,grade)
//!   numbers: prediction,q10,...,q90,range80_lo,range80_hi  (count: + p_zero)
//!   multilabel: p_<label>...,<label>... (0/1)          ranking: group,[candidate,]score,rank
//! --precise prints every number with round-trip digits (for scoring) instead of 6 significant digits.
//! --logits prints the raw network outputs instead of answers (a tfp-model-v3 file: the networks' average; a file with
//! the rate-trees section: the networks' outputs, before the blend; a file with the linear base: the networks' outputs,
//! the target minus the base in network units).
//! --exact-gelu uses the fdlibm erf in every GELU (bit-compatible with predict.py) instead of the fast one.
//! --info prints the model and CPU facts and exits.

use std::io::Write;
use tfp_rt::text::fmt_g;
use tfp_rt::{Mode, Model, Point, Task, Threads};

fn usage() -> ! {
    eprintln!(
        "usage: tfp MODEL.tfpb ROWS.csv [--mode f32|int8-unpacked|int8-resident|int8] [--out FILE] [--point mean|median] \
         [--logits] [--precise] [--exact-gelu] [--threads N] [--info]"
    );
    std::process::exit(2)
}

fn main() {
    let mut args = std::env::args().skip(1);
    let (mut pos, mut mode, mut out, mut point, mut logits, mut precise, mut threads, mut info) =
        (Vec::new(), Mode::F32, None, None, false, false, 0usize, false);
    let mut exact = false;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--mode" => mode = args.next().and_then(|m| Mode::parse(&m)).unwrap_or_else(|| usage()),
            "--out" => out = Some(args.next().unwrap_or_else(|| usage())),
            "--point" => {
                point = match args.next().as_deref() {
                    Some("mean") => Some(Point::Mean),
                    Some("median") => Some(Point::Median),
                    _ => usage(),
                }
            }
            "--logits" => logits = true,
            "--precise" => precise = true,
            "--info" => info = true,
            "--exact-gelu" => exact = true,
            "--threads" => threads = args.next().and_then(|t| t.parse().ok()).unwrap_or_else(|| usage()),
            "-h" | "--help" => usage(),
            _ if a.starts_with("--") => usage(),
            _ => pos.push(a),
        }
    }
    if pos.is_empty() || (pos.len() < 2 && !info) {
        usage();
    }
    let mut m = Model::load(&pos[0], mode).unwrap_or_else(|e| {
        eprintln!("tfp: {e}");
        std::process::exit(1)
    });
    m.set_exact_gelu(exact);
    if info {
        println!("file: {} ({} bytes)", pos[0], m.file_bytes);
        println!("task: {:?}  outputs: {}  classes: {:?}  temperature: {:?}", m.task, m.n_out(), m.classes, m.temperature);
        if m.task == Task::Multilabel { println!("labels: {:?}  temperatures: {:?}", m.labels, m.label_temperatures); }
        if m.task == Task::Ordinal { println!("grade values: {:?}", m.ordinal_values); }
        if m.task == Task::Ranking { println!("group: {:?}  candidate: {:?}", m.group_column, m.candidate_column); }
        if matches!(m.task, Task::Regression | Task::Count) { println!("range80 scale: {}", m.range_scale); }
        println!("networks: {} (outputs averaged)", m.networks());
        if let Some(rt) = &m.rate { println!("rate trees: {} ({} bytes in memory)", rt.describe(), rt.bytes()); }
        if let Some(ps) = &m.patterns { println!("pattern sections: {} ({} bytes in memory)", ps.describe(), ps.bytes()); }
        if let Some(lb) = &m.base { println!("linear base: {}", lb.describe()); }
        println!("mode: {}  int8 matrices: {:?}", m.mode().name(), m.quantized());
        println!("weights in memory: {} bytes", m.weight_bytes());
        println!("int8 kernel: {}", m.net.kernel.name());
        println!("columns: {:?}", m.columns());
        return;
    }
    let text = std::fs::read_to_string(&pos[1]).unwrap_or_else(|e| {
        eprintln!("tfp: {}: {e}", pos[1]);
        std::process::exit(1)
    });
    let rows = tfp_rt::csv::records(&text);
    let th = if threads == 1 { Threads::One } else { Threads::All };
    #[cfg(feature = "parallel")]
    if threads > 1 {
        rayon::ThreadPoolBuilder::new().num_threads(threads).build_global().ok();
    }
    let groups = if m.task == Task::Ranking { Some(m.groups(&rows)) } else { None };
    // a file with the rate-trees section: its trees' outputs, blended into the answers (None for any other file)
    let rate = m.rate_outputs(&rows, th).unwrap_or_else(|e| { eprintln!("tfp: {e}"); std::process::exit(1) });
    // a file with pattern sections: their outputs, applied after the rate trees (None for any other file)
    let pattern = m.pattern_outputs(&rows, th).unwrap_or_else(|e| { eprintln!("tfp: {e}"); std::process::exit(1) });
    // a file with the linear base: each row's base, added to the mean and the quantiles (None for any other file)
    let base = m.base_outputs(&rows, th).unwrap_or_else(|e| { eprintln!("tfp: {e}"); std::process::exit(1) });
    let res = m.answer_base(m.logits(&rows, th), point, groups, rate, pattern, base).unwrap_or_else(|e| { eprintln!("tfp: {e}"); std::process::exit(1) });
    let mut w: Box<dyn Write> = match &out {
        Some(p) => Box::new(std::io::BufWriter::new(std::fs::File::create(p).expect("cannot write --out"))),
        None => Box::new(std::io::BufWriter::new(std::io::stdout().lock())),
    };
    let f32s = |x: f32| if precise { format!("{x:?}") } else { fmt_g(x as f64, 6) };
    let f64s = |x: f64| if precise { format!("{x:?}") } else { fmt_g(x, 6) };
    let no = res.n_out;
    if logits {
        writeln!(w, "{}", (0..no).map(|i| format!("z{i}")).collect::<Vec<_>>().join(",")).unwrap();
        for r in 0..res.n {
            writeln!(w, "{}", res.logits[r * no..(r + 1) * no].iter().map(|&x| f32s(x)).collect::<Vec<_>>().join(",")).unwrap();
        }
    } else if m.task.is_class() {
        let cl = m.classes.clone().unwrap_or_default();
        let ord = m.task == Task::Ordinal;
        writeln!(w, "label,{}{}", cl.iter().map(|c| tfp_rt::csv::field(&format!("p_{c}"))).collect::<Vec<_>>().join(","),
                 if ord { ",expected_grade,grade" } else { "" }).unwrap();
        for r in 0..res.n {
            let p = &res.probabilities[r * no..(r + 1) * no];
            let lab = &cl[res.label[r]];
            let lab = tfp_rt::csv::field(lab);
            let tail = if ord { format!(",{},{}", f64s(res.expected_grade[r]), tfp_rt::csv::field(&cl[res.grade[r]])) } else { String::new() };
            writeln!(w, "{},{}{}", lab, p.iter().map(|&x| f32s(x)).collect::<Vec<_>>().join(","), tail).unwrap();
        }
    } else if m.task == Task::Multilabel {
        let l = m.labels.clone().unwrap_or_default();
        let head: Vec<String> = l.iter().map(|c| format!("p_{c}")).chain(l.iter().cloned()).collect();
        writeln!(w, "{}", head.iter().map(|s| tfp_rt::csv::field(s)).collect::<Vec<_>>().join(",")).unwrap();
        for r in 0..res.n {
            let p = res.probabilities[r * no..(r + 1) * no].iter().map(|&x| f32s(x));
            let b = res.positive[r * no..(r + 1) * no].iter().map(|&x| if x { "1".to_string() } else { "0".to_string() });
            writeln!(w, "{}", p.chain(b).collect::<Vec<_>>().join(",")).unwrap();
        }
    } else if m.task == Task::MultiRegression {
        let targets: Vec<String> = m.targets().map(|t| t.to_vec()).unwrap_or_else(|| (0..no).map(|i| format!("y{i}")).collect());
        writeln!(w, "{}", targets.iter().map(|s| tfp_rt::csv::field(s)).collect::<Vec<_>>().join(",")).unwrap();
        for r in 0..res.n {
            let vals = res.prediction[r * no..(r + 1) * no].iter().map(|&x| f64s(x)).collect::<Vec<_>>().join(",");
            writeln!(w, "{vals}").unwrap();
        }
    } else if m.task == Task::Ranking {
        let cand = m.candidate_column.as_ref().map(|c| rows.header.iter().position(|h| h == c));
        let mut head = vec!["group".to_string()];
        if cand.is_some() { head.push("candidate".into()); }
        head.push("score".into());
        head.push("rank".into());
        writeln!(w, "{}", head.join(",")).unwrap();
        for r in 0..res.n {
            let mut v = vec![tfp_rt::csv::field(res.group[r].as_deref().unwrap_or(""))];
            if let Some(ci) = cand {
                let c = ci.and_then(|i| {
                    use tfp_rt::RowSource;
                    tfp_rt::text::canon(rows.cell(r, i)).map(|s| s.into_owned())
                }).unwrap_or_default();
                v.push(tfp_rt::csv::field(&c));
            }
            v.push(f64s(res.score[r]));
            v.push(res.rank[r].to_string());
            writeln!(w, "{}", v.join(",")).unwrap();
        }
    } else {
        let available = res.quantiles_available;
        let count = m.task == Task::Count;
        let mut header = vec!["prediction".to_string()];
        if available {
            header.extend(m.q9_levels.iter().map(|q| format!("q{}", (100.0*q).round() as i64)));
            header.push("range80_lo".into());
            header.push("range80_hi".into());
            if count { header.push("p_zero".into()); }
        }
        if precise { header.push("mean".into()); if available { header.push("median".into()); } }
        writeln!(w, "{}", header.iter().map(|s| tfp_rt::csv::field(s)).collect::<Vec<_>>().join(",")).unwrap();
        for r in 0..res.n {
            let mut values = vec![f64s(res.prediction[r])];
            if available {
                values.extend(res.q9[r*9..(r+1)*9].iter().map(|&x| f64s(x)));
                values.extend(res.range80[r*2..(r+1)*2].iter().map(|&x| f64s(x)));
                if count { values.push(f64s(res.p_zero[r])); }
            }
            if precise { values.push(f64s(res.mean[r])); if available { values.push(f64s(res.median[r])); } }
            writeln!(w, "{}", values.iter().map(|s| tfp_rt::csv::field(s)).collect::<Vec<_>>().join(",")).unwrap();
        }
    }
}
