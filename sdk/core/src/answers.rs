//! Optional binary answers: exactly the same values, without numeric JSON text.
use serde_json::{json, Map, Value as J};
use tfp_rt::{err, Output, Result, Task};
struct Packet {
    data: Vec<u8>,
    fields: Map<String, J>,
    rows: usize,
}
impl Packet {
    fn field(&mut self, name: &str, kind: &str, width: usize, bytes: Vec<u8>) {
        while self.data.len() % 8 != 0 {
            self.data.push(0);
        }
        let start = self.data.len();
        self.data.extend_from_slice(&bytes);
        let is_vector = matches!(name, "probabilities" | "positive" | "q9" | "range80") || width > 1;
        self.fields.insert(name.into(),json!({"kind":kind,"shape":[self.rows,width],"vector":is_vector,"data":[start,bytes.len()]}));
    }
    fn f64(&mut self, name: &str, width: usize, values: impl Iterator<Item = f64>) {
        self.field(
            name,
            "f64",
            width,
            values.flat_map(f64::to_le_bytes).collect(),
        );
    }
    fn indices(&mut self, name: &str, values: &[usize], kind: &str) {
        self.field(
            name,
            kind,
            1,
            values
                .iter()
                .flat_map(|&v| (v as u32).to_le_bytes())
                .collect(),
        );
    }
}
pub fn encode(
    task: Task,
    out: &Output,
    metadata: J,
    manifest: &J,
    candidates: Option<Vec<J>>,
    contract: Option<&crate::serving::Contract>,
) -> Result<Vec<u8>> {
    let mut p = Packet {
        data: Vec::new(),
        fields: Map::new(),
        rows: out.n,
    };
    let mut records = Map::new();
    let mut constants = Map::new();
    match task {
        Task::Binary | Task::Multiclass | Task::Ordinal => {
            if let Some(index) = contract.and_then(|c| c.positive) {
                p.f64(
                    "event_probability",
                    1,
                    (0..out.n).map(|r| out.probabilities[r * out.n_out + index] as f64),
                );
            }
            p.f64(
                "probabilities",
                out.n_out,
                out.probabilities.iter().map(|&v| v as f64),
            );
            p.indices("label", &out.label, "class_index");
            if task == Task::Ordinal {
                p.f64("expected_grade", 1, out.expected_grade.iter().copied());
                p.indices("grade", &out.grade, "class_index");
            }
        }
        Task::Multilabel => {
            p.f64(
                "probabilities",
                out.n_out,
                out.probabilities.iter().map(|&v| v as f64),
            );
            p.field(
                "positive",
                "bool",
                out.n_out,
                out.positive.iter().map(|&v| u8::from(v)).collect(),
            );
        }
        Task::Ranking => {
            p.f64("score", 1, out.score.iter().copied());
            p.f64("prediction", 1, out.prediction.iter().copied());
            p.indices("rank", &out.rank, "u32");
            records.insert("group".into(), json!(out.group));
            if let Some(c) = candidates {
                records.insert("candidate".into(), json!(c));
            }
        }
        Task::MultiRegression => {
            p.f64("prediction", out.n_out, out.prediction.iter().copied());
            let targets: Vec<String> = manifest["multi_regression"]["targets"]
                .as_array()
                .map(|a| {
                    a.iter()
                        .enumerate()
                        .map(|(i, v)| v.as_str().map(str::to_owned).unwrap_or_else(|| format!("y{i}")))
                        .collect()
                })
                .unwrap_or_else(|| (0..out.n_out).map(|i| format!("y{i}")).collect());
            let mut keyed_rows = Vec::with_capacity(out.n);
            for r in 0..out.n {
                let mut row_map = Map::with_capacity(out.n_out);
                let sl = &out.prediction[r * out.n_out..(r + 1) * out.n_out];
                for (name, &val) in targets.iter().zip(sl) {
                    row_map.insert(name.clone(), json!(val));
                }
                keyed_rows.push(J::Object(row_map));
            }
            records.insert("predictions".into(), J::Array(keyed_rows));
        }
        Task::Regression | Task::Count => {
            p.f64("prediction", 1, out.prediction.iter().copied());
            p.f64("mean", 1, out.mean.iter().copied());
            constants.insert("quantiles_available".into(), json!(out.quantiles_available));
            if out.quantiles_available {
                p.f64("median", 1, out.median.iter().copied());
                p.f64("q9", 9, out.q9.iter().copied());
                p.f64("range80", 2, out.range80.iter().copied());
                constants.insert("levels".into(), manifest["student"]["q9_levels"].clone());
                constants.insert(
                    "range80_scale".into(),
                    json!(manifest["range80"]["scale"].as_f64().unwrap_or(1.0)),
                );
                if task == Task::Count {
                    p.f64("p_zero", 1, out.p_zero.iter().copied());
                }
            }
        }
    }
    if out.epistemic_available {
        let ep_width = match task {
            Task::Regression | Task::Count | Task::Ranking | Task::Binary => 1,
            Task::Multiclass | Task::Ordinal | Task::Multilabel | Task::MultiRegression => out.n_out,
        };
        if out.epistemic_std.len() == out.n * ep_width {
            p.f64("epistemic_std", ep_width, out.epistemic_std.iter().copied());
        }
    }
    let mut header=serde_json::to_vec(&json!({"rows":out.n,"metadata":metadata,"fields":p.fields,"records":records,"constants":constants})).map_err(|e|err(e.to_string()))?;
    while header.len() % 8 != 0 {
        header.push(b' ');
    }
    let size = 8usize
        .checked_add(header.len())
        .and_then(|n| n.checked_add(p.data.len()))
        .ok_or_else(|| err("answer packet overflow"))?;
    if size > 64 * 1024 * 1024 {
        return Err(err("answer packet exceeds 64 MiB"));
    }
    let mut packet = Vec::with_capacity(size);
    packet.extend_from_slice(b"TPA1");
    packet.extend_from_slice(&(header.len() as u32).to_le_bytes());
    packet.extend(header);
    packet.extend(p.data);
    Ok(packet)
}
