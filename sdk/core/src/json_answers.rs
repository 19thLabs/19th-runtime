//! Borrow answer vectors while serializing; do not construct a JSON object per row.
use serde::{
    ser::{SerializeMap, SerializeSeq},
    Serialize, Serializer,
};
use serde_json::Value as J;
use tfp_rt::{err, Output, Result, Task};

struct Probabilities<'a>(&'a [f32]);
impl Serialize for Probabilities<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        let mut seq = serializer.serialize_seq(Some(self.0.len()))?;
        // The existing JSON Value path widens f32 to f64 before formatting.
        for &value in self.0 {
            seq.serialize_element(&(value as f64))?;
        }
        seq.end()
    }
}
struct Rows<'a> {
    contract: Option<&'a crate::serving::Contract>,
    task: Task,
    out: &'a Output,
    manifest: &'a J,
    candidates: Option<&'a [J]>,
}
struct Row<'a, 'b> {
    rows: &'a Rows<'b>,
    r: usize,
}
impl Serialize for Rows<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        let mut seq = serializer.serialize_seq(Some(self.out.n))?;
        for r in 0..self.out.n {
            seq.serialize_element(&Row { rows: self, r })?;
        }
        seq.end()
    }
}
impl Serialize for Row<'_, '_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        let Rows {
            contract,
            task,
            out: o,
            manifest: m,
            candidates,
        } = self.rows;
        let r = self.r;
        let mut map = serializer.serialize_map(None)?;
        // Keep the old sorted map order as well as all value types and float bits.
        match task {
            Task::Binary | Task::Multiclass | Task::Ordinal => {
                if let Some(index) = contract.and_then(|c| c.positive) {
                    map.serialize_entry(
                        "event_probability",
                        &(o.probabilities[r * o.n_out + index] as f64),
                    )?;
                }
                if *task == Task::Ordinal {
                    map.serialize_entry("expected_grade", &o.expected_grade[r])?;
                    // Under a contract the grade is the typed class value, as the label is.
                    map.serialize_entry(
                        "grade",
                        &contract.map_or(&m["classes"][o.grade[r]], |c| &c.labels[o.grade[r]]),
                    )?;
                }
                map.serialize_entry(
                    "label",
                    &contract.map_or(&m["classes"][o.label[r]], |c| &c.labels[o.label[r]]),
                )?;
                map.serialize_entry(
                    "probabilities",
                    &Probabilities(&o.probabilities[r * o.n_out..(r + 1) * o.n_out]),
                )?;
            }
            Task::Multilabel => {
                map.serialize_entry("positive", &o.positive[r * o.n_out..(r + 1) * o.n_out])?;
                map.serialize_entry(
                    "probabilities",
                    &Probabilities(&o.probabilities[r * o.n_out..(r + 1) * o.n_out]),
                )?;
            }
            Task::Ranking => {
                if let Some(c) = candidates {
                    map.serialize_entry("candidate", &c[r])?;
                }
                map.serialize_entry("group", &o.group[r])?;
                map.serialize_entry("prediction", &o.prediction[r])?;
                map.serialize_entry("rank", &o.rank[r])?;
                map.serialize_entry("score", &o.score[r])?;
            }
            Task::Regression | Task::Count => {
                if o.quantiles_available {
                    map.serialize_entry("levels", &m["student"]["q9_levels"])?;
                }
                map.serialize_entry("mean", &o.mean[r])?;
                if o.quantiles_available {
                    map.serialize_entry("median", &o.median[r])?;
                    if *task == Task::Count {
                        map.serialize_entry("p_zero", &o.p_zero[r])?;
                    }
                }
                map.serialize_entry("prediction", &o.prediction[r])?;
                if o.quantiles_available {
                    map.serialize_entry("q9", &o.q9[r * 9..(r + 1) * 9])?;
                }
                map.serialize_entry("quantiles_available", &o.quantiles_available)?;
                if o.quantiles_available {
                    map.serialize_entry("range80", &o.range80[r * 2..(r + 1) * 2])?;
                    map.serialize_entry(
                        "range80_scale",
                        &m["range80"]["scale"].as_f64().unwrap_or(1.0),
                    )?;
                }
            }
        }
        map.end()
    }
}
struct Answer<'a> {
    rows: Rows<'a>,
    metadata: &'a J,
    embed_contract: bool,
}
impl Serialize for Answer<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        let contract = self.rows.contract;
        // Borrowed from the loaded contract: no copy per answer.
        let embedded = contract.filter(|_| self.embed_contract).map(|c| &c.json);
        let len = 6 + usize::from(contract.is_some()) + usize::from(embedded.is_some());
        let mut map = serializer.serialize_map(Some(len))?;
        for key in ["classes", "diagnostics", "labels", "ordinal_values"] {
            map.serialize_entry(key, &self.metadata[key])?;
        }
        map.serialize_entry("predictions", &self.rows)?;
        map.serialize_entry("runtime_api", &self.metadata["runtime_api"])?;
        if contract.is_some() {
            map.serialize_entry("self_contained", &true)?;
        }
        // Last key: an answer without it is the full answer up to this entry.
        if let Some(v) = embedded {
            map.serialize_entry("serving_contract", v)?;
        }
        map.end()
    }
}
/// A contract answer has `self_contained: true` and, when `embed_contract`, the `serving_contract` last.
pub fn encode(
    task: Task,
    out: &Output,
    manifest: &J,
    metadata: &J,
    embed_contract: bool,
    candidates: Option<&[J]>,
    contract: Option<&crate::serving::Contract>,
) -> Result<Vec<u8>> {
    serde_json::to_vec(&Answer {
        rows: Rows {
            contract,
            task,
            out,
            manifest,
            candidates,
        },
        metadata,
        embed_contract,
    })
    .map_err(|e| err(e.to_string()))
}
