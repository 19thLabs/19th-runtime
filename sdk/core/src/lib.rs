//! Raw structured rows, current kernels, explicit ownership, bounded buffers.
mod answers;
mod backend;
mod columns;
pub mod explain;
pub mod ffi;
pub mod grad;
mod json_answers;
mod json_rows;
mod request;
mod serving;
#[cfg(feature = "wasm")]
pub mod wasm;
use backend::{Native, Work};
use serde_json::{json, Value as J};
use sha2::{Digest, Sha256};
use tfp_rt::{err, intonly, Plan, Point, Result, RowSource, Task, BLOCK};
pub const RUNTIME_API: &str = "tfp-runtime-0.4";
pub const MAX_REQUEST_BYTES: usize = 4 * 1024 * 1024;
pub const MAX_ROWS: usize = 4096;
pub const MAX_CELLS: usize = 1024 * 1024;
/// Answer option bit (`Session::set_answer_options`, `tfp_set_answer_options`): prediction answers omit the
/// `serving_contract` member; `tfp_info` still returns it.
pub const ANSWER_OMIT_SERVING_CONTRACT: u32 = 1;
/// True if manifest vector field `f` represents transparent named tabular numeric columns
/// (`kind == "vector"`, `allow_partial_missing: true`, non-empty `columns`, no text/embedded encoder).
pub(crate) fn is_transparent_split_field(f: &J) -> bool {
    f["kind"] == "vector"
        && f.get("allow_partial_missing").and_then(J::as_bool) == Some(true)
        && f.get("columns").and_then(J::as_array).map_or(false, |c| !c.is_empty())
        && f.get("embedded_encoder").and_then(J::as_str).is_none()
        && f.get("text_column").and_then(J::as_str).is_none()
        && tfp_rt::vector_field::hosted_text_column(
            f["name"].as_str().unwrap_or(""),
            f.get("encoder"),
        )
        .is_none()
}
/// One raw embedding field as `Session::vector_absence` reads it.
struct VectorInput {
    name: String,
    dimension: usize,
    /// The split numeric columns the field was built from (manifest `columns`), or empty.
    split: Vec<String>,
    /// A hosted-text or embedded-text field's raw text column (`<col>` of `<col>__emb` whose `encoder` carries the
    /// six-key descriptor, `embedded_encoder` / `text_column`, or declared by the serving contract's `text_encoding`).
    text: Option<String>,
    /// True when the `.tfpb` bundle embeds a native text encoder for this field (SDK 0.16+).
    has_embedded_encoder: bool,
}
use columns::Named;
/// JSON request rows (objects; checked by the caller).
struct JsonNamed<'a>(&'a [J]);
impl Named for JsonNamed<'_> {
    type Col = String;
    fn column(&self, name: &str) -> Option<String> {
        self.0.iter().any(|r| r.get(name).is_some()).then(|| name.to_owned())
    }
    fn sent(&self, col: &String, r: usize) -> Option<bool> {
        self.0[r].get(col.as_str()).map(|v| match v {
            J::Null => false,
            J::String(s) => !tfp_rt::text::py_strip(s).is_empty(),
            _ => true,
        })
    }
    fn missing_vector(&self, col: &String, r: usize) -> bool {
        self.0[r].get(col.as_str()).map_or(true, |v| match v {
            J::Null => true,
            J::String(s) => s.is_empty(),
            _ => false,
        })
    }
}
pub struct Session {
    contract: Option<std::sync::Arc<serving::Contract>>,
    model: std::sync::Arc<Native>,
    scratch: Work,
    header: std::sync::Arc<Vec<String>>,
    header_unique: bool,
    /// Declared raw vector column positions and decoded widths; pairs are derived in the runtime.
    vectors: std::sync::Arc<Vec<(usize, usize)>>,
    /// What an absent embedding cell needs checked, per raw vector field (SDK 0.13.1, `vector_absence`).
    vector_inputs: std::sync::Arc<Vec<VectorInput>>,
    /// Column name -> position for JSON rows (unique headers only).
    json_index: std::sync::Arc<json_rows::Index>,
    /// Whether `predict_request` can ever answer for this model (see `request_eligible`).
    request_ok: bool,
    /// Key order of the last request row read, which the next row is expected to repeat (column positions only).
    request_order: Vec<u32>,
    plan: Plan,
    logits: Vec<f32>,
    scores: Vec<i32>,
    epistemic: Vec<f64>,
    /// Each categorical input's column, name and fitted levels, matched by the runtime's own rule (tfp_rt::prep::Levels)
    /// so the unseen counts name exactly the cells the model coded as unseen.
    categories: std::sync::Arc<Vec<(usize, String, tfp_rt::prep::Levels)>>,
    /// This handle's answer option bits (0: the default answers); a fork starts with its source's.
    answer_options: u32,
}
const DATETIME_V1_APIS: [&str; 11] = [
    serving::API_V2,
    serving::API_V3,
    serving::API_V4,
    serving::API_V10,
    serving::API_V11,
    serving::API_V12,
    serving::API_V13,
    serving::API_V14,
    serving::API_V15,
    serving::API_V16,
    serving::API_V17,
];
impl Session {
    /// Open a standalone `.tfpb` model without an external integrity receipt.
    /// Verifies the file's embedded CRC32 checksum and serving contract, and applies the
    /// same `tfp-datetime/1` and input validation rules as `Session::load`.
    pub fn open(bytes: &[u8]) -> Result<Self> {
        let contract = serving::load(bytes, false)?.map(std::sync::Arc::new);
        let native = Native::from_bytes(bytes)?;
        Self::finish(native, contract)
    }
    /// Caller trusts receipt origin. Complete-byte SHA256 detects damage, not forgery.
    pub fn load(bytes: &[u8], receipt: &[u8]) -> Result<Self> {
        if receipt.len() > 65536 {
            return Err(err("bundle exceeds limits"));
        }
        let b: J = serde_json::from_slice(receipt).map_err(|e| err(format!("bundle JSON: {e}")))?;
        let (desc, declared) = if b["schema"] == "tfp-bundle/1" {
            let name = b["model"]
                .as_str()
                .ok_or_else(|| err("bundle model must be a filename"))?;
            if name.is_empty() || name.contains(['/', '\\']) || matches!(name, "." | "..") {
                return Err(err("invalid model filename"));
            }
            (
                b["files"]
                    .get(name)
                    .ok_or_else(|| err("model missing from bundle file index"))?,
                &b["compatibility"]["binary"],
            )
        } else {
            if b["format"] != "tfp-bundle-v1"
                || !matches!(
                    b["runtime_api"].as_str(),
                    Some(
                        "tfp-runtime-0.3"
                            | "tfp-runtime-0.4"
                            | "tfp-runtime-0.6"
                            | "tfp-runtime-0.7"
                            | "tfp-runtime-0.8"
                            | "tfp-runtime-0.9"
                            | "tfp-runtime-0.10"
                            | "tfp-runtime-0.11"
                            | "tfp-runtime-0.12"
                            | "tfp-runtime-0.13"
                            | "tfp-runtime-0.14"
                            | "tfp-runtime-0.15"
                            | "tfp-runtime-0.16"
                            | "tfp-runtime-0.17"
                    )
                )
            {
                return Err(err("unsupported bundle/runtime contract"));
            }
            (&b["model"], &b["model"]["format"])
        };
        if !matches!(declared.as_str(), Some("tfpb-v1" | "tfpb-int-v1")) {
            return Err(err("unsupported binary compatibility"));
        }
        if desc["bytes"].as_u64() != Some(bytes.len() as u64) {
            return Err(err("bundle byte size mismatch"));
        }
        let digest = format!("{:x}", Sha256::digest(bytes));
        if desc["sha256"].as_str() != Some(digest.as_str()) {
            return Err(err("complete model SHA256 mismatch"));
        }
        if (declared == "tfpb-int-v1") != intonly::is_int_file(bytes) {
            return Err(err("declared binary format disagrees with model"));
        }
        // the SHA-256 above covers every byte, so neither reader recomputes the data CRC32
        let contract = serving::load(bytes, true)?.map(std::sync::Arc::new);
        // Each new runtime API (0.7, 0.8, 0.9, 0.10, 0.11, 0.12, 0.13) names exactly the API of the file's contract
        // (0.9..0.13 all serving/4). Another declared pair is refused; legacy 0.3/0.4/0.6 receipts are read as before.
        let api = contract.as_ref().map(|c| c.runtime_api);
        if b["runtime_api"].as_str().map_or(false, |declared| {
            DATETIME_V1_APIS.iter().any(|p| (declared == *p) != (api == Some(*p)))
        }) {
            return Err(err("unsupported bundle/runtime contract"));
        }
        let native = Native::from_verified_bytes(bytes)?;
        Self::finish(native, contract)
    }
    fn finish(mut native: Native, contract: Option<std::sync::Arc<serving::Contract>>) -> Result<Self> {
        if contract.as_ref().map_or(false, |c| DATETIME_V1_APIS.contains(&c.runtime_api)) {
            native.set_datetime_v1();
        }
        let model = std::sync::Arc::new(native);
        if contract.as_ref().map_or(false, |c| {
            !c.labels.is_empty() && c.labels.len() != model.n_out()
        }) {
            return Err(err("serving classes differ from network output width"));
        }
        let mut header = model.columns();
        // Group/candidate metadata may refer to raw columns absent from the feature inputs. Under tfp-serving/2 the
        // contract names them (never inputs, checked at load).
        if let Some(c) = contract.as_ref().filter(|c| !c.ranking.is_empty()) {
            header.extend(c.ranking.iter().cloned());
        } else if model.task() == Task::Ranking {
            for key in ["group", "candidate_id"] {
                if let Some(c) = model.manifest()["ranking"][key].as_str() {
                    if !header.iter().any(|h| h == c) {
                        header.push(c.to_owned());
                    }
                }
            }
        }
        // SDK 0.16+: raw text columns bound to embedded text encoders must be read from incoming rows
        // even when the precomputed `<col>__emb` vector column is omitted (deduplicating against `native_text`).
        if let Some(fields) = model.manifest()["vector_fields"].as_array() {
            for f in fields.iter().filter(|f| {
                f["kind"] == "vector"
                    && f.get("embedded_encoder").and_then(|v| v.as_str()).is_some()
            }) {
                let text_col = f.get("text_column").and_then(|v| v.as_str()).or_else(|| {
                    f["name"].as_str().and_then(|n| n.strip_suffix("__emb"))
                });
                if let Some(col) = text_col {
                    if !col.is_empty() && !header.iter().any(|h| h == col) {
                        header.push(col.to_owned());
                    }
                }
            }
        }
        let header_unique = header
            .iter()
            .collect::<std::collections::HashSet<_>>()
            .len()
            == header.len();
        let vectors = model.manifest()["vector_fields"].as_array().map_or(Ok(Vec::new()), |fields| {
            fields.iter().filter(|f| f["kind"] == "vector" && !is_transparent_split_field(f)).map(|f| {
                let name = f["name"].as_str().ok_or_else(|| err("invalid raw vector name"))?;
                let c = header.iter().position(|h| h == name).ok_or_else(|| err("raw vector missing from runtime header"))?;
                let d = f["dimension"].as_u64().and_then(|d| usize::try_from(d).ok()).ok_or_else(|| err("invalid raw vector dimension"))?;
                Ok((c, d))
            }).collect::<Result<Vec<_>>>()
        })?;
        let vector_inputs = model.manifest()["vector_fields"].as_array().map_or(Vec::new(), |fields| {
            fields.iter().filter(|f| f["kind"] == "vector" && !is_transparent_split_field(f)).filter_map(|f| {
                let name = f["name"].as_str()?.to_owned();
                let dimension = f["dimension"].as_u64()? as usize;
                let split = f["columns"].as_array().map_or(Vec::new(), |c| c.iter().filter_map(|c| c.as_str().map(str::to_owned)).collect());
                let has_embedded_encoder = f
                    .get("embedded_encoder")
                    .and_then(|v| v.as_str())
                    .is_some();
                // tool tfp/text_embed.py: a hosted-text field is `<text column>__emb` with the six-key `encoder`; or
                // one the serving contract lists as a hosted text input (its `text_encoding`, any encoder form);
                // SDK 0.16+: or an embedded-text field bound to `text_column` / `<col>__emb`.
                let text = f
                    .get("text_column")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
                    .or_else(|| tfp_rt::vector_field::hosted_text_column(&name, f.get("encoder")))
                    .or_else(|| {
                        contract
                            .as_ref()?
                            .hosted_text
                            .iter()
                            .find(|(field, _)| *field == name)
                            .map(|(_, text)| text.clone())
                    })
                    .or_else(|| {
                        if has_embedded_encoder {
                            name.strip_suffix("__emb")
                                .filter(|s| !s.is_empty())
                                .map(str::to_owned)
                        } else {
                            None
                        }
                    });
                Some(VectorInput { name, dimension, split, text, has_embedded_encoder })
            }).collect()
        });
        let plan = model.plan(&header);
        let scratch = model.scratch();
        let mut categories = Vec::new();
        let cols = model.manifest()["columns"]
            .as_array()
            .ok_or_else(|| err("manifest columns missing"))?;
        for c in cols.iter().filter(|c| c["kind"] == "categorical") {
            let name = c["name"]
                .as_str()
                .ok_or_else(|| err("invalid column name"))?;
            if let Some(i) = header.iter().position(|h| h == name) {
                let vocab = c["vocab"]
                    .as_array()
                    .ok_or_else(|| err("categorical vocabulary missing"))?
                    .iter()
                    .map(|s| {
                        s.as_str()
                            .ok_or_else(|| err("invalid categorical vocabulary"))
                    })
                    .collect::<Result<Vec<&str>>>()?;
                categories.push((i, name.to_owned(), tfp_rt::prep::Levels::new(vocab)));
            }
        }
        let request_ok = header_unique
            && vectors.is_empty()
            && model.task() != Task::Ranking
            && contract.as_ref().map_or(true, |c| c.ranking.is_empty())
            && request::plain_header(&header);
        Ok(Self {
            contract,
            model,
            scratch,
            request_ok,
            request_order: Vec::new(),
            json_index: std::sync::Arc::new(json_rows::index(&header)),
            header: std::sync::Arc::new(header),
            header_unique,
            vectors: std::sync::Arc::new(vectors),
            vector_inputs: std::sync::Arc::new(vector_inputs),
            plan,
            logits: Vec::new(),
            scores: Vec::new(),
            epistemic: Vec::new(),
            categories: std::sync::Arc::new(categories),
            answer_options: 0,
        })
    }
    pub fn fork(&self) -> Self {
        let h = self.header.clone();
        Self {
            contract: self.contract.clone(),
            model: self.model.clone(),
            scratch: self.model.scratch(),
            plan: self.model.plan(&h),
            header: h,
            header_unique: self.header_unique,
            vectors: self.vectors.clone(),
            vector_inputs: self.vector_inputs.clone(),
            json_index: self.json_index.clone(),
            request_ok: self.request_ok,
            request_order: self.request_order.clone(),
            logits: Vec::new(),
            scores: Vec::new(),
            epistemic: Vec::new(),
            categories: self.categories.clone(),
            answer_options: self.answer_options,
        }
    }
    /// Replaces this handle's answer options; unknown bits are refused and leave them unchanged.
    pub fn set_answer_options(&mut self, flags: u32) -> Result<()> {
        let unknown = flags & !ANSWER_OMIT_SERVING_CONTRACT;
        if unknown != 0 {
            return Err(err(format!("unknown answer option bits {unknown:#010x}")));
        }
        self.answer_options = flags;
        Ok(())
    }
    pub fn info(&self) -> J {
        let m = self.model.manifest();
        let (file_bytes, weight_bytes, mode, networks) = self.model.summary();
        let mut info = json!({"sdk_version":env!("CARGO_PKG_VERSION"),"column_packet_versions":[1,2],"runtime_version":"0.10.0","runtime_api":self.runtime_api(),"supported_runtime_apis":serving::RUNTIME_APIS,"task":self.model.task().as_str(),"columns":self.header.as_ref(),"classes":m.get("classes"),"labels":m.get("labels"),"model_bytes":file_bytes,"weight_bytes":weight_bytes,"mode":mode,"networks":networks,"manifest_format":m["format"],"output_width":self.model.n_out(),"limits":{"request_bytes":MAX_REQUEST_BYTES,"rows":MAX_ROWS,"cells":MAX_CELLS,"kernel_block_rows":BLOCK,"explain_rows":explain::MAX_EXPLAIN_ROWS},"quantiles_available":matches!(self.model.task(),Task::Regression|Task::Count)&&m["quantiles_trained"].as_bool().unwrap_or(true)});
        if self.model.task() == Task::MultiRegression {
            info["target_columns"] = m["multi_regression"]["targets"].clone();
        }
        info["self_contained"] = json!(self.contract.is_some());
        // Request text versions `predict_request` reads for this model; empty when it never answers for it.
        info["request_versions"] = if self.request_ok { json!([1]) } else { json!([]) };
        info["serving_contract"] = self.contract.as_ref().map_or(J::Null, |c| c.json.clone());
        if let Some(fields) = m.get("vector_fields") {
            info["vector_fields"] = fields.clone();
            if let Some(arr) = fields.as_array() {
                let raw: Vec<J> = arr
                    .iter()
                    .filter(|f| f["kind"] == "vector" && !is_transparent_split_field(f))
                    .cloned()
                    .collect();
                let pairs: Vec<J> = arr.iter().filter(|f| f["kind"] != "vector").cloned().collect();
                info["raw_vector_fields"] = json!(raw);
                info["derived_vector_pairs"] = json!(pairs);
            }
        }
        if let Some(c) = &self.contract {
            if !c.labels.is_empty() {
                info["classes"] = json!(c.labels);
            }
        }
        if matches!(
            self.model.task(),
            Task::Binary | Task::Multiclass | Task::Ordinal
        ) {
            let effective_classes: Vec<J> = match &self.contract {
                Some(c) if !c.labels.is_empty() => c.labels.clone(),
                _ => m
                    .get("classes")
                    .and_then(J::as_array)
                    .cloned()
                    .unwrap_or_default(),
            };
            let explicit_dtype = m
                .get("label_dtype")
                .and_then(J::as_str)
                .filter(|s| !s.is_empty());
            let all_int_json = !effective_classes.is_empty()
                && effective_classes
                    .iter()
                    .all(|v| v.is_i64() || v.is_u64());
            let label_dtype = if let Some(dt) = explicit_dtype {
                dt.to_owned()
            } else if all_int_json {
                "int64".to_owned()
            } else {
                "string".to_owned()
            };
            let probability_column_order: Vec<J> = if label_dtype == "int64" {
                let parsed: Option<Vec<J>> = effective_classes
                    .iter()
                    .map(|v| {
                        if v.is_i64() || v.is_u64() {
                            Some(v.clone())
                        } else {
                            v.as_str()
                                .and_then(|s| s.trim().parse::<i64>().ok())
                                .map(|n| json!(n))
                        }
                    })
                    .collect();
                parsed.unwrap_or_else(|| effective_classes.clone())
            } else {
                effective_classes
            };
            let positive_label = if self.model.task() == Task::Binary {
                let pos_idx = match &self.contract {
                    Some(c) => c.positive,
                    None => (probability_column_order.len() >= 2).then_some(1),
                };
                pos_idx
                    .and_then(|idx| probability_column_order.get(idx).cloned())
                    .unwrap_or(J::Null)
            } else {
                J::Null
            };
            info["resolved_task"] = json!(self.model.task().as_str());
            info["label_dtype"] = json!(label_dtype);
            info["probability_column_order"] = json!(probability_column_order);
            info["positive_label"] = positive_label;
        }
        info
    }
    fn runtime_api(&self) -> &'static str {
        self.contract.as_ref().map_or(RUNTIME_API, |c| c.runtime_api)
    }
    /// Whether this session emits `epistemic_std` in JSON/TPA1 answers: true for every `M >= 2`
    /// ensemble except legacy `tfp-serving/1` (`tfp-runtime-0.6`, pinned byte-for-byte to SDK 0.6.1)
    /// and legacy pre-v4 contractless files. All `tfp-serving/2..4` (`0.7..0.17`) and all `v4`/`v5`
    /// files (including all `v0.13.x` `.tfpb` models) emit `epistemic_std`.
    fn emit_epistemic_std(&self) -> bool {
        if self.model.ensemble_member_count() < 2 {
            return false;
        }
        match self.contract.as_ref() {
            Some(c) => c.runtime_api != serving::API,
            None => matches!(
                self.model.manifest().get("format").and_then(J::as_str),
                Some("tfp-model-v4" | "tfp-model-v5")
            ),
        }
    }
    /// Ranking spans the whole request, across all internal blocks.
    pub fn predict_json(&mut self, request: &[u8], point: Option<Point>) -> Result<Vec<u8>> {
        if request.len() > MAX_REQUEST_BYTES {
            return Err(err("request exceeds 4 MiB"));
        }
        if !self.vectors.is_empty() { return self.predict_vector_json(request, point); }
        if self.header_unique {
            let header = self.header.clone();
            let index = self.json_index.clone();
            let records = match json_rows::parse(request, &header, &index, self.model.n_out()) {
                Err(e) if e.0 == "cells must be scalar" => return Err(self.nested_error(request, e)),
                parsed => parsed?,
            };
            let missing = header
                .iter()
                .zip(records.absent())
                .filter_map(|(name, absent)| absent.then(|| name.clone()))
                .collect();
            return self.predict_checked(
                &records,
                |r, c| !matches!(records.slots[r * header.len() + c], json_rows::Slot::Absent),
                missing,
                point,
                false,
            );
        }
        // Repeated header names (not produced by current exports): SDK 0.5's Value path.
        let rows: J =
            serde_json::from_slice(request).map_err(|e| err(format!("rows JSON: {e}")))?;
        let rows = rows
            .as_array()
            .ok_or_else(|| err("rows must be an array of objects"))?;
        if rows.len() > MAX_ROWS {
            return Err(err("batch exceeds 4096 rows"));
        }
        for width in [self.header.len(), self.model.n_out()] {
            if rows
                .len()
                .checked_mul(width)
                .filter(|&v| v <= MAX_CELLS)
                .is_none()
            {
                return Err(err("batch exceeds cell/output allocation limit"));
            }
        }
        for row in rows {
            let row = row
                .as_object()
                .ok_or_else(|| err("each row must be an object"))?;
            if row.values().any(|v| v.is_array() || v.is_object()) {
                return Err(err("cells must be scalar"));
            }
        }
        let mut absent = vec![false; self.header.len()];
        let records = columns::JsonRows {
            header: &self.header.clone(),
            rows: rows
                .iter()
                .map(|r| {
                    self.header
                        .iter()
                        .enumerate()
                        .map(|(i, c)| match r.get(c) {
                            Some(v) => v,
                            None => {
                                absent[i] = true;
                                &J::Null
                            }
                        })
                        .collect()
                })
                .collect(),
        };
        let missing = self
            .header
            .iter()
            .zip(absent)
            .filter_map(|(name, absent)| absent.then(|| name.clone()))
            .collect();
        self.predict_source(&records, missing, None, point, false)
    }
    fn input_cell_width(&self) -> Result<usize> {
        self.vectors.iter().try_fold(self.header.len(), |width, (_, d)| {
            width.checked_sub(1).and_then(|w| w.checked_add(*d)).ok_or_else(|| err("input cell width overflow"))
        })
    }
    /// SDK 0.13.1 (tool 0.11.12): an embedding cell left out of a row, or a column left out of the request, reads as a
    /// missing vector (zeros and missing flag 1), exactly as null; SDK 0.8.0-0.13.0 refused the request. Two refusals
    /// go with that rule, read from the request by name before any cell is parsed:
    /// - a field built from split columns (manifest `columns`) whose own cell is absent while the request carries
    ///   every split column: the tool assembles those columns into the vector (FORMAT.md step 4c), this SDK reads only
    ///   the field's own cell, so answering on the missing flag would silently drop the vector sent;
    /// - TEXT_VECTOR_MISSING: a hosted-text field `<col>__emb` whose vector is missing (absent, null or "") on a row
    ///   whose raw text `<col>` holds a value (not null, NaN or blank after str.strip). Such a file must never answer
    ///   text it cannot read; a row with neither reads the field as missing.
    /// Free for a model without embedding columns.
    fn vector_absence<N: Named>(&self, n: usize, request: &N) -> Result<()> {
        for field in self.vector_inputs.iter() {
            let own = request.column(&field.name);
            if !field.split.is_empty()
                && (0..n).any(|r| own.as_ref().and_then(|c| request.sent(c, r)).is_none())
                && field.split.iter().all(|c| request.column(c).is_some())
            {
                return Err(err(format!(
                    "{}: the embedding was sent as its split columns; send it as one cell named {} (this runtime does not assemble split columns)",
                    field.name, field.name
                )));
            }
            if field.has_embedded_encoder {
                continue;
            }
            let Some(text) = field.text.as_ref() else { continue };
            let Some(t) = request.column(text) else { continue };
            if (0..n).any(|r| request.sent(&t, r) == Some(true) && own.as_ref().map_or(true, |c| request.missing_vector(c, r))) {
                return Err(err(tfp_rt::vector_field::text_vector_message(text, &field.name, field.dimension)));
            }
        }
        Ok(())
    }
    /// Arrays are accepted only in declared raw vector cells. Every encoded carrier
    /// consumes its decoded dimension against the same public cell bound.
    fn predict_vector_json(&mut self, request: &[u8], point: Option<Point>) -> Result<Vec<u8>> {
        let doc: J = serde_json::from_slice(request).map_err(|e| err(format!("rows JSON: {e}")))?;
        let rows = doc.as_array().ok_or_else(|| err("rows must be an array of objects"))?;
        let width = self.input_cell_width()?;
        if rows.len() > MAX_ROWS || [width, self.model.n_out()].iter().any(|&w| rows.len().checked_mul(w).map_or(true, |n| n > MAX_CELLS)) {
            return Err(err("batch exceeds row/cell/output limit"));
        }
        let header = self.header.clone();
        let mut missing = std::collections::BTreeSet::new();
        let mut cells = Vec::with_capacity(rows.len());
        for row in rows {
            let row = row.as_object().ok_or_else(|| err("each row must be an object"))?;
            for (name, value) in row {
                let vector = self.vectors.iter().any(|(c, _)| header[*c] == *name);
                if value.is_object() || (value.is_array() && !vector) { return Err(err("cells must be scalar except declared raw vectors")); }
            }
            // SDK 0.13.1 (tool 0.11.12): a row without an embedding cell reads it as null (vector_absence); 0.8.0-0.13.0
            // refused the request ("absent required raw vector cell")
            cells.push(header.iter().map(|name| match row.get(name) {
                Some(value) => value,
                None => { missing.insert(name.clone()); &J::Null }
            }).collect());
        }
        self.vector_absence(rows.len(), &JsonNamed(rows))?;
        let records = columns::JsonRows { header: &header, rows: cells };
        self.predict_checked(&records, |r, c| rows[r].get(&header[c]).is_some(), missing, point, false)
    }
    /// A JSON request with a list or object cell: under a tfp-serving/2 ranking contract, a row whose group or
    /// candidate is the first such cell is a ranking metadata error; every other case keeps "cells must be scalar".
    fn nested_error(&self, request: &[u8], scalar: tfp_rt::Error) -> tfp_rt::Error {
        let Some(c) = self.contract.as_ref().filter(|c| !c.ranking.is_empty()) else {
            return scalar;
        };
        let Ok(J::Array(rows)) = serde_json::from_slice::<J>(request) else {
            return scalar;
        };
        for row in rows.iter().filter_map(J::as_object) {
            if let Some(name) = c
                .ranking
                .iter()
                .find(|name| row.get(*name).map_or(false, |v| v.is_array() || v.is_object()))
            {
                return serving::ranking_error(name);
            }
            if row.values().any(|v| v.is_array() || v.is_object()) {
                break;
            }
        }
        scalar
    }
    /// Borrowed, bounded columns; preprocessing and answer computation stay identical.
    pub fn predict_columns(&mut self, request: &[u8], point: Option<Point>) -> Result<Vec<u8>> {
        let header = self.header.clone();
        let records = columns::Columns::parse_with_vectors(request, &header, self.header_unique, &self.vectors.iter().map(|(c, _)| header[*c].as_str()).collect::<Vec<_>>())?;
        self.vector_absence(records.n_rows(), &records)?;
        self.predict_checked(
            &records,
            |r, c| records.present(r, c),
            records.absent_columns(),
            point,
            false,
        )
    }
    /// A hosted request body (`{"records":[rows]}`, or `{"model":..,"input":[rows]|row}` naming `model_id`) read once
    /// into the columns `predict_columns` would decode from a packet of the same rows; the answer and the row count.
    /// `Ok(None)`: not handled here, nothing was predicted and the caller's existing path decides (request.rs lists
    /// what is handled). `max_rows` is the caller's own row bound; 0 leaves only the SDK's.
    pub fn predict_request(
        &mut self,
        request: &[u8],
        model_id: Option<&[u8]>,
        max_rows: usize,
        point: Option<Point>,
    ) -> Result<Option<(Vec<u8>, usize)>> {
        if !self.request_ok {
            return Ok(None);
        }
        let header = self.header.clone();
        // The rows the SDK's own row, cell and output bounds admit: past them the caller's path refuses.
        let mut row_limit = [header.len(), self.model.n_out()]
            .iter()
            .fold(MAX_ROWS, |limit, &w| limit.min(MAX_CELLS / w.max(1)));
        if max_rows != 0 {
            row_limit = row_limit.min(max_rows);
        }
        let Ok(cells) = request::read(request, &header, &self.json_index, &mut self.request_order, model_id, row_limit)
        else {
            return Ok(None);
        };
        let buffers = cells.buffers(request);
        let Ok(records) = columns::Columns::from_typed(&header, buffers.rows, &buffers.data, buffers.columns) else {
            return Ok(None);
        };
        let answer = self.predict_checked(
            &records,
            |r, c| records.present(r, c),
            records.absent_columns(),
            point,
            false,
        )?;
        Ok(Some((answer, buffers.rows)))
    }
    /// Column input with owned TPA1 numeric answer buffers; ordinary answers are unchanged.
    pub fn predict_arrays(&mut self, request: &[u8], point: Option<Point>) -> Result<Vec<u8>> {
        let header = self.header.clone();
        let records = columns::Columns::parse_with_vectors(request, &header, self.header_unique, &self.vectors.iter().map(|(c, _)| header[*c].as_str()).collect::<Vec<_>>())?;
        self.vector_absence(records.n_rows(), &records)?;
        self.predict_checked(
            &records,
            |r, c| records.present(r, c),
            records.absent_columns(),
            point,
            true,
        )
    }
    fn predict_checked(
        &mut self,
        records: &dyn RowSource,
        present: impl Fn(usize, usize) -> bool,
        missing: std::collections::BTreeSet<String>,
        point: Option<Point>,
        arrays: bool,
    ) -> Result<Vec<u8>> {
        // SDK 0.13.1 (tool 0.11.12): an absent embedding cell is no longer refused here; it reads as null in the runtime
        // (tfp_rt vector_field::parse) and under a contract (serving.rs Contract::validate)
        if let Some(contract) = self.contract.clone() {
            contract.validate(records, present)?;
            // tfp-datetime/1 date cells the model reads as missing although a value was sent. Numbers and booleans
            // (not an accepted type) are counted here on the cells as sent; unreadable text, now/today and years
            // outside 0001-9999 are counted by the runtime while it reads them (predict_source), so no cell is
            // parsed twice.
            let dates = (!contract.datetime.is_empty()).then(|| {
                let mut counts = std::collections::BTreeMap::<String, usize>::new();
                for (c, _, name, _) in &contract.datetime {
                    let n = (0..records.n_rows())
                        .filter(|&r| match records.cell(r, *c) {
                            tfp_rt::text::Cell::Int(_) | tfp_rt::text::Cell::Bool(_) => true,
                            tfp_rt::text::Cell::Num(x) => !x.is_nan(),
                            _ => false,
                        })
                        .count();
                    counts.insert(name.clone(), n);
                }
                counts
            });
            self.predict_source(
                &serving::Input {
                    source: records,
                    contract: &contract,
                },
                missing,
                dates,
                point,
                arrays,
            )
        } else {
            self.predict_source(records, missing, None, point, arrays)
        }
    }
    fn predict_source(
        &mut self,
        records: &dyn RowSource,
        missing: std::collections::BTreeSet<String>,
        invalid_dates: Option<std::collections::BTreeMap<String, usize>>,
        point: Option<Point>,
        arrays: bool,
    ) -> Result<Vec<u8>> {
        let nrows = records.n_rows();
        if nrows > MAX_ROWS
            || [self.input_cell_width()?, self.model.n_out()]
                .iter()
                .any(|&w| nrows.checked_mul(w).map_or(true, |n| n > MAX_CELLS))
        {
            return Err(err("batch exceeds row/cell/output limit"));
        }
        let mut unseen = std::collections::BTreeMap::<String, usize>::new();
        for r in 0..nrows {
            for (i, name, levels) in self.categories.iter() {
                if levels.code(records.cell(r, *i)) == levels.unseen {
                    *unseen.entry(name.clone()).or_default() += 1;
                }
            }
        }
        let task = self.model.task();
        let m = self.model.manifest();
        let no = self.model.n_out();
        let groups = if task == Task::Ranking {
            let idx = self
                .header
                .iter()
                .position(|h| Some(h.as_str()) == m["ranking"]["group"].as_str());
            Some(
                (0..nrows)
                    .map(|r| {
                        idx.and_then(|i| {
                            tfp_rt::text::canon(records.cell(r, i)).map(|s| s.into_owned())
                        })
                    })
                    .collect(),
            )
        } else {
            None
        };
        let empty = self.model.sections(None)?;
        self.model.answer(Vec::new(), &[], point, None, empty)?;
        self.scratch.take_invalid_dates(); // nothing from an earlier request that failed after reading
        self.logits.resize(nrows * no, 0.0);
        self.scores.resize(nrows * no, 0);
        let track_ep = self.emit_epistemic_std();
        let ew = self.model.epistemic_width();
        if track_ep {
            self.epistemic.resize(nrows * ew, 0.0);
        }
        for start in (0..nrows).step_by(BLOCK) {
            let n = (nrows - start).min(BLOCK);
            let ep_slice = if track_ep {
                Some(&mut self.epistemic[start * ew..(start + n) * ew])
            } else {
                None
            };
            self.model.evaluate_with_epistemic(
                &self.plan,
                records,
                start,
                n,
                point,
                &mut self.scratch,
                &mut self.logits[start * no..(start + n) * no],
                &mut self.scores[start * no..(start + n) * no],
                ep_slice,
            )?;
        }
        let sections = self.model.sections(Some(records))?;
        let ep_arg = track_ep.then(|| std::mem::take(&mut self.epistemic));
        let out = self.model.answer_with_epistemic(
            std::mem::take(&mut self.logits),
            &self.scores,
            point,
            groups,
            sections,
            ep_arg,
        )?;
        let candidates = if task == Task::Ranking {
            m["ranking"]["candidate_id"].as_str().map(|c| {
                (0..nrows)
                    .map(|r| {
                        let v = self.header.iter().position(|h| h == c).and_then(|i| {
                            tfp_rt::text::canon(records.cell(r, i)).map(|s| s.into_owned())
                        });
                        json!(v)
                    })
                    .collect()
            })
        } else {
            None
        };
        let mut metadata = json!({"classes":m.get("classes"),"labels":m.get("labels"),"ordinal_values":m.get("ordinal").and_then(|v|v.get("values")),"diagnostics":{"absent_columns":missing,"unseen_category_counts":unseen},"runtime_api":self.runtime_api()});
        if task == Task::MultiRegression {
            metadata["target_columns"] = m["multi_regression"]["targets"].clone();
        }
        if let Some(drift) = self.model.vector_drift(&self.plan, records)? {
            metadata["diagnostics"]["vector_drift"] = drift;
        }
        if let (Some(mut counts), Some(c)) = (invalid_dates, &self.contract) {
            let read = self.scratch.take_invalid_dates();
            for (_, fitted_idx, name, _) in &c.datetime {
                *counts.entry(name.clone()).or_default() += read[*fitted_idx];
            }
            counts.retain(|_, n| *n > 0);
            metadata["diagnostics"]["invalid_datetime_counts"] = json!(counts);
        }
        if let Some(c) = self.contract.as_ref().filter(|c| !c.labels.is_empty()) {
            metadata["classes"] = json!(c.labels);
        }
        let embed_contract = self.answer_options & ANSWER_OMIT_SERVING_CONTRACT == 0;
        let answer = if arrays {
            if let Some(c) = &self.contract {
                metadata["self_contained"] = json!(true);
                if embed_contract {
                    metadata["serving_contract"] = c.json.clone();
                }
            }
            answers::encode(
                task,
                &out,
                metadata,
                m,
                candidates,
                self.contract.as_deref(),
            )
        } else {
            json_answers::encode(
                task,
                &out,
                m,
                &metadata,
                embed_contract,
                candidates.as_deref(),
                self.contract.as_deref(),
            )
        };
        self.logits = out.logits;
        if track_ep {
            self.epistemic = out.epistemic_std;
        }
        answer
    }
}
