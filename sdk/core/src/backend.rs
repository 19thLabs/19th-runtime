use serde_json::Value as J;
use tfp_rt::{
    intonly::{self, IntModel},
    Mode, Model, Output, Plan, Point, Result, RowSource, Scratch, Task, Threads,
};
/// The optional file sections' outputs for one request's rows (tool 0.11.7: rate trees, pattern sections; tool
/// 0.11.9, tfp-runtime-0.12: the linear base). All None for a file without sections, which answers exactly as before.
#[derive(Default)]
pub struct Sections {
    pub rate: Option<Vec<f64>>,
    pub leaf: Option<Vec<f64>>,
    pub pattern: Option<Vec<f64>>,
    pub base: Option<Vec<f64>>,
}
pub enum Native {
    Float(Model),
    Integer(IntModel),
}
pub enum Work {
    Float(Scratch),
    Integer(intonly::Scratch),
}
impl Work {
    /// tfp-datetime/1 invalid date cells per model column read since the last call.
    pub fn take_invalid_dates(&mut self) -> Vec<usize> {
        match self {
            Self::Float(w) => w.take_invalid_dates(),
            Self::Integer(w) => w.take_invalid_dates(),
        }
    }
}
impl Native {
    /// Standalone `.tfpb` bytes without an external receipt: verifies the embedded CRC32 checksum.
    pub fn from_bytes(b: &[u8]) -> Result<Self> {
        Ok(if intonly::is_int_file(b) {
            Self::Integer(IntModel::from_bytes(b)?)
        } else {
            // an int8 file's matrices stay int8 in memory (answers as F32, bit for bit); an f32 file runs as F32
            Self::Float(Model::from_bytes(b, Mode::Int8Resident)?)
        })
    }
    /// `b`: bytes whose complete SHA-256 the caller verified (Session::load's receipt check).
    pub fn from_verified_bytes(b: &[u8]) -> Result<Self> {
        Ok(if intonly::is_int_file(b) {
            Self::Integer(IntModel::from_bytes(b)?)
        } else {
            // an int8 file's matrices stay int8 in memory (answers as F32, bit for bit); an f32 file runs as F32
            Self::Float(Model::from_verified_bytes(b, Mode::Int8Resident)?)
        })
    }
    /// Read date columns under tfp-datetime/1 (tfp-serving/2 contracts).
    pub fn set_datetime_v1(&mut self) {
        match self {
            Self::Float(m) => m.set_datetime_v1(),
            Self::Integer(m) => m.set_datetime_v1(),
        }
    }
    pub fn manifest(&self) -> &J {
        match self {
            Self::Float(m) => &m.manifest,
            Self::Integer(m) => &m.manifest,
        }
    }
    pub fn task(&self) -> Task {
        match self {
            Self::Float(m) => m.task,
            Self::Integer(m) => m.task(),
        }
    }
    pub fn n_out(&self) -> usize {
        match self {
            Self::Float(m) => m.n_out(),
            Self::Integer(m) => m.n_out(),
        }
    }
    pub fn columns(&self) -> Vec<String> {
        match self {
            Self::Float(m) => m.columns(),
            Self::Integer(m) => m.columns(),
        }
    }
    pub fn plan(&self, h: &[String]) -> Plan {
        match self {
            Self::Float(m) => m.plan(h),
            Self::Integer(m) => m.plan(h),
        }
    }
    pub fn scratch(&self) -> Work {
        match self {
            Self::Float(m) => Work::Float(m.scratch()),
            Self::Integer(m) => Work::Integer(m.scratch()),
        }
    }
    pub fn summary(&self) -> (usize, usize, &str, usize) {
        match self {
            Self::Float(m) => (
                m.file_bytes,
                m.weight_bytes(),
                // Int8Resident on a file without int8 matrices is F32
                if m.quantized().is_empty() { Mode::F32.name() } else { m.mode().name() },
                m.networks(),
            ),
            Self::Integer(m) => (m.file_bytes, m.weight_bytes(), "int-only", m.networks()),
        }
    }
    pub fn ensemble_member_count(&self) -> usize {
        match self {
            Self::Float(m) => m.ensemble_member_count(),
            Self::Integer(_) => 1,
        }
    }
    pub fn epistemic_width(&self) -> usize {
        match self {
            Self::Float(m) => m.epistemic_width(),
            Self::Integer(_) => 1,
        }
    }
    pub fn answer(
        &self,
        z: Vec<f32>,
        s: &[i32],
        p: Option<Point>,
        g: Option<Vec<Option<String>>>,
        sections: Sections,
    ) -> Result<Output> {
        self.answer_with_epistemic(z, s, p, g, sections, None)
    }
    pub fn answer_with_epistemic(
        &self,
        z: Vec<f32>,
        s: &[i32],
        p: Option<Point>,
        g: Option<Vec<Option<String>>>,
        sections: Sections,
        epistemic_std: Option<Vec<f64>>,
    ) -> Result<Output> {
        match self {
            Self::Float(m) => m.answer_full_with_epistemic(
                z,
                p,
                g,
                sections.rate,
                sections.leaf,
                sections.pattern,
                sections.base,
                epistemic_std,
            ),
            Self::Integer(m) => m.answer(s, p, g),
        }
    }
    /// The sections' outputs for all rows of `r` (one thread, like the network blocks); empty `Sections` for a file
    /// without them. `None` rows: zero-row outputs, for the request's early point check.
    pub fn sections(&self, r: Option<&dyn RowSource>) -> Result<Sections> {
        let Self::Float(m) = self else { return Ok(Sections::default()) };
        Ok(match r {
            Some(r) => Sections {
                rate: m.rate_outputs(r, Threads::One)?,
                leaf: m.leaf_outputs(r, Threads::One)?,
                pattern: m.pattern_outputs(r, Threads::One)?,
                base: m.base_outputs(r, Threads::One)?,
            },
            None => Sections {
                rate: (m.rate.is_some() || m.leaf.is_some()).then(Vec::new),
                leaf: (m.rate.is_some() && m.leaf.is_some()).then(Vec::new),
                pattern: m.patterns.as_ref().map(|_| Vec::new()),
                base: m.base.as_ref().map(|_| Vec::new()),
            },
        })
    }
    /// Tool 0.7.0 embedding columns: drift against the file's fingerprints (None for a model without them).
    pub fn vector_drift(&self, p: &Plan, r: &dyn RowSource) -> Result<Option<J>> {
        match self {
            Self::Float(m) if m.prep.has_vectors() => m.vector_drift(p, r).map(Some),
            _ => Ok(None),
        }
    }
    /// Default training-mean baseline `(col_name, mu[j])` for transparent split-column numeric vector fields.
    pub fn vector_split_baselines(&self) -> Vec<(String, f64)> {
        let Self::Float(m) = self else { return Vec::new() };
        let mut out = Vec::new();
        for f in m.prep.vector_fields() {
            if f.is_transparent_split() {
                if let Some(cols) = &f.columns {
                    for (col, &mu) in cols.iter().zip(f.mu()) {
                        out.push((col.clone(), mu as f64));
                    }
                }
            }
        }
        out
    }
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate(
        &self,
        p: &Plan,
        r: &dyn RowSource,
        start: usize,
        n: usize,
        w: &mut Work,
        z: &mut [f32],
        s: &mut [i32],
    ) -> Result<()> {
        self.evaluate_with_epistemic(p, r, start, n, None, w, z, s, None)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_with_epistemic(
        &self,
        p: &Plan,
        r: &dyn RowSource,
        start: usize,
        n: usize,
        point: Option<Point>,
        w: &mut Work,
        z: &mut [f32],
        s: &mut [i32],
        ep: Option<&mut [f64]>,
    ) -> Result<()> {
        match (self, w) {
            (Self::Float(m), Work::Float(w)) => {
                m.try_logits_and_epistemic_block(p, r, start, n, point, w, z, ep)
            }
            (Self::Integer(m), Work::Integer(w)) => {
                m.scores_block(p, r, start, n, w, s);
                Ok(())
            }
            _ => unreachable!("private scratch kind"),
        }
    }
}
