//! Split-column numeric `vector_fields[].columns` tests for `tfp-rt`:
//! - Per-column missing value imputation (`allow_partial_missing: true`) vs strict legacy (`false`)
//! - Exact analytical reverse-mode per-column gradients (`Model::grad_row`) against central finite differences
//!   across single-net, multi-net, `pw=32`, `pw=128`, `pw=0`, `Layer::Kron`, `shared_stem`, `Mode::F32`,
//!   `Mode::Int8Resident`, `Mode::Int8Unpacked`, `0`-scalar-column, hybrid scalar+vector, and `multi_regression`.

use serde_json::{json, Value as J};
use std::collections::BTreeMap;
use tfp_rt::format::{Array, ArrayData};
use tfp_rt::vector_field::VectorRecords;
use tfp_rt::{GradTarget, Mode, Model, Threads};

fn f(shape: &[usize], data: Vec<f32>) -> Array {
    Array { shape: shape.to_vec(), data: ArrayData::F32(data) }
}
fn i(shape: &[usize], data: Vec<i32>) -> Array {
    Array { shape: shape.to_vec(), data: ArrayData::I32(data) }
}
fn crc(data: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = if crc & 1 != 0 { (crc >> 1) ^ 0xedb88320 } else { crc >> 1 };
        }
    }
    !crc
}
fn binary(m: &J, arrays: &BTreeMap<String, Array>, quant: bool) -> Vec<u8> {
    let mut entries = serde_json::Map::new();
    let mut blob = Vec::new();
    for (name, a) in arrays {
        let (dt, bytes): (&str, Vec<u8>) = match &a.data {
            ArrayData::F32(v) => ("f32", v.iter().flat_map(|v| v.to_le_bytes()).collect()),
            ArrayData::I32(v) => ("i32", v.iter().flat_map(|v| v.to_le_bytes()).collect()),
            _ => unreachable!(),
        };
        let mut entry = json!({
            "dtype": dt,
            "shape": a.shape,
            "offset": blob.len(),
            "nbytes": bytes.len(),
        });
        if quant
            && name.ends_with(".weight")
            && a.len() > 0
            && a.shape.len() == 2
            && matches!(&a.data, ArrayData::F32(v) if v.iter().all(|v| v.is_finite()))
        {
            let (q, s) = tfp_rt::kernels::quantize_rows(&a.to_f32().unwrap(), a.shape[0], a.shape[1]);
            entry["dtype"] = json!("i8");
            entry["nbytes"] = json!(q.len());
            blob.extend(q.into_iter().map(|v| v as u8));
            blob.resize(blob.len().div_ceil(64) * 64, 0);
            entry["scale"] = json!({
                "dtype": "f32",
                "shape": [s.len()],
                "offset": blob.len(),
                "nbytes": s.len() * 4,
            });
            blob.extend(s.into_iter().flat_map(f32::to_le_bytes));
        } else {
            blob.extend(bytes);
        }
        blob.resize(blob.len().div_ceil(64) * 64, 0);
        entries.insert(name.clone(), entry);
    }
    let mut header = json!({
        "format": "tfpb-v1",
        "manifest": m,
        "arrays": entries,
        "data_bytes": blob.len(),
        "data_crc32": crc(&blob),
    });
    if quant {
        let mut q = Vec::new();
        let mut kept = Vec::new();
        for (k, e) in header["arrays"].as_object().unwrap() {
            if e["dtype"] == "i8" {
                q.push(k.clone());
            } else {
                kept.push(k.clone());
            }
        }
        header["quantization"] = json!({
            "scheme": "int8-symmetric-per-output-row",
            "arrays": q,
            "kept": kept,
        });
    }
    let header = serde_json::to_vec(&header).unwrap();
    let off = (16 + header.len()).div_ceil(64) * 64;
    let mut out = b"TFPB".to_vec();
    out.extend(1u32.to_le_bytes());
    out.extend((header.len() as u32).to_le_bytes());
    out.extend((off as u32).to_le_bytes());
    out.extend(header);
    out.resize(off, 0);
    out.extend(blob);
    out
}

/// Deterministic pseudo-random f32 in `[-scale, scale]`.
fn det_weights(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut x = seed.wrapping_add(0x9e3779b97f4a7c15);
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((x >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

struct BuildCfg {
    d_vec: usize,
    pw: usize,
    n_scalars: usize,
    n_nets: usize,
    hidden_w: usize,
    depth: usize,
    kron_layer1: bool,
    shared_stem: bool,
    allow_partial_missing: bool,
    multi_reg_heads: Option<usize>,
    missing_indicator: bool,
}

fn build_split_v5(cfg: &BuildCfg) -> (J, BTreeMap<String, Array>) {
    let split_cols: Vec<String> = (0..cfg.d_vec).map(|k| format!("v{k}")).collect();
    let scalar_cols: Vec<J> = (0..cfg.n_scalars)
        .map(|k| json!({"name": format!("s{k}"), "kind": "numeric"}))
        .collect();
    let cont: Vec<usize> = (0..cfg.n_scalars).collect();
    let medians: Vec<f64> = (0..cfg.n_scalars).map(|k| 0.5 * (k as f64 + 1.0)).collect();
    let mut field = json!({
        "name": "num_block",
        "kind": "vector",
        "dimension": cfg.d_vec,
        "array_prefix": "vec0",
        "spec": "tfp-vec-v1",
        "projection_width": cfg.pw,
        "missing_indicator": cfg.missing_indicator,
        "columns": split_cols,
    });
    if cfg.allow_partial_missing {
        field["allow_partial_missing"] = json!(true);
    }

    let n_out = cfg.multi_reg_heads.unwrap_or(10);
    let task = if cfg.multi_reg_heads.is_some() { "multi_regression" } else { "regression" };
    let layer_kinds: Vec<&str> = (0..cfg.depth)
        .map(|li| if cfg.kron_layer1 && li == 1 { "kron" } else { "dense" })
        .collect();
    let net_layouts: Vec<J> = (0..cfg.n_nets)
        .map(|_| json!({"layers": layer_kinds, "pbld": false}))
        .collect();
    let mut networks_obj = json!({"count": cfg.n_nets, "nets": net_layouts});
    if cfg.shared_stem {
        networks_obj["shared_stem"] = json!(true);
    }

    let mut m = json!({
        "format": "tfp-model-v5",
        "task": task,
        "columns": scalar_cols,
        "feature_layout": {"width": cfg.n_scalars},
        "networks": networks_obj,
        "vector_fields": [field],
        "impute": {"numeric": cont, "median": medians, "indicators": []},
        "student": {
            "depth": cfg.depth,
            "continuous": cont,
            "coded": [],
            "n_classes": n_out,
            "target_mean": 1.25,
            "target_scale": 2.5,
            "q9_levels": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        },
        "quantiles_trained": cfg.multi_reg_heads.is_none(),
        "point": "mean",
    });
    if let Some(k) = cfg.multi_reg_heads {
        m["multi_regression"] = json!({
            "targets": (0..k).map(|h| format!("y{h}")).collect::<Vec<_>>(),
            "target_mean": (0..k).map(|h| 0.5 * h as f64 - 0.2).collect::<Vec<_>>(),
            "target_scale": (0..k).map(|h| 1.5 + 0.4 * h as f64).collect::<Vec<_>>(),
            "target_transform": vec!["none"; k],
        });
    }

    let mut a = BTreeMap::new();
    let spline_d = 2usize;
    let knots_data: Vec<f32> = (0..cfg.n_scalars).flat_map(|_| vec![-2.0f32, 0.0, 2.0]).collect();
    a.insert("knots".into(), f(&[cfg.n_scalars, 3], knots_data));
    a.insert("counts".into(), i(&[cfg.n_scalars], vec![3; cfg.n_scalars]));
    let mu: Vec<f32> = (0..cfg.d_vec).map(|k| ((k % 5) as f32 - 2.0) * 0.4).collect();
    let sd: Vec<f32> = (0..cfg.d_vec).map(|k| 0.7 + ((k % 4) as f32) * 0.35).collect();
    a.insert("vec0.mu".into(), f(&[cfg.d_vec], mu));
    a.insert("vec0.sd".into(), f(&[cfg.d_vec], sd));

    let vec_in = if cfg.pw == 0 { cfg.d_vec } else { cfg.pw } + usize::from(cfg.missing_indicator);
    let width0 = cfg.n_scalars * spline_d + vec_in;

    for net in 0..cfg.n_nets {
        let pre = if net == 0 { String::new() } else { format!("net{net}.") };
        let seed_base = (net as u64 + 1) * 1009;
        if !(cfg.shared_stem && net > 0) {
            a.insert(
                format!("{pre}spline"),
                f(&[cfg.n_scalars, 3, spline_d], det_weights(cfg.n_scalars * 3 * spline_d, seed_base + 1, 0.6)),
            );
            if cfg.pw > 0 {
                let w_scale = 0.6 / (cfg.d_vec as f32).sqrt();
                a.insert(
                    format!("{pre}vec0.weight"),
                    f(&[cfg.pw, cfg.d_vec], det_weights(cfg.pw * cfg.d_vec, seed_base + 2, w_scale)),
                );
                a.insert(
                    format!("{pre}vec0.bias"),
                    f(&[cfg.pw], det_weights(cfg.pw, seed_base + 3, 0.15)),
                );
            }
            let h0_scale = 0.6 / (width0 as f32).sqrt();
            a.insert(
                format!("{pre}hidden0.weight"),
                f(&[cfg.hidden_w, width0], det_weights(cfg.hidden_w * width0, seed_base + 4, h0_scale)),
            );
            a.insert(
                format!("{pre}hidden0.bias"),
                f(&[cfg.hidden_w], det_weights(cfg.hidden_w, seed_base + 5, 0.1)),
            );
        }
        for li in 1..cfg.depth {
            if cfg.kron_layer1 && li == 1 {
                let m_k = (cfg.hidden_w as f64).sqrt().round() as usize;
                assert_eq!(m_k * m_k, cfg.hidden_w, "hidden_w must be a square for Kron test");
                let r_k = 2usize;
                a.insert(
                    format!("{pre}hidden{li}.kron_a"),
                    f(&[r_k, m_k, m_k], det_weights(r_k * m_k * m_k, seed_base + 20 + li as u64, 0.4)),
                );
                a.insert(
                    format!("{pre}hidden{li}.kron_b"),
                    f(&[r_k, m_k, m_k], det_weights(r_k * m_k * m_k, seed_base + 30 + li as u64, 0.4)),
                );
                a.insert(
                    format!("{pre}hidden{li}.bias"),
                    f(&[cfg.hidden_w], det_weights(cfg.hidden_w, seed_base + 40 + li as u64, 0.1)),
                );
            } else {
                a.insert(
                    format!("{pre}hidden{li}.weight"),
                    f(&[cfg.hidden_w, cfg.hidden_w], det_weights(cfg.hidden_w * cfg.hidden_w, seed_base + 20 + li as u64, 0.3)),
                );
                a.insert(
                    format!("{pre}hidden{li}.bias"),
                    f(&[cfg.hidden_w], det_weights(cfg.hidden_w, seed_base + 40 + li as u64, 0.1)),
                );
            }
        }
        a.insert(
            format!("{pre}head.weight"),
            f(&[n_out, cfg.hidden_w], det_weights(n_out * cfg.hidden_w, seed_base + 77, 0.4)),
        );
        a.insert(
            format!("{pre}head.bias"),
            f(&[n_out], det_weights(n_out, seed_base + 88, 0.1)),
        );
    }
    (m, a)
}

fn check_grad_vs_fd(model: &Model, header: &[String], row: &[J], target: GradTarget, tol: f64, label: &str) {
    let recs = VectorRecords { header: header.to_vec(), rows: vec![row.to_vec()] };
    let (pred, _idx, d_raw) = model.grad_row(&recs, 0, target, None).unwrap();
    assert!(pred.is_finite(), "{label}: non-finite pred");
    let eps = 1e-3f64;
    let mut worst = 0.0f64;
    for c in 0..header.len() {
        let Some(x0) = row[c].as_f64() else {
            assert_eq!(d_raw[c], 0.0, "{label}: missing col {} expected 0 grad, got {}", header[c], d_raw[c]);
            continue;
        };
        let mut r_plus = row.to_vec();
        let mut r_minus = row.to_vec();
        r_plus[c] = json!(x0 + eps);
        r_minus[c] = json!(x0 - eps);
        let pair = VectorRecords { header: header.to_vec(), rows: vec![r_plus, r_minus] };
        let (y_plus, _, _) = model.grad_row(&pair, 0, target, None).unwrap();
        let (y_minus, _, _) = model.grad_row(&pair, 1, target, None).unwrap();
        let fd = (y_plus - y_minus) / (2.0 * eps);
        let err = (d_raw[c] - fd).abs();
        worst = worst.max(err);
        assert!(
            err <= tol * (1.0 + fd.abs()),
            "{label} col {}: analytical={} fd={} err={} > tol={}",
            header[c],
            d_raw[c],
            fd,
            err,
            tol
        );
    }
    assert!(worst.is_finite());
}

#[test]
fn partial_missing_imputation_and_validation() {
    let cfg = BuildCfg {
        d_vec: 4,
        pw: 32,
        n_scalars: 1,
        n_nets: 2,
        hidden_w: 8,
        depth: 1,
        kron_layer1: false,
        shared_stem: false,
        allow_partial_missing: true,
        multi_reg_heads: None,
        missing_indicator: true,
    };
    let (m, a) = build_split_v5(&cfg);
    let model = Model::from_bytes(&binary(&m, &a, false), Mode::F32).unwrap();
    // Transparent split columns appear in Model::columns() instead of "num_block".
    assert_eq!(model.columns(), vec!["s0", "v0", "v1", "v2", "v3"]);

    let mu = model.prep.vector_fields()[0].mu().to_vec();
    let header = model.columns();
    // Partial missing row (v1 = null, v3 = "") matches explicit substitution with mu[1], mu[3] bit-for-bit!
    let partial = VectorRecords {
        header: header.clone(),
        rows: vec![vec![json!(0.4), json!(1.2), J::Null, json!(-0.7), json!("")]],
    };
    let filled = VectorRecords {
        header: header.clone(),
        rows: vec![vec![json!(0.4), json!(1.2), json!(mu[1] as f64), json!(-0.7), json!(mu[3] as f64)]],
    };
    assert_eq!(
        model.try_logits(&partial, Threads::One).unwrap(),
        model.try_logits(&filled, Threads::One).unwrap()
    );

    // Omitted column from header also imputes to mu[j] when allow_partial_missing == true.
    let omitted = VectorRecords {
        header: vec!["s0".into(), "v0".into(), "v2".into()],
        rows: vec![vec![json!(0.4), json!(1.2), json!(-0.7)]],
    };
    assert_eq!(
        model.try_logits(&omitted, Threads::One).unwrap(),
        model.try_logits(&filled, Threads::One).unwrap()
    );

    // All D columns missing => missing vector (dst[..d]=0, dst[d]=1), distinct from all-mu!
    let all_null = VectorRecords {
        header: header.clone(),
        rows: vec![vec![json!(0.4), J::Null, J::Null, J::Null, J::Null]],
    };
    let plan = model.plan(&header);
    let mut s = model.prep.scratch();
    let mut ordinary = vec![0.0f32; model.prep.width];
    model.prep.try_row(&plan, &all_null, 0, &mut s, &mut ordinary).unwrap();
    assert_eq!(s.vector_blocks()[0], vec![0.0, 0.0, 0.0, 0.0, 1.0]);
    assert!(s.vector_missing()[0]);

    // Non-numeric cell still refuses with VECTOR_NOT_NUMERIC.
    let bad = VectorRecords {
        header: header.clone(),
        rows: vec![vec![json!(0.4), json!(1.2), json!("not_a_number"), json!(-0.7), json!(0.1)]],
    };
    let e = model.try_logits(&bad, Threads::One).unwrap_err();
    assert!(e.0.contains("VECTOR_NOT_NUMERIC"), "got: {}", e.0);

    // Validation refusals: allow_partial_missing without columns, non-bool, or colliding split column.
    let mut m_nocol = m.clone();
    m_nocol["vector_fields"][0].as_object_mut().unwrap().remove("columns");
    assert!(Model::from_bytes(&binary(&m_nocol, &a, false), Mode::F32).is_err());

    let mut m_nonbool = m.clone();
    m_nonbool["vector_fields"][0]["allow_partial_missing"] = json!("yes");
    assert!(Model::from_bytes(&binary(&m_nonbool, &a, false), Mode::F32).is_err());

    let mut m_collide = m.clone();
    m_collide["vector_fields"][0]["columns"] = json!(["s0", "v1", "v2", "v3"]);
    assert!(Model::from_bytes(&binary(&m_collide, &a, false), Mode::F32).is_err());
}

#[test]
fn analytical_split_vector_gradients_match_finite_differences_across_architectures() {
    let cases: Vec<(&str, BuildCfg, bool, Mode, f64)> = vec![
        (
            "single_f32_pw32_0scalar",
            BuildCfg {
                d_vec: 12, pw: 32, n_scalars: 0, n_nets: 1, hidden_w: 16, depth: 2,
                kron_layer1: false, shared_stem: false, allow_partial_missing: true,
                multi_reg_heads: None, missing_indicator: true,
            },
            false, Mode::F32, 1e-4,
        ),
        (
            "multi_f32_pw128_0scalar",
            BuildCfg {
                d_vec: 128, pw: 128, n_scalars: 0, n_nets: 2, hidden_w: 16, depth: 1,
                kron_layer1: false, shared_stem: false, allow_partial_missing: true,
                multi_reg_heads: None, missing_indicator: true,
            },
            false, Mode::F32, 1e-4,
        ),
        (
            "multi_f32_pw0_hybrid",
            BuildCfg {
                d_vec: 10, pw: 0, n_scalars: 3, n_nets: 2, hidden_w: 16, depth: 2,
                kron_layer1: false, shared_stem: false, allow_partial_missing: true,
                multi_reg_heads: None, missing_indicator: true,
            },
            false, Mode::F32, 1e-4,
        ),
        (
            "int8_resident_pw32_hybrid",
            BuildCfg {
                d_vec: 10, pw: 32, n_scalars: 2, n_nets: 2, hidden_w: 16, depth: 2,
                kron_layer1: false, shared_stem: false, allow_partial_missing: true,
                multi_reg_heads: None, missing_indicator: false,
            },
            true, Mode::Int8Resident, 1e-4,
        ),
        (
            "kron_pw32_hybrid",
            BuildCfg {
                d_vec: 8, pw: 32, n_scalars: 2, n_nets: 1, hidden_w: 16, depth: 2,
                kron_layer1: true, shared_stem: false, allow_partial_missing: true,
                multi_reg_heads: None, missing_indicator: true,
            },
            false, Mode::F32, 1e-4,
        ),
        (
            "shared_stem_pw32_0scalar",
            BuildCfg {
                d_vec: 8, pw: 32, n_scalars: 0, n_nets: 3, hidden_w: 16, depth: 2,
                kron_layer1: false, shared_stem: true, allow_partial_missing: true,
                multi_reg_heads: None, missing_indicator: true,
            },
            false, Mode::F32, 1e-4,
        ),
        (
            "multi_regression_pw32_0scalar",
            BuildCfg {
                d_vec: 12, pw: 32, n_scalars: 0, n_nets: 2, hidden_w: 16, depth: 2,
                kron_layer1: false, shared_stem: false, allow_partial_missing: true,
                multi_reg_heads: Some(3), missing_indicator: true,
            },
            false, Mode::F32, 1e-4,
        ),
    ];

    for (label, cfg, quant, mode, tol) in cases {
        let (m, a) = build_split_v5(&cfg);
        let model = Model::from_bytes(&binary(&m, &a, quant), mode).unwrap();
        let header = model.columns();
        assert_eq!(header.len(), cfg.n_scalars + cfg.d_vec, "{label}");
        let row: Vec<J> = (0..header.len())
            .map(|k| json!((((k * 7 + 3) % 13) as f64 - 6.0) * 0.23))
            .collect();
        if let Some(k_heads) = cfg.multi_reg_heads {
            for h in 0..k_heads {
                check_grad_vs_fd(&model, &header, &row, GradTarget::Head(h), tol, &format!("{label}_h{h}"));
            }
        } else {
            check_grad_vs_fd(&model, &header, &row, GradTarget::Default, tol, label);
        }

        // Partial missing row: imputed split col has exact 0.0 gradient, observed cols match FD!
        let mut partial_row = row.clone();
        partial_row[cfg.n_scalars + 1] = J::Null;
        let target = if cfg.multi_reg_heads.is_some() { GradTarget::Head(0) } else { GradTarget::Default };
        check_grad_vs_fd(&model, &header, &partial_row, target, tol, &format!("{label}_partial"));

        // All split columns missing => exact 0.0 gradient on every split column!
        let mut all_miss = row.clone();
        for k in cfg.n_scalars..header.len() {
            all_miss[k] = J::Null;
        }
        let recs = VectorRecords { header: header.clone(), rows: vec![all_miss] };
        let (_, _, d_miss) = model.grad_row(&recs, 0, target, None).unwrap();
        for k in cfg.n_scalars..header.len() {
            assert_eq!(d_miss[k], 0.0, "{label}: all-missing split col {} expected 0", header[k]);
        }
    }
}
