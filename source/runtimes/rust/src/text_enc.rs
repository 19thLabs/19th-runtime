//! Pure zero-dependency Rust ModernBERT W4/W8 Dual-Mode (Dense + Gated-ColBERT) & Task-Specific text encoder.
//!
//! Runs compact and full embedded encoder tiers with one compact kernel powered by `tfp-rt::kernels`:
//!   - English & Multilingual task-compiled encoders (`TBPE1` / `TBPE2`, W4/W8/F32)
//!   - Precomputed RoPE cache, thread-local zero-alloc scratch, L1-tiled W8A8 SDOT / AVX2 / WASM SIMD128,
//!     chunked long-document pooling, Matryoshka (`mrl_dim`) truncation, and parallel batch encoding
//!
//! Works BOTH standalone (`TextEncoder::load` / `TextEncoder::from_bytes` for `tfp-text-enc-v1` files) AND
//! embedded inside `tfp-model-v5` tabular `.tfpb` files (`manifest.text_encoders` + `text_enc.<id>.*` arrays),
//! enabling single-file raw-text tabular prediction across Rust, Python, C, WASM, iOS, and Android.

use crate::bpe::ModernBertTokenizer;
use crate::format::{Array, ArrayData};
use crate::kernels::{self, I8Kernel, PANEL};
use crate::net::Mode;
use crate::{err, Result};
use serde_json::Value as Json;
use std::collections::BTreeMap;
use std::sync::Arc;

pub const STANDALONE_FORMAT: &str = "tfp-text-enc-v1";
pub const MANIFEST_KEY: &str = "text_encoders";

pub fn is_text_enc_array(name: &str) -> bool {
    name.starts_with("text_enc.")
}

#[derive(Clone, Debug)]
pub struct TextEncoderConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub local_attention: usize,
    pub global_attn_every_n_layers: usize,
    pub local_rope_theta: f32,
    pub global_rope_theta: f32,
    pub norm_eps: f32,
    /// "cls" or "mean_cls"
    pub dense_pool: String,
    pub dense_dim: usize,
    pub colbert_dim: usize,
    pub has_svd_vocab: bool,
    pub svd_rank: usize,
    pub max_tokens: usize,
    /// Optional overlapping chunk stride (>0 enables multi-chunk pooling for documents longer than `max_tokens`).
    pub chunk_stride: usize,
    /// Max chunks to evaluate when chunking long documents (default 8).
    pub max_chunks: usize,
    /// Optional Matryoshka output slice (`0` = keep full `dense_dim`; e.g. `128` or `256` re-L2-normalized).
    pub mrl_dim: usize,
}

impl TextEncoderConfig {
    pub fn from_json(v: &Json) -> Result<Self> {
        let u = |k: &str| -> Result<usize> {
            v.get(k)
                .and_then(Json::as_u64)
                .map(|x| x as usize)
                .ok_or_else(|| err(format!("text_enc config lacks {k}")))
        };
        let f = |k: &str, def: f32| -> f32 { v.get(k).and_then(Json::as_f64).map(|x| x as f32).unwrap_or(def) };
        let hidden_size = u("hidden_size")?;
        let num_attention_heads = u("num_attention_heads")?;
        let vocab_size = u("vocab_size")?;
        let dense_dim = u("dense_dim")?;
        let dense_pool = v.get("dense_pool").and_then(Json::as_str).unwrap_or("mean_cls").to_string();
        let mrl_dim = v.get("mrl_dim").and_then(Json::as_u64).unwrap_or(0) as usize;
        if hidden_size == 0 || num_attention_heads == 0 || hidden_size % num_attention_heads != 0 {
            return Err(err("text_enc: invalid hidden_size / num_attention_heads"));
        }
        if vocab_size == 0 || dense_dim == 0 {
            return Err(err("text_enc: invalid vocab_size / dense_dim"));
        }
        if dense_pool == "cls" && dense_dim > hidden_size {
            return Err(err("text_enc: cls dense_dim exceeds hidden_size"));
        }
        if mrl_dim > dense_dim {
            return Err(err("text_enc: mrl_dim exceeds dense_dim"));
        }
        Ok(Self {
            hidden_size,
            num_hidden_layers: u("num_hidden_layers")?,
            num_attention_heads,
            intermediate_size: u("intermediate_size")?,
            vocab_size,
            local_attention: v.get("local_attention").and_then(Json::as_u64).unwrap_or(128) as usize,
            global_attn_every_n_layers: v.get("global_attn_every_n_layers").and_then(Json::as_u64).unwrap_or(3).max(1) as usize,
            local_rope_theta: f("local_rope_theta", 10_000.0),
            global_rope_theta: f("global_rope_theta", 160_000.0),
            norm_eps: f("norm_eps", 1e-5),
            dense_pool,
            dense_dim,
            colbert_dim: v.get("colbert_dim").and_then(Json::as_u64).unwrap_or(0) as usize,
            has_svd_vocab: v.get("has_svd_vocab").and_then(Json::as_bool).unwrap_or(false),
            svd_rank: v.get("svd_rank").and_then(Json::as_u64).unwrap_or(0) as usize,
            max_tokens: v.get("max_tokens").and_then(Json::as_u64).unwrap_or(512) as usize,
            chunk_stride: v.get("chunk_stride").and_then(Json::as_u64).unwrap_or(0) as usize,
            max_chunks: v.get("max_chunks").and_then(Json::as_u64).unwrap_or(8).max(1) as usize,
            mrl_dim,
        })
    }
}

/// Execution precision mode for linear projections inside `TextEncoder`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncExecMode {
    /// Bit-exact W8A32 using `tfp-rt::kernels::gemm_i8w` (NEON / AVX2 / AVX-512 / WASM SIMD128).
    Int8Resident,
    /// Hybrid W8A8 SDOT/AVX2/SIMD128 on LayerNorm-bounded projections (`Wqkv`, `Wo`, `Wi`) + W8A32 `Int8Resident`
    /// on `w_mlp_o` for deep (>12L) encoders.
    Int8Fast,
    /// Pure W8A8 SDOT/AVX2/SIMD128 on all `i8` projections.
    Int8Sdot,
}

impl From<Mode> for EncExecMode {
    fn from(m: Mode) -> Self {
        match m {
            Mode::Int8Computed => EncExecMode::Int8Fast,
            Mode::F32 | Mode::Int8Unpacked | Mode::Int8Resident => EncExecMode::Int8Resident,
        }
    }
}

enum Weight {
    F32 {
        rows: usize,
        cols: usize,
        packed: Vec<f32>,
        zero_bias: Vec<f32>,
        raw: Vec<f32>,
    },
    I8 {
        rows: usize,
        cols: usize,
        in_pad: usize,
        q_row: Vec<i8>,
        #[cfg(target_arch = "aarch64")]
        q_panel: Vec<i8>,
        scale: Vec<f32>,
        packed: Vec<i8>,
        scale_pad: Vec<f32>,
        zero_bias: Vec<f32>,
    },
    U4 {
        rows: usize,
        cols: usize,
        gs: usize,
        packed: Vec<u8>,
        scale: Vec<f32>,
    },
}

#[cfg(target_arch = "aarch64")]
mod aarch64_sdot {
    use std::arch::aarch64::*;
    use std::arch::asm;

    #[inline(always)]
    unsafe fn sdot(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
        let mut acc = acc;
        asm!("sdot {0:v}.4s, {1:v}.16b, {2:v}.16b", inout(vreg) acc, in(vreg) a, in(vreg) b,
             options(pure, nomem, nostack));
        acc
    }

    /// Reduces 4 horizontal int32x4 accumulators into a single float32x4 vector using pairwise NEON adds.
    #[inline(always)]
    unsafe fn hsum4_to_f32(a0: int32x4_t, a1: int32x4_t, a2: int32x4_t, a3: int32x4_t) -> float32x4_t {
        let p01 = vpaddq_s32(a0, a1);
        let p23 = vpaddq_s32(a2, a3);
        vcvtq_f32_s32(vpaddq_s32(p01, p23))
    }

    /// Packs `[rows, in_pad]` row-major i8 weights into contiguous 4-row x 16-byte cache-line panels
    /// `[ceil(rows/4), in_pad/16, 64]` so the SDOT kernel reads ONE sequential cache-line stream!
    pub fn pack_sdot_panels(q_row: &[i8], rows: usize, in_pad: usize) -> Vec<i8> {
        let nb_j = rows.div_ceil(4);
        let nb_k = in_pad / 16;
        let mut out = vec![0i8; nb_j * nb_k * 64];
        for bj in 0..nb_j {
            let j0 = bj * 4;
            for bk in 0..nb_k {
                let k0 = bk * 16;
                let dst_base = (bj * nb_k + bk) * 64;
                for c in 0..4 {
                    let j = j0 + c;
                    if j < rows {
                        let src = &q_row[j * in_pad + k0..j * in_pad + k0 + 16];
                        out[dst_base + c * 16..dst_base + (c + 1) * 16].copy_from_slice(src);
                    }
                }
            }
        }
        out
    }

    /// L1-tiled 4x4 SDOT W8A8 GEMM over contiguous 64-byte cache-line weight panels!
    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn gemm_i8_sdot_packed(
        qx: &[i8],
        sx: &[f32],
        n: usize,
        in_pad: usize,
        q_panel: &[i8],
        sw: &[f32],
        out: usize,
        y: &mut [f32],
        ldy: usize,
    ) {
        const J_TILE: usize = 64;
        let nb_k = in_pad / 16;
        let panel_stride = nb_k * 64;
        let mut j0 = 0usize;
        while j0 < out {
            let j_end = (j0 + J_TILE).min(out);
            let mut r = 0usize;
            while r + 4 <= n {
                let px0 = qx.as_ptr().add(r * in_pad);
                let px1 = qx.as_ptr().add((r + 1) * in_pad);
                let px2 = qx.as_ptr().add((r + 2) * in_pad);
                let px3 = qx.as_ptr().add((r + 3) * in_pad);
                let sx0 = vdupq_n_f32(sx[r]);
                let sx1 = vdupq_n_f32(sx[r + 1]);
                let sx2 = vdupq_n_f32(sx[r + 2]);
                let sx3 = vdupq_n_f32(sx[r + 3]);
                let mut j = j0;
                while j + 4 <= j_end {
                    let mut pw = q_panel.as_ptr().add((j / 4) * panel_stride);
                    let mut a00 = vdupq_n_s32(0);
                    let mut a01 = vdupq_n_s32(0);
                    let mut a02 = vdupq_n_s32(0);
                    let mut a03 = vdupq_n_s32(0);
                    let mut a10 = vdupq_n_s32(0);
                    let mut a11 = vdupq_n_s32(0);
                    let mut a12 = vdupq_n_s32(0);
                    let mut a13 = vdupq_n_s32(0);
                    let mut a20 = vdupq_n_s32(0);
                    let mut a21 = vdupq_n_s32(0);
                    let mut a22 = vdupq_n_s32(0);
                    let mut a23 = vdupq_n_s32(0);
                    let mut a30 = vdupq_n_s32(0);
                    let mut a31 = vdupq_n_s32(0);
                    let mut a32 = vdupq_n_s32(0);
                    let mut a33 = vdupq_n_s32(0);
                    let mut k = 0usize;
                    while k < in_pad {
                        let w0 = vld1q_s8(pw);
                        let w1 = vld1q_s8(pw.add(16));
                        let w2 = vld1q_s8(pw.add(32));
                        let w3 = vld1q_s8(pw.add(48));
                        pw = pw.add(64);
                        let x0 = vld1q_s8(px0.add(k));
                        a00 = sdot(a00, w0, x0);
                        a01 = sdot(a01, w1, x0);
                        a02 = sdot(a02, w2, x0);
                        a03 = sdot(a03, w3, x0);
                        let x1 = vld1q_s8(px1.add(k));
                        a10 = sdot(a10, w0, x1);
                        a11 = sdot(a11, w1, x1);
                        a12 = sdot(a12, w2, x1);
                        a13 = sdot(a13, w3, x1);
                        let x2 = vld1q_s8(px2.add(k));
                        a20 = sdot(a20, w0, x2);
                        a21 = sdot(a21, w1, x2);
                        a22 = sdot(a22, w2, x2);
                        a23 = sdot(a23, w3, x2);
                        let x3 = vld1q_s8(px3.add(k));
                        a30 = sdot(a30, w0, x3);
                        a31 = sdot(a31, w1, x3);
                        a32 = sdot(a32, w2, x3);
                        a33 = sdot(a33, w3, x3);
                        k += 16;
                    }
                    let swv = vld1q_f32(sw.as_ptr().add(j));
                    vst1q_f32(y.as_mut_ptr().add(r * ldy + j), vmulq_f32(hsum4_to_f32(a00, a01, a02, a03), vmulq_f32(sx0, swv)));
                    vst1q_f32(y.as_mut_ptr().add((r + 1) * ldy + j), vmulq_f32(hsum4_to_f32(a10, a11, a12, a13), vmulq_f32(sx1, swv)));
                    vst1q_f32(y.as_mut_ptr().add((r + 2) * ldy + j), vmulq_f32(hsum4_to_f32(a20, a21, a22, a23), vmulq_f32(sx2, swv)));
                    vst1q_f32(y.as_mut_ptr().add((r + 3) * ldy + j), vmulq_f32(hsum4_to_f32(a30, a31, a32, a33), vmulq_f32(sx3, swv)));
                    j += 4;
                }
                if j < j_end {
                    let rem = j_end - j;
                    let mut pw = q_panel.as_ptr().add((j / 4) * panel_stride);
                    let mut a = [[vdupq_n_s32(0); 4]; 4];
                    let mut k = 0usize;
                    while k < in_pad {
                        let wv = [vld1q_s8(pw), vld1q_s8(pw.add(16)), vld1q_s8(pw.add(32)), vld1q_s8(pw.add(48))];
                        pw = pw.add(64);
                        let xv = [vld1q_s8(px0.add(k)), vld1q_s8(px1.add(k)), vld1q_s8(px2.add(k)), vld1q_s8(px3.add(k))];
                        for ri in 0..4 {
                            for cj in 0..rem {
                                a[ri][cj] = sdot(a[ri][cj], wv[cj], xv[ri]);
                            }
                        }
                        k += 16;
                    }
                    for ri in 0..4 {
                        for cj in 0..rem {
                            *y.as_mut_ptr().add((r + ri) * ldy + j + cj) =
                                (vaddvq_s32(a[ri][cj]) as f32) * sx[r + ri] * sw[j + cj];
                        }
                    }
                }
                r += 4;
            }
            while r < n {
                let px = qx.as_ptr().add(r * in_pad);
                let sx_i = sx[r];
                let sx_v = vdupq_n_f32(sx_i);
                let mut j = j0;
                while j + 4 <= j_end {
                    let mut pw = q_panel.as_ptr().add((j / 4) * panel_stride);
                    let mut a0 = vdupq_n_s32(0);
                    let mut a1 = vdupq_n_s32(0);
                    let mut a2 = vdupq_n_s32(0);
                    let mut a3 = vdupq_n_s32(0);
                    let mut k = 0usize;
                    while k < in_pad {
                        let xv = vld1q_s8(px.add(k));
                        a0 = sdot(a0, vld1q_s8(pw), xv);
                        a1 = sdot(a1, vld1q_s8(pw.add(16)), xv);
                        a2 = sdot(a2, vld1q_s8(pw.add(32)), xv);
                        a3 = sdot(a3, vld1q_s8(pw.add(48)), xv);
                        pw = pw.add(64);
                        k += 16;
                    }
                    let swv = vld1q_f32(sw.as_ptr().add(j));
                    vst1q_f32(y.as_mut_ptr().add(r * ldy + j), vmulq_f32(hsum4_to_f32(a0, a1, a2, a3), vmulq_f32(sx_v, swv)));
                    j += 4;
                }
                if j < j_end {
                    let rem = j_end - j;
                    let mut pw = q_panel.as_ptr().add((j / 4) * panel_stride);
                    let mut a = [vdupq_n_s32(0); 4];
                    let mut k = 0usize;
                    while k < in_pad {
                        let xv = vld1q_s8(px.add(k));
                        for cj in 0..rem {
                            a[cj] = sdot(a[cj], vld1q_s8(pw.add(cj * 16)), xv);
                        }
                        pw = pw.add(64);
                        k += 16;
                    }
                    for cj in 0..rem {
                        *y.as_mut_ptr().add(r * ldy + j + cj) = (vaddvq_s32(a[cj]) as f32) * sx_i * sw[j + cj];
                    }
                }
                r += 1;
            }
            j0 = j_end;
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn quantize_row_i8_neon(src: &[f32], dst: &mut [i8]) -> f32 {
        let cols = src.len();
        let mut vmax0 = vdupq_n_f32(0.0);
        let mut vmax1 = vdupq_n_f32(0.0);
        let mut c = 0usize;
        while c + 8 <= cols {
            vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(src.as_ptr().add(c))));
            vmax1 = vmaxq_f32(vmax1, vabsq_f32(vld1q_f32(src.as_ptr().add(c + 4))));
            c += 8;
        }
        let mut amax = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
        while c < cols {
            amax = amax.max(src[c].abs());
            c += 1;
        }
        if amax == 0.0 {
            dst.fill(0);
            return 0.0;
        }
        let inv = 127.0f32 / amax;
        let vinv = vdupq_n_f32(inv);
        let vlo = vdupq_n_f32(-127.0);
        let vhi = vdupq_n_f32(127.0);
        let mut i = 0usize;
        while i + 16 <= cols {
            let q0 = vcvtq_s32_f32(vrndnq_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(src.as_ptr().add(i)), vinv), vlo), vhi)));
            let q1 = vcvtq_s32_f32(vrndnq_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(src.as_ptr().add(i + 4)), vinv), vlo), vhi)));
            let q2 = vcvtq_s32_f32(vrndnq_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(src.as_ptr().add(i + 8)), vinv), vlo), vhi)));
            let q3 = vcvtq_s32_f32(vrndnq_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(src.as_ptr().add(i + 12)), vinv), vlo), vhi)));
            let p01 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
            let p23 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
            let b16 = vcombine_s8(vqmovn_s16(p01), vqmovn_s16(p23));
            vst1q_s8(dst.as_mut_ptr().add(i), b16);
            i += 16;
        }
        while i < cols {
            dst[i] = (src[i] * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
            i += 1;
        }
        if dst.len() > cols {
            dst[cols..].fill(0);
        }
        amax / 127.0f32
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn dot_f32_neon(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len();
        let mut s0 = vdupq_n_f32(0.0);
        let mut s1 = vdupq_n_f32(0.0);
        let mut s2 = vdupq_n_f32(0.0);
        let mut s3 = vdupq_n_f32(0.0);
        let mut i = 0usize;
        while i + 16 <= n {
            s0 = vfmaq_f32(s0, vld1q_f32(a.as_ptr().add(i)), vld1q_f32(b.as_ptr().add(i)));
            s1 = vfmaq_f32(s1, vld1q_f32(a.as_ptr().add(i + 4)), vld1q_f32(b.as_ptr().add(i + 4)));
            s2 = vfmaq_f32(s2, vld1q_f32(a.as_ptr().add(i + 8)), vld1q_f32(b.as_ptr().add(i + 8)));
            s3 = vfmaq_f32(s3, vld1q_f32(a.as_ptr().add(i + 12)), vld1q_f32(b.as_ptr().add(i + 12)));
            i += 16;
        }
        let mut sum = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
        while i < n {
            sum += a[i] * b[i];
            i += 1;
        }
        sum
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn axpy_f32_neon(dst: &mut [f32], w: f32, src: &[f32]) {
        let n = dst.len();
        let vw = vdupq_n_f32(w);
        let mut i = 0usize;
        while i + 16 <= n {
            let d0 = vfmaq_f32(vld1q_f32(dst.as_ptr().add(i)), vw, vld1q_f32(src.as_ptr().add(i)));
            let d1 = vfmaq_f32(vld1q_f32(dst.as_ptr().add(i + 4)), vw, vld1q_f32(src.as_ptr().add(i + 4)));
            let d2 = vfmaq_f32(vld1q_f32(dst.as_ptr().add(i + 8)), vw, vld1q_f32(src.as_ptr().add(i + 8)));
            let d3 = vfmaq_f32(vld1q_f32(dst.as_ptr().add(i + 12)), vw, vld1q_f32(src.as_ptr().add(i + 12)));
            vst1q_f32(dst.as_mut_ptr().add(i), d0);
            vst1q_f32(dst.as_mut_ptr().add(i + 4), d1);
            vst1q_f32(dst.as_mut_ptr().add(i + 8), d2);
            vst1q_f32(dst.as_mut_ptr().add(i + 12), d3);
            i += 16;
        }
        while i < n {
            dst[i] += w * src[i];
            i += 1;
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn layer_norm_no_bias_neon(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
        let n = x.len();
        let mut s0 = vdupq_n_f32(0.0);
        let mut s1 = vdupq_n_f32(0.0);
        let mut i = 0usize;
        while i + 8 <= n {
            s0 = vaddq_f32(s0, vld1q_f32(x.as_ptr().add(i)));
            s1 = vaddq_f32(s1, vld1q_f32(x.as_ptr().add(i + 4)));
            i += 8;
        }
        let mut sum = vaddvq_f32(vaddq_f32(s0, s1));
        while i < n {
            sum += x[i];
            i += 1;
        }
        let mean = sum / (n as f32);
        let vmean = vdupq_n_f32(mean);
        let mut v0 = vdupq_n_f32(0.0);
        let mut v1 = vdupq_n_f32(0.0);
        let mut j = 0usize;
        while j + 8 <= n {
            let d0 = vsubq_f32(vld1q_f32(x.as_ptr().add(j)), vmean);
            let d1 = vsubq_f32(vld1q_f32(x.as_ptr().add(j + 4)), vmean);
            v0 = vfmaq_f32(v0, d0, d0);
            v1 = vfmaq_f32(v1, d1, d1);
            j += 8;
        }
        let mut var = vaddvq_f32(vaddq_f32(v0, v1));
        while j < n {
            let d = x[j] - mean;
            var += d * d;
            j += 1;
        }
        let inv = 1.0f32 / (var / (n as f32) + eps).sqrt();
        let vinv = vdupq_n_f32(inv);
        let mut k = 0usize;
        while k + 8 <= n {
            let d0 = vsubq_f32(vld1q_f32(x.as_ptr().add(k)), vmean);
            let d1 = vsubq_f32(vld1q_f32(x.as_ptr().add(k + 4)), vmean);
            let y0 = vmulq_f32(vmulq_f32(d0, vinv), vld1q_f32(w.as_ptr().add(k)));
            let y1 = vmulq_f32(vmulq_f32(d1, vinv), vld1q_f32(w.as_ptr().add(k + 4)));
            vst1q_f32(out.as_mut_ptr().add(k), y0);
            vst1q_f32(out.as_mut_ptr().add(k + 4), y1);
            k += 8;
        }
        while k < n {
            out[k] = (x[k] - mean) * inv * w[k];
            k += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86_avx2_i8 {
    use std::arch::x86_64::*;

    /// L1-tiled 4x4 register-blocked W8A8 integer GEMM using AVX2 (`_mm256_maddubs_epi16` + `_mm256_madd_epi16`).
    /// Clamped weights in `[-127, 127]` ensure `_mm256_abs_epi8(w)` is exact unsigned in `[0, 127]`.
    #[target_feature(enable = "avx2")]
    pub unsafe fn gemm_i8_avx2(
        qx: &[i8],
        sx: &[f32],
        n: usize,
        in_pad: usize,
        q_row: &[i8],
        sw: &[f32],
        out: usize,
        y: &mut [f32],
        ldy: usize,
    ) {
        const J_TILE: usize = 64;
        let ones16 = _mm256_set1_epi16(1);
        let hsum = |v: __m256i| -> i32 {
            let hi = _mm256_extracti128_si256(v, 1);
            let lo = _mm256_castsi256_si128(v);
            let s1 = _mm_add_epi32(lo, hi);
            let s2 = _mm_hadd_epi32(s1, s1);
            let s3 = _mm_hadd_epi32(s2, s2);
            _mm_cvtsi128_si32(s3)
        };
        let mut j0 = 0usize;
        while j0 < out {
            let j_end = (j0 + J_TILE).min(out);
            let mut r = 0usize;
            while r + 4 <= n {
                let px = [
                    qx.as_ptr().add(r * in_pad),
                    qx.as_ptr().add((r + 1) * in_pad),
                    qx.as_ptr().add((r + 2) * in_pad),
                    qx.as_ptr().add((r + 3) * in_pad),
                ];
                let sxr = [sx[r], sx[r + 1], sx[r + 2], sx[r + 3]];
                let mut j = j0;
                while j + 4 <= j_end {
                    let pw = [
                        q_row.as_ptr().add(j * in_pad),
                        q_row.as_ptr().add((j + 1) * in_pad),
                        q_row.as_ptr().add((j + 2) * in_pad),
                        q_row.as_ptr().add((j + 3) * in_pad),
                    ];
                    let mut a = [[_mm256_setzero_si256(); 4]; 4];
                    let mut k = 0usize;
                    while k + 32 <= in_pad {
                        let wv = [
                            _mm256_loadu_si256(pw[0].add(k) as *const __m256i),
                            _mm256_loadu_si256(pw[1].add(k) as *const __m256i),
                            _mm256_loadu_si256(pw[2].add(k) as *const __m256i),
                            _mm256_loadu_si256(pw[3].add(k) as *const __m256i),
                        ];
                        let aw = [
                            _mm256_abs_epi8(wv[0]),
                            _mm256_abs_epi8(wv[1]),
                            _mm256_abs_epi8(wv[2]),
                            _mm256_abs_epi8(wv[3]),
                        ];
                        for ri in 0..4 {
                            let xv = _mm256_loadu_si256(px[ri].add(k) as *const __m256i);
                            for cj in 0..4 {
                                let p16 = _mm256_maddubs_epi16(aw[cj], _mm256_sign_epi8(xv, wv[cj]));
                                a[ri][cj] = _mm256_add_epi32(a[ri][cj], _mm256_madd_epi16(p16, ones16));
                            }
                        }
                        k += 32;
                    }
                    let swj = [sw[j], sw[j + 1], sw[j + 2], sw[j + 3]];
                    for ri in 0..4 {
                        let row_out = y.as_mut_ptr().add((r + ri) * ldy + j);
                        let sxi = sxr[ri];
                        for cj in 0..4 {
                            *row_out.add(cj) = (hsum(a[ri][cj]) as f32) * sxi * swj[cj];
                        }
                    }
                    j += 4;
                }
                while j < j_end {
                    let pw = q_row.as_ptr().add(j * in_pad);
                    let mut a = [_mm256_setzero_si256(); 4];
                    let mut k = 0usize;
                    while k + 32 <= in_pad {
                        let wv = _mm256_loadu_si256(pw.add(k) as *const __m256i);
                        let aw = _mm256_abs_epi8(wv);
                        for ri in 0..4 {
                            let xv = _mm256_loadu_si256(px[ri].add(k) as *const __m256i);
                            let p16 = _mm256_maddubs_epi16(aw, _mm256_sign_epi8(xv, wv));
                            a[ri] = _mm256_add_epi32(a[ri], _mm256_madd_epi16(p16, ones16));
                        }
                        k += 32;
                    }
                    let sw_j = sw[j];
                    for ri in 0..4 {
                        *y.as_mut_ptr().add((r + ri) * ldy + j) = (hsum(a[ri]) as f32) * sxr[ri] * sw_j;
                    }
                    j += 1;
                }
                r += 4;
            }
            while r < n {
                let px = qx.as_ptr().add(r * in_pad);
                let sx_i = sx[r];
                for j in j0..j_end {
                    let pw = q_row.as_ptr().add(j * in_pad);
                    let mut acc = _mm256_setzero_si256();
                    let mut k = 0usize;
                    while k + 32 <= in_pad {
                        let xv = _mm256_loadu_si256(px.add(k) as *const __m256i);
                        let wv = _mm256_loadu_si256(pw.add(k) as *const __m256i);
                        let p16 = _mm256_maddubs_epi16(_mm256_abs_epi8(wv), _mm256_sign_epi8(xv, wv));
                        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p16, ones16));
                        k += 32;
                    }
                    *y.as_mut_ptr().add(r * ldy + j) = (hsum(acc) as f32) * sx_i * sw[j];
                }
                r += 1;
            }
            j0 = j_end;
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm_simd_i8 {
    use core::arch::wasm32::*;

    pub unsafe fn gemm_i8_wasm(
        qx: &[i8],
        sx: &[f32],
        n: usize,
        in_pad: usize,
        q_row: &[i8],
        sw: &[f32],
        out: usize,
        y: &mut [f32],
        ldy: usize,
    ) {
        for r in 0..n {
            let px = qx.as_ptr().add(r * in_pad);
            let sx_i = sx[r];
            for j in 0..out {
                let pw = q_row.as_ptr().add(j * in_pad);
                let mut acc = i32x4_splat(0);
                let mut k = 0usize;
                while k + 16 <= in_pad {
                    let xv = v128_load(px.add(k) as *const v128);
                    let wv = v128_load(pw.add(k) as *const v128);
                    let xl = i16x8_extend_low_i8x16(xv);
                    let wl = i16x8_extend_low_i8x16(wv);
                    let xh = i16x8_extend_high_i8x16(xv);
                    let wh = i16x8_extend_high_i8x16(wv);
                    acc = i32x4_add(acc, i32x4_dot_i16x8(xl, wl));
                    acc = i32x4_add(acc, i32x4_dot_i16x8(xh, wh));
                    k += 16;
                }
                let total = i32x4_extract_lane::<0>(acc)
                    + i32x4_extract_lane::<1>(acc)
                    + i32x4_extract_lane::<2>(acc)
                    + i32x4_extract_lane::<3>(acc);
                *y.as_mut_ptr().add(r * ldy + j) = (total as f32) * sx_i * sw[j];
            }
        }
    }
}

#[allow(dead_code)]
fn quantize_rows_i8(x: &[f32], n: usize, cols: usize, in_pad: usize, qx: &mut Vec<i8>, sx: &mut Vec<f32>) {
    qx.resize(n * in_pad, 0);
    sx.resize(n, 0.0);
    for r in 0..n {
        let src = &x[r * cols..(r + 1) * cols];
        let dst = &mut qx[r * in_pad..(r + 1) * in_pad];
        #[cfg(target_arch = "aarch64")]
        {
            sx[r] = unsafe { aarch64_sdot::quantize_row_i8_neon(src, dst) };
            continue;
        }
        #[allow(unreachable_code)]
        {
            let mut amax = 0.0f32;
            for &v in src {
                amax = amax.max(v.abs());
            }
            if amax == 0.0 {
                dst.fill(0);
                sx[r] = 0.0;
            } else {
                let inv = 127.0f32 / amax;
                for c in 0..cols {
                    dst[c] = (src[c] * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
                }
                if in_pad > cols {
                    dst[cols..in_pad].fill(0);
                }
                sx[r] = amax / 127.0f32;
            }
        }
    }
}

impl Weight {
    fn from_array(a: &Array, pack_for_gemm: bool) -> Result<Self> {
        match &a.data {
            ArrayData::F32(v) => {
                if a.shape.len() == 2 && pack_for_gemm {
                    let (rows, cols) = (a.shape[0], a.shape[1]);
                    let out_pad = rows.div_ceil(PANEL) * PANEL;
                    Ok(Weight::F32 {
                        rows,
                        cols,
                        packed: kernels::pack_f32(v, rows, cols),
                        zero_bias: vec![0.0; out_pad],
                        raw: Vec::new(),
                    })
                } else {
                    let cols = *a.shape.last().unwrap_or(&1);
                    let rows = v.len() / cols.max(1);
                    Ok(Weight::F32 { rows, cols, packed: Vec::new(), zero_bias: Vec::new(), raw: v.clone() })
                }
            }
            ArrayData::I8 { q, scale } => {
                if a.shape.len() != 2 {
                    return Err(err("text_enc: i8 weight must be 2D"));
                }
                let (rows, cols) = (a.shape[0], a.shape[1]);
                let in_pad = cols.div_ceil(32) * 32;
                let build_q_row = || {
                    let mut buf = vec![0i8; rows * in_pad];
                    for r in 0..rows {
                        for c in 0..cols {
                            // Clamp -128 -> -127 so x86 AVX2 `_mm256_abs_epi8` never overflows signed i8!
                            buf[r * in_pad + c] = q[r * cols + c].max(-127);
                        }
                    }
                    buf
                };
                #[cfg(target_arch = "aarch64")]
                let (q_row, q_panel) = if pack_for_gemm {
                    let tmp = build_q_row();
                    let panel = aarch64_sdot::pack_sdot_panels(&tmp, rows, in_pad);
                    (Vec::new(), panel)
                } else {
                    (build_q_row(), Vec::new())
                };
                #[cfg(all(
                    not(target_arch = "aarch64"),
                    any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128"))
                ))]
                let q_row = build_q_row();
                #[cfg(not(any(
                    target_arch = "aarch64",
                    target_arch = "x86_64",
                    all(target_arch = "wasm32", target_feature = "simd128")
                )))]
                let q_row = if !pack_for_gemm { build_q_row() } else { Vec::new() };

                let (packed, scale_pad, zero_bias) = if pack_for_gemm {
                    let (p, sp) = kernels::pack_i8(q, scale, rows, cols);
                    let out_pad = sp.len();
                    (p, sp, vec![0.0f32; out_pad])
                } else {
                    (Vec::new(), Vec::new(), Vec::new())
                };
                Ok(Weight::I8 {
                    rows,
                    cols,
                    in_pad,
                    q_row,
                    #[cfg(target_arch = "aarch64")]
                    q_panel,
                    scale: scale.clone(),
                    packed,
                    scale_pad,
                    zero_bias,
                })
            }
            ArrayData::U4 { packed, scale, group_size } => {
                if a.shape.len() != 2 {
                    return Err(err("text_enc: u4 weight must be 2D"));
                }
                Ok(Weight::U4 {
                    rows: a.shape[0],
                    cols: a.shape[1],
                    gs: *group_size,
                    packed: packed.clone(),
                    scale: scale.clone(),
                })
            }
            _ => Err(err("text_enc: unsupported weight array dtype")),
        }
    }

    #[inline]
    fn lookup_row(&self, r: usize, out: &mut [f32]) {
        match self {
            Weight::F32 { cols, raw, .. } => {
                out.copy_from_slice(&raw[r * cols..(r + 1) * cols]);
            }
            Weight::I8 { cols, in_pad, q_row, scale, .. } => {
                let sc = scale[r];
                let row = &q_row[r * in_pad..r * in_pad + cols];
                for c in 0..*cols {
                    out[c] = row[c] as f32 * sc;
                }
            }
            Weight::U4 { cols, gs, packed, scale, .. } => {
                let half = cols / 2;
                let ng = cols / gs;
                let prow = &packed[r * half..(r + 1) * half];
                let srow = &scale[r * ng..(r + 1) * ng];
                for g in 0..ng {
                    let sc = srow[g];
                    let c0 = g * gs;
                    let b0 = c0 / 2;
                    let nb = gs / 2;
                    for j in 0..nb {
                        let byte = prow[b0 + j];
                        let hi = ((byte >> 4) as i32 - 8) as f32;
                        let lo = ((byte & 0x0F) as i32 - 8) as f32;
                        out[c0 + 2 * j] = hi * sc;
                        out[c0 + 2 * j + 1] = lo * sc;
                    }
                }
            }
        }
    }

    /// Batched GEMM `Y[n, rows] = X[n, cols] @ W^T[rows, cols]` powered directly by `tfp-rt::kernels`!
    #[allow(clippy::too_many_arguments)]
    fn matmul(
        &self,
        kernel: I8Kernel,
        x: &[f32],
        n: usize,
        out: &mut [f32],
        use_sdot: bool,
        pad_out: &mut Vec<f32>,
        qx: &mut Vec<i8>,
        sx: &mut Vec<f32>,
    ) {
        match self {
            Weight::F32 { rows, cols, packed, zero_bias, .. } => {
                let out_pad = zero_bias.len();
                if out_pad == *rows {
                    kernels::gemm_f32(kernel, x, *cols, n, *cols, packed, zero_bias, out, *rows);
                } else {
                    pad_out.resize(n * out_pad, 0.0);
                    kernels::gemm_f32(kernel, x, *cols, n, *cols, packed, zero_bias, pad_out, out_pad);
                    for t in 0..n {
                        out[t * rows..(t + 1) * rows].copy_from_slice(&pad_out[t * out_pad..t * out_pad + rows]);
                    }
                }
            }
            Weight::I8 {
                rows,
                cols,
                in_pad,
                q_row,
                #[cfg(target_arch = "aarch64")]
                q_panel,
                scale,
                packed,
                scale_pad,
                zero_bias,
            } => {
                #[cfg(target_arch = "aarch64")]
                if use_sdot && kernel == I8Kernel::Sdot {
                    quantize_rows_i8(x, n, *cols, *in_pad, qx, sx);
                    unsafe {
                        aarch64_sdot::gemm_i8_sdot_packed(qx, sx, n, *in_pad, q_panel, scale, *rows, out, *rows);
                    }
                    return;
                }
                #[cfg(target_arch = "x86_64")]
                if use_sdot && std::arch::is_x86_feature_detected!("avx2") {
                    quantize_rows_i8(x, n, *cols, *in_pad, qx, sx);
                    unsafe {
                        x86_avx2_i8::gemm_i8_avx2(qx, sx, n, *in_pad, q_row, scale, *rows, out, *rows);
                    }
                    return;
                }
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                if use_sdot {
                    quantize_rows_i8(x, n, *cols, *in_pad, qx, sx);
                    unsafe {
                        wasm_simd_i8::gemm_i8_wasm(qx, sx, n, *in_pad, q_row, scale, *rows, out, *rows);
                    }
                    return;
                }
                let _ = (use_sdot, in_pad, q_row, scale, qx, sx);
                let out_pad = zero_bias.len();
                if out_pad == *rows {
                    kernels::gemm_i8w(kernel, x, *cols, n, *cols, packed, scale_pad, zero_bias, out, *rows);
                } else {
                    pad_out.resize(n * out_pad, 0.0);
                    kernels::gemm_i8w(kernel, x, *cols, n, *cols, packed, scale_pad, zero_bias, pad_out, out_pad);
                    for t in 0..n {
                        out[t * rows..(t + 1) * rows].copy_from_slice(&pad_out[t * out_pad..t * out_pad + rows]);
                    }
                }
            }
            Weight::U4 { rows, cols, gs, packed, scale } => {
                let half = cols / 2;
                let ng = cols / gs;
                let nb = gs / 2;
                for t in 0..n {
                    let xt = &x[t * cols..(t + 1) * cols];
                    let yt = &mut out[t * rows..(t + 1) * rows];
                    for r in 0..*rows {
                        let prow = &packed[r * half..(r + 1) * half];
                        let srow = &scale[r * ng..(r + 1) * ng];
                        let mut total = 0.0f32;
                        for g in 0..ng {
                            let c0 = g * gs;
                            let b0 = c0 / 2;
                            let mut gacc = 0.0f32;
                            for j in 0..nb {
                                let byte = prow[b0 + j];
                                let hi = ((byte >> 4) as i32 - 8) as f32;
                                let lo = ((byte & 0x0F) as i32 - 8) as f32;
                                gacc += hi * xt[c0 + 2 * j] + lo * xt[c0 + 2 * j + 1];
                            }
                            total += gacc * srow[g];
                        }
                        yt[r] = total;
                    }
                }
            }
        }
    }
}

struct LayerWeights {
    attn_norm: Option<Vec<f32>>,
    wqkv: Weight,
    wo: Weight,
    mlp_norm: Vec<f32>,
    wi: Weight,
    w_mlp_o: Weight,
}

#[derive(Clone, Debug)]
pub struct DualOutput {
    pub dense: Vec<f32>,
    pub colbert: Vec<f32>,
    pub gates: Vec<f32>,
    pub seq_len: usize,
    pub colbert_dim: usize,
}

#[derive(Default)]
struct EncScratch {
    pad_out: Vec<f32>,
    qx: Vec<i8>,
    sx: Vec<f32>,
    hidden: Vec<f32>,
    raw_emb: Vec<f32>,
    svd_all: Vec<f32>,
    norm_buf: Vec<f32>,
    qkv_all: Vec<f32>,
    q_hm: Vec<f32>,
    k_hm: Vec<f32>,
    v_hm: Vec<f32>,
    attn_cat: Vec<f32>,
    out_all: Vec<f32>,
    scores: Vec<f32>,
    wi_all: Vec<f32>,
    glu_all: Vec<f32>,
    cat: Vec<f32>,
    cat_n: Vec<f32>,
}

thread_local! {
    static ENC_SCRATCH: std::cell::RefCell<EncScratch> = std::cell::RefCell::new(EncScratch::default());
}

pub struct TextEncoder {
    pub cfg: TextEncoderConfig,
    pub mode: EncExecMode,
    kernel: I8Kernel,
    tokenizer: Option<ModernBertTokenizer>,
    tok_emb: Weight,
    svd_proj: Option<Weight>,
    emb_norm: Vec<f32>,
    layers: Vec<LayerWeights>,
    final_norm: Vec<f32>,
    dense_norm: Option<Vec<f32>>,
    dense_head: Option<Weight>,
    colbert_head: Option<Weight>,
    token_gate_w: Option<Vec<f32>>,
    token_gate_b: f32,
    rope_len: usize,
    cos_loc: Vec<f32>,
    sin_loc: Vec<f32>,
    cos_glb: Vec<f32>,
    sin_glb: Vec<f32>,
}

#[inline]
fn layer_norm_no_bias(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { aarch64_sdot::layer_norm_no_bias_neon(x, w, eps, out) };
        return;
    }
    #[allow(unreachable_code)]
    {
        let n = x.len() as f32;
        let mut sum = 0.0f32;
        for &v in x {
            sum += v;
        }
        let mean = sum / n;
        let mut var = 0.0f32;
        for &v in x {
            let d = v - mean;
            var += d * d;
        }
        let inv = 1.0f32 / (var / n + eps).sqrt();
        for i in 0..x.len() {
            out[i] = (x[i] - mean) * inv * w[i];
        }
    }
}

#[inline]
fn rms_norm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let inv = 1.0f32 / (ss / x.len() as f32 + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv * w[i];
    }
}

#[inline]
fn l2_normalize(v: &mut [f32]) {
    let mut ss = 0.0f32;
    for &x in v.iter() {
        ss += x * x;
    }
    let inv = 1.0f32 / ss.sqrt().max(1e-9);
    for x in v.iter_mut() {
        *x *= inv;
    }
}

/// Fast branchless IEEE-754 exp(x) for x in [-87, 88] (Cody-Waite range reduction + degree-5 minimax poly, max rel err < 2e-7).
#[inline(always)]
fn fast_exp_f32(x: f32) -> f32 {
    let x = x.clamp(-87.33654f32, 88.72284f32);
    const LOG2E: f32 = 1.4426950408889634;
    const LN2_HI: f32 = 0.693359375;
    const LN2_LO: f32 = -2.12194440e-4;
    let k = (x * LOG2E).round_ties_even();
    let r = (x - k * LN2_HI) - k * LN2_LO;
    let p = 1.0f32
        + r * (1.0f32
            + r * (0.5f32
                + r * (0.16666667f32 + r * (0.041666668f32 + r * 0.008333334f32))));
    let ki = (k as i32 + 127) << 23;
    p * f32::from_bits(ki as u32)
}

#[inline(always)]
fn gelu_exact(x: f32) -> f32 {
    let z = x * std::f32::consts::FRAC_1_SQRT_2;
    let az = z.abs();
    let t = 1.0f32 / (1.0f32 + 0.3275911f32 * az);
    let poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    let erf = (1.0f32 - poly * fast_exp_f32(-az * az)).copysign(z);
    0.5f32 * x * (1.0f32 + erf)
}

#[inline(always)]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        return unsafe { aarch64_sdot::dot_f32_neon(a, b) };
    }
    #[allow(unreachable_code)]
    {
        let mut s = 0.0f32;
        for i in 0..a.len() {
            s += a[i] * b[i];
        }
        s
    }
}

#[inline(always)]
fn axpy_f32(dst: &mut [f32], w: f32, src: &[f32]) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { aarch64_sdot::axpy_f32_neon(dst, w, src) };
        return;
    }
    #[allow(unreachable_code)]
    {
        for i in 0..dst.len() {
            dst[i] += w * src[i];
        }
    }
}

fn build_rope_tables(l_seq: usize, hd: usize, theta: f32) -> (Vec<f32>, Vec<f32>) {
    let half = hd / 2;
    let inv_freq: Vec<f32> = (0..half).map(|i| 1.0f32 / theta.powf((2 * i) as f32 / hd as f32)).collect();
    let mut cos_t = vec![0.0f32; l_seq * half];
    let mut sin_t = vec![0.0f32; l_seq * half];
    for p in 0..l_seq {
        let pf = p as f32;
        for i in 0..half {
            let (s, c) = (pf * inv_freq[i]).sin_cos();
            cos_t[p * half + i] = c;
            sin_t[p * half + i] = s;
        }
    }
    (cos_t, sin_t)
}

#[inline(always)]
fn copy_apply_rope_cached(src: &[f32], dst: &mut [f32], cos_row: &[f32], sin_row: &[f32]) {
    let half = cos_row.len();
    for i in 0..half {
        let c = cos_row[i];
        let s = sin_row[i];
        let x1 = src[i];
        let x2 = src[i + half];
        dst[i] = x1 * c - x2 * s;
        dst[i + half] = x2 * c + x1 * s;
    }
}

impl TextEncoder {
    /// Load a standalone `tfp-text-enc-v1` `.tfpb` encoder from disk.
    pub fn load(path: impl AsRef<std::path::Path>, mode: EncExecMode) -> Result<Self> {
        let bytes = std::fs::read(path.as_ref()).map_err(|e| err(format!("{}: {e}", path.as_ref().display())))?;
        Self::from_bytes(&bytes, mode)
    }

    /// Load a standalone `tfp-text-enc-v1` `.tfpb` encoder from bytes (with CRC32 verification).
    pub fn from_bytes(bytes: &[u8], mode: EncExecMode) -> Result<Self> {
        let f = crate::format::parse(bytes, true)?;
        let fmt = f.manifest.get("format").and_then(Json::as_str).unwrap_or("");
        if fmt != STANDALONE_FORMAT {
            return Err(err(format!("not a {STANDALONE_FORMAT} file: {fmt:?}")));
        }
        let cfg_json = f.manifest.get("config").ok_or_else(|| err("tfp-text-enc-v1 lacks config"))?;
        Self::from_arrays(cfg_json, &f.arrays, "text_enc.", mode)
    }

    /// Build from a named prefix inside a `.tfpb` array map (e.g., `"text_enc.main."` or `"text_enc."`).
    pub fn from_arrays(cfg_json: &Json, arrays: &BTreeMap<String, Array>, prefix: &str, mode: EncExecMode) -> Result<Self> {
        let cfg = TextEncoderConfig::from_json(cfg_json)?;
        let get = |k: &str| -> Option<&Array> { arrays.get(&format!("{prefix}{k}")) };
        let req_f32 = |k: &str| -> Result<Vec<f32>> {
            let a = get(k).ok_or_else(|| err(format!("text_enc missing {prefix}{k}")))?;
            a.to_f32()
        };
        let req_w = |k: &str, pack: bool| -> Result<Weight> {
            let a = get(k).ok_or_else(|| err(format!("text_enc missing {prefix}{k}")))?;
            Weight::from_array(a, pack)
        };

        let tokenizer = match get("tokenizer") {
            Some(a) => {
                let ArrayData::U8(raw) = &a.data else {
                    return Err(err("text_enc tokenizer array must have dtype u8"));
                };
                Some(ModernBertTokenizer::from_json_bytes(raw)?)
            }
            None => None,
        };

        let (tok_emb, svd_proj) = if cfg.has_svd_vocab {
            (
                req_w("backbone.embeddings.tok_embeddings.emb.weight", false)?,
                Some(req_w("backbone.embeddings.tok_embeddings.proj.weight", true)?),
            )
        } else {
            (req_w("backbone.embeddings.tok_embeddings.weight", false)?, None)
        };
        let emb_norm = req_f32("backbone.embeddings.norm.weight")?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let attn_norm = get(&format!("backbone.layers.{l}.attn_norm.weight")).map(|a| a.to_f32()).transpose()?;
            let wqkv = req_w(&format!("backbone.layers.{l}.attn.Wqkv.weight"), true)?;
            let wo = req_w(&format!("backbone.layers.{l}.attn.Wo.weight"), true)?;
            let mlp_norm = req_f32(&format!("backbone.layers.{l}.mlp_norm.weight"))?;
            let wi = req_w(&format!("backbone.layers.{l}.mlp.Wi.weight"), true)?;
            let w_mlp_o = req_w(&format!("backbone.layers.{l}.mlp.Wo.weight"), true)?;
            layers.push(LayerWeights { attn_norm, wqkv, wo, mlp_norm, wi, w_mlp_o });
        }

        let final_norm = req_f32("backbone.final_norm.weight")?;
        let dense_norm = get("dense_norm.w")
            .or_else(|| get("dense_norm.weight"))
            .map(|a| a.to_f32())
            .transpose()?;
        let dense_head = get("dense_head.weight")
            .or_else(|| get("emb_proj.weight"))
            .map(|a| Weight::from_array(a, true))
            .transpose()?;
        let colbert_head = get("colbert_head.weight").map(|a| Weight::from_array(a, true)).transpose()?;
        let token_gate_w = get("token_gate.weight").map(|a| a.to_f32()).transpose()?;
        let token_gate_b = get("token_gate.bias")
            .map(|a| a.to_f32())
            .transpose()?
            .and_then(|v| v.first().copied())
            .unwrap_or(0.54132485);

        let hd = cfg.hidden_size / cfg.num_attention_heads;
        let rope_len = cfg.max_tokens.max(512);
        let (cos_loc, sin_loc) = build_rope_tables(rope_len, hd, cfg.local_rope_theta);
        let (cos_glb, sin_glb) = build_rope_tables(rope_len, hd, cfg.global_rope_theta);

        Ok(Self {
            cfg,
            mode,
            kernel: I8Kernel::detect(),
            tokenizer,
            tok_emb,
            svd_proj,
            emb_norm,
            layers,
            final_norm,
            dense_norm,
            dense_head,
            colbert_head,
            token_gate_w,
            token_gate_b,
            rope_len,
            cos_loc,
            sin_loc,
            cos_glb,
            sin_glb,
        })
    }

    pub fn has_tokenizer(&self) -> bool {
        self.tokenizer.is_some()
    }

    /// Effective output dimension (respects optional Matryoshka `mrl_dim` slice).
    pub fn output_dim(&self) -> usize {
        if self.cfg.mrl_dim > 0 && self.cfg.mrl_dim < self.cfg.dense_dim {
            self.cfg.mrl_dim
        } else {
            self.cfg.dense_dim
        }
    }

    fn apply_mrl_slice(&self, mut v: Vec<f32>) -> Vec<f32> {
        let out_d = self.output_dim();
        if out_d < v.len() {
            v.truncate(out_d);
            l2_normalize(&mut v);
        }
        v
    }

    /// Encode a raw text string into an L2-normalized dense embedding (`Vec<f32>` of length `output_dim()`).
    /// Automatically applies overlapping chunked pooling when `cfg.chunk_stride > 0` and text exceeds `limit`.
    pub fn encode_text(&self, text: &str, max_tokens: usize) -> Result<Vec<f32>> {
        let tok = self.tokenizer.as_ref().ok_or_else(|| err("text_enc has no embedded tokenizer"))?;
        let limit = if max_tokens > 0 { max_tokens.min(self.cfg.max_tokens) } else { self.cfg.max_tokens };
        if self.cfg.chunk_stride > 0 && limit > 4 {
            let win = limit - 2;
            let stride = self.cfg.chunk_stride.min(win).max(1);
            let max_total = win + (self.cfg.max_chunks.saturating_sub(1)) * stride;
            let inner = tok.encode_inner(text, max_total);
            if inner.len() > win {
                let mut acc = vec![0.0f32; self.cfg.dense_dim];
                let mut total_w = 0.0f32;
                let mut start = 0usize;
                let mut chunks = 0usize;
                let mut buf = Vec::with_capacity(limit);
                while start < inner.len() && chunks < self.cfg.max_chunks {
                    let end = (start + win).min(inner.len());
                    buf.clear();
                    buf.push(tok.cls_id());
                    buf.extend_from_slice(&inner[start..end]);
                    buf.push(tok.sep_id());
                    let c_emb = self.encode_ids_inner(&buf, self.mode, false).dense;
                    let w = (end - start) as f32;
                    for (a, &v) in acc.iter_mut().zip(&c_emb) {
                        *a += w * v;
                    }
                    total_w += w;
                    chunks += 1;
                    if end == inner.len() {
                        break;
                    }
                    start += stride;
                }
                if total_w > 0.0 {
                    for a in &mut acc {
                        *a /= total_w;
                    }
                }
                l2_normalize(&mut acc);
                return Ok(self.apply_mrl_slice(acc));
            }
            let mut ids = Vec::with_capacity(inner.len() + 2);
            ids.push(tok.cls_id());
            ids.extend_from_slice(&inner);
            ids.push(tok.sep_id());
            return Ok(self.apply_mrl_slice(self.encode_ids_inner(&ids, self.mode, false).dense));
        }
        let ids = tok.encode(text, limit);
        Ok(self.apply_mrl_slice(self.encode_ids_inner(&ids, self.mode, false).dense))
    }

    /// Encode a raw text string into BOTH Dense + Gated-ColBERT token vectors + Gates!
    pub fn encode_dual_text(&self, text: &str, max_tokens: usize) -> Result<DualOutput> {
        let tok = self.tokenizer.as_ref().ok_or_else(|| err("text_enc has no embedded tokenizer"))?;
        let limit = if max_tokens > 0 { max_tokens.min(self.cfg.max_tokens) } else { self.cfg.max_tokens };
        let ids = tok.encode(text, limit);
        Ok(self.encode_ids_inner(&ids, self.mode, true))
    }

    /// Encode a batch of raw text strings (automatically parallelized across CPU cores via `rayon` when `parallel` feature is on).
    pub fn encode_texts_batch(&self, texts: &[&str], max_tokens: usize) -> Result<Vec<Vec<f32>>> {
        #[cfg(feature = "parallel")]
        if texts.len() >= 8 {
            use rayon::prelude::*;
            return texts.par_iter().map(|t| self.encode_text(t, max_tokens)).collect();
        }
        texts.iter().map(|t| self.encode_text(t, max_tokens)).collect()
    }

    /// Encode pre-tokenized IDs with explicit execution mode (Dense + optional ColBERT).
    pub fn encode_ids(&self, token_ids: &[u32], mode: EncExecMode) -> DualOutput {
        self.encode_ids_inner(token_ids, mode, true)
    }

    /// Encode pre-tokenized IDs into a dense embedding only (skips ColBERT head if present).
    pub fn encode_ids_dense(&self, token_ids: &[u32], mode: EncExecMode) -> Vec<f32> {
        self.apply_mrl_slice(self.encode_ids_inner(token_ids, mode, false).dense)
    }

    fn encode_ids_inner(&self, token_ids: &[u32], mode: EncExecMode, want_colbert: bool) -> DualOutput {
        let l_seq = token_ids.len().max(1);
        let d = self.cfg.hidden_size;
        let n_heads = self.cfg.num_attention_heads;
        let hd = d / n_heads;
        let half_hd = hd / 2;
        let inter = self.cfg.intermediate_size;
        let half_win = self.cfg.local_attention / 2;
        let scale = 1.0f32 / (hd as f32).sqrt();

        let sdot_main = matches!(mode, EncExecMode::Int8Fast | EncExecMode::Int8Sdot);
        // Full W8A8 SDOT on w_mlp_o preserves >=0.9985 cosine parity on compact (<=12L) encoders while
        // keeping W8A32 GeGLU outlier protection for deep (>12L) encoders under `Int8Fast`!
        let sdot_mlp_o = matches!(mode, EncExecMode::Int8Sdot)
            || (matches!(mode, EncExecMode::Int8Fast) && self.cfg.num_hidden_layers <= 12);

        // Use cached RoPE tables (zero trig per call!) unless caller passes a sequence longer than max_tokens.
        let dyn_rope = if l_seq > self.rope_len {
            Some((
                build_rope_tables(l_seq, hd, self.cfg.local_rope_theta),
                build_rope_tables(l_seq, hd, self.cfg.global_rope_theta),
            ))
        } else {
            None
        };
        let (cos_loc, sin_loc, cos_glb, sin_glb): (&[f32], &[f32], &[f32], &[f32]) = match &dyn_rope {
            Some(((cl, sl), (cg, sg))) => (cl, sl, cg, sg),
            None => (&self.cos_loc, &self.sin_loc, &self.cos_glb, &self.sin_glb),
        };

        ENC_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            let EncScratch {
                pad_out,
                qx,
                sx,
                hidden,
                raw_emb,
                svd_all,
                norm_buf,
                qkv_all,
                q_hm,
                k_hm,
                v_hm,
                attn_cat,
                out_all,
                scores,
                wi_all,
                glu_all,
                cat,
                cat_n,
            } = &mut *sc;

            hidden.resize(l_seq * d, 0.0);
            raw_emb.resize(l_seq * d, 0.0);
            if let Some(proj) = &self.svd_proj {
                let r = self.cfg.svd_rank;
                svd_all.resize(l_seq * r, 0.0);
                for (t, &tid) in token_ids.iter().enumerate() {
                    self.tok_emb.lookup_row((tid as usize).min(self.cfg.vocab_size - 1), &mut svd_all[t * r..(t + 1) * r]);
                }
                proj.matmul(self.kernel, svd_all, l_seq, raw_emb, false, pad_out, qx, sx);
            } else {
                for (t, &tid) in token_ids.iter().enumerate() {
                    self.tok_emb.lookup_row((tid as usize).min(self.cfg.vocab_size - 1), &mut raw_emb[t * d..(t + 1) * d]);
                }
            }
            for t in 0..l_seq {
                layer_norm_no_bias(&raw_emb[t * d..(t + 1) * d], &self.emb_norm, self.cfg.norm_eps, &mut hidden[t * d..(t + 1) * d]);
            }

            norm_buf.resize(l_seq * d, 0.0);
            qkv_all.resize(l_seq * 3 * d, 0.0);
            q_hm.resize(n_heads * l_seq * hd, 0.0);
            k_hm.resize(n_heads * l_seq * hd, 0.0);
            v_hm.resize(n_heads * l_seq * hd, 0.0);
            attn_cat.resize(l_seq * d, 0.0);
            out_all.resize(l_seq * d, 0.0);
            scores.resize(l_seq, 0.0);
            wi_all.resize(l_seq * 2 * inter, 0.0);
            glu_all.resize(l_seq * inter, 0.0);

            for (li, layer) in self.layers.iter().enumerate() {
                let is_global = li % self.cfg.global_attn_every_n_layers == 0;
                let (cos_t, sin_t) = if is_global { (cos_glb, sin_glb) } else { (cos_loc, sin_loc) };

                if let Some(an) = &layer.attn_norm {
                    for t in 0..l_seq {
                        layer_norm_no_bias(&hidden[t * d..(t + 1) * d], an, self.cfg.norm_eps, &mut norm_buf[t * d..(t + 1) * d]);
                    }
                } else {
                    norm_buf[..l_seq * d].copy_from_slice(&hidden[..l_seq * d]);
                }

                layer.wqkv.matmul(self.kernel, &norm_buf[..l_seq * d], l_seq, &mut qkv_all[..l_seq * 3 * d], sdot_main, pad_out, qx, sx);
                let h_stride = l_seq * hd;
                for t in 0..l_seq {
                    let src = &qkv_all[t * 3 * d..(t + 1) * 3 * d];
                    let cr = &cos_t[t * half_hd..(t + 1) * half_hd];
                    let sr = &sin_t[t * half_hd..(t + 1) * half_hd];
                    for h in 0..n_heads {
                        let ho = h * hd;
                        let dst_off = h * h_stride + t * hd;
                        let qd = &mut q_hm[dst_off..dst_off + hd];
                        let kd = &mut k_hm[dst_off..dst_off + hd];
                        let vd = &mut v_hm[dst_off..dst_off + hd];
                        copy_apply_rope_cached(&src[ho..ho + hd], qd, cr, sr);
                        copy_apply_rope_cached(&src[d + ho..d + ho + hd], kd, cr, sr);
                        vd.copy_from_slice(&src[2 * d + ho..2 * d + ho + hd]);
                    }
                }

                attn_cat[..l_seq * d].fill(0.0);
                for h in 0..n_heads {
                    let ho = h * hd;
                    let qh = &q_hm[h * h_stride..(h + 1) * h_stride];
                    let kh = &k_hm[h * h_stride..(h + 1) * h_stride];
                    let vh = &v_hm[h * h_stride..(h + 1) * h_stride];
                    for i in 0..l_seq {
                        let j_start = if is_global { 0 } else { i.saturating_sub(half_win) };
                        let j_end = if is_global { l_seq } else { (i + half_win + 1).min(l_seq) };
                        let qi = &qh[i * hd..(i + 1) * hd];
                        let mut max_s = f32::NEG_INFINITY;
                        for j in j_start..j_end {
                            let kj = &kh[j * hd..(j + 1) * hd];
                            let s = dot_f32(qi, kj) * scale;
                            scores[j] = s;
                            if s > max_s {
                                max_s = s;
                            }
                        }
                        let mut denom = 0.0f32;
                        for j in j_start..j_end {
                            let e = fast_exp_f32(scores[j] - max_s);
                            scores[j] = e;
                            denom += e;
                        }
                        let inv_d = 1.0f32 / denom;
                        let dst = &mut attn_cat[i * d + ho..i * d + ho + hd];
                        for j in j_start..j_end {
                            let w = scores[j] * inv_d;
                            let vj = &vh[j * hd..(j + 1) * hd];
                            axpy_f32(dst, w, vj);
                        }
                    }
                }

                layer.wo.matmul(self.kernel, &attn_cat[..l_seq * d], l_seq, &mut out_all[..l_seq * d], sdot_main, pad_out, qx, sx);
                for i in 0..l_seq * d {
                    hidden[i] += out_all[i];
                }

                for t in 0..l_seq {
                    layer_norm_no_bias(&hidden[t * d..(t + 1) * d], &layer.mlp_norm, self.cfg.norm_eps, &mut norm_buf[t * d..(t + 1) * d]);
                }
                layer.wi.matmul(self.kernel, &norm_buf[..l_seq * d], l_seq, &mut wi_all[..l_seq * 2 * inter], sdot_main, pad_out, qx, sx);
                for t in 0..l_seq {
                    let wr = &wi_all[t * 2 * inter..(t + 1) * 2 * inter];
                    let gr = &mut glu_all[t * inter..(t + 1) * inter];
                    for c in 0..inter {
                        gr[c] = gelu_exact(wr[c]) * wr[inter + c];
                    }
                }
                // Hybrid Int8Fast keeps w_mlp_o in exact W8A32 on deep (>12L) models to avoid GeGLU outlier drift.
                layer.w_mlp_o.matmul(self.kernel, &glu_all[..l_seq * inter], l_seq, &mut out_all[..l_seq * d], sdot_mlp_o, pad_out, qx, sx);
                for i in 0..l_seq * d {
                    hidden[i] += out_all[i];
                }
            }

            for t in 0..l_seq {
                layer_norm_no_bias(&hidden[t * d..(t + 1) * d], &self.final_norm, self.cfg.norm_eps, &mut norm_buf[t * d..(t + 1) * d]);
            }
            std::mem::swap(hidden, norm_buf);

            let mut dense = vec![0.0f32; self.cfg.dense_dim];
            if self.cfg.dense_pool == "cls" {
                dense.copy_from_slice(&hidden[0..self.cfg.dense_dim]);
            } else {
                cat.resize(2 * d, 0.0);
                cat[0..d].copy_from_slice(&hidden[0..d]);
                cat[d..2 * d].fill(0.0);
                let inv_l = 1.0f32 / (l_seq as f32);
                for t in 0..l_seq {
                    let hr = &hidden[t * d..(t + 1) * d];
                    for c in 0..d {
                        cat[d + c] += hr[c] * inv_l;
                    }
                }
                cat_n.resize(2 * d, 0.0);
                if let Some(dn) = &self.dense_norm {
                    rms_norm(&cat[..2 * d], dn, 1e-6, &mut cat_n[..2 * d]);
                } else {
                    cat_n[..2 * d].copy_from_slice(&cat[..2 * d]);
                }
                if let Some(dh) = &self.dense_head {
                    dh.matmul(self.kernel, &cat_n[..2 * d], 1, &mut dense, false, pad_out, qx, sx);
                }
            }
            l2_normalize(&mut dense);

            let cb_d = self.cfg.colbert_dim;
            let mut colbert = Vec::new();
            let mut gates = Vec::new();
            if want_colbert {
                if let Some(cb_h) = &self.colbert_head {
                    colbert = vec![0.0f32; l_seq * cb_d];
                    gates = vec![1.0f32; l_seq];
                    cb_h.matmul(self.kernel, &hidden[..l_seq * d], l_seq, &mut colbert, false, pad_out, qx, sx);
                    for t in 0..l_seq {
                        l2_normalize(&mut colbert[t * cb_d..(t + 1) * cb_d]);
                        if let Some(gw) = &self.token_gate_w {
                            let hrow = &hidden[t * d..(t + 1) * d];
                            let g = self.token_gate_b + dot_f32(gw, hrow);
                            let sp = if g > 20.0 { g } else { (1.0f32 + g.exp()).ln() };
                            gates[t] = sp.clamp(0.02, 8.0);
                        }
                    }
                }
            }

            DualOutput { dense, colbert, gates, seq_len: l_seq, colbert_dim: cb_d }
        })
    }
}

/// Load all embedded `manifest.text_encoders` declared inside a tabular `.tfpb` file.
pub fn from_model(m: &Json, arrays: &BTreeMap<String, Array>, mode: Mode) -> Result<BTreeMap<String, Arc<TextEncoder>>> {
    let mut out = BTreeMap::new();
    let Some(section) = m.get(MANIFEST_KEY) else {
        if !arrays.is_empty() {
            return Err(err("text_enc arrays without manifest.text_encoders section"));
        }
        return Ok(out);
    };
    let obj = section.as_object().ok_or_else(|| err("manifest.text_encoders must be an object"))?;
    let exec_mode = EncExecMode::from(mode);
    for (enc_id, cfg_json) in obj {
        if enc_id.is_empty() || enc_id.contains('.') {
            return Err(err(format!("invalid text encoder id {enc_id:?}")));
        }
        let enc = TextEncoder::from_arrays(cfg_json, arrays, &format!("text_enc.{enc_id}."), exec_mode)?;
        out.insert(enc_id.clone(), Arc::new(enc));
    }
    Ok(out)
}

/// Exact Importance-Weighted ColBERTv2 MaxSim scorer between query & document DualOutputs.
pub fn gated_maxsim(q: &DualOutput, d: &DualOutput) -> f32 {
    let cb = q.colbert_dim;
    if cb == 0 || q.seq_len == 0 || d.seq_len == 0 {
        return 0.0;
    }
    let mut num = 0.0f32;
    let mut den = 0.0f32;
    for i in 0..q.seq_len {
        let qi = &q.colbert[i * cb..(i + 1) * cb];
        let mut best = f32::NEG_INFINITY;
        for j in 0..d.seq_len {
            let dj = &d.colbert[j * cb..(j + 1) * cb];
            let mut dot = 0.0f32;
            for k in 0..cb {
                dot += qi[k] * dj[k];
            }
            if dot > best {
                best = dot;
            }
        }
        let w = q.gates[i];
        num += w * best;
        den += w;
    }
    num / den.max(1e-4)
}
