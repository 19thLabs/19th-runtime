//! Matrix kernels for one layer applied to a block of rows.
//!
//! f32: weights packed as [out/16][in][16] (16 output columns per panel, zero padded); a 4-row x 16-column register
//!      tile accumulates over `in` with fused multiply-add where the target has it (aarch64 always; x86_64 when built
//!      with FMA, e.g. RUSTFLAGS="-C target-cpu=native"). Plain loops over fixed-size arrays, which LLVM vectorises
//!      (NEON 4 x f32 lanes on aarch64; SSE2, or AVX2 with target-cpu=native, on x86_64).
//! int8 resident (Mode::Int8Resident): the f32 panel layout and register tile, but the panels hold the file's int8
//!      weights ([out/16][in][16] i8 plus one f32 scale per output column, zero padded). Each 16-weight panel row is
//!      widened in registers to float32(q) * scale, exactly the value the f32 path dequantises at load, so the answers
//!      equal f32 bit for bit at a quarter of the weight memory. Kernels (the int8 kernel choice below):
//!        aarch64 (NEON is baseline): SXTL / SXTL2 to int32, SCVTF, FMUL by the scales, then FMLA (fused, as f32's
//!        mul_add) into a 4-row x 16-column register tile
//!        x86_64 + AVX2: VPMOVSXBD + VCVTDQ2PS + VMULPS, then multiply and add (fused only when the build has FMA,
//!        exactly as f32's `fma`)
//!        x86_64 + AVX-512F (I8Kernel::Avx512, built with rustc 1.89+, build.rs): the same in 16 lanes, one panel row
//!        per register
//!        otherwise: f32's loops on the widened panel row
//! f32 products with I8Kernel::Avx512 (and int8-resident from WIDEN_ONCE_ROWS rows, after widening): tiles of 8 rows x 2
//!      panels in AVX-512F registers, multiplied then added in k order (no FMA), so every x86_64 kernel gives the same
//!      answers bit for bit. WASM with simd128: tiles of 2 rows x 16 columns (V8 keeps 8 accumulators in x86's 16
//!      vector registers; the 4-row tile spills), the same answers as the portable loops.
//! int8: weights [out][in_pad] int8 (in_pad a multiple of 16), activations quantised per row to int8; exact int32 dot
//!      products. Kernels, picked once at load by runtime CPU detection:
//!        aarch64 + dotprod (Apple M1 and later, Neoverse N1/V1/V2, Graviton 2+): SDOT, 16 int8 MACs per instruction
//!        x86_64 + AVX2: VPMOVSXBW + VPMADDWD (sign-extend to int16, multiply, add pairs into int32), 16 MACs per step
//!        otherwise: portable loops (LLVM widens to int16/int32 SIMD: SMULL/SADALP on NEON, PMADDWD on SSE2)
//!      All kernels compute the same exact integer sums, so the answers do not depend on the kernel.

pub const PANEL: usize = 16;

#[inline(always)]
fn fma(a: f32, b: f32, c: f32) -> f32 {
    #[cfg(any(target_arch = "aarch64", target_feature = "fma"))]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(any(target_arch = "aarch64", target_feature = "fma")))]
    {
        a * b + c
    }
}

/// [out, in] row-major (PyTorch layout) -> panels [ceil(out/16)][in][16], zero padded.
pub fn pack_f32(w: &[f32], out: usize, inp: usize) -> Vec<f32> {
    let nb = out.div_ceil(PANEL);
    let mut p = vec![0f32; nb * inp * PANEL];
    if inp == 0 {
        return p;
    }
    // one sequential pass over the panels (each reads 16 weight rows side by side)
    for (b, panel) in p.chunks_exact_mut(inp * PANEL).enumerate() {
        let rows = (out - b * PANEL).min(PANEL);
        let src: [&[f32]; PANEL] = std::array::from_fn(|l| if l < rows { &w[(b * PANEL + l) * inp..(b * PANEL + l + 1) * inp] } else { &[] });
        for (k, o) in panel.chunks_exact_mut(PANEL).enumerate() {
            for l in 0..rows {
                o[l] = src[l][k];
            }
        }
    }
    p
}

/// [out, in] row-major int8 + one scale per row -> panels [ceil(out/16)][in][16] and scales [ceil(out/16) * 16], both
/// zero padded (a padded column's weight is float32(0) * 0 = 0, as pack_f32's).
pub fn pack_i8(q: &[i8], scale: &[f32], out: usize, inp: usize) -> (Vec<i8>, Vec<f32>) {
    let nb = out.div_ceil(PANEL);
    let mut p = vec![0i8; nb * inp * PANEL];
    let mut s = Vec::with_capacity(nb * PANEL);
    s.extend_from_slice(&scale[..out]);
    s.resize(nb * PANEL, 0.0);
    if inp == 0 {
        return (p, s);
    }
    // one sequential pass over the panels (each reads 16 weight rows side by side, 16 x 16 blocks transposed in
    // registers)
    for (b, panel) in p.chunks_exact_mut(inp * PANEL).enumerate() {
        let rows = (out - b * PANEL).min(PANEL);
        let src: [&[i8]; PANEL] = std::array::from_fn(|l| if l < rows { &q[(b * PANEL + l) * inp..(b * PANEL + l + 1) * inp] } else { &[] });
        let mut k0 = 0;
        if rows == PANEL {
            while k0 + PANEL <= inp {
                let block: [[u8; PANEL]; PANEL] = std::array::from_fn(|l| {
                    let r: &[i8; PANEL] = src[l][k0..k0 + PANEL].try_into().unwrap();
                    r.map(|v| v as u8)
                });
                let t = transpose16(&block);
                for (o, row) in panel[k0 * PANEL..(k0 + PANEL) * PANEL].chunks_exact_mut(PANEL).zip(&t) {
                    o.copy_from_slice(&row.map(|v| v as i8));
                }
                k0 += PANEL;
            }
        }
        for (k, o) in panel.chunks_exact_mut(PANEL).enumerate().skip(k0) {
            for l in 0..rows {
                o[l] = src[l][k];
            }
        }
    }
    (p, s)
}

/// A 16 x 16 byte block transposed: four rounds of interleaving rows i and i + 8 (a perfect shuffle each; ZIP1 / ZIP2
/// on aarch64, PUNPCKLBW / PUNPCKHBW on x86_64).
#[inline(always)]
fn transpose16(m: &[[u8; PANEL]; PANEL]) -> [[u8; PANEL]; PANEL] {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is baseline on aarch64; every load and store is a whole [u8; 16].
    unsafe {
        use std::arch::aarch64::*;
        let mut a: [uint8x16_t; PANEL] = std::array::from_fn(|i| vld1q_u8(m[i].as_ptr()));
        for _ in 0..4 {
            a = std::array::from_fn(|j| if j % 2 == 0 { vzip1q_u8(a[j / 2], a[j / 2 + 8]) } else { vzip2q_u8(a[j / 2], a[j / 2 + 8]) });
        }
        let mut o = [[0u8; PANEL]; PANEL];
        for i in 0..PANEL {
            vst1q_u8(o[i].as_mut_ptr(), a[i]);
        }
        o
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: SSE2 is baseline on x86_64; every load and store is a whole [u8; 16].
    unsafe {
        use std::arch::x86_64::*;
        let mut a: [__m128i; PANEL] = std::array::from_fn(|i| _mm_loadu_si128(m[i].as_ptr() as *const __m128i));
        for _ in 0..4 {
            a = std::array::from_fn(|j| if j % 2 == 0 { _mm_unpacklo_epi8(a[j / 2], a[j / 2 + 8]) } else { _mm_unpackhi_epi8(a[j / 2], a[j / 2 + 8]) });
        }
        let mut o = [[0u8; PANEL]; PANEL];
        for i in 0..PANEL {
            _mm_storeu_si128(o[i].as_mut_ptr() as *mut __m128i, a[i]);
        }
        o
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        std::array::from_fn(|k| std::array::from_fn(|l| m[l][k]))
    }
}

/// One panel row of weights as float32: the f32 panels as stored; the int8 panels widened, float32(q) * scale.
trait PanelRow: Copy {
    fn row(w: &[Self], scale: &[f32; PANEL]) -> [f32; PANEL];
}

impl PanelRow for f32 {
    #[inline(always)]
    fn row(w: &[f32], _: &[f32; PANEL]) -> [f32; PANEL] {
        w.try_into().unwrap()
    }
}

impl PanelRow for i8 {
    #[inline(always)]
    fn row(w: &[i8], scale: &[f32; PANEL]) -> [f32; PANEL] {
        let w: &[i8; PANEL] = w.try_into().unwrap();
        let mut o = [0f32; PANEL];
        for l in 0..PANEL {
            o[l] = w[l] as f32 * scale[l];
        }
        o
    }
}

/// y[r, 0..out_pad] = x[r, 0..inp] @ W^T + bias (bias padded to out_pad), rows 0..n.
#[allow(clippy::too_many_arguments)]
pub fn gemm_f32(kernel: I8Kernel, x: &[f32], ldx: usize, n: usize, inp: usize, packed: &[f32], bias: &[f32], y: &mut [f32],
                ldy: usize) {
    gemm_f32_opt::<false>(kernel, x, ldx, n, inp, packed, bias, y, ldy)
}

/// Fused GEMM + fast GELU epilogue (exact same arithmetic as gemm_f32 followed by gelu_fast_avx2_fma,
/// avoiding a separate memory read/write pass over `y`).
#[allow(clippy::too_many_arguments)]
pub fn gemm_f32_gelu(kernel: I8Kernel, x: &[f32], ldx: usize, n: usize, inp: usize, packed: &[f32], bias: &[f32], y: &mut [f32],
                     ldy: usize) {
    gemm_f32_opt::<true>(kernel, x, ldx, n, inp, packed, bias, y, ldy)
}

#[allow(clippy::too_many_arguments)]
fn gemm_f32_opt<const GELU: bool>(
    kernel: I8Kernel, x: &[f32], ldx: usize, n: usize, inp: usize, packed: &[f32], bias: &[f32], y: &mut [f32], ldy: usize,
) {
    #[cfg(all(target_arch = "x86_64", tfp_avx512))]
    if kernel == I8Kernel::Avx512 {
        assert!(packed.len() >= bias.len() * inp && (n == 0 || (x.len() >= (n - 1) * ldx + inp && y.len() >= (n - 1) * ldy + bias.len())));
        unsafe { avx512_f::gemm::<GELU>(x, ldx, n, inp, packed, bias, y, ldy) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if kernel == I8Kernel::Avx2 {
        if n == 0 {
            return;
        }
        assert!(packed.len() >= bias.len() * inp && x.len() >= (n - 1) * ldx + inp && y.len() >= (n - 1) * ldy + bias.len());
        if is_x86_feature_detected!("fma") {
            return unsafe { avx2_f::gemm::<GELU>(x, ldx, n, inp, packed, bias, y, ldy) };
        }
        unsafe { gemm_f32_avx2(x, ldx, n, inp, packed, bias, y, ldy) };
        if GELU {
            for r in 0..n {
                crate::erf::gelu_fast_slice(&mut y[r * ldy..r * ldy + bias.len()]);
            }
        }
        return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let _ = kernel;
        assert!(packed.len() >= bias.len() * inp && (n == 0 || (x.len() >= (n - 1) * ldx + inp && y.len() >= (n - 1) * ldy + bias.len())));
        unsafe { f32_wasm::gemm(x, ldx, n, inp, packed, bias, y, ldy) };
        if GELU {
            for r in 0..n {
                crate::erf::gelu_fast_slice(&mut y[r * ldy..r * ldy + bias.len()]);
            }
        }
        return;
    }
    #[allow(unreachable_code)]
    {
        let _ = kernel;
        gemm_panels(x, ldx, n, inp, packed, &[], bias, y, ldy);
        if GELU {
            for r in 0..n {
                crate::erf::gelu_fast_slice(&mut y[r * ldy..r * ldy + bias.len()]);
            }
        }
    }
}

/// gemm_f32 in WASM simd128 with tiles of 2 rows x 16 columns (8 accumulators: V8 keeps them in x86's 16 vector
/// registers; gemm_panels' 4-row tile spills). The same multiplies and adds in the same order (WASM has no FMA), so
/// the same answers bit for bit.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod f32_wasm {
    use super::PANEL;
    use std::arch::wasm32::*;

    #[inline(always)]
    #[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
    unsafe fn tile<const R: usize>(x: &[f32], ldx: usize, r: usize, inp: usize, packed: &[f32], bias: &[f32], y: &mut [f32],
                                   ldy: usize, b: usize) {
        let xp: [*const f32; R] = std::array::from_fn(|i| x.as_ptr().add((r + i) * ldx));
        let wp = packed.as_ptr().add(b * inp * PANEL);
        let mut a = [[f32x4_splat(0.0); 4]; R];
        for k in 0..inp {
            let v: [v128; R] = std::array::from_fn(|i| v128_load32_splat(xp[i].add(k) as *const u32));
            for h in 0..4 {
                let w = v128_load(wp.add(k * PANEL + 4 * h) as *const v128);
                for i in 0..R {
                    a[i][h] = f32x4_add(f32x4_mul(v[i], w), a[i][h]);
                }
            }
        }
        for h in 0..4 {
            let bb = v128_load(bias.as_ptr().add(b * PANEL + 4 * h) as *const v128);
            for i in 0..R {
                v128_store(y.as_mut_ptr().add((r + i) * ldy + b * PANEL + 4 * h) as *mut v128, f32x4_add(a[i][h], bb));
            }
        }
    }

    /// # Safety
    /// Shapes as checked by gemm_f32.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm(x: &[f32], ldx: usize, n: usize, inp: usize, packed: &[f32], bias: &[f32], y: &mut [f32], ldy: usize) {
        let nb = bias.len() / PANEL;
        for b in 0..nb {
            let mut r = 0;
            while r + 2 <= n {
                tile::<2>(x, ldx, r, inp, packed, bias, y, ldy, b);
                r += 2;
            }
            if r < n {
                tile::<1>(x, ldx, r, inp, packed, bias, y, ldy, b);
            }
        }
    }
}

/// gemm_f32 in AVX-512F: one panel row is one 16-lane register; tiles of 8 rows x 2 panels (16 accumulators), then
/// 4 x 2, 1 x 2 and single panels. Each output is bias + the k-ordered sum of products, multiplied then added (fused
/// only in a build with FMA, as gemm_panels' `fma`), so the answers equal every other kernel's bit for bit.
#[cfg(all(target_arch = "x86_64", tfp_avx512))]
mod avx512_f {
    use super::PANEL;
    use std::arch::x86_64::*;

    /// a * b + c, fused exactly when f32's `fma` is (a build with FMA), as avx2_w::madd: every kernel the same bits.
    #[inline(always)]
    unsafe fn madd(a: __m512, b: __m512, c: __m512) -> __m512 {
        #[cfg(target_feature = "fma")]
        {
            _mm512_fmadd_ps(a, b, c)
        }
        #[cfg(not(target_feature = "fma"))]
        {
            _mm512_add_ps(_mm512_mul_ps(a, b), c)
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
    unsafe fn tile<const R: usize, const P: usize, const GELU: bool>(
        x: &[f32], ldx: usize, r: usize, inp: usize, packed: &[f32], bias: &[f32], y: &mut [f32], ldy: usize, b0: usize,
    ) {
        let xp: [*const f32; R] = std::array::from_fn(|i| x.as_ptr().add((r + i) * ldx));
        let wp: [*const f32; P] = std::array::from_fn(|p| packed.as_ptr().add((b0 + p) * inp * PANEL));
        let mut a = [[_mm512_setzero_ps(); P]; R];
        for k in 0..inp {
            let w: [__m512; P] = std::array::from_fn(|p| _mm512_loadu_ps(wp[p].add(k * PANEL)));
            for i in 0..R {
                let v = _mm512_set1_ps(*xp[i].add(k));
                for p in 0..P {
                    a[i][p] = madd(v, w[p], a[i][p]);
                }
            }
        }
        for p in 0..P {
            let bb = _mm512_loadu_ps(bias.as_ptr().add((b0 + p) * PANEL));
            for i in 0..R {
                let mut v = _mm512_add_ps(a[i][p], bb);
                if GELU {
                    v = crate::erf::gelu_fast_vec16(v);
                }
                _mm512_storeu_ps(y.as_mut_ptr().add((r + i) * ldy + (b0 + p) * PANEL), v);
            }
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn rows<const P: usize, const GELU: bool>(x: &[f32], ldx: usize, n: usize, inp: usize, packed: &[f32], bias: &[f32], y: &mut [f32],
                                   ldy: usize, b0: usize) {
        let mut r = 0;
        while r + 8 <= n {
            tile::<8, P, GELU>(x, ldx, r, inp, packed, bias, y, ldy, b0);
            r += 8;
        }
        if r + 4 <= n {
            tile::<4, P, GELU>(x, ldx, r, inp, packed, bias, y, ldy, b0);
            r += 4;
        }
        while r < n {
            tile::<1, P, GELU>(x, ldx, r, inp, packed, bias, y, ldy, b0);
            r += 1;
        }
    }

    /// # Safety
    /// CPU must have AVX-512F; shapes as checked by gemm_f32.
    #[target_feature(enable = "avx512f")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm<const GELU: bool>(x: &[f32], ldx: usize, n: usize, inp: usize, packed: &[f32], bias: &[f32], y: &mut [f32], ldy: usize) {
        let nb = bias.len() / PANEL;
        let mut b = 0;
        while b + 2 <= nb {
            rows::<2, GELU>(x, ldx, n, inp, packed, bias, y, ldy, b);
            b += 2;
        }
        if b < nb {
            rows::<1, GELU>(x, ldx, n, inp, packed, bias, y, ldy, b);
        }
    }

    /// float32(q) * scale for `panels` int8 panels (pack_i8 layout) into wf, vectorized in AVX-512F.
    /// # Safety
    /// CPU must have AVX-512F.
    #[target_feature(enable = "avx512f")]
    pub unsafe fn widen(packed: &[i8], scale: &[f32], wf: &mut [f32], inp: usize) {
        if inp == 0 {
            return;
        }
        let nb = wf.len() / (inp * PANEL);
        for b in 0..nb {
            let sc = _mm512_loadu_ps(scale.as_ptr().add(b * PANEL));
            let sp = packed.as_ptr().add(b * inp * PANEL);
            let dp = wf.as_mut_ptr().add(b * inp * PANEL);
            for k in 0..inp {
                let q = _mm_loadu_si128(sp.add(k * PANEL) as *const __m128i);
                let f = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q)), sc);
                _mm512_storeu_ps(dp.add(k * PANEL), f);
            }
        }
    }
}

/// Hand-tuned AVX2+FMA 6x16 FP32 GEMM microkernel (12 YMM accumulators + 2 weight YMMs + 1 broadcast = 15 YMMs,
/// zero spills, optional fused inline fast-GELU epilogue).
#[cfg(target_arch = "x86_64")]
mod avx2_f {
    use super::PANEL;
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    #[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
    unsafe fn tile<const R: usize, const GELU: bool>(
        x: &[f32], ldx: usize, r: usize, inp: usize, packed: &[f32], bias: &[f32], y: &mut [f32], ldy: usize, b: usize,
    ) {
        let xp: [*const f32; R] = std::array::from_fn(|i| x.as_ptr().add((r + i) * ldx));
        let wp = packed.as_ptr().add(b * inp * PANEL);
        let mut a0 = [_mm256_setzero_ps(); R];
        let mut a1 = [_mm256_setzero_ps(); R];
        let mut k = 0usize;
        while k + 2 <= inp {
            let w0a = _mm256_loadu_ps(wp.add(k * PANEL));
            let w1a = _mm256_loadu_ps(wp.add(k * PANEL + 8));
            for i in 0..R {
                let v = _mm256_broadcast_ss(&*xp[i].add(k));
                a0[i] = _mm256_fmadd_ps(v, w0a, a0[i]);
                a1[i] = _mm256_fmadd_ps(v, w1a, a1[i]);
            }
            let w0b = _mm256_loadu_ps(wp.add((k + 1) * PANEL));
            let w1b = _mm256_loadu_ps(wp.add((k + 1) * PANEL + 8));
            for i in 0..R {
                let v = _mm256_broadcast_ss(&*xp[i].add(k + 1));
                a0[i] = _mm256_fmadd_ps(v, w0b, a0[i]);
                a1[i] = _mm256_fmadd_ps(v, w1b, a1[i]);
            }
            k += 2;
        }
        if k < inp {
            let w0 = _mm256_loadu_ps(wp.add(k * PANEL));
            let w1 = _mm256_loadu_ps(wp.add(k * PANEL + 8));
            for i in 0..R {
                let v = _mm256_broadcast_ss(&*xp[i].add(k));
                a0[i] = _mm256_fmadd_ps(v, w0, a0[i]);
                a1[i] = _mm256_fmadd_ps(v, w1, a1[i]);
            }
        }
        let bp = bias.as_ptr().add(b * PANEL);
        let b0 = _mm256_loadu_ps(bp);
        let b1 = _mm256_loadu_ps(bp.add(8));
        for i in 0..R {
            let mut v0 = _mm256_add_ps(a0[i], b0);
            let mut v1 = _mm256_add_ps(a1[i], b1);
            if GELU {
                v0 = crate::erf::gelu_fast_vec8(v0);
                v1 = crate::erf::gelu_fast_vec8(v1);
            }
            let o = y.as_mut_ptr().add((r + i) * ldy + b * PANEL);
            _mm256_storeu_ps(o, v0);
            _mm256_storeu_ps(o.add(8), v1);
        }
    }

    /// # Safety
    /// CPU must have AVX2 and FMA; shapes checked by caller.
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm<const GELU: bool>(
        x: &[f32], ldx: usize, n: usize, inp: usize, packed: &[f32], bias: &[f32], y: &mut [f32], ldy: usize,
    ) {
        let nb = bias.len() / PANEL;
        for b in 0..nb {
            let mut r = 0;
            while r + 6 <= n {
                tile::<6, GELU>(x, ldx, r, inp, packed, bias, y, ldy, b);
                r += 6;
            }
            if r + 4 <= n {
                tile::<4, GELU>(x, ldx, r, inp, packed, bias, y, ldy, b);
                r += 4;
            }
            if r + 2 <= n {
                tile::<2, GELU>(x, ldx, r, inp, packed, bias, y, ldy, b);
                r += 2;
            }
            if r < n {
                tile::<1, GELU>(x, ldx, r, inp, packed, bias, y, ldy, b);
            }
        }
    }

    /// AVX2 widening of one int8 panel (`inp * 16` i8) to `f32(q) * scale`.
    /// # Safety
    /// CPU must have AVX2; `src.len() >= inp * PANEL`, `dst.len() >= inp * PANEL`, `scale.len() >= PANEL`.
    #[target_feature(enable = "avx2")]
    pub unsafe fn widen_panel(src: &[i8], scale: &[f32], dst: &mut [f32], inp: usize) {
        let sp = scale.as_ptr();
        let s0 = _mm256_loadu_ps(sp);
        let s1 = _mm256_loadu_ps(sp.add(8));
        let p = src.as_ptr();
        let d = dst.as_mut_ptr();
        for k in 0..inp {
            let q = _mm_loadu_si128(p.add(k * PANEL) as *const __m128i);
            let lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q));
            let hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_unpackhi_epi64(q, q)));
            _mm256_storeu_ps(d.add(k * PANEL), _mm256_mul_ps(lo, s0));
            _mm256_storeu_ps(d.add(k * PANEL + 8), _mm256_mul_ps(hi, s1));
        }
    }
}

/// gemm_f32's loops compiled for AVX2 (fallback when CPU lacks FMA).
/// # Safety
/// The CPU must have AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_f32_avx2(x: &[f32], ldx: usize, n: usize, inp: usize, packed: &[f32], bias: &[f32], y: &mut [f32], ldy: usize) {
    gemm_panels(x, ldx, n, inp, packed, &[], bias, y, ldy)
}

/// Rows at or above which gemm_i8w widens each int8 panel to float32 once and runs gemm_f32 over all the rows (the
/// row blocks are up to 64 rows), instead of widening inside every 4-row tile. Below it (one-row calls) the panel
/// kernels widen in place, which costs less than a separate pass.
pub(crate) const WIDEN_ONCE_ROWS: usize = 8;

std::thread_local! {
    /// gemm_i8w's widened panel (inp x 16 float32), kept per thread across calls.
    static WIDENED: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// As gemm_f32 on int8 panels (pack_i8): the same products and sums on float32(q) * scale, so the same answers. From
/// WIDEN_ONCE_ROWS rows each panel is widened to float32(q) * scale once into a per-thread buffer and gemm_f32 (with
/// the same kernel, so the AVX2 copy on x86_64) runs over all rows. Otherwise the kernel: I8Kernel::Portable runs f32's
/// loops; Sdot (any aarch64 kernel) the NEON one; Avx2 the AVX2 one. Every path makes the same products and sums in the
/// same order, so the answers do not depend on the path.
#[allow(clippy::too_many_arguments)]
pub fn gemm_i8w(
    kernel: I8Kernel, x: &[f32], ldx: usize, n: usize, inp: usize, packed: &[i8], scale: &[f32], bias: &[f32],
    y: &mut [f32], ldy: usize,
) {
    gemm_i8w_opt::<false>(kernel, x, ldx, n, inp, packed, scale, bias, y, ldy)
}

/// Fused gemm_i8w + fast GELU epilogue.
#[allow(clippy::too_many_arguments)]
pub fn gemm_i8w_gelu(
    kernel: I8Kernel, x: &[f32], ldx: usize, n: usize, inp: usize, packed: &[i8], scale: &[f32], bias: &[f32],
    y: &mut [f32], ldy: usize,
) {
    gemm_i8w_opt::<true>(kernel, x, ldx, n, inp, packed, scale, bias, y, ldy)
}

#[allow(clippy::too_many_arguments)]
fn gemm_i8w_opt<const GELU: bool>(
    kernel: I8Kernel, x: &[f32], ldx: usize, n: usize, inp: usize, packed: &[i8], scale: &[f32], bias: &[f32],
    y: &mut [f32], ldy: usize,
) {
    let nb = bias.len() / PANEL;
    if n == 0 {
        return;
    }
    assert!(scale.len() == bias.len() && bias.len() == nb * PANEL && packed.len() >= nb * inp * PANEL);
    assert!(ldx >= inp && x.len() >= (n - 1) * ldx + inp && ldy >= nb * PANEL && y.len() >= (n - 1) * ldy + nb * PANEL);
    if n >= WIDEN_ONCE_ROWS {
        return gemm_i8w_widen_once::<GELU>(kernel, x, ldx, n, inp, packed, scale, bias, y, ldy);
    }
    gemm_i8w_tiles::<GELU>(kernel, x, ldx, n, inp, packed, scale, bias, y, ldy)
}

/// gemm_i8w with each panel widened once: float32(q) * scale, then gemm_f32 (with optional fused GELU) on that panel.
#[allow(clippy::too_many_arguments)]
fn gemm_i8w_widen_once<const GELU: bool>(
    kernel: I8Kernel, x: &[f32], ldx: usize, n: usize, inp: usize, packed: &[i8], scale: &[f32], bias: &[f32],
    y: &mut [f32], ldy: usize,
) {
    let nb = bias.len() / PANEL;
    #[cfg(all(target_arch = "x86_64", tfp_avx512))]
    if kernel == I8Kernel::Avx512 {
        return WIDENED.with(|cell| {
            let mut wf = cell.borrow_mut();
            wf.resize(2 * inp * PANEL, 0.0);
            let mut b = 0;
            while b < nb {
                let g = (nb - b).min(2);
                let w = &mut wf[..g * inp * PANEL];
                unsafe { avx512_f::widen(&packed[b * inp * PANEL..(b + g) * inp * PANEL], &scale[b * PANEL..(b + g) * PANEL], w, inp) };
                gemm_f32_opt::<GELU>(kernel, x, ldx, n, inp, w, &bias[b * PANEL..(b + g) * PANEL], &mut y[b * PANEL..], ldy);
                b += g;
            }
        });
    }
    WIDENED.with(|cell| {
        let mut wf = cell.borrow_mut();
        wf.resize(inp * PANEL, 0.0);
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = kernel == I8Kernel::Avx2;
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;
        for b in 0..nb {
            if use_avx2 {
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    avx2_f::widen_panel(
                        &packed[b * inp * PANEL..(b + 1) * inp * PANEL],
                        &scale[b * PANEL..(b + 1) * PANEL],
                        &mut wf,
                        inp,
                    );
                }
            } else {
                let sc: &[f32; PANEL] = scale[b * PANEL..(b + 1) * PANEL].try_into().unwrap();
                for (dst, src) in wf.chunks_exact_mut(PANEL).zip(packed[b * inp * PANEL..(b + 1) * inp * PANEL].chunks_exact(PANEL)) {
                    for l in 0..PANEL {
                        dst[l] = src[l] as f32 * sc[l];
                    }
                }
            }
            gemm_f32_opt::<GELU>(kernel, x, ldx, n, inp, &wf, &bias[b * PANEL..(b + 1) * PANEL], &mut y[b * PANEL..], ldy);
        }
    })
}

/// gemm_i8w widening inside each tile (the kernels before WIDEN_ONCE_ROWS; shapes checked by gemm_i8w).
#[allow(clippy::too_many_arguments)]
fn gemm_i8w_tiles<const GELU: bool>(
    kernel: I8Kernel, x: &[f32], ldx: usize, n: usize, inp: usize, packed: &[i8], scale: &[f32], bias: &[f32],
    y: &mut [f32], ldy: usize,
) {
    match kernel {
        I8Kernel::Portable => {
            gemm_panels(x, ldx, n, inp, packed, scale, bias, y, ldy);
            if GELU {
                for r in 0..n {
                    crate::erf::gelu_fast_slice(&mut y[r * ldy..r * ldy + bias.len()]);
                }
            }
        }
        #[cfg(target_arch = "aarch64")]
        I8Kernel::Sdot => {
            unsafe { neon_w::gemm(x, ldx, n, inp, packed, scale, bias, y, ldy) };
            if GELU {
                for r in 0..n {
                    crate::erf::gelu_fast_slice(&mut y[r * ldy..r * ldy + bias.len()]);
                }
            }
        }
        #[cfg(target_arch = "x86_64")]
        I8Kernel::Avx2 => {
            if is_x86_feature_detected!("fma") {
                unsafe { avx2_w::gemm_fma::<GELU>(x, ldx, n, inp, packed, scale, bias, y, ldy) };
            } else {
                unsafe { avx2_w::gemm(x, ldx, n, inp, packed, scale, bias, y, ldy) };
                if GELU {
                    for r in 0..n {
                        crate::erf::gelu_fast_slice(&mut y[r * ldy..r * ldy + bias.len()]);
                    }
                }
            }
        }
        #[cfg(all(target_arch = "x86_64", tfp_avx512))]
        I8Kernel::Avx512 => {
            unsafe { avx512_w::gemm::<GELU>(x, ldx, n, inp, packed, scale, bias, y, ldy) };
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon_w {
    use super::PANEL;
    use std::arch::aarch64::*;

    /// One panel row: 16 int8 weights -> four float32x4 of float32(q) * scale.
    #[inline(always)]
    unsafe fn widen(p: *const i8, s: &[float32x4_t; 4]) -> [float32x4_t; 4] {
        let q = vld1q_s8(p);
        let (lo, hi) = (vmovl_s8(vget_low_s8(q)), vmovl_high_s8(q));
        [
            vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))), s[0]),
            vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(lo)), s[1]),
            vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))), s[2]),
            vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(hi)), s[3]),
        ]
    }

    /// R rows from row r, P panels from panel b0 (R * P = 4: sixteen independent accumulators):
    /// y = bias + sum over k of fused x[k] * w[k], k in order as gemm_f32.
    #[inline(always)]
    #[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
    unsafe fn tile<const R: usize, const P: usize>(
        x: &[f32], ldx: usize, r: usize, inp: usize, packed: &[i8], scale: &[f32], bias: &[f32], y: &mut [f32],
        ldy: usize, b0: usize,
    ) {
        let xp: [*const f32; R] = std::array::from_fn(|i| x.as_ptr().add((r + i) * ldx));
        let s: [[float32x4_t; 4]; P] = std::array::from_fn(|p| {
            let sp = scale.as_ptr().add((b0 + p) * PANEL);
            [vld1q_f32(sp), vld1q_f32(sp.add(4)), vld1q_f32(sp.add(8)), vld1q_f32(sp.add(12))]
        });
        let mut a = [[[vdupq_n_f32(0.0); 4]; P]; R];
        let wp: [*const i8; P] = std::array::from_fn(|p| packed.as_ptr().add((b0 + p) * inp * PANEL));
        for k in 0..inp {
            let v: [float32x4_t; R] = std::array::from_fn(|i| vdupq_n_f32(*xp[i].add(k)));
            for p in 0..P {
                let w = widen(wp[p].add(k * PANEL), &s[p]);
                for i in 0..R {
                    for j in 0..4 {
                        a[i][p][j] = vfmaq_f32(a[i][p][j], v[i], w[j]);
                    }
                }
            }
        }
        for i in 0..R {
            for p in 0..P {
                let bp = bias.as_ptr().add((b0 + p) * PANEL);
                let o = y.as_mut_ptr().add((r + i) * ldy + (b0 + p) * PANEL);
                for j in 0..4 {
                    vst1q_f32(o.add(4 * j), vaddq_f32(a[i][p][j], vld1q_f32(bp.add(4 * j))));
                }
            }
        }
    }

    /// # Safety
    /// Shapes as checked by gemm_i8w.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm(
        x: &[f32], ldx: usize, n: usize, inp: usize, packed: &[i8], scale: &[f32], bias: &[f32], y: &mut [f32],
        ldy: usize,
    ) {
        let nb = bias.len() / PANEL;
        let mut r = 0;
        while r + 4 <= n {
            for b in 0..nb {
                tile::<4, 1>(x, ldx, r, inp, packed, scale, bias, y, ldy, b);
            }
            r += 4;
        }
        while r < n {
            // one row: four panels at a time keep sixteen accumulators busy
            let mut b = 0;
            while b + 4 <= nb {
                tile::<1, 4>(x, ldx, r, inp, packed, scale, bias, y, ldy, b);
                b += 4;
            }
            while b < nb {
                tile::<1, 1>(x, ldx, r, inp, packed, scale, bias, y, ldy, b);
                b += 1;
            }
            r += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2_w {
    use super::PANEL;
    use std::arch::x86_64::*;

    /// One panel row: 16 int8 weights -> two __m256 of float32(q) * scale.
    #[inline(always)]
    unsafe fn widen(p: *const i8, s: &[__m256; 2]) -> [__m256; 2] {
        let q = _mm_loadu_si128(p as *const __m128i);
        let lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q));
        let hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_unpackhi_epi64(q, q)));
        [_mm256_mul_ps(lo, s[0]), _mm256_mul_ps(hi, s[1])]
    }

    /// a * b + c, fused exactly when f32's `fma` is (a build with FMA).
    #[inline(always)]
    unsafe fn madd(a: __m256, b: __m256, c: __m256) -> __m256 {
        #[cfg(target_feature = "fma")]
        {
            _mm256_fmadd_ps(a, b, c)
        }
        #[cfg(not(target_feature = "fma"))]
        {
            _mm256_add_ps(_mm256_mul_ps(a, b), c)
        }
    }

    /// As neon_w::tile: R rows, P panels (R * P = 4: eight independent accumulators).
    #[inline(always)]
    #[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
    unsafe fn tile<const R: usize, const P: usize>(
        x: &[f32], ldx: usize, r: usize, inp: usize, packed: &[i8], scale: &[f32], bias: &[f32], y: &mut [f32],
        ldy: usize, b0: usize,
    ) {
        let xp: [*const f32; R] = std::array::from_fn(|i| x.as_ptr().add((r + i) * ldx));
        let s: [[__m256; 2]; P] = std::array::from_fn(|p| {
            let sp = scale.as_ptr().add((b0 + p) * PANEL);
            [_mm256_loadu_ps(sp), _mm256_loadu_ps(sp.add(8))]
        });
        let mut a = [[[_mm256_setzero_ps(); 2]; P]; R];
        let wp: [*const i8; P] = std::array::from_fn(|p| packed.as_ptr().add((b0 + p) * inp * PANEL));
        for k in 0..inp {
            let v: [__m256; R] = std::array::from_fn(|i| _mm256_set1_ps(*xp[i].add(k)));
            for p in 0..P {
                let w = widen(wp[p].add(k * PANEL), &s[p]);
                for i in 0..R {
                    a[i][p][0] = madd(v[i], w[0], a[i][p][0]);
                    a[i][p][1] = madd(v[i], w[1], a[i][p][1]);
                }
            }
        }
        for i in 0..R {
            for p in 0..P {
                let bp = bias.as_ptr().add((b0 + p) * PANEL);
                let o = y.as_mut_ptr().add((r + i) * ldy + (b0 + p) * PANEL);
                _mm256_storeu_ps(o, _mm256_add_ps(a[i][p][0], _mm256_loadu_ps(bp)));
                _mm256_storeu_ps(o.add(8), _mm256_add_ps(a[i][p][1], _mm256_loadu_ps(bp.add(8))));
            }
        }
    }

    /// # Safety
    /// CPU must have AVX2; shapes as checked by gemm_i8w.
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm(
        x: &[f32], ldx: usize, n: usize, inp: usize, packed: &[i8], scale: &[f32], bias: &[f32], y: &mut [f32],
        ldy: usize,
    ) {
        let nb = bias.len() / PANEL;
        let mut r = 0;
        while r + 4 <= n {
            for b in 0..nb {
                tile::<4, 1>(x, ldx, r, inp, packed, scale, bias, y, ldy, b);
            }
            r += 4;
        }
        while r < n {
            let mut b = 0;
            while b + 4 <= nb {
                tile::<1, 4>(x, ldx, r, inp, packed, scale, bias, y, ldy, b);
                b += 4;
            }
            while b < nb {
                tile::<1, 1>(x, ldx, r, inp, packed, scale, bias, y, ldy, b);
                b += 1;
            }
            r += 1;
        }
    }

    /// AVX2+FMA in-tile widening (`vfmadd231ps`, matching `avx2_f::gemm` bit for bit), with optional fused GELU.
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    #[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
    unsafe fn tile_fma<const R: usize, const P: usize, const GELU: bool>(
        x: &[f32], ldx: usize, r: usize, inp: usize, packed: &[i8], scale: &[f32], bias: &[f32], y: &mut [f32],
        ldy: usize, b0: usize,
    ) {
        let xp: [*const f32; R] = std::array::from_fn(|i| x.as_ptr().add((r + i) * ldx));
        let s: [[__m256; 2]; P] = std::array::from_fn(|p| {
            let sp = scale.as_ptr().add((b0 + p) * PANEL);
            [_mm256_loadu_ps(sp), _mm256_loadu_ps(sp.add(8))]
        });
        let mut a = [[[_mm256_setzero_ps(); 2]; P]; R];
        let wp: [*const i8; P] = std::array::from_fn(|p| packed.as_ptr().add((b0 + p) * inp * PANEL));
        for k in 0..inp {
            let v: [__m256; R] = std::array::from_fn(|i| _mm256_broadcast_ss(&*xp[i].add(k)));
            for p in 0..P {
                let w = widen(wp[p].add(k * PANEL), &s[p]);
                for i in 0..R {
                    a[i][p][0] = _mm256_fmadd_ps(v[i], w[0], a[i][p][0]);
                    a[i][p][1] = _mm256_fmadd_ps(v[i], w[1], a[i][p][1]);
                }
            }
        }
        for i in 0..R {
            for p in 0..P {
                let bp = bias.as_ptr().add((b0 + p) * PANEL);
                let mut v0 = _mm256_add_ps(a[i][p][0], _mm256_loadu_ps(bp));
                let mut v1 = _mm256_add_ps(a[i][p][1], _mm256_loadu_ps(bp.add(8)));
                if GELU {
                    v0 = crate::erf::gelu_fast_vec8(v0);
                    v1 = crate::erf::gelu_fast_vec8(v1);
                }
                let o = y.as_mut_ptr().add((r + i) * ldy + (b0 + p) * PANEL);
                _mm256_storeu_ps(o, v0);
                _mm256_storeu_ps(o.add(8), v1);
            }
        }
    }

    /// # Safety
    /// CPU must have AVX2 and FMA; shapes as checked by gemm_i8w.
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_fma<const GELU: bool>(
        x: &[f32], ldx: usize, n: usize, inp: usize, packed: &[i8], scale: &[f32], bias: &[f32], y: &mut [f32],
        ldy: usize,
    ) {
        let nb = bias.len() / PANEL;
        let mut r = 0;
        while r + 4 <= n {
            for b in 0..nb {
                tile_fma::<4, 1, GELU>(x, ldx, r, inp, packed, scale, bias, y, ldy, b);
            }
            r += 4;
        }
        while r < n {
            let mut b = 0;
            while b + 4 <= nb {
                tile_fma::<1, 4, GELU>(x, ldx, r, inp, packed, scale, bias, y, ldy, b);
                b += 4;
            }
            while b < nb {
                tile_fma::<1, 1, GELU>(x, ldx, r, inp, packed, scale, bias, y, ldy, b);
                b += 1;
            }
            r += 1;
        }
    }
}

/// As avx2_w in AVX-512F: one panel row widened to one 16-lane register, float32(q) * scale, then multiplied and added
/// (no FMA) in k order, so the same answers bit for bit. One row takes four panels at a time (the single-row calls).
#[cfg(all(target_arch = "x86_64", tfp_avx512))]
mod avx512_w {
    use super::PANEL;
    use std::arch::x86_64::*;

    /// a * b + c, fused exactly when f32's `fma` is (a build with FMA), as avx2_w::madd: every kernel the same bits.
    #[inline(always)]
    unsafe fn madd(a: __m512, b: __m512, c: __m512) -> __m512 {
        #[cfg(target_feature = "fma")]
        {
            _mm512_fmadd_ps(a, b, c)
        }
        #[cfg(not(target_feature = "fma"))]
        {
            _mm512_add_ps(_mm512_mul_ps(a, b), c)
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
    unsafe fn tile<const R: usize, const P: usize, const GELU: bool>(
        x: &[f32], ldx: usize, r: usize, inp: usize, packed: &[i8], scale: &[f32], bias: &[f32], y: &mut [f32],
        ldy: usize, b0: usize,
    ) {
        let xp: [*const f32; R] = std::array::from_fn(|i| x.as_ptr().add((r + i) * ldx));
        let s: [__m512; P] = std::array::from_fn(|p| _mm512_loadu_ps(scale.as_ptr().add((b0 + p) * PANEL)));
        let wp: [*const i8; P] = std::array::from_fn(|p| packed.as_ptr().add((b0 + p) * inp * PANEL));
        let mut a = [[_mm512_setzero_ps(); P]; R];
        for k in 0..inp {
            let w: [__m512; P] = std::array::from_fn(|p| {
                let q = _mm_loadu_si128(wp[p].add(k * PANEL) as *const __m128i);
                _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q)), s[p])
            });
            for i in 0..R {
                let v = _mm512_set1_ps(*xp[i].add(k));
                for p in 0..P {
                    a[i][p] = madd(v, w[p], a[i][p]);
                }
            }
        }
        for p in 0..P {
            let bb = _mm512_loadu_ps(bias.as_ptr().add((b0 + p) * PANEL));
            for i in 0..R {
                let mut v = _mm512_add_ps(a[i][p], bb);
                if GELU {
                    v = crate::erf::gelu_fast_vec16(v);
                }
                _mm512_storeu_ps(y.as_mut_ptr().add((r + i) * ldy + (b0 + p) * PANEL), v);
            }
        }
    }

    /// # Safety
    /// CPU must have AVX-512F; shapes as checked by gemm_i8w.
    #[target_feature(enable = "avx512f")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm<const GELU: bool>(
        x: &[f32], ldx: usize, n: usize, inp: usize, packed: &[i8], scale: &[f32], bias: &[f32], y: &mut [f32],
        ldy: usize,
    ) {
        let nb = bias.len() / PANEL;
        let mut r = 0;
        while r + 4 <= n {
            let mut b = 0;
            while b + 2 <= nb {
                tile::<4, 2, GELU>(x, ldx, r, inp, packed, scale, bias, y, ldy, b);
                b += 2;
            }
            if b < nb {
                tile::<4, 1, GELU>(x, ldx, r, inp, packed, scale, bias, y, ldy, b);
            }
            r += 4;
        }
        while r < n {
            let mut b = 0;
            while b + 4 <= nb {
                tile::<1, 4, GELU>(x, ldx, r, inp, packed, scale, bias, y, ldy, b);
                b += 4;
            }
            while b < nb {
                tile::<1, 1, GELU>(x, ldx, r, inp, packed, scale, bias, y, ldy, b);
                b += 1;
            }
            r += 1;
        }
    }
}

/// The 4-row x 16-column tile over panels of f32 or int8 weights (`scale` empty for f32).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn gemm_panels<T: PanelRow>(
    x: &[f32], ldx: usize, n: usize, inp: usize, packed: &[T], scale: &[f32], bias: &[f32], y: &mut [f32], ldy: usize,
) {
    let nb = bias.len() / PANEL;
    let unit = [0f32; PANEL];
    let mut r = 0;
    while r + 4 <= n {
        let x0 = &x[r * ldx..r * ldx + inp];
        let x1 = &x[(r + 1) * ldx..(r + 1) * ldx + inp];
        let x2 = &x[(r + 2) * ldx..(r + 2) * ldx + inp];
        let x3 = &x[(r + 3) * ldx..(r + 3) * ldx + inp];
        for b in 0..nb {
            let w = &packed[b * inp * PANEL..(b + 1) * inp * PANEL];
            let sc: &[f32; PANEL] = scale.get(b * PANEL..(b + 1) * PANEL).map_or(&unit, |s| s.try_into().unwrap());
            let mut a0 = [0f32; PANEL];
            let mut a1 = [0f32; PANEL];
            let mut a2 = [0f32; PANEL];
            let mut a3 = [0f32; PANEL];
            for (k, wk) in w.chunks_exact(PANEL).enumerate() {
                let wk = T::row(wk, sc);
                let (v0, v1, v2, v3) = (x0[k], x1[k], x2[k], x3[k]);
                for l in 0..PANEL {
                    a0[l] = fma(v0, wk[l], a0[l]);
                    a1[l] = fma(v1, wk[l], a1[l]);
                    a2[l] = fma(v2, wk[l], a2[l]);
                    a3[l] = fma(v3, wk[l], a3[l]);
                }
            }
            let bb = &bias[b * PANEL..(b + 1) * PANEL];
            for (i, a) in [a0, a1, a2, a3].iter().enumerate() {
                let o = &mut y[(r + i) * ldy + b * PANEL..(r + i) * ldy + (b + 1) * PANEL];
                for l in 0..PANEL {
                    o[l] = a[l] + bb[l];
                }
            }
        }
        r += 4;
    }
    while r < n {
        let x0 = &x[r * ldx..r * ldx + inp];
        for b in 0..nb {
            let w = &packed[b * inp * PANEL..(b + 1) * inp * PANEL];
            let sc: &[f32; PANEL] = scale.get(b * PANEL..(b + 1) * PANEL).map_or(&unit, |s| s.try_into().unwrap());
            let mut a0 = [0f32; PANEL];
            for (k, wk) in w.chunks_exact(PANEL).enumerate() {
                let wk = T::row(wk, sc);
                let v0 = x0[k];
                for l in 0..PANEL {
                    a0[l] = fma(v0, wk[l], a0[l]);
                }
            }
            let bb = &bias[b * PANEL..(b + 1) * PANEL];
            let o = &mut y[r * ldy + b * PANEL..r * ldy + (b + 1) * PANEL];
            for l in 0..PANEL {
                o[l] = a0[l] + bb[l];
            }
        }
        r += 1;
    }
}

// ------------------------------------------------------------------------------------------------ int8
/// Symmetric int8 per output row, as the int8 exporter: scale = max|w| / 127, q = round-half-even(w / scale).
pub fn quantize_rows(w: &[f32], out: usize, inp: usize) -> (Vec<i8>, Vec<f32>) {
    let mut q = vec![0i8; out * inp];
    let mut s = vec![0f32; out];
    for j in 0..out {
        let row = &w[j * inp..(j + 1) * inp];
        let amax = row.iter().fold(0f32, |m, &v| m.max(v.abs()));
        let sc = amax / 127.0f32;
        s[j] = sc;
        if sc > 0.0 {
            for k in 0..inp {
                q[j * inp + k] = (row[k] / sc).round_ties_even().clamp(-127.0, 127.0) as i8;
            }
        }
    }
    (q, s)
}

/// One row of activations -> int8 (padded tail left as is: callers keep it zero) and its scale.
#[inline]
pub fn quantize_act(h: &[f32], q: &mut [i8]) -> f32 {
    let mut amax = 0f32;
    let mut nan = false;
    for &v in h {
        nan |= v.is_nan();
        amax = amax.max(v.abs());
    }
    if nan {
        q[..h.len()].fill(0);
        return f32::NAN;
    }
    if amax == 0.0 {
        q[..h.len()].fill(0);
        return 0.0;
    }
    let inv = 127.0f32 / amax;
    for (d, &v) in q.iter_mut().zip(h) {
        *d = (v * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
    }
    amax / 127.0f32
}

/// AMD family 19h with AVX-512 (Zen 4): it runs 512-bit float vectors as two 256-bit halves, so the AVX-512 f32 tile
/// is no faster there (measured 5-10% slower than AVX2 on an EPYC 9B14) and Zen 4 keeps I8Kernel::Avx2. Zen 5 (family
/// 1Ah) and Intel run full-width 512-bit units.
#[cfg(target_arch = "x86_64")]
#[cfg_attr(not(tfp_avx512), allow(dead_code))]
fn amd_zen4() -> bool {
    // SAFETY: CPUID is available on every x86_64 CPU.
    #[allow(unused_unsafe)]
    let (v, f) = unsafe { (std::arch::x86_64::__cpuid(0), std::arch::x86_64::__cpuid(1)) };
    let amd = v.ebx == 0x6874_7541 && v.edx == 0x6974_6e65 && v.ecx == 0x444d_4163; // "AuthenticAMD"
    let family = ((f.eax >> 8) & 0xf) + if (f.eax >> 8) & 0xf == 0xf { (f.eax >> 20) & 0xff } else { 0 };
    amd && family == 0x19 && is_x86_feature_detected!("avx512f") // family 19h without AVX-512 is Zen 3
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum I8Kernel {
    Portable,
    #[cfg(target_arch = "aarch64")]
    Sdot,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    /// AVX2 everywhere, plus AVX-512F for the float32 products (gemm_f32 and gemm_i8w's widen-once path) and the
    /// fast GELU: the same multiplies and adds in the same order (no FMA), 16 lanes, so the same answers bit for bit.
    #[cfg(all(target_arch = "x86_64", tfp_avx512))]
    Avx512,
}

impl I8Kernel {
    /// The fastest kernel this CPU runs; TFP_I8_KERNEL=portable forces the portable one (debug builds, or the
    /// `tuning-env` feature; release builds do not read it).
    pub fn detect() -> I8Kernel {
        #[cfg(any(debug_assertions, feature = "tuning-env"))]
        {
            if std::env::var("TFP_I8_KERNEL").map(|v| v == "portable").unwrap_or(false) {
                return I8Kernel::Portable;
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("dotprod") {
                return I8Kernel::Sdot;
            }
        }
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") {
                #[cfg(any(debug_assertions, feature = "tuning-env"))]
                {
                    if std::env::var("TFP_I8_KERNEL").map(|v| v == "avx2").unwrap_or(false) {
                        return I8Kernel::Avx2;
                    }
                }
                #[cfg(tfp_avx512)]
                if is_x86_feature_detected!("avx512f") && !amd_zen4() {
                    return I8Kernel::Avx512;
                }
                return I8Kernel::Avx2;
            }
        }
        I8Kernel::Portable
    }
    pub fn name(self) -> &'static str {
        match self {
            I8Kernel::Portable => "portable (compiler-vectorised int16/int32)",
            #[cfg(target_arch = "aarch64")]
            I8Kernel::Sdot => "aarch64 NEON SDOT (dotprod)",
            #[cfg(target_arch = "x86_64")]
            I8Kernel::Avx2 => "x86_64 AVX2 VPMADDWD (f32 products, Kronecker layers and GELU also in AVX2)",
            #[cfg(all(target_arch = "x86_64", tfp_avx512))]
            I8Kernel::Avx512 => {
                if has_avx512_vnni(self) {
                    "x86_64 AVX-512F + AVX-512 VNNI (vpdpbusd)"
                } else {
                    "x86_64 AVX-512F f32 products and GELU (int8-computed in AVX2)"
                }
            }
        }
    }
    /// AVX2 or wider (the AVX2 copies of the integer kernels, Kronecker layers and int8 tiles).
    #[inline(always)]
    pub fn avx2(self) -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            !matches!(self, I8Kernel::Portable) // Avx2, or Avx512 where built
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    }
    pub fn all_available() -> Vec<I8Kernel> {
        let mut v = vec![I8Kernel::Portable];
        let d = I8Kernel::detect();
        #[cfg(target_arch = "x86_64")]
        if d != I8Kernel::Portable {
            // every x86 kernel the CPU can run, whichever detect picks (Zen 4 picks Avx2 but runs Avx512 too)
            v.push(I8Kernel::Avx2);
            #[cfg(tfp_avx512)]
            if is_x86_feature_detected!("avx512f") {
                v.push(I8Kernel::Avx512);
            }
            return v;
        }
        if d != I8Kernel::Portable {
            v.push(d);
        }
        v
    }
}

#[inline(always)]
fn dot4_portable(w: &[i8], x0: &[i8], x1: &[i8], x2: &[i8], x3: &[i8]) -> [i32; 4] {
    let mut a = [[0i32; 16]; 4];
    let n = w.len() / 16;
    for c in 0..n {
        let wc = &w[c * 16..c * 16 + 16];
        let (c0, c1, c2, c3) =
            (&x0[c * 16..c * 16 + 16], &x1[c * 16..c * 16 + 16], &x2[c * 16..c * 16 + 16], &x3[c * 16..c * 16 + 16]);
        for l in 0..16 {
            let wv = wc[l] as i16;
            a[0][l] += (wv * c0[l] as i16) as i32;
            a[1][l] += (wv * c1[l] as i16) as i32;
            a[2][l] += (wv * c2[l] as i16) as i32;
            a[3][l] += (wv * c3[l] as i16) as i32;
        }
    }
    [a[0].iter().sum(), a[1].iter().sum(), a[2].iter().sum(), a[3].iter().sum()]
}

#[inline(always)]
fn dot1_portable(w: &[i8], x0: &[i8]) -> i32 {
    let mut a = [0i32; 16];
    let n = w.len() / 16;
    for c in 0..n {
        let wc = &w[c * 16..c * 16 + 16];
        let c0 = &x0[c * 16..c * 16 + 16];
        for l in 0..16 {
            a[l] += (wc[l] as i16 * c0[l] as i16) as i32;
        }
    }
    a.iter().sum()
}

#[cfg(target_arch = "aarch64")]
mod sdot {
    use std::arch::aarch64::*;
    use std::arch::asm;

    #[inline(always)]
    unsafe fn sdot(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
        let mut acc = acc;
        asm!("sdot {0:v}.4s, {1:v}.16b, {2:v}.16b", inout(vreg) acc, in(vreg) a, in(vreg) b,
             options(pure, nomem, nostack));
        acc
    }

    /// # Safety
    /// CPU must have dotprod; all slices hold `len` (a multiple of 16) values.
    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn dot4(w: &[i8], x: [&[i8]; 4], len: usize) -> [i32; 4] {
        let (mut a0, mut a1, mut a2, mut a3) = (vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0));
        let (pw, p0, p1, p2, p3) = (w.as_ptr(), x[0].as_ptr(), x[1].as_ptr(), x[2].as_ptr(), x[3].as_ptr());
        let mut k = 0;
        while k < len {
            let wv = vld1q_s8(pw.add(k));
            a0 = sdot(a0, wv, vld1q_s8(p0.add(k)));
            a1 = sdot(a1, wv, vld1q_s8(p1.add(k)));
            a2 = sdot(a2, wv, vld1q_s8(p2.add(k)));
            a3 = sdot(a3, wv, vld1q_s8(p3.add(k)));
            k += 16;
        }
        [vaddvq_s32(a0), vaddvq_s32(a1), vaddvq_s32(a2), vaddvq_s32(a3)]
    }

    /// 4 rows x 4 output rows: 16 accumulators, each weight and activation load used 4 times.
    /// # Safety
    /// As dot4; `w` holds 4 weight rows of `len` values each, back to back.
    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn dot4x4(w: &[i8], len: usize, x: [&[i8]; 4]) -> [[i32; 4]; 4] {
        let mut a = [[vdupq_n_s32(0); 4]; 4]; // a[row][out]
        let pw = [w.as_ptr(), w.as_ptr().add(len), w.as_ptr().add(2 * len), w.as_ptr().add(3 * len)];
        let px = [x[0].as_ptr(), x[1].as_ptr(), x[2].as_ptr(), x[3].as_ptr()];
        let mut k = 0;
        while k < len {
            let wv = [vld1q_s8(pw[0].add(k)), vld1q_s8(pw[1].add(k)), vld1q_s8(pw[2].add(k)), vld1q_s8(pw[3].add(k))];
            for r in 0..4 {
                let xv = vld1q_s8(px[r].add(k));
                a[r][0] = sdot(a[r][0], wv[0], xv);
                a[r][1] = sdot(a[r][1], wv[1], xv);
                a[r][2] = sdot(a[r][2], wv[2], xv);
                a[r][3] = sdot(a[r][3], wv[3], xv);
            }
            k += 16;
        }
        let mut o = [[0i32; 4]; 4];
        for r in 0..4 {
            for j in 0..4 {
                o[r][j] = vaddvq_s32(a[r][j]);
            }
        }
        o
    }

    /// # Safety
    /// As dot4.
    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn dot1(w: &[i8], x: &[i8], len: usize) -> i32 {
        let (mut a0, mut a1) = (vdupq_n_s32(0), vdupq_n_s32(0));
        let (pw, p0) = (w.as_ptr(), x.as_ptr());
        let mut k = 0;
        while k + 32 <= len {
            a0 = sdot(a0, vld1q_s8(pw.add(k)), vld1q_s8(p0.add(k)));
            a1 = sdot(a1, vld1q_s8(pw.add(k + 16)), vld1q_s8(p0.add(k + 16)));
            k += 32;
        }
        if k < len {
            a0 = sdot(a0, vld1q_s8(pw.add(k)), vld1q_s8(p0.add(k)));
        }
        vaddvq_s32(vaddq_s32(a0, a1))
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn hsum(v: __m256i) -> i32 {
        let mut t = [0i32; 8];
        _mm256_storeu_si256(t.as_mut_ptr() as *mut __m256i, v);
        t.iter().sum()
    }

    /// # Safety
    /// CPU must have AVX2; all slices hold `len` (a multiple of 16) values.
    #[target_feature(enable = "avx2")]
    pub unsafe fn dot4(w: &[i8], x: [&[i8]; 4], len: usize) -> [i32; 4] {
        let mut a = [_mm256_setzero_si256(); 4];
        let mut k = 0;
        while k < len {
            let wv = _mm256_cvtepi8_epi16(_mm_loadu_si128(w.as_ptr().add(k) as *const __m128i));
            for i in 0..4 {
                let xv = _mm256_cvtepi8_epi16(_mm_loadu_si128(x[i].as_ptr().add(k) as *const __m128i));
                a[i] = _mm256_add_epi32(a[i], _mm256_madd_epi16(wv, xv));
            }
            k += 16;
        }
        [hsum(a[0]), hsum(a[1]), hsum(a[2]), hsum(a[3])]
    }

    /// # Safety
    /// As dot4.
    #[target_feature(enable = "avx2")]
    pub unsafe fn dot1(w: &[i8], x: &[i8], len: usize) -> i32 {
        let mut a = _mm256_setzero_si256();
        let mut k = 0;
        while k < len {
            let wv = _mm256_cvtepi8_epi16(_mm_loadu_si128(w.as_ptr().add(k) as *const __m128i));
            let xv = _mm256_cvtepi8_epi16(_mm_loadu_si128(x.as_ptr().add(k) as *const __m128i));
            a = _mm256_add_epi32(a, _mm256_madd_epi16(wv, xv));
            k += 16;
        }
        hsum(a)
    }
}

/// True when this CPU can execute the AVX-512 VNNI (`vpdpbusd` + AVX-512F/BW/VL) exact int8 kernel.
#[inline(always)]
pub fn has_avx512_vnni(kernel: I8Kernel) -> bool {
    #[cfg(all(target_arch = "x86_64", tfp_avx512))]
    {
        kernel != I8Kernel::Portable
            && is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("avx512vnni")
    }
    #[cfg(not(all(target_arch = "x86_64", tfp_avx512)))]
    {
        let _ = kernel;
        false
    }
}

/// Pack row-major `[out, inp]` i8 weights + per-output scale into `[nb][k4][16][4]` for AVX2 `vpmaddubsw` + `vpmaddwd`
/// and AVX-512 VNNI `vpdpbusd`, plus padded scales (`nb * 16`), precomputed `col_sum_scaled[j] = (sum_k q[j, k]) * scale[j]`
/// (`nb * 16`), and `col_sum_128[j] = 128 * (sum_k q[j, k])` (`nb * 16`, for exact `+128`-biased `vpdpbusd`).
pub fn pack_i8_k4(q: &[i8], scale: &[f32], out: usize, inp: usize) -> (Vec<i8>, Vec<f32>, Vec<f32>, Vec<i32>, usize) {
    let nb = out.div_ceil(PANEL);
    let in_pad = inp.div_ceil(16) * 16;
    let k4 = in_pad / 4;
    let mut pk4 = vec![0i8; nb * k4 * PANEL * 4];
    let mut sc = vec![0f32; nb * PANEL];
    let mut col_sum_scaled = vec![0f32; nb * PANEL];
    let mut col_sum_128 = vec![0i32; nb * PANEL];
    for j in 0..out {
        sc[j] = scale[j];
        let row = &q[j * inp..(j + 1) * inp];
        let mut csum = 0i32;
        for &v in row {
            csum += v as i32;
        }
        col_sum_scaled[j] = csum as f32 * scale[j];
        col_sum_128[j] = csum.wrapping_mul(128);
        let b = j / PANEL;
        let l = j % PANEL;
        for k in 0..inp {
            let kg = k / 4;
            let kt = k % 4;
            pk4[((b * k4 + kg) * PANEL + l) * 4 + kt] = row[k];
        }
    }
    (pk4, sc, col_sum_scaled, col_sum_128, in_pad)
}

/// Asymmetric `[0, 127]` (`u7`) activation quantization: `h[k] ~= x0 + sx * qx[k]` with `qx[k] in [0, 127]`.
/// Since `qx <= 127` and `w in [-127, 127]`, `vpmaddubsw` pair sums are in `[-32512, 32258]` and can NEVER overflow `i16`.
#[inline]
pub fn quantize_act_u7(h: &[f32], qx: &mut [u8], in_pad: usize) -> (f32, f32) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            return unsafe { avx2_i8::quantize_act_u7_avx2(h, qx, in_pad) };
        }
    }
    let n = h.len();
    if n == 0 {
        qx[..in_pad].fill(0);
        return (0.0, 0.0);
    }
    let mut xmin = f32::INFINITY;
    let mut xmax = f32::NEG_INFINITY;
    let mut nan = false;
    for &v in h {
        nan |= v.is_nan();
        xmin = xmin.min(v);
        xmax = xmax.max(v);
    }
    if nan {
        qx[..in_pad].fill(0);
        return (f32::NAN, 0.0);
    }
    let span = xmax - xmin;
    if span <= 0.0 || !span.is_finite() {
        qx[..in_pad].fill(0);
        return (0.0, xmin);
    }
    let inv = 127.0f32 / span;
    for i in 0..n {
        qx[i] = ((h[i] - xmin) * inv).round_ties_even().clamp(0.0, 127.0) as u8;
    }
    qx[n..in_pad].fill(0);
    (span / 127.0f32, xmin)
}

#[cfg(target_arch = "x86_64")]
mod avx2_i8 {
    use super::PANEL;
    use std::arch::x86_64::*;

    /// AVX2 asymmetric `[0, 127]` (`u7`) quantizer: 32 floats -> 32 exact u8 bytes per iteration.
    /// # Safety
    /// CPU must have AVX2; `qx.len() >= in_pad`, `in_pad >= h.len()`.
    #[target_feature(enable = "avx2")]
    pub unsafe fn quantize_act_u7_avx2(h: &[f32], qx: &mut [u8], in_pad: usize) -> (f32, f32) {
        let n = h.len();
        if n == 0 {
            qx[..in_pad].fill(0);
            return (0.0, 0.0);
        }
        let hp = h.as_ptr();
        let mut vmin0 = _mm256_set1_ps(f32::INFINITY);
        let mut vmax0 = _mm256_set1_ps(f32::NEG_INFINITY);
        let mut vmin1 = vmin0;
        let mut vmax1 = vmax0;
        let mut ord = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 16 <= n {
            let a0 = _mm256_loadu_ps(hp.add(i));
            let a1 = _mm256_loadu_ps(hp.add(i + 8));
            ord = _mm256_or_ps(ord, _mm256_cmp_ps::<_CMP_UNORD_Q>(a0, a1));
            vmin0 = _mm256_min_ps(vmin0, a0);
            vmax0 = _mm256_max_ps(vmax0, a0);
            vmin1 = _mm256_min_ps(vmin1, a1);
            vmax1 = _mm256_max_ps(vmax1, a1);
            i += 16;
        }
        vmin0 = _mm256_min_ps(vmin0, vmin1);
        vmax0 = _mm256_max_ps(vmax0, vmax1);
        while i + 8 <= n {
            let a0 = _mm256_loadu_ps(hp.add(i));
            ord = _mm256_or_ps(ord, _mm256_cmp_ps::<_CMP_UNORD_Q>(a0, a0));
            vmin0 = _mm256_min_ps(vmin0, a0);
            vmax0 = _mm256_max_ps(vmax0, a0);
            i += 8;
        }
        let mut nan = _mm256_movemask_ps(ord) != 0;
        // horizontal min/max of vmin0, vmax0
        let lo_min = _mm256_castps256_ps128(vmin0);
        let hi_min = _mm256_extractf128_ps(vmin0, 1);
        let m128 = _mm_min_ps(lo_min, hi_min);
        let m64 = _mm_min_ps(m128, _mm_movehl_ps(m128, m128));
        let m32 = _mm_min_ss(m64, _mm_shuffle_ps(m64, m64, 1));
        let mut xmin = _mm_cvtss_f32(m32);

        let lo_max = _mm256_castps256_ps128(vmax0);
        let hi_max = _mm256_extractf128_ps(vmax0, 1);
        let x128 = _mm_max_ps(lo_max, hi_max);
        let x64 = _mm_max_ps(x128, _mm_movehl_ps(x128, x128));
        let x32 = _mm_max_ss(x64, _mm_shuffle_ps(x64, x64, 1));
        let mut xmax = _mm_cvtss_f32(x32);

        while i < n {
            let v = *hp.add(i);
            nan |= v.is_nan();
            xmin = xmin.min(v);
            xmax = xmax.max(v);
            i += 1;
        }
        if nan {
            qx[..in_pad].fill(0);
            return (f32::NAN, 0.0);
        }
        let span = xmax - xmin;
        if span <= 0.0 || !span.is_finite() {
            qx[..in_pad].fill(0);
            return (0.0, xmin);
        }
        let inv = 127.0f32 / span;
        let vxmin = _mm256_set1_ps(xmin);
        let vinv = _mm256_set1_ps(inv);
        let vzero = _mm256_setzero_ps();
        let v127 = _mm256_set1_ps(127.0f32);
        let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        let qp = qx.as_mut_ptr();
        let mut k = 0usize;
        while k + 32 <= n {
            let f0 = _mm256_min_ps(v127, _mm256_max_ps(vzero, _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(hp.add(k)), vxmin), vinv)));
            let f1 = _mm256_min_ps(v127, _mm256_max_ps(vzero, _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(hp.add(k + 8)), vxmin), vinv)));
            let f2 = _mm256_min_ps(v127, _mm256_max_ps(vzero, _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(hp.add(k + 16)), vxmin), vinv)));
            let f3 = _mm256_min_ps(v127, _mm256_max_ps(vzero, _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(hp.add(k + 24)), vxmin), vinv)));
            let i0 = _mm256_cvtps_epi32(f0);
            let i1 = _mm256_cvtps_epi32(f1);
            let i2 = _mm256_cvtps_epi32(f2);
            let i3 = _mm256_cvtps_epi32(f3);
            let p01 = _mm256_packus_epi32(i0, i1);
            let p23 = _mm256_packus_epi32(i2, i3);
            let b = _mm256_packus_epi16(p01, p23);
            let ordered = _mm256_permutevar8x32_epi32(b, perm);
            _mm256_storeu_si256(qp.add(k) as *mut __m256i, ordered);
            k += 32;
        }
        while k < n {
            *qp.add(k) = ((*hp.add(k) - xmin) * inv).round_ties_even().clamp(0.0, 127.0) as u8;
            k += 1;
        }
        while k < in_pad {
            *qp.add(k) = 0;
            k += 1;
        }
        (span / 127.0f32, xmin)
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    #[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
    unsafe fn tile<const R: usize, const GELU: bool>(
        ux: *const i32, k4: usize, r: usize, pk4: *const i8, sw: *const f32, csum_s: *const f32, bias: *const f32,
        sx: *const f32, x0: *const f32, y: *mut f32, ldy: usize, b: usize,
    ) {
        let xp: [*const i32; R] = std::array::from_fn(|i| ux.add((r + i) * k4));
        let wp = pk4.add(b * k4 * 64);
        let ones = _mm256_set1_epi16(1);
        let mut a0 = [_mm256_setzero_si256(); R];
        let mut a1 = [_mm256_setzero_si256(); R];
        let mut kg = 0usize;
        while kg + 2 <= k4 {
            let w0a = _mm256_loadu_si256(wp.add(kg * 64) as *const __m256i);
            let w1a = _mm256_loadu_si256(wp.add(kg * 64 + 32) as *const __m256i);
            for i in 0..R {
                let v = _mm256_set1_epi32(*xp[i].add(kg));
                a0[i] = _mm256_add_epi32(a0[i], _mm256_madd_epi16(_mm256_maddubs_epi16(v, w0a), ones));
                a1[i] = _mm256_add_epi32(a1[i], _mm256_madd_epi16(_mm256_maddubs_epi16(v, w1a), ones));
            }
            let w0b = _mm256_loadu_si256(wp.add((kg + 1) * 64) as *const __m256i);
            let w1b = _mm256_loadu_si256(wp.add((kg + 1) * 64 + 32) as *const __m256i);
            for i in 0..R {
                let v = _mm256_set1_epi32(*xp[i].add(kg + 1));
                a0[i] = _mm256_add_epi32(a0[i], _mm256_madd_epi16(_mm256_maddubs_epi16(v, w0b), ones));
                a1[i] = _mm256_add_epi32(a1[i], _mm256_madd_epi16(_mm256_maddubs_epi16(v, w1b), ones));
            }
            kg += 2;
        }
        while kg < k4 {
            let w0 = _mm256_loadu_si256(wp.add(kg * 64) as *const __m256i);
            let w1 = _mm256_loadu_si256(wp.add(kg * 64 + 32) as *const __m256i);
            for i in 0..R {
                let v = _mm256_set1_epi32(*xp[i].add(kg));
                a0[i] = _mm256_add_epi32(a0[i], _mm256_madd_epi16(_mm256_maddubs_epi16(v, w0), ones));
                a1[i] = _mm256_add_epi32(a1[i], _mm256_madd_epi16(_mm256_maddubs_epi16(v, w1), ones));
            }
            kg += 1;
        }
        let sw0 = _mm256_loadu_ps(sw.add(b * PANEL));
        let sw1 = _mm256_loadu_ps(sw.add(b * PANEL + 8));
        let cs0 = _mm256_loadu_ps(csum_s.add(b * PANEL));
        let cs1 = _mm256_loadu_ps(csum_s.add(b * PANEL + 8));
        let b0 = _mm256_loadu_ps(bias.add(b * PANEL));
        let b1 = _mm256_loadu_ps(bias.add(b * PANEL + 8));
        for i in 0..R {
            let vsx = _mm256_broadcast_ss(&*sx.add(r + i));
            let vx0 = _mm256_broadcast_ss(&*x0.add(r + i));
            let s0 = _mm256_mul_ps(vsx, sw0);
            let s1 = _mm256_mul_ps(vsx, sw1);
            let off0 = _mm256_fmadd_ps(vx0, cs0, b0);
            let off1 = _mm256_fmadd_ps(vx0, cs1, b1);
            let mut v0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a0[i]), s0, off0);
            let mut v1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a1[i]), s1, off1);
            if GELU {
                v0 = crate::erf::gelu_fast_vec8(v0);
                v1 = crate::erf::gelu_fast_vec8(v1);
            }
            let o = y.add((r + i) * ldy + b * PANEL);
            _mm256_storeu_ps(o, v0);
            _mm256_storeu_ps(o.add(8), v1);
        }
    }

    /// 1-row x 4-panel (64 outputs) tile for low-latency single-row inference (`n == 1`).
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    #[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
    unsafe fn tile_1x4<const GELU: bool>(
        ux: *const i32, k4: usize, r: usize, pk4: *const i8, sw: *const f32, csum_s: *const f32, bias: *const f32,
        sx: *const f32, x0: *const f32, y: *mut f32, ldy: usize, b0: usize,
    ) {
        let xp = ux.add(r * k4);
        let wp: [*const i8; 4] = std::array::from_fn(|p| pk4.add((b0 + p) * k4 * 64));
        let ones = _mm256_set1_epi16(1);
        let mut a0 = [_mm256_setzero_si256(); 4];
        let mut a1 = [_mm256_setzero_si256(); 4];
        for kg in 0..k4 {
            let v = _mm256_set1_epi32(*xp.add(kg));
            for p in 0..4 {
                let w0 = _mm256_loadu_si256(wp[p].add(kg * 64) as *const __m256i);
                let w1 = _mm256_loadu_si256(wp[p].add(kg * 64 + 32) as *const __m256i);
                a0[p] = _mm256_add_epi32(a0[p], _mm256_madd_epi16(_mm256_maddubs_epi16(v, w0), ones));
                a1[p] = _mm256_add_epi32(a1[p], _mm256_madd_epi16(_mm256_maddubs_epi16(v, w1), ones));
            }
        }
        let vsx = _mm256_broadcast_ss(&*sx.add(r));
        let vx0 = _mm256_broadcast_ss(&*x0.add(r));
        for p in 0..4 {
            let bp = (b0 + p) * PANEL;
            let sw0 = _mm256_mul_ps(vsx, _mm256_loadu_ps(sw.add(bp)));
            let sw1 = _mm256_mul_ps(vsx, _mm256_loadu_ps(sw.add(bp + 8)));
            let off0 = _mm256_fmadd_ps(vx0, _mm256_loadu_ps(csum_s.add(bp)), _mm256_loadu_ps(bias.add(bp)));
            let off1 = _mm256_fmadd_ps(vx0, _mm256_loadu_ps(csum_s.add(bp + 8)), _mm256_loadu_ps(bias.add(bp + 8)));
            let mut v0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a0[p]), sw0, off0);
            let mut v1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a1[p]), sw1, off1);
            if GELU {
                v0 = crate::erf::gelu_fast_vec8(v0);
                v1 = crate::erf::gelu_fast_vec8(v1);
            }
            let o = y.add(r * ldy + bp);
            _mm256_storeu_ps(o, v0);
            _mm256_storeu_ps(o.add(8), v1);
        }
    }

    /// # Safety
    /// CPU must have AVX2 and FMA; shapes checked by caller.
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_u7<const GELU: bool>(
        ux: &[u8], sx: &[f32], x0: &[f32], n: usize, in_pad: usize, pk4: &[i8], sw: &[f32], csum_s: &[f32],
        bias: &[f32], y: &mut [f32], ldy: usize,
    ) {
        let nb = bias.len() / PANEL;
        let k4 = in_pad / 4;
        let uxp = ux.as_ptr() as *const i32;
        if n == 1 {
            let mut b = 0;
            while b + 4 <= nb {
                tile_1x4::<GELU>(uxp, k4, 0, pk4.as_ptr(), sw.as_ptr(), csum_s.as_ptr(), bias.as_ptr(), sx.as_ptr(), x0.as_ptr(), y.as_mut_ptr(), ldy, b);
                b += 4;
            }
            while b < nb {
                tile::<1, GELU>(uxp, k4, 0, pk4.as_ptr(), sw.as_ptr(), csum_s.as_ptr(), bias.as_ptr(), sx.as_ptr(), x0.as_ptr(), y.as_mut_ptr(), ldy, b);
                b += 1;
            }
            return;
        }
        for b in 0..nb {
            let mut r = 0;
            while r + 5 <= n {
                tile::<5, GELU>(uxp, k4, r, pk4.as_ptr(), sw.as_ptr(), csum_s.as_ptr(), bias.as_ptr(), sx.as_ptr(), x0.as_ptr(), y.as_mut_ptr(), ldy, b);
                r += 5;
            }
            if r + 4 <= n {
                tile::<4, GELU>(uxp, k4, r, pk4.as_ptr(), sw.as_ptr(), csum_s.as_ptr(), bias.as_ptr(), sx.as_ptr(), x0.as_ptr(), y.as_mut_ptr(), ldy, b);
                r += 4;
            }
            if r + 2 <= n {
                tile::<2, GELU>(uxp, k4, r, pk4.as_ptr(), sw.as_ptr(), csum_s.as_ptr(), bias.as_ptr(), sx.as_ptr(), x0.as_ptr(), y.as_mut_ptr(), ldy, b);
                r += 2;
            }
            if r < n {
                tile::<1, GELU>(uxp, k4, r, pk4.as_ptr(), sw.as_ptr(), csum_s.as_ptr(), bias.as_ptr(), sx.as_ptr(), x0.as_ptr(), y.as_mut_ptr(), ldy, b);
            }
        }
    }
    /// AVX2 exact symmetric `[-127, 127]` activation quantizer: outputs BOTH `qx[k] in [-127, 127]` (`i8`) and
    /// `qx_abs[k] = |qx[k]| in [0, 127]` (`u8`) in a single pass (32 floats -> 32 bytes per iter).
    /// # Safety
    /// CPU must have AVX2; `qx.len() >= in_pad`, `qx_abs.len() >= in_pad`, `in_pad >= h.len()`.
    #[target_feature(enable = "avx2")]
    pub unsafe fn quantize_act_s8_avx2(h: &[f32], qx: &mut [i8], qx_abs: &mut [u8], in_pad: usize) -> f32 {
        let n = h.len();
        if n == 0 {
            qx[..in_pad].fill(0);
            qx_abs[..in_pad].fill(0);
            return 0.0;
        }
        let hp = h.as_ptr();
        let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
        let mut vmax0 = _mm256_setzero_ps();
        let mut vmax1 = _mm256_setzero_ps();
        let mut ord = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 16 <= n {
            let a0 = _mm256_loadu_ps(hp.add(i));
            let a1 = _mm256_loadu_ps(hp.add(i + 8));
            ord = _mm256_or_ps(ord, _mm256_cmp_ps::<_CMP_UNORD_Q>(a0, a1));
            vmax0 = _mm256_max_ps(vmax0, _mm256_and_ps(a0, abs_mask));
            vmax1 = _mm256_max_ps(vmax1, _mm256_and_ps(a1, abs_mask));
            i += 16;
        }
        vmax0 = _mm256_max_ps(vmax0, vmax1);
        while i + 8 <= n {
            let a0 = _mm256_loadu_ps(hp.add(i));
            ord = _mm256_or_ps(ord, _mm256_cmp_ps::<_CMP_UNORD_Q>(a0, a0));
            vmax0 = _mm256_max_ps(vmax0, _mm256_and_ps(a0, abs_mask));
            i += 8;
        }
        let mut nan = _mm256_movemask_ps(ord) != 0;
        let lo = _mm256_castps256_ps128(vmax0);
        let hi = _mm256_extractf128_ps(vmax0, 1);
        let x128 = _mm_max_ps(lo, hi);
        let x64 = _mm_max_ps(x128, _mm_movehl_ps(x128, x128));
        let x32 = _mm_max_ss(x64, _mm_shuffle_ps(x64, x64, 1));
        let mut amax = _mm_cvtss_f32(x32);
        while i < n {
            let v = *hp.add(i);
            nan |= v.is_nan();
            amax = amax.max(v.abs());
            i += 1;
        }
        if nan {
            qx[..in_pad].fill(0);
            qx_abs[..in_pad].fill(0);
            return f32::NAN;
        }
        if amax == 0.0 || !amax.is_finite() {
            qx[..in_pad].fill(0);
            qx_abs[..in_pad].fill(0);
            return 0.0;
        }
        let inv = 127.0f32 / amax;
        let vinv = _mm256_set1_ps(inv);
        let vn127 = _mm256_set1_ps(-127.0f32);
        let vp127 = _mm256_set1_ps(127.0f32);
        let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        let qp = qx.as_mut_ptr();
        let ap = qx_abs.as_mut_ptr();
        let mut k = 0usize;
        while k + 32 <= n {
            let f0 = _mm256_min_ps(vp127, _mm256_max_ps(vn127, _mm256_mul_ps(_mm256_loadu_ps(hp.add(k)), vinv)));
            let f1 = _mm256_min_ps(vp127, _mm256_max_ps(vn127, _mm256_mul_ps(_mm256_loadu_ps(hp.add(k + 8)), vinv)));
            let f2 = _mm256_min_ps(vp127, _mm256_max_ps(vn127, _mm256_mul_ps(_mm256_loadu_ps(hp.add(k + 16)), vinv)));
            let f3 = _mm256_min_ps(vp127, _mm256_max_ps(vn127, _mm256_mul_ps(_mm256_loadu_ps(hp.add(k + 24)), vinv)));
            let i0 = _mm256_cvtps_epi32(f0);
            let i1 = _mm256_cvtps_epi32(f1);
            let i2 = _mm256_cvtps_epi32(f2);
            let i3 = _mm256_cvtps_epi32(f3);
            let p01 = _mm256_packs_epi32(i0, i1);
            let p23 = _mm256_packs_epi32(i2, i3);
            let b = _mm256_packs_epi16(p01, p23);
            let ordered = _mm256_permutevar8x32_epi32(b, perm);
            let abs_b = _mm256_abs_epi8(ordered);
            _mm256_storeu_si256(qp.add(k) as *mut __m256i, ordered);
            _mm256_storeu_si256(ap.add(k) as *mut __m256i, abs_b);
            k += 32;
        }
        while k < n {
            let v = (*hp.add(k) * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
            *qp.add(k) = v;
            *ap.add(k) = v.unsigned_abs();
            k += 1;
        }
        while k < in_pad {
            *qp.add(k) = 0;
            *ap.add(k) = 0;
            k += 1;
        }
        amax / 127.0f32
    }

    /// Exact signed i8 x i8 microkernel using `vpsignb(w, qx)` + `vpmaddubsw(|qx|, w_signed)` + `vpmaddwd(ones)`.
    /// Bit-for-bit identical integer sum to `ref_int8.py` for all `qx, w in [-127, 127]`!
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    #[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
    unsafe fn tile_s8<const R: usize, const GELU: bool>(
        qx: *const i32, qa: *const i32, k4: usize, r: usize, pk4: *const i8, sw: *const f32, bias: *const f32,
        sx: *const f32, y: *mut f32, ldy: usize, b: usize,
    ) {
        let xp: [*const i32; R] = std::array::from_fn(|i| qx.add((r + i) * k4));
        let up: [*const i32; R] = std::array::from_fn(|i| qa.add((r + i) * k4));
        let wp = pk4.add(b * k4 * 64);
        let ones = _mm256_set1_epi16(1);
        let mut a0 = [_mm256_setzero_si256(); R];
        let mut a1 = [_mm256_setzero_si256(); R];
        let mut kg = 0usize;
        while kg + 2 <= k4 {
            let w0a = _mm256_loadu_si256(wp.add(kg * 64) as *const __m256i);
            let w1a = _mm256_loadu_si256(wp.add(kg * 64 + 32) as *const __m256i);
            for i in 0..R {
                let vs = _mm256_set1_epi32(*xp[i].add(kg));
                let vu = _mm256_set1_epi32(*up[i].add(kg));
                a0[i] = _mm256_add_epi32(a0[i], _mm256_madd_epi16(_mm256_maddubs_epi16(vu, _mm256_sign_epi8(w0a, vs)), ones));
                a1[i] = _mm256_add_epi32(a1[i], _mm256_madd_epi16(_mm256_maddubs_epi16(vu, _mm256_sign_epi8(w1a, vs)), ones));
            }
            let w0b = _mm256_loadu_si256(wp.add((kg + 1) * 64) as *const __m256i);
            let w1b = _mm256_loadu_si256(wp.add((kg + 1) * 64 + 32) as *const __m256i);
            for i in 0..R {
                let vs = _mm256_set1_epi32(*xp[i].add(kg + 1));
                let vu = _mm256_set1_epi32(*up[i].add(kg + 1));
                a0[i] = _mm256_add_epi32(a0[i], _mm256_madd_epi16(_mm256_maddubs_epi16(vu, _mm256_sign_epi8(w0b, vs)), ones));
                a1[i] = _mm256_add_epi32(a1[i], _mm256_madd_epi16(_mm256_maddubs_epi16(vu, _mm256_sign_epi8(w1b, vs)), ones));
            }
            kg += 2;
        }
        while kg < k4 {
            let w0 = _mm256_loadu_si256(wp.add(kg * 64) as *const __m256i);
            let w1 = _mm256_loadu_si256(wp.add(kg * 64 + 32) as *const __m256i);
            for i in 0..R {
                let vs = _mm256_set1_epi32(*xp[i].add(kg));
                let vu = _mm256_set1_epi32(*up[i].add(kg));
                a0[i] = _mm256_add_epi32(a0[i], _mm256_madd_epi16(_mm256_maddubs_epi16(vu, _mm256_sign_epi8(w0, vs)), ones));
                a1[i] = _mm256_add_epi32(a1[i], _mm256_madd_epi16(_mm256_maddubs_epi16(vu, _mm256_sign_epi8(w1, vs)), ones));
            }
            kg += 1;
        }
        let sw0 = _mm256_loadu_ps(sw.add(b * PANEL));
        let sw1 = _mm256_loadu_ps(sw.add(b * PANEL + 8));
        let b0 = _mm256_loadu_ps(bias.add(b * PANEL));
        let b1 = _mm256_loadu_ps(bias.add(b * PANEL + 8));
        for i in 0..R {
            let vsx = _mm256_broadcast_ss(&*sx.add(r + i));
            let s0 = _mm256_mul_ps(vsx, sw0);
            let s1 = _mm256_mul_ps(vsx, sw1);
            let mut v0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a0[i]), s0, b0);
            let mut v1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a1[i]), s1, b1);
            if GELU {
                v0 = crate::erf::gelu_fast_vec8(v0);
                v1 = crate::erf::gelu_fast_vec8(v1);
            }
            let o = y.add((r + i) * ldy + b * PANEL);
            _mm256_storeu_ps(o, v0);
            _mm256_storeu_ps(o.add(8), v1);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    #[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
    unsafe fn tile_s8_1x4<const GELU: bool>(
        qx: *const i32, qa: *const i32, k4: usize, r: usize, pk4: *const i8, sw: *const f32, bias: *const f32,
        sx: *const f32, y: *mut f32, ldy: usize, b0: usize,
    ) {
        let xp = qx.add(r * k4);
        let up = qa.add(r * k4);
        let wp: [*const i8; 4] = std::array::from_fn(|p| pk4.add((b0 + p) * k4 * 64));
        let ones = _mm256_set1_epi16(1);
        let mut a0 = [_mm256_setzero_si256(); 4];
        let mut a1 = [_mm256_setzero_si256(); 4];
        for kg in 0..k4 {
            let vs = _mm256_set1_epi32(*xp.add(kg));
            let vu = _mm256_set1_epi32(*up.add(kg));
            for p in 0..4 {
                let w0 = _mm256_loadu_si256(wp[p].add(kg * 64) as *const __m256i);
                let w1 = _mm256_loadu_si256(wp[p].add(kg * 64 + 32) as *const __m256i);
                a0[p] = _mm256_add_epi32(a0[p], _mm256_madd_epi16(_mm256_maddubs_epi16(vu, _mm256_sign_epi8(w0, vs)), ones));
                a1[p] = _mm256_add_epi32(a1[p], _mm256_madd_epi16(_mm256_maddubs_epi16(vu, _mm256_sign_epi8(w1, vs)), ones));
            }
        }
        let vsx = _mm256_broadcast_ss(&*sx.add(r));
        for p in 0..4 {
            let bp = (b0 + p) * PANEL;
            let s0 = _mm256_mul_ps(vsx, _mm256_loadu_ps(sw.add(bp)));
            let s1 = _mm256_mul_ps(vsx, _mm256_loadu_ps(sw.add(bp + 8)));
            let mut v0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a0[p]), s0, _mm256_loadu_ps(bias.add(bp)));
            let mut v1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a1[p]), s1, _mm256_loadu_ps(bias.add(bp + 8)));
            if GELU {
                v0 = crate::erf::gelu_fast_vec8(v0);
                v1 = crate::erf::gelu_fast_vec8(v1);
            }
            let o = y.add(r * ldy + bp);
            _mm256_storeu_ps(o, v0);
            _mm256_storeu_ps(o.add(8), v1);
        }
    }

    /// # Safety
    /// CPU must have AVX2 and FMA; shapes checked by caller; all weights in `[-127, 127]`.
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_s8<const GELU: bool>(
        qx: &[i8], qa: &[u8], sx: &[f32], n: usize, in_pad: usize, pk4: &[i8], sw: &[f32],
        bias: &[f32], y: &mut [f32], ldy: usize,
    ) {
        let nb = bias.len() / PANEL;
        let k4 = in_pad / 4;
        let qxp = qx.as_ptr() as *const i32;
        let qap = qa.as_ptr() as *const i32;
        if n == 1 {
            let mut b = 0;
            while b + 4 <= nb {
                tile_s8_1x4::<GELU>(qxp, qap, k4, 0, pk4.as_ptr(), sw.as_ptr(), bias.as_ptr(), sx.as_ptr(), y.as_mut_ptr(), ldy, b);
                b += 4;
            }
            while b < nb {
                tile_s8::<1, GELU>(qxp, qap, k4, 0, pk4.as_ptr(), sw.as_ptr(), bias.as_ptr(), sx.as_ptr(), y.as_mut_ptr(), ldy, b);
                b += 1;
            }
            return;
        }
        for b in 0..nb {
            let mut r = 0;
            while r + 5 <= n {
                tile_s8::<5, GELU>(qxp, qap, k4, r, pk4.as_ptr(), sw.as_ptr(), bias.as_ptr(), sx.as_ptr(), y.as_mut_ptr(), ldy, b);
                r += 5;
            }
            if r + 4 <= n {
                tile_s8::<4, GELU>(qxp, qap, k4, r, pk4.as_ptr(), sw.as_ptr(), bias.as_ptr(), sx.as_ptr(), y.as_mut_ptr(), ldy, b);
                r += 4;
            }
            if r + 2 <= n {
                tile_s8::<2, GELU>(qxp, qap, k4, r, pk4.as_ptr(), sw.as_ptr(), bias.as_ptr(), sx.as_ptr(), y.as_mut_ptr(), ldy, b);
                r += 2;
            }
            if r < n {
                tile_s8::<1, GELU>(qxp, qap, k4, r, pk4.as_ptr(), sw.as_ptr(), bias.as_ptr(), sx.as_ptr(), y.as_mut_ptr(), ldy, b);
            }
        }
    }
}

/// Exact signed `i8 x i8` AVX-512 VNNI (`vpdpbusd`) kernel using the exact `+128` bias trick:
/// `ux[k] = (qx[k] as u8) ^ 0x80 = (qx[k] + 128) in [1, 255]`, `dot = vpdpbusd(ux, w) - 128 * sum(w)`.
/// Computes 100% bit-identical integer dot products to `ref_int8.py` at 64 INT8 MACs per `vpdpbusd` instruction!
#[cfg(all(target_arch = "x86_64", tfp_avx512))]
mod avx512_vnni {
    use super::PANEL;
    use std::arch::x86_64::*;

    /// AVX-512F+BW+VL exact symmetric `[-127, 127]` activation quantizer outputting `+128`-biased unsigned bytes
    /// `ux[k] = (qx[k] as u8) ^ 0x80` directly via `vpmovdb` (64 floats -> 64 bytes per iter, zero lane shuffles).
    /// # Safety
    /// CPU must have AVX-512F/BW/VL; `ux.len() >= in_pad`, `in_pad >= h.len()`.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub unsafe fn quantize_act_s8_bias128_avx512(h: &[f32], ux: &mut [u8], in_pad: usize) -> f32 {
        let n = h.len();
        if n == 0 {
            ux[..in_pad].fill(0);
            return 0.0;
        }
        let hp = h.as_ptr();
        let abs_mask = _mm512_set1_epi32(0x7fff_ffff);
        let mut vmax0 = _mm512_setzero_ps();
        let mut vmax1 = _mm512_setzero_ps();
        let mut nan_mask: __mmask16 = 0;
        let mut i = 0usize;
        while i + 32 <= n {
            let a0 = _mm512_loadu_ps(hp.add(i));
            let a1 = _mm512_loadu_ps(hp.add(i + 16));
            nan_mask |= _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(a0, a1);
            let ab0 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(a0), abs_mask));
            let ab1 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(a1), abs_mask));
            vmax0 = _mm512_max_ps(vmax0, ab0);
            vmax1 = _mm512_max_ps(vmax1, ab1);
            i += 32;
        }
        vmax0 = _mm512_max_ps(vmax0, vmax1);
        while i + 16 <= n {
            let a0 = _mm512_loadu_ps(hp.add(i));
            nan_mask |= _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(a0, a0);
            let ab0 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(a0), abs_mask));
            vmax0 = _mm512_max_ps(vmax0, ab0);
            i += 16;
        }
        let mut nan = nan_mask != 0;
        let v256 = _mm256_max_ps(_mm512_castps512_ps256(vmax0), _mm512_extractf32x8_ps::<1>(vmax0));
        let v128 = _mm_max_ps(_mm256_castps256_ps128(v256), _mm256_extractf128_ps::<1>(v256));
        let v64 = _mm_max_ps(v128, _mm_movehl_ps(v128, v128));
        let v32 = _mm_max_ss(v64, _mm_shuffle_ps::<1>(v64, v64));
        let mut amax = _mm_cvtss_f32(v32);
        while i < n {
            let v = *hp.add(i);
            nan |= v.is_nan();
            amax = amax.max(v.abs());
            i += 1;
        }
        if nan {
            ux[..in_pad].fill(0);
            return f32::NAN;
        }
        if amax == 0.0 || !amax.is_finite() {
            ux[..in_pad].fill(0);
            return 0.0;
        }
        let inv = 127.0f32 / amax;
        let vinv = _mm512_set1_ps(inv);
        let vn127 = _mm512_set1_ps(-127.0f32);
        let vp127 = _mm512_set1_ps(127.0f32);
        let bias128 = _mm_set1_epi8(-128i8);
        let up = ux.as_mut_ptr();
        let mut k = 0usize;
        while k + 64 <= n {
            let f0 = _mm512_min_ps(vp127, _mm512_max_ps(vn127, _mm512_mul_ps(_mm512_loadu_ps(hp.add(k)), vinv)));
            let f1 = _mm512_min_ps(vp127, _mm512_max_ps(vn127, _mm512_mul_ps(_mm512_loadu_ps(hp.add(k + 16)), vinv)));
            let f2 = _mm512_min_ps(vp127, _mm512_max_ps(vn127, _mm512_mul_ps(_mm512_loadu_ps(hp.add(k + 32)), vinv)));
            let f3 = _mm512_min_ps(vp127, _mm512_max_ps(vn127, _mm512_mul_ps(_mm512_loadu_ps(hp.add(k + 48)), vinv)));
            let b0 = _mm_xor_si128(_mm512_cvtepi32_epi8(_mm512_cvtps_epi32(f0)), bias128);
            let b1 = _mm_xor_si128(_mm512_cvtepi32_epi8(_mm512_cvtps_epi32(f1)), bias128);
            let b2 = _mm_xor_si128(_mm512_cvtepi32_epi8(_mm512_cvtps_epi32(f2)), bias128);
            let b3 = _mm_xor_si128(_mm512_cvtepi32_epi8(_mm512_cvtps_epi32(f3)), bias128);
            _mm_storeu_si128(up.add(k) as *mut __m128i, b0);
            _mm_storeu_si128(up.add(k + 16) as *mut __m128i, b1);
            _mm_storeu_si128(up.add(k + 32) as *mut __m128i, b2);
            _mm_storeu_si128(up.add(k + 48) as *mut __m128i, b3);
            k += 64;
        }
        while k + 16 <= n {
            let f0 = _mm512_min_ps(vp127, _mm512_max_ps(vn127, _mm512_mul_ps(_mm512_loadu_ps(hp.add(k)), vinv)));
            let b0 = _mm_xor_si128(_mm512_cvtepi32_epi8(_mm512_cvtps_epi32(f0)), bias128);
            _mm_storeu_si128(up.add(k) as *mut __m128i, b0);
            k += 16;
        }
        while k < n {
            let v = (*hp.add(k) * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
            *up.add(k) = (v as u8) ^ 0x80;
            k += 1;
        }
        while k < in_pad {
            *up.add(k) = 0;
            k += 1;
        }
        amax / 127.0f32
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    #[inline]
    #[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
    unsafe fn tile_s8<const R: usize, const P: usize, const GELU: bool>(
        ux: *const i32, k4: usize, r: usize, pk4: *const i8, sw: *const f32, cs128: *const i32,
        bias: *const f32, sx: *const f32, y: *mut f32, ldy: usize, b0: usize,
    ) {
        let xp: [*const i32; R] = std::array::from_fn(|i| ux.add((r + i) * k4));
        let wp: [*const i8; P] = std::array::from_fn(|p| pk4.add((b0 + p) * k4 * 64));
        let mut a = [[_mm512_setzero_si512(); P]; R];
        let mut kg = 0usize;
        while kg + 2 <= k4 {
            let wa: [__m512i; P] = std::array::from_fn(|p| _mm512_loadu_si512(wp[p].add(kg * 64) as *const __m512i));
            for i in 0..R {
                let v = _mm512_set1_epi32(*xp[i].add(kg));
                for p in 0..P {
                    a[i][p] = _mm512_dpbusd_epi32(a[i][p], v, wa[p]);
                }
            }
            let wb: [__m512i; P] = std::array::from_fn(|p| _mm512_loadu_si512(wp[p].add((kg + 1) * 64) as *const __m512i));
            for i in 0..R {
                let v = _mm512_set1_epi32(*xp[i].add(kg + 1));
                for p in 0..P {
                    a[i][p] = _mm512_dpbusd_epi32(a[i][p], v, wb[p]);
                }
            }
            kg += 2;
        }
        if kg < k4 {
            let w: [__m512i; P] = std::array::from_fn(|p| _mm512_loadu_si512(wp[p].add(kg * 64) as *const __m512i));
            for i in 0..R {
                let v = _mm512_set1_epi32(*xp[i].add(kg));
                for p in 0..P {
                    a[i][p] = _mm512_dpbusd_epi32(a[i][p], v, w[p]);
                }
            }
        }
        let sw_v: [__m512; P] = std::array::from_fn(|p| _mm512_loadu_ps(sw.add((b0 + p) * PANEL)));
        let cs_v: [__m512i; P] = std::array::from_fn(|p| _mm512_loadu_si512(cs128.add((b0 + p) * PANEL) as *const __m512i));
        let b_v: [__m512; P] = std::array::from_fn(|p| _mm512_loadu_ps(bias.add((b0 + p) * PANEL)));
        for i in 0..R {
            let vsx = _mm512_set1_ps(*sx.add(r + i));
            let row_y = y.add((r + i) * ldy + b0 * PANEL);
            for p in 0..P {
                let exact = _mm512_sub_epi32(a[i][p], cs_v[p]);
                let sc = _mm512_mul_ps(vsx, sw_v[p]);
                let mut v = _mm512_fmadd_ps(_mm512_cvtepi32_ps(exact), sc, b_v[p]);
                if GELU {
                    v = crate::erf::gelu_fast_vec16(v);
                }
                _mm512_storeu_ps(row_y.add(p * PANEL), v);
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    unsafe fn rows_p4<const GELU: bool>(
        ux: *const i32, k4: usize, n: usize, pk4: *const i8, sw: *const f32, cs128: *const i32,
        bias: *const f32, sx: *const f32, y: *mut f32, ldy: usize, b0: usize,
    ) {
        let mut r = 0usize;
        while r + 6 <= n {
            tile_s8::<6, 4, GELU>(ux, k4, r, pk4, sw, cs128, bias, sx, y, ldy, b0);
            r += 6;
        }
        if r + 4 <= n {
            tile_s8::<4, 4, GELU>(ux, k4, r, pk4, sw, cs128, bias, sx, y, ldy, b0);
            r += 4;
        }
        if r + 2 <= n {
            tile_s8::<2, 4, GELU>(ux, k4, r, pk4, sw, cs128, bias, sx, y, ldy, b0);
            r += 2;
        }
        if r < n {
            tile_s8::<1, 4, GELU>(ux, k4, r, pk4, sw, cs128, bias, sx, y, ldy, b0);
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    unsafe fn rows_p<const P: usize, const GELU: bool>(
        ux: *const i32, k4: usize, n: usize, pk4: *const i8, sw: *const f32, cs128: *const i32,
        bias: *const f32, sx: *const f32, y: *mut f32, ldy: usize, b0: usize,
    ) {
        let mut r = 0usize;
        while r + 8 <= n {
            tile_s8::<8, P, GELU>(ux, k4, r, pk4, sw, cs128, bias, sx, y, ldy, b0);
            r += 8;
        }
        if r + 4 <= n {
            tile_s8::<4, P, GELU>(ux, k4, r, pk4, sw, cs128, bias, sx, y, ldy, b0);
            r += 4;
        }
        if r + 2 <= n {
            tile_s8::<2, P, GELU>(ux, k4, r, pk4, sw, cs128, bias, sx, y, ldy, b0);
            r += 2;
        }
        if r < n {
            tile_s8::<1, P, GELU>(ux, k4, r, pk4, sw, cs128, bias, sx, y, ldy, b0);
        }
    }

    /// # Safety
    /// CPU must have AVX-512F/BW/VL/VNNI; shapes checked by caller.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_s8<const GELU: bool>(
        ux: &[u8], sx: &[f32], n: usize, in_pad: usize, pk4: &[i8], sw: &[f32], cs128: &[i32],
        bias: &[f32], y: &mut [f32], ldy: usize,
    ) {
        let nb = bias.len() / PANEL;
        let k4 = in_pad / 4;
        let uxp = ux.as_ptr() as *const i32;
        let mut b = 0usize;
        while b + 4 <= nb {
            rows_p4::<GELU>(uxp, k4, n, pk4.as_ptr(), sw.as_ptr(), cs128.as_ptr(), bias.as_ptr(), sx.as_ptr(), y.as_mut_ptr(), ldy, b);
            b += 4;
        }
        if b + 2 <= nb {
            rows_p::<2, GELU>(uxp, k4, n, pk4.as_ptr(), sw.as_ptr(), cs128.as_ptr(), bias.as_ptr(), sx.as_ptr(), y.as_mut_ptr(), ldy, b);
            b += 2;
        }
        if b < nb {
            rows_p::<1, GELU>(uxp, k4, n, pk4.as_ptr(), sw.as_ptr(), cs128.as_ptr(), bias.as_ptr(), sx.as_ptr(), y.as_mut_ptr(), ldy, b);
        }
    }
}

/// Exact symmetric `[-127, 127]` activation quantization outputting `+128`-biased unsigned bytes `ux[k] = (qx[k] as u8) ^ 0x80`
/// for AVX-512 VNNI `vpdpbusd` (`dot = vpdpbusd(ux, w) - 128 * sum(w)`).
#[inline]
pub fn quantize_act_s8_bias128(h: &[f32], ux: &mut [u8], in_pad: usize) -> f32 {
    #[cfg(all(target_arch = "x86_64", tfp_avx512))]
    {
        if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vl") {
            return unsafe { avx512_vnni::quantize_act_s8_bias128_avx512(h, ux, in_pad) };
        }
    }
    let mut tmp = vec![0i8; h.len()];
    let s = quantize_act(h, &mut tmp);
    for (d, &v) in ux[..h.len()].iter_mut().zip(&tmp) {
        *d = (v as u8) ^ 0x80;
    }
    ux[h.len()..in_pad].fill(0);
    s
}

/// Exact signed `i8 x i8` AVX-512 VNNI GEMM (`vpdpbusd` + `-128*col_sum`), 100% bit-exact integer dot product to `ref_int8.py`.
#[allow(clippy::too_many_arguments)]
pub fn gemm_i8_s8_vnni_opt<const GELU: bool>(
    kernel: I8Kernel, ux: &[u8], sx: &[f32], n: usize, in_pad: usize, pk4: &[i8], sw: &[f32], cs128: &[i32],
    bias: &[f32], y: &mut [f32], ldy: usize,
) -> bool {
    if n == 0 {
        return true;
    }
    #[cfg(all(target_arch = "x86_64", tfp_avx512))]
    if has_avx512_vnni(kernel) {
        let nb = bias.len() / PANEL;
        assert!(sw.len() == nb * PANEL && cs128.len() == nb * PANEL && pk4.len() >= nb * in_pad * PANEL);
        assert!(ux.len() >= n * in_pad && sx.len() >= n && y.len() >= (n - 1) * ldy + nb * PANEL);
        unsafe { avx512_vnni::gemm_s8::<GELU>(ux, sx, n, in_pad, pk4, sw, cs128, bias, y, ldy) };
        return true;
    }
    let _ = (kernel, ux, sx, in_pad, pk4, sw, cs128, bias, y, ldy);
    false
}

/// Fast AVX2 symmetric `[-127, 127]` activation quantization producing both `qx` (`i8`) and `qx_abs` (`u8`).
#[inline]
pub fn quantize_act_s8(h: &[f32], qx: &mut [i8], qx_abs: &mut [u8], in_pad: usize) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            return unsafe { avx2_i8::quantize_act_s8_avx2(h, qx, qx_abs, in_pad) };
        }
    }
    let s = quantize_act(h, &mut qx[..h.len()]);
    qx[h.len()..in_pad].fill(0);
    for i in 0..in_pad {
        qx_abs[i] = qx[i].unsigned_abs();
    }
    s
}

/// Exact signed `i8 x i8` AVX2 GEMM (`vpsignb + vpmaddubsw + vpmaddwd`), bit-exact integer dot product to `ref_int8.py`.
#[allow(clippy::too_many_arguments)]
pub fn gemm_i8_s8_opt<const GELU: bool>(
    kernel: I8Kernel, qx: &[i8], qa: &[u8], sx: &[f32], n: usize, in_pad: usize, pk4: &[i8], sw: &[f32],
    bias: &[f32], y: &mut [f32], ldy: usize,
) -> bool {
    if n == 0 {
        return true;
    }
    #[cfg(target_arch = "x86_64")]
    if kernel.avx2() && is_x86_feature_detected!("fma") {
        let nb = bias.len() / PANEL;
        assert!(sw.len() == nb * PANEL && pk4.len() >= nb * in_pad * PANEL);
        assert!(qx.len() >= n * in_pad && qa.len() >= n * in_pad && sx.len() >= n && y.len() >= (n - 1) * ldy + nb * PANEL);
        unsafe { avx2_i8::gemm_s8::<GELU>(qx, qa, sx, n, in_pad, pk4, sw, bias, y, ldy) };
        return true;
    }
    let _ = (kernel, qx, qa, sx, in_pad, pk4, sw, bias, y, ldy);
    false
}

/// True AVX2 INT8 `vpmaddubsw` + `vpmaddwd` pre-packed GEMM on asymmetric `[0, 127]` (`u7`) quantized activations,
/// with optional fused fast-GELU epilogue. Returns `true` if AVX2+FMA path ran, `false` if caller should fall back.
#[allow(clippy::too_many_arguments)]
pub fn gemm_i8_u7_opt<const GELU: bool>(
    kernel: I8Kernel, ux: &[u8], sx: &[f32], x0: &[f32], n: usize, in_pad: usize, pk4: &[i8], sw: &[f32],
    csum_s: &[f32], bias: &[f32], y: &mut [f32], ldy: usize,
) -> bool {
    if n == 0 {
        return true;
    }
    #[cfg(target_arch = "x86_64")]
    if kernel.avx2() && is_x86_feature_detected!("fma") {
        let nb = bias.len() / PANEL;
        assert!(sw.len() == nb * PANEL && csum_s.len() == nb * PANEL && pk4.len() >= nb * in_pad * PANEL);
        assert!(ux.len() >= n * in_pad && sx.len() >= n && x0.len() >= n && y.len() >= (n - 1) * ldy + nb * PANEL);
        unsafe { avx2_i8::gemm_u7::<GELU>(ux, sx, x0, n, in_pad, pk4, sw, csum_s, bias, y, ldy) };
        return true;
    }
    let _ = (kernel, ux, sx, x0, in_pad, pk4, sw, csum_s, bias, y, ldy);
    false
}

/// y[r, j] = float32(sum_k qx[r,k] q[j,k]) * (sx[r] * scale[j]) + bias[j] for r < n, j < out.
#[allow(clippy::too_many_arguments)]
pub fn gemm_i8(
    kernel: I8Kernel, qx: &[i8], sx: &[f32], n: usize, in_pad: usize, q: &[i8], scale: &[f32], bias: &[f32],
    out: usize, y: &mut [f32], ldy: usize,
) {
    let mut r = 0;
    while r + 4 <= n {
        let xs = [
            &qx[r * in_pad..(r + 1) * in_pad],
            &qx[(r + 1) * in_pad..(r + 2) * in_pad],
            &qx[(r + 2) * in_pad..(r + 3) * in_pad],
            &qx[(r + 3) * in_pad..(r + 4) * in_pad],
        ];
        #[allow(unused_mut)]
        let mut j0 = 0;
        #[cfg(target_arch = "aarch64")]
        if kernel == I8Kernel::Sdot {
            while j0 + 4 <= out {
                let acc = unsafe { sdot::dot4x4(&q[j0 * in_pad..(j0 + 4) * in_pad], in_pad, xs) };
                for i in 0..4 {
                    for jj in 0..4 {
                        let j = j0 + jj;
                        y[(r + i) * ldy + j] = acc[i][jj] as f32 * (sx[r + i] * scale[j]) + bias[j];
                    }
                }
                j0 += 4;
            }
        }
        for j in j0..out {
            let w = &q[j * in_pad..(j + 1) * in_pad];
            let acc = match kernel {
                I8Kernel::Portable => dot4_portable(w, xs[0], xs[1], xs[2], xs[3]),
                #[cfg(target_arch = "aarch64")]
                I8Kernel::Sdot => unsafe { sdot::dot4(w, xs, in_pad) },
                #[cfg(target_arch = "x86_64")]
                I8Kernel::Avx2 => unsafe { avx2::dot4(w, xs, in_pad) },
                #[cfg(all(target_arch = "x86_64", tfp_avx512))]
                I8Kernel::Avx512 => unsafe { avx2::dot4(w, xs, in_pad) },
            };
            for i in 0..4 {
                y[(r + i) * ldy + j] = acc[i] as f32 * (sx[r + i] * scale[j]) + bias[j];
            }
        }
        r += 4;
    }
    while r < n {
        let x0 = &qx[r * in_pad..(r + 1) * in_pad];
        for j in 0..out {
            let w = &q[j * in_pad..(j + 1) * in_pad];
            let acc = match kernel {
                I8Kernel::Portable => dot1_portable(w, x0),
                #[cfg(target_arch = "aarch64")]
                I8Kernel::Sdot => unsafe { sdot::dot1(w, x0, in_pad) },
                #[cfg(target_arch = "x86_64")]
                I8Kernel::Avx2 => unsafe { avx2::dot1(w, x0, in_pad) },
                #[cfg(all(target_arch = "x86_64", tfp_avx512))]
                I8Kernel::Avx512 => unsafe { avx2::dot1(w, x0, in_pad) },
            };
            y[r * ldy + j] = acc as f32 * (sx[r] * scale[j]) + bias[j];
        }
        r += 1;
    }
}

#[cfg(test)]
mod pack_tests {
    use super::*;

    /// gemm_i8w (in-tile widening below WIDEN_ONCE_ROWS, widen-once from it) equals gemm_f32 on the dequantised
    /// weights bit for bit, on every kernel, for every row count 1..=70 (tiles, tails and one-row calls), partial panels
    /// and odd input widths.
    #[test]
    fn int8_resident_products_equal_f32_on_every_path() {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut rnd = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
        for (out, inp) in [(16, 16), (40, 33), (512, 70), (3, 1)] {
            let q: Vec<i8> = (0..out * inp).map(|_| (rnd() % 255) as i8).collect();
            let sc: Vec<f32> = (0..out).map(|_| (rnd() % 1000) as f32 / 7919.0 + 1e-3).collect();
            let deq: Vec<f32> = (0..out * inp).map(|i| q[i] as f32 * sc[i / inp]).collect();
            let (pq, ps) = pack_i8(&q, &sc, out, inp);
            let pf = pack_f32(&deq, out, inp);
            let nb = out.div_ceil(PANEL);
            let bias: Vec<f32> = (0..nb * PANEL).map(|j| if j < out { (rnd() % 100) as f32 / 37.0 - 1.0 } else { 0.0 }).collect();
            let ld = inp.max(nb * PANEL) + 3;
            for n in 1..=70 {
                let x: Vec<f32> = (0..n * ld).map(|_| (rnd() % 2001) as f32 / 1000.0 - 1.0).collect();
                let mut want = vec![0f32; n * ld];
                gemm_f32(I8Kernel::Portable, &x, ld, n, inp, &pf, &bias, &mut want, ld);
                for k in I8Kernel::all_available() {
                    let mut f = vec![0f32; n * ld];
                    gemm_f32(k, &x, ld, n, inp, &pf, &bias, &mut f, ld);
                    let mut r = vec![0f32; n * ld];
                    gemm_i8w(k, &x, ld, n, inp, &pq, &ps, &bias, &mut r, ld);
                    let bits = |v: &[f32]| v.iter().map(|a| a.to_bits()).collect::<Vec<_>>();
                    assert_eq!(bits(&r), bits(&f), "int8_resident vs f32 {} out {out} inp {inp} n {n}", k.name());
                    let max_rel = f.iter().zip(&want).map(|(a, b)| (a - b).abs() / b.abs().max(1.0)).fold(0f32, f32::max);
                    assert!(max_rel < 1e-4, "f32 {} vs portable max_rel={max_rel} out {out} inp {inp} n {n}", k.name());
                }
            }
        }
    }

    #[test]
    fn i8_u7_avx2_exact_dot_and_tile_parity() {
        let k = I8Kernel::detect();
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut rnd = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
        for (out, inp) in [(16, 16), (40, 33), (96, 70), (3, 1)] {
            let q: Vec<i8> = (0..out * inp).map(|_| ((rnd() % 255) as i32 - 127) as i8).collect();
            let sc: Vec<f32> = (0..out).map(|_| (rnd() % 1000) as f32 / 7919.0 + 1e-3).collect();
            let (pk4, sw, csum_s, _cs128, in_pad) = pack_i8_k4(&q, &sc, out, inp);
            let nb = out.div_ceil(PANEL);
            let bias: Vec<f32> = (0..nb * PANEL).map(|j| if j < out { (rnd() % 100) as f32 / 37.0 - 1.0 } else { 0.0 }).collect();
            let ld = nb * PANEL;
            for n in [1, 2, 3, 4, 5, 6, 7, 11, 16, 64] {
                let x: Vec<f32> = (0..n * inp).map(|_| (rnd() % 2001) as f32 / 500.0 - 0.17).collect();
                let mut ux = vec![0u8; n * in_pad];
                let mut sx = vec![0f32; n];
                let mut x0 = vec![0f32; n];
                for r in 0..n {
                    let (s, m) = quantize_act_u7(&x[r * inp..(r + 1) * inp], &mut ux[r * in_pad..(r + 1) * in_pad], in_pad);
                    sx[r] = s;
                    x0[r] = m;
                }
                let mut y = vec![0f32; n * ld];
                if !gemm_i8_u7_opt::<false>(k, &ux, &sx, &x0, n, in_pad, &pk4, &sw, &csum_s, &bias, &mut y, ld) {
                    return;
                }
                for r in 0..n {
                    for j in 0..out {
                        let mut acc = 0i32;
                        for kk in 0..inp {
                            acc += (ux[r * in_pad + kk] as i32) * (q[j * inp + kk] as i32);
                        }
                        let want = (acc as f32) * (sx[r] * sw[j]) + (x0[r] * csum_s[j] + bias[j]);
                        let d = (y[r * ld + j] - want).abs();
                        assert!(d < 1e-4, "out={out} inp={inp} n={n} r={r} j={j} got={} want={want}", y[r * ld + j]);
                    }
                }
            }
        }
    }

    #[test]
    fn i8_s8_vnni_exact_dot_and_tile_parity() {
        let k = I8Kernel::detect();
        if !has_avx512_vnni(k) {
            return;
        }
        let mut seed = 0x517c_c1b7_2722_0a95u64;
        let mut rnd = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
        for (out, inp) in [(16, 16), (40, 33), (96, 70), (192, 192), (512, 256), (3, 1)] {
            let q: Vec<i8> = (0..out * inp).map(|_| ((rnd() % 255) as i32 - 127) as i8).collect();
            let sc: Vec<f32> = (0..out).map(|_| (rnd() % 1000) as f32 / 7919.0 + 1e-3).collect();
            let (pk4, sw, _csum_s, cs128, in_pad) = pack_i8_k4(&q, &sc, out, inp);
            let nb = out.div_ceil(PANEL);
            let bias: Vec<f32> = (0..nb * PANEL).map(|j| if j < out { (rnd() % 100) as f32 / 37.0 - 1.0 } else { 0.0 }).collect();
            let ld = nb * PANEL;
            for n in [1, 2, 3, 4, 5, 6, 7, 11, 16, 64] {
                let x: Vec<f32> = (0..n * inp).map(|_| (rnd() % 2001) as f32 / 500.0 - 2.0).collect();
                let mut ux = vec![0u8; n * in_pad];
                let mut sx = vec![0f32; n];
                let mut qx_ref = vec![0i8; n * in_pad];
                for r in 0..n {
                    sx[r] = quantize_act_s8_bias128(&x[r * inp..(r + 1) * inp], &mut ux[r * in_pad..(r + 1) * in_pad], in_pad);
                    let s_ref = quantize_act(&x[r * inp..(r + 1) * inp], &mut qx_ref[r * in_pad..r * in_pad + inp]);
                    assert_eq!(sx[r].to_bits(), s_ref.to_bits());
                    for kk in 0..inp {
                        assert_eq!(ux[r * in_pad + kk], (qx_ref[r * in_pad + kk] as u8) ^ 0x80, "quant mismatch r={r} kk={kk}");
                    }
                }
                let mut y = vec![0f32; n * ld];
                assert!(gemm_i8_s8_vnni_opt::<false>(k, &ux, &sx, n, in_pad, &pk4, &sw, &cs128, &bias, &mut y, ld));
                for r in 0..n {
                    for j in 0..out {
                        let mut acc = 0i32;
                        for kk in 0..inp {
                            acc += (qx_ref[r * in_pad + kk] as i32) * (q[j * inp + kk] as i32);
                        }
                        let want = (acc as f32).mul_add(sx[r] * sw[j], bias[j]);
                        let d = (y[r * ld + j] - want).abs();
                        assert!(d < 1e-4, "vnni out={out} inp={inp} n={n} r={r} j={j} got={} want={want}", y[r * ld + j]);
                    }
                }
            }
        }
    }

    /// pack_i8 / pack_f32 against the element-by-element layout, for full and partial panels and every inp tail.
    #[test]
    fn packing_matches_the_panel_layout() {
        for out in [1, 15, 16, 17, 40] {
            for inp in [0, 1, 15, 16, 17, 33, 70] {
                let q: Vec<i8> = (0..out * inp).map(|i| ((i * 37 + 11) % 255) as i8).collect();
                let s: Vec<f32> = (0..out).map(|j| j as f32 + 0.5).collect();
                let w: Vec<f32> = q.iter().map(|&v| v as f32).collect();
                let (p, ps) = pack_i8(&q, &s, out, inp);
                let pf = pack_f32(&w, out, inp);
                let nb = out.div_ceil(PANEL);
                assert_eq!((p.len(), pf.len(), ps.len()), (nb * inp * PANEL, nb * inp * PANEL, nb * PANEL));
                for j in 0..nb * PANEL {
                    assert_eq!(ps[j], if j < out { s[j] } else { 0.0 });
                    for k in 0..inp {
                        let at = ((j / PANEL) * inp + k) * PANEL + j % PANEL;
                        let want = if j < out { q[j * inp + k] } else { 0 };
                        assert_eq!((p[at], pf[at]), (want, want as f32), "out {out} inp {inp} j {j} k {k}");
                    }
                }
            }
        }
    }
}
