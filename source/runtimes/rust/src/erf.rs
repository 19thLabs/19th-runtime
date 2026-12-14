//! erf in f64 (fdlibm s_erf.c, as runtimes/tfp_predict.js), error < 1 ulp; the GELU rounds it to float32.

const ERX: f64 = 8.45062911510467529297e-01;
const EFX: f64 = 1.28379167095512586316e-01;
const PP: [f64; 5] = [
    1.28379167095512558561e-01, -3.25042107247001499370e-01, -2.84817495755985104766e-02, -5.77027029648944159157e-03,
    -2.37630166566501626084e-05,
];
const QQ: [f64; 5] = [
    3.97917223959155352819e-01, 6.50222499887672944485e-02, 5.08130628187576562776e-03, 1.32494738004321644526e-04,
    -3.96022827877536812320e-06,
];
const PA: [f64; 7] = [
    -2.36211856075265944077e-03, 4.14856118683748331666e-01, -3.72207876035701323847e-01, 3.18346619901161753674e-01,
    -1.10894694282396677476e-01, 3.54783043256182359371e-02, -2.16637559486879084300e-03,
];
const QA: [f64; 6] = [
    1.06420880400844228286e-01, 5.40397917702171048937e-01, 7.18286544141962662868e-02, 1.26171219808761642112e-01,
    1.36370839120290507362e-02, 1.19844998467991074170e-02,
];
const RA: [f64; 8] = [
    -9.86494403484714822705e-03, -6.93858572707181764372e-01, -1.05586262253232909814e+01, -6.23753324503260060396e+01,
    -1.62396669462573470355e+02, -1.84605092906711035994e+02, -8.12874355063065934246e+01, -9.81432934416914548592e+00,
];
const SA: [f64; 8] = [
    1.96512716674392571292e+01, 1.37657754143519042600e+02, 4.34565877475229228821e+02, 6.45387271733267880336e+02,
    4.29008140027567833386e+02, 1.08635005541779435134e+02, 6.57024977031928170135e+00, -6.04244152148580987438e-02,
];
const RB: [f64; 7] = [
    -9.86494292470009928597e-03, -7.99283237680523006574e-01, -1.77579549177547519889e+01, -1.60636384855821916062e+02,
    -6.37566443368389627722e+02, -1.02509513161107724954e+03, -4.83519191608651397019e+02,
];
const SB: [f64; 7] = [
    3.03380607434824582924e+01, 3.25792512996573918826e+02, 1.53672958608443695994e+03, 3.19985821950859553908e+03,
    2.55305040643316442583e+03, 4.74528541206955367215e+02, -2.24409524465858183362e+01,
];

pub fn erf(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let ax = x.abs();
    if ax < 0.84375 {
        if ax < 3.725290298461914e-9 {
            return x + EFX * x;
        }
        let z = x * x;
        let r = PP[0] + z * (PP[1] + z * (PP[2] + z * (PP[3] + z * PP[4])));
        let s = 1.0 + z * (QQ[0] + z * (QQ[1] + z * (QQ[2] + z * (QQ[3] + z * QQ[4]))));
        return x + x * (r / s);
    }
    if ax < 1.25 {
        let s = ax - 1.0;
        let p = PA[0] + s * (PA[1] + s * (PA[2] + s * (PA[3] + s * (PA[4] + s * (PA[5] + s * PA[6])))));
        let q = 1.0 + s * (QA[0] + s * (QA[1] + s * (QA[2] + s * (QA[3] + s * (QA[4] + s * QA[5])))));
        return if x >= 0.0 { ERX + p / q } else { -ERX - p / q };
    }
    if ax >= 6.0 {
        return if x >= 0.0 { 1.0 - 1e-300 } else { 1e-300 - 1.0 };
    }
    let s = 1.0 / (ax * ax);
    let (r, ss) = if ax < 1.0 / 0.35 {
        (
            RA[0] + s * (RA[1] + s * (RA[2] + s * (RA[3] + s * (RA[4] + s * (RA[5] + s * (RA[6] + s * RA[7])))))),
            1.0 + s * (SA[0] + s * (SA[1] + s * (SA[2] + s * (SA[3] + s * (SA[4] + s * (SA[5] + s * (SA[6] + s * SA[7]))))))),
        )
    } else {
        (
            RB[0] + s * (RB[1] + s * (RB[2] + s * (RB[3] + s * (RB[4] + s * (RB[5] + s * RB[6]))))),
            1.0 + s * (SB[0] + s * (SB[1] + s * (SB[2] + s * (SB[3] + s * (SB[4] + s * (SB[5] + s * SB[6])))))),
        )
    };
    let z = f64::from_bits(ax.to_bits() & 0xffff_ffff_0000_0000);
    let rr = (-z * z - 0.5625).exp() * ((z - ax) * (z + ax) + r / ss).exp();
    if x >= 0.0 {
        1.0 - rr / ax
    } else {
        rr / ax - 1.0
    }
}

pub const INV_SQRT2_F32: f32 = 0.70710677; // np.float32(1 / math.sqrt(2))

/// predict.py's exact-erf GELU in float32 steps: 0.5 * a * (1 + erf(a * float32(1/sqrt 2))).
#[inline]
pub fn gelu(a: f32) -> f32 {
    let e = erf((a * INV_SQRT2_F32) as f64) as f32;
    (0.5f32 * a) * (1.0f32 + e)
}

/// Exact analytical derivative of GELU(z) = 0.5 * z * (1 + erf(z / sqrt(2))) in float64:
/// d/dz GELU(z) = 0.5 * (1 + erf(z / sqrt(2))) + (z / sqrt(2 * pi)) * exp(-0.5 * z^2).
#[inline]
pub fn gelu_deriv(z: f64) -> f64 {
    const INV_SQRT2: f64 = std::f64::consts::FRAC_1_SQRT_2;
    const INV_SQRT_2PI: f64 = 0.39894228040143267794; // 1 / sqrt(2 * pi)
    0.5 * (1.0 + erf(z * INV_SQRT2)) + z * INV_SQRT_2PI * (-0.5 * z * z).exp()
}

// ------------------------------------------------------------------------------------------------ fast GELU
// erf(x) ~ x * P(x^2) / Q(x^2) on x clamped to [-4, 4] (the rational approximation Eigen and TensorFlow use for
// float erf), evaluated here in f64 so its only error is the approximation's own: max |error| 6.5e-8 against
// scipy's erf over [-6, 6] (about one float32 ulp near 1). Branch-free, so LLVM vectorises the slice loop (2 x f64
// NEON lanes on aarch64; SSE2 / AVX2 on x86_64). The GELU output differs from predict.py's by at most ~1.5e-7.
const EA: [f64; 7] = [
    -1.60960333262415e-02, -2.95459980854025e-03, -7.34990630326855e-04, -5.69250639462346e-05, -2.10102402082508e-06,
    2.77068142495902e-08, -2.72614225801306e-10,
];
const EB: [f64; 5] =
    [-1.42647390514189e-02, -7.37332916720468e-03, -1.68282697438203e-03, -2.13374055278905e-04, -1.45660718464996e-05];

#[inline(always)]
pub fn erf_fast(x: f64) -> f64 {
    let x = x.clamp(-4.0, 4.0);
    let x2 = x * x;
    let p = ((((((EA[6] * x2 + EA[5]) * x2 + EA[4]) * x2 + EA[3]) * x2 + EA[2]) * x2 + EA[1]) * x2 + EA[0]) * x;
    let q = (((EB[4] * x2 + EB[3]) * x2 + EB[2]) * x2 + EB[1]) * x2 + EB[0];
    p / q
}

/// GELU over a slice, fast (erf_fast) or exact (fdlibm erf, bit-compatible with predict.py + SciPy).
#[inline]
pub fn gelu_slice(v: &mut [f32], exact: bool) {
    if exact {
        for x in v.iter_mut() {
            *x = gelu(*x);
        }
    } else {
        gelu_fast_slice(v);
    }
}

/// The fast GELU loop (erf_fast), always inlined so a caller compiled for wider vectors widens it too.
#[inline(always)]
pub fn gelu_fast_slice(v: &mut [f32]) {
    for x in v.iter_mut() {
        let a = *x;
        let e = erf_fast((a * INV_SQRT2_F32) as f64) as f32;
        *x = (0.5f32 * a) * (1.0f32 + e);
    }
}

/// Inline 8-lane AVX2+FMA fast GELU on a `__m256` register (Eigen/TF degree-(7,5) rational erf in f32,
/// exact IEEE-754 `vdivps` -> deterministic across all x86_64 CPUs, max error vs exact GELU < 1.5e-7).
/// # Safety
/// Caller must have `avx2` and `fma` enabled.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub unsafe fn gelu_fast_vec8(a: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let inv_sqrt2 = _mm256_set1_ps(INV_SQRT2_F32);
    let half = _mm256_set1_ps(0.5f32);
    let one = _mm256_set1_ps(1.0f32);
    let c_neg4 = _mm256_set1_ps(-4.0f32);
    let c_pos4 = _mm256_set1_ps(4.0f32);

    let x = _mm256_max_ps(c_neg4, _mm256_min_ps(c_pos4, _mm256_mul_ps(a, inv_sqrt2)));
    let z = _mm256_mul_ps(x, x);

    let mut p = _mm256_fmadd_ps(_mm256_set1_ps(EA[6] as f32), z, _mm256_set1_ps(EA[5] as f32));
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(EA[4] as f32));
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(EA[3] as f32));
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(EA[2] as f32));
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(EA[1] as f32));
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(EA[0] as f32));
    p = _mm256_mul_ps(p, x);

    let mut q = _mm256_fmadd_ps(_mm256_set1_ps(EB[4] as f32), z, _mm256_set1_ps(EB[3] as f32));
    q = _mm256_fmadd_ps(q, z, _mm256_set1_ps(EB[2] as f32));
    q = _mm256_fmadd_ps(q, z, _mm256_set1_ps(EB[1] as f32));
    q = _mm256_fmadd_ps(q, z, _mm256_set1_ps(EB[0] as f32));

    let e = _mm256_div_ps(p, q);
    _mm256_mul_ps(_mm256_mul_ps(half, a), _mm256_add_ps(one, e))
}

/// Inline 16-lane AVX-512F fast GELU on a `__m512` register (Eigen/TF degree-(7,5) rational erf in f32,
/// exact IEEE-754 `vdivps` -> bit-identical to `gelu_fast_vec8` across all x86_64 CPUs).
/// # Safety
/// Caller must have `avx512f` enabled.
#[cfg(all(target_arch = "x86_64", tfp_avx512))]
#[target_feature(enable = "avx512f")]
#[inline]
pub unsafe fn gelu_fast_vec16(a: std::arch::x86_64::__m512) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;
    let inv_sqrt2 = _mm512_set1_ps(INV_SQRT2_F32);
    let half = _mm512_set1_ps(0.5f32);
    let one = _mm512_set1_ps(1.0f32);
    let c_neg4 = _mm512_set1_ps(-4.0f32);
    let c_pos4 = _mm512_set1_ps(4.0f32);

    let x = _mm512_max_ps(c_neg4, _mm512_min_ps(c_pos4, _mm512_mul_ps(a, inv_sqrt2)));
    let z = _mm512_mul_ps(x, x);

    let mut p = _mm512_fmadd_ps(_mm512_set1_ps(EA[6] as f32), z, _mm512_set1_ps(EA[5] as f32));
    p = _mm512_fmadd_ps(p, z, _mm512_set1_ps(EA[4] as f32));
    p = _mm512_fmadd_ps(p, z, _mm512_set1_ps(EA[3] as f32));
    p = _mm512_fmadd_ps(p, z, _mm512_set1_ps(EA[2] as f32));
    p = _mm512_fmadd_ps(p, z, _mm512_set1_ps(EA[1] as f32));
    p = _mm512_fmadd_ps(p, z, _mm512_set1_ps(EA[0] as f32));
    p = _mm512_mul_ps(p, x);

    let mut q = _mm512_fmadd_ps(_mm512_set1_ps(EB[4] as f32), z, _mm512_set1_ps(EB[3] as f32));
    q = _mm512_fmadd_ps(q, z, _mm512_set1_ps(EB[2] as f32));
    q = _mm512_fmadd_ps(q, z, _mm512_set1_ps(EB[1] as f32));
    q = _mm512_fmadd_ps(q, z, _mm512_set1_ps(EB[0] as f32));

    let e = _mm512_div_ps(p, q);
    _mm512_mul_ps(_mm512_mul_ps(half, a), _mm512_add_ps(one, e))
}

/// 16-lane AVX-512F float32 fast GELU over a slice.
/// # Safety
/// CPU must support AVX-512F.
#[cfg(all(target_arch = "x86_64", tfp_avx512))]
#[target_feature(enable = "avx512f")]
pub unsafe fn gelu_fast_avx512_f32(v: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = v.len();
    let ptr = v.as_mut_ptr();
    let mut i = 0usize;
    while i + 16 <= n {
        let a = _mm512_loadu_ps(ptr.add(i));
        _mm512_storeu_ps(ptr.add(i), gelu_fast_vec16(a));
        i += 16;
    }
    while i < n {
        let a = *ptr.add(i);
        let e = erf_fast((a * INV_SQRT2_F32) as f64) as f32;
        *ptr.add(i) = (0.5f32 * a) * (1.0f32 + e);
        i += 1;
    }
}

/// 8-lane AVX2+FMA float32 fast GELU using the same Eigen/TF degree-(7,5) rational erf approximation
/// directly in f32 (max error vs exact GELU < 5e-7 across all inputs, ~6-8x faster than f64 version).
/// # Safety
/// CPU must support AVX2 and FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn gelu_fast_avx2_fma(v: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = v.len();
    let ptr = v.as_mut_ptr();
    let inv_sqrt2 = _mm256_set1_ps(INV_SQRT2_F32);
    let half = _mm256_set1_ps(0.5f32);
    let one = _mm256_set1_ps(1.0f32);
    let c_neg4 = _mm256_set1_ps(-4.0f32);
    let c_pos4 = _mm256_set1_ps(4.0f32);

    let ea0 = _mm256_set1_ps(EA[0] as f32);
    let ea1 = _mm256_set1_ps(EA[1] as f32);
    let ea2 = _mm256_set1_ps(EA[2] as f32);
    let ea3 = _mm256_set1_ps(EA[3] as f32);
    let ea4 = _mm256_set1_ps(EA[4] as f32);
    let ea5 = _mm256_set1_ps(EA[5] as f32);
    let ea6 = _mm256_set1_ps(EA[6] as f32);

    let eb0 = _mm256_set1_ps(EB[0] as f32);
    let eb1 = _mm256_set1_ps(EB[1] as f32);
    let eb2 = _mm256_set1_ps(EB[2] as f32);
    let eb3 = _mm256_set1_ps(EB[3] as f32);
    let eb4 = _mm256_set1_ps(EB[4] as f32);

    let mut i = 0usize;
    while i + 16 <= n {
        let a0 = _mm256_loadu_ps(ptr.add(i));
        let a1 = _mm256_loadu_ps(ptr.add(i + 8));

        let x0 = _mm256_max_ps(c_neg4, _mm256_min_ps(c_pos4, _mm256_mul_ps(a0, inv_sqrt2)));
        let x1 = _mm256_max_ps(c_neg4, _mm256_min_ps(c_pos4, _mm256_mul_ps(a1, inv_sqrt2)));
        let z0 = _mm256_mul_ps(x0, x0);
        let z1 = _mm256_mul_ps(x1, x1);

        let mut p0 = _mm256_fmadd_ps(ea6, z0, ea5);
        let mut p1 = _mm256_fmadd_ps(ea6, z1, ea5);
        p0 = _mm256_fmadd_ps(p0, z0, ea4);
        p1 = _mm256_fmadd_ps(p1, z1, ea4);
        p0 = _mm256_fmadd_ps(p0, z0, ea3);
        p1 = _mm256_fmadd_ps(p1, z1, ea3);
        p0 = _mm256_fmadd_ps(p0, z0, ea2);
        p1 = _mm256_fmadd_ps(p1, z1, ea2);
        p0 = _mm256_fmadd_ps(p0, z0, ea1);
        p1 = _mm256_fmadd_ps(p1, z1, ea1);
        p0 = _mm256_fmadd_ps(p0, z0, ea0);
        p1 = _mm256_fmadd_ps(p1, z1, ea0);
        p0 = _mm256_mul_ps(p0, x0);
        p1 = _mm256_mul_ps(p1, x1);

        let mut q0 = _mm256_fmadd_ps(eb4, z0, eb3);
        let mut q1 = _mm256_fmadd_ps(eb4, z1, eb3);
        q0 = _mm256_fmadd_ps(q0, z0, eb2);
        q1 = _mm256_fmadd_ps(q1, z1, eb2);
        q0 = _mm256_fmadd_ps(q0, z0, eb1);
        q1 = _mm256_fmadd_ps(q1, z1, eb1);
        q0 = _mm256_fmadd_ps(q0, z0, eb0);
        q1 = _mm256_fmadd_ps(q1, z1, eb0);

        let e0 = _mm256_div_ps(p0, q0);
        let e1 = _mm256_div_ps(p1, q1);
        let y0 = _mm256_mul_ps(_mm256_mul_ps(half, a0), _mm256_add_ps(one, e0));
        let y1 = _mm256_mul_ps(_mm256_mul_ps(half, a1), _mm256_add_ps(one, e1));
        _mm256_storeu_ps(ptr.add(i), y0);
        _mm256_storeu_ps(ptr.add(i + 8), y1);
        i += 16;
    }
    while i + 8 <= n {
        let a0 = _mm256_loadu_ps(ptr.add(i));
        _mm256_storeu_ps(ptr.add(i), gelu_fast_vec8(a0));
        i += 8;
    }
    while i < n {
        let a = *ptr.add(i);
        let e = erf_fast((a * INV_SQRT2_F32) as f64) as f32;
        *ptr.add(i) = (0.5f32 * a) * (1.0f32 + e);
        i += 1;
    }
}
