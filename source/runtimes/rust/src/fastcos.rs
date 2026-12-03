//! 0.8.1: the cosine of the tfp-model-v5 periodic encoding, evaluated over a slice of float32 arguments at once in a
//! form the compiler vectorises (4 float32 lanes on NEON / SSE2, 8 with AVX2; no libm call per element), instead of
//! libm's cos one element at a time.
//!
//! Method (float32 throughout, Cephes cosf's reduction and polynomials): j = nearest integer to t * 2 / pi through
//! the 1.5 * 2^23 shifter (whose low mantissa bits are j mod 4); r = ((t - j * DP1) - j * DP2) - j * DP3, a three-part
//! Cody-Waite pi / 2 (DP1 has 8 significant bits, so j * DP1 is exact for |j| < 2^16), |r| <= pi / 4; cos(r) or sin(r)
//! from degree-8 / degree-7 minimax polynomials picked by j's quadrant, and the quadrant's sign. Arguments with
//! |t| > LIMIT (far beyond what a trained encoding produces: |t| is at most a few hundred), infinities and NaN take
//! libm's cos of the float32 argument instead.
//!
//! Accuracy (`tests::sweep`, ~14 M arguments incl. the float32 values next to every multiple of pi / 2 up to
//! |t| = 9,400): max abs error 6.0e-8 (one float32 ulp below 1) vs the correctly rounded cosine of the float32
//! argument, 7.0e-8 vs the exact cosine; the target was 2e-7. Network outputs move by ~1e-7, far inside the runtimes'
//! 1e-5 bars.

/// |t| above this takes libm (the three-part reduction is exact to within float32 rounding up to here).
pub const LIMIT: f32 = 8192.0;
const SHIFT: f32 = 12582912.0; // 1.5 * 2^23
const DP1: f32 = 1.5703125;
const DP2: f32 = 4.837512969970703125e-4;
const DP3: f32 = 7.54978995489188216e-8;

/// a * b + c, fused where the target has it (as kernels.rs: aarch64 always, x86_64 when built with FMA).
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

/// cos(t) for |t| <= LIMIT (branch-free; the caller handles the rest).
#[inline(always)]
fn lane(t: f32) -> f32 {
    let y = t * std::f32::consts::FRAC_2_PI + SHIFT;
    let j = y - SHIFT;
    let q = y.to_bits();
    let r = ((t - j * DP1) - j * DP2) - j * DP3;
    let z = r * r;
    let c = fma(fma(fma(fma(2.443315711809948e-5, z, -1.388731625493765e-3), z, 4.166664568298827e-2), z, -0.5), z, 1.0);
    let s = fma(fma(fma(-1.9515295891e-4, z, 8.3321608736e-3), z, -1.6666654611e-1), z * r, r);
    // quadrant j mod 4: cos r, -sin r, -cos r, sin r
    let v = if q & 1 == 1 { s } else { c };
    f32::from_bits(v.to_bits() ^ ((q.wrapping_add(1) & 2) << 30))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn cos_f32_avx2_fma(args: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = args.len();
    let ap = args.as_ptr();
    let op = out.as_mut_ptr();
    let frac_2_pi = _mm256_set1_ps(std::f32::consts::FRAC_2_PI);
    let shift = _mm256_set1_ps(SHIFT);
    let dp1 = _mm256_set1_ps(DP1);
    let dp2 = _mm256_set1_ps(DP2);
    let dp3 = _mm256_set1_ps(DP3);
    let c4 = _mm256_set1_ps(2.443315711809948e-5);
    let c3 = _mm256_set1_ps(-1.388731625493765e-3);
    let c2 = _mm256_set1_ps(4.166664568298827e-2);
    let c1 = _mm256_set1_ps(-0.5);
    let c0 = _mm256_set1_ps(1.0);
    let s3 = _mm256_set1_ps(-1.9515295891e-4);
    let s2 = _mm256_set1_ps(8.3321608736e-3);
    let s1 = _mm256_set1_ps(-1.6666654611e-1);
    let lim = _mm256_set1_ps(LIMIT);
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
    let one_i = _mm256_set1_epi32(1);
    let two_i = _mm256_set1_epi32(2);
    let mut bad_mask = 0i32;

    let mut i = 0usize;
    while i + 16 <= n {
        let t0 = _mm256_loadu_ps(ap.add(i));
        let t1 = _mm256_loadu_ps(ap.add(i + 8));
        let ok0 = _mm256_cmp_ps::<_CMP_LE_OQ>(_mm256_and_ps(t0, abs_mask), lim);
        let ok1 = _mm256_cmp_ps::<_CMP_LE_OQ>(_mm256_and_ps(t1, abs_mask), lim);
        bad_mask |= (_mm256_movemask_ps(ok0) & _mm256_movemask_ps(ok1)) ^ 0xff;

        let y0 = _mm256_fmadd_ps(t0, frac_2_pi, shift);
        let y1 = _mm256_fmadd_ps(t1, frac_2_pi, shift);
        let j0 = _mm256_sub_ps(y0, shift);
        let j1 = _mm256_sub_ps(y1, shift);
        let q0 = _mm256_castps_si256(y0);
        let q1 = _mm256_castps_si256(y1);

        let r0 = _mm256_fnmadd_ps(j0, dp3, _mm256_fnmadd_ps(j0, dp2, _mm256_fnmadd_ps(j0, dp1, t0)));
        let r1 = _mm256_fnmadd_ps(j1, dp3, _mm256_fnmadd_ps(j1, dp2, _mm256_fnmadd_ps(j1, dp1, t1)));
        let z0 = _mm256_mul_ps(r0, r0);
        let z1 = _mm256_mul_ps(r1, r1);

        let c_0 = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(c4, z0, c3), z0, c2), z0, c1), z0, c0);
        let c_1 = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(c4, z1, c3), z1, c2), z1, c1), z1, c0);

        let s_0 = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(s3, z0, s2), z0, s1), _mm256_mul_ps(z0, r0), r0);
        let s_1 = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(s3, z1, s2), z1, s1), _mm256_mul_ps(z1, r1), r1);

        let odd0 = _mm256_cmpeq_epi32(_mm256_and_si256(q0, one_i), one_i);
        let odd1 = _mm256_cmpeq_epi32(_mm256_and_si256(q1, one_i), one_i);
        let v0 = _mm256_blendv_ps(c_0, s_0, _mm256_castsi256_ps(odd0));
        let v1 = _mm256_blendv_ps(c_1, s_1, _mm256_castsi256_ps(odd1));
        let sign0 = _mm256_slli_epi32(_mm256_and_si256(_mm256_add_epi32(q0, one_i), two_i), 30);
        let sign1 = _mm256_slli_epi32(_mm256_and_si256(_mm256_add_epi32(q1, one_i), two_i), 30);
        _mm256_storeu_ps(op.add(i), _mm256_xor_ps(v0, _mm256_castsi256_ps(sign0)));
        _mm256_storeu_ps(op.add(i + 8), _mm256_xor_ps(v1, _mm256_castsi256_ps(sign1)));
        i += 16;
    }
    while i + 8 <= n {
        let t = _mm256_loadu_ps(ap.add(i));
        let abs_t = _mm256_and_ps(t, abs_mask);
        let ok = _mm256_cmp_ps::<_CMP_LE_OQ>(abs_t, lim);
        bad_mask |= _mm256_movemask_ps(ok) ^ 0xff;

        let y = _mm256_fmadd_ps(t, frac_2_pi, shift);
        let j = _mm256_sub_ps(y, shift);
        let q = _mm256_castps_si256(y);

        let r = _mm256_fnmadd_ps(j, dp1, t);
        let r = _mm256_fnmadd_ps(j, dp2, r);
        let r = _mm256_fnmadd_ps(j, dp3, r);
        let z = _mm256_mul_ps(r, r);

        let c = _mm256_fmadd_ps(c4, z, c3);
        let c = _mm256_fmadd_ps(c, z, c2);
        let c = _mm256_fmadd_ps(c, z, c1);
        let c = _mm256_fmadd_ps(c, z, c0);

        let s = _mm256_fmadd_ps(s3, z, s2);
        let s = _mm256_fmadd_ps(s, z, s1);
        let s = _mm256_fmadd_ps(s, _mm256_mul_ps(z, r), r);

        let odd = _mm256_cmpeq_epi32(_mm256_and_si256(q, one_i), one_i);
        let v = _mm256_blendv_ps(c, s, _mm256_castsi256_ps(odd));
        let sign = _mm256_slli_epi32(_mm256_and_si256(_mm256_add_epi32(q, one_i), two_i), 30);
        let res = _mm256_xor_ps(v, _mm256_castsi256_ps(sign));
        _mm256_storeu_ps(op.add(i), res);
        i += 8;
    }
    while i < n {
        let a = *ap.add(i);
        *op.add(i) = lane(a);
        if !(a.abs() <= LIMIT) {
            bad_mask = 1;
        }
        i += 1;
    }
    if bad_mask != 0 {
        for (a, o) in args.iter().zip(out.iter_mut()) {
            if !(a.abs() <= LIMIT) {
                *o = (*a as f64).cos() as f32;
            }
        }
    }
}

/// out[i] = cos(args[i]) of the float32 argument, as float32 (within 2e-7 of the correctly rounded value), for
/// args.len() == out.len().
#[inline]
pub fn cos_f32(args: &[f32], out: &mut [f32]) {
    assert_eq!(args.len(), out.len());
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe { return cos_f32_avx2_fma(args, out); }
        }
    }
    for (a, o) in args.iter().zip(out.iter_mut()) {
        *o = lane(*a);
    }
    // NaN / inf fail the comparison and take libm too.
    if !args.iter().fold(true, |ok, a| ok & (a.abs() <= LIMIT)) {
        for (a, o) in args.iter().zip(out.iter_mut()) {
            if !(a.abs() <= LIMIT) {
                *o = (*a as f64).cos() as f32;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{cos_f32, LIMIT};

    fn check(args: &[f32]) -> f64 {
        let mut out = vec![0f32; args.len()];
        cos_f32(args, &mut out);
        let mut worst = 0f64;
        for (a, o) in args.iter().zip(&out) {
            let want = (*a as f64).cos() as f32;
            if want.is_nan() {
                assert!(o.is_nan(), "cos({a}) = {o}, want NaN");
                continue;
            }
            worst = worst.max((*o as f64 - want as f64).abs());
        }
        worst
    }

    /// Wide sweep: every argument the encoding can produce (|t| up to a few hundred) and far beyond, plus edge cases.
    #[test]
    fn sweep() {
        let mut args = Vec::new();
        // dense near zero
        for i in 0..2_000_000 {
            args.push((i as f32 - 1_000_000.0) * 1e-5);
        }
        // the float32 values next to the multiples of pi / 2 (hardest for the reduction), up to LIMIT and past it
        for k in -6000i32..=6000 {
            let mut v = (k as f64 * std::f64::consts::FRAC_PI_2) as f32;
            for _ in 0..4 {
                v = f32::from_bits(v.to_bits().wrapping_sub(1));
            }
            for _ in 0..9 {
                args.push(v);
                args.push(-v);
                v = f32::from_bits(v.to_bits().wrapping_add(1));
            }
        }
        // uniform over |t| <= 700 and <= LIMIT, log-uniform up to 1e7, arbitrary bit patterns
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        for i in 0..4_000_000u64 {
            s ^= s << 13; s ^= s >> 7; s ^= s << 17;
            let u = (s >> 11) as f64 / (1u64 << 53) as f64;
            let w = match i % 3 { 0 => 700.0, 1 => LIMIT as f64, _ => 10f64.powf(-6.0 + 13.0 * u) };
            args.push(((2.0 * u - 1.0) * w) as f32);
            args.push(f32::from_bits((s >> 32) as u32));
            args.push(-((u * w) as f32));
        }
        args.extend([0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, f32::MAX, f32::MIN_POSITIVE, LIMIT, -LIMIT,
                     f32::from_bits(LIMIT.to_bits() + 1), 1e6, -3.4e38]);
        let worst = check(&args);
        eprintln!("fast cos: max abs error vs (t as f64).cos() as f32 over {} args: {worst:e}", args.len());
        assert!(worst <= 2.0e-7, "fast cos error {worst:e}");
        // short / odd lengths
        for n in [1, 3, 13, 16, 17] {
            assert!(check(&args[1000..1000 + n]) <= 2.0e-7);
        }
    }
}
