//! Allocation-free integer primitives. Caller supplies flash-resident weights and output scratch.
//! This is an embedded feasibility component, not the raw-cell/model SDK.
#![no_std]
#[derive(Debug, PartialEq)]
pub enum Error {
    Shape,
    Scale,
    Overflow,
}
/// Original Q12 33-knot GELU, including its fitted constant tails.
pub fn gelu(t: i32, table: &[i64; 33]) -> Result<i32, Error> {
    let v = i64::from(t) + 16384;
    let value = if v < 0 {
        table[0]
    } else {
        let k = (v >> 10) as usize;
        if k >= 32 {
            i64::from(t)
                .checked_add(table[32] - 16384)
                .ok_or(Error::Overflow)?
        } else {
            let r = v & 1023;
            (table[k]
                .checked_mul(1024 - r)
                .and_then(|a| table[k + 1].checked_mul(r).and_then(|b| a.checked_add(b)))
                .and_then(|a| a.checked_add(512))
                .ok_or(Error::Overflow)?)
                >> 10
        }
    };
    i32::try_from(value).map_err(|_| Error::Overflow)
}
fn scaled(acc: i64, bias: i64, mult: i64, shift: i64) -> Result<i32, Error> {
    if !(1..=62).contains(&shift) {
        return Err(Error::Scale);
    }
    let value = acc
        .checked_add(bias)
        .and_then(|a| a.checked_mul(mult))
        .and_then(|a| a.checked_add(1i64 << (shift - 1)))
        .ok_or(Error::Overflow)?
        >> shift;
    i32::try_from(value).map_err(|_| Error::Overflow)
}
/// Row-major int8 weights; rescale rows contain bias,mult,shift (head) or five hidden columns.
/// Handles the original wide-layer sums in i64. Outputs are exact Q12/Q16 integers.
pub fn dense(
    input: &[i16],
    weights: &[i8],
    rescale: &[i64],
    columns: usize,
    out: &mut [i32],
) -> Result<(), Error> {
    if ![3, 5].contains(&columns)
        || weights.len() != input.len().checked_mul(out.len()).ok_or(Error::Shape)?
        || rescale.len() != out.len() * columns
    {
        return Err(Error::Shape);
    }
    for (j, value) in out.iter_mut().enumerate() {
        let mut acc = 0i64;
        for (&w, &h) in weights[j * input.len()..(j + 1) * input.len()]
            .iter()
            .zip(input)
        {
            acc = acc
                .checked_add(i64::from(w) * i64::from(h))
                .ok_or(Error::Overflow)?;
        }
        let r = &rescale[j * columns..(j + 1) * columns];
        *value = scaled(acc, r[0], r[1], r[2])?;
    }
    Ok(())
}
/// Reuses caller-owned scratch for hidden activation quantization, with original clipping.
pub fn activate(
    t: &[i32],
    rescale: &[i64],
    table: &[i64; 33],
    hmax: i16,
    out: &mut [i16],
) -> Result<(), Error> {
    if hmax < 0 || t.len() != out.len() || rescale.len() != t.len() * 5 {
        return Err(Error::Shape);
    }
    for (j, (&value, result)) in t.iter().zip(out).enumerate() {
        let r = &rescale[j * 5..j * 5 + 5];
        let g = gelu(value, table)?;
        *result =
            scaled(i64::from(g), 0, r[3], r[4])?.clamp(-i32::from(hmax), i32::from(hmax)) as i16;
    }
    Ok(())
}
/// Add a continuous folded input's two rows using the original Q15 interpolation.
pub fn blend_add(left: &[i16], right: &[i16], frac: u16, sum: &mut [i32]) -> Result<(), Error> {
    if frac > 32768 || left.len() != sum.len() || right.len() != sum.len() {
        return Err(Error::Shape);
    }
    for ((&a, &b), s) in left.iter().zip(right).zip(sum) {
        let value =
            ((32768 - i64::from(frac)) * i64::from(a) + i64::from(frac) * i64::from(b) + 16384)
                >> 15;
        *s = s.checked_add(value as i32).ok_or(Error::Overflow)?;
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounds_and_rounding() {
        let mut sum = [0];
        blend_add(&[-3], &[4], 16384, &mut sum).unwrap();
        assert_eq!(sum, [1]);
        assert_eq!(blend_add(&[1], &[2], 32769, &mut sum), Err(Error::Shape));
        let mut t = [0];
        dense(&[32767, -32767], &[127, -127], &[0, 1, 1], 3, &mut t).unwrap();
        assert_eq!(t, [4161409]);
        assert_eq!(dense(&[], &[], &[0, 1, 0], 3, &mut t), Err(Error::Scale));
        let table = [0i64; 33];
        assert_eq!(gelu(-20000, &table), Ok(0));
        assert_eq!(gelu(20000, &table), Ok(3616));
    }
}
