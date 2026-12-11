//! tfp-vec-v1 reader, a copy of tools/table_field_contracts/vector_v1.rs with ordered f64 centering / division
//! (SPEC_VEC_V1.md). Used by the table runtime for tool 0.7.0 embedding columns.
//!
//! JSON is deliberately a caller responsibility: reject non-number tokens (including
//! booleans), parse JSON numbers as f64, then call `parse_numeric_array`. Likewise,
//! validate JSON dimension tokens as positive integers before conversion to usize.
//! Null and the exact empty string use `missing_vector`; whitespace is not missing.
//! No Cargo workspace, dependencies, fused multiply-add, or native-endian decoding.

pub const SPEC: &str = "tfp-vec-v1";
pub const MAX_DIMENSION: usize = 4096;
pub const MAX_FIELD_WIDTH: usize = 2 * MAX_DIMENSION + 1;
pub const SD_FLOOR: f32 = 1e-6_f32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VectorError {
    Dimension,
    Length,
    NotNumeric,
    Encoding,
}

impl VectorError {
    pub fn code(self) -> &'static str {
        match self {
            Self::Dimension => "VECTOR_DIMENSION",
            Self::Length => "VECTOR_LENGTH",
            Self::NotNumeric => "VECTOR_NOT_NUMERIC",
            Self::Encoding => "VECTOR_ENCODING",
        }
    }
}

impl std::fmt::Display for VectorError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.code())
    }
}
impl std::error::Error for VectorError {}

#[derive(Debug, Clone, PartialEq)]
pub struct ParsedVector {
    pub values: Vec<f32>,
    pub missing: bool,
}

fn dimension(d: usize) -> Result<(), VectorError> {
    if d == 0 || d > MAX_DIMENSION {
        Err(VectorError::Dimension)
    } else {
        Ok(())
    }
}

fn finite(value: f32) -> Result<f32, VectorError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(VectorError::NotNumeric)
    }
}

fn checked(vector: &ParsedVector, max_width: usize) -> Result<(), VectorError> {
    if vector.values.is_empty() || vector.values.len() > max_width {
        return Err(VectorError::Dimension);
    }
    for &value in &vector.values {
        finite(value)?;
    }
    Ok(())
}

pub fn missing_vector(d: usize) -> Result<ParsedVector, VectorError> {
    dimension(d)?;
    Ok(ParsedVector {
        values: vec![0.0; d],
        missing: true,
    })
}

pub fn parse_numeric_array(values: &[f64], d: usize) -> Result<ParsedVector, VectorError> {
    dimension(d)?;
    if values.len() != d {
        return Err(VectorError::Length);
    }
    let mut rounded = Vec::with_capacity(d);
    for &value in values {
        if !value.is_finite() {
            return Err(VectorError::NotNumeric);
        }
        rounded.push(finite(value as f32)?);
    }
    Ok(ParsedVector {
        values: rounded,
        missing: false,
    })
}

pub fn parse_le_bytes(bytes: &[u8], d: usize) -> Result<ParsedVector, VectorError> {
    dimension(d)?;
    if bytes.len() != d * 4 {
        return Err(VectorError::Length);
    }
    let mut values = Vec::with_capacity(d);
    for chunk in bytes.chunks_exact(4) {
        let raw = [chunk[0], chunk[1], chunk[2], chunk[3]];
        values.push(finite(f32::from_le_bytes(raw))?);
    }
    Ok(ParsedVector {
        values,
        missing: false,
    })
}

const B64_LUT: [u8; 256] = {
    let mut t = [0xFFu8; 256];
    let mut i = 0usize;
    while i < 26 {
        t[b'A' as usize + i] = i as u8;
        t[b'a' as usize + i] = (i + 26) as u8;
        i += 1;
    }
    let mut j = 0usize;
    while j < 10 {
        t[b'0' as usize + j] = (j + 52) as u8;
        j += 1;
    }
    t[b'+' as usize] = 62;
    t[b'/' as usize] = 63;
    t
};

pub fn parse_base64(encoded: &str, d: usize) -> Result<ParsedVector, VectorError> {
    dimension(d)?;
    let bytes = encoded
        .strip_prefix("base64:")
        .unwrap_or(encoded)
        .as_bytes();
    if bytes.len() != 4 * ((d * 4 + 2) / 3) {
        return Err(VectorError::Encoding);
    }
    if bytes.is_empty() || bytes.len() % 4 != 0 {
        return Err(VectorError::Encoding);
    }
    let padding = if bytes.ends_with(b"==") {
        2
    } else if bytes.ends_with(b"=") {
        1
    } else {
        0
    };
    let n = bytes.len();
    let decoded_len = n / 4 * 3 - padding;
    let mut decoded = Vec::with_capacity(decoded_len);
    for chunk in bytes[..n - 4].chunks_exact(4) {
        let a = B64_LUT[chunk[0] as usize];
        let b = B64_LUT[chunk[1] as usize];
        let c = B64_LUT[chunk[2] as usize];
        let e = B64_LUT[chunk[3] as usize];
        if (a | b | c | e) & 0x80 != 0 {
            return Err(VectorError::Encoding);
        }
        decoded.push((a << 2) | (b >> 4));
        decoded.push((b << 4) | (c >> 2));
        decoded.push((c << 6) | e);
    }
    let last = &bytes[n - 4..];
    match padding {
        2 => {
            let a = B64_LUT[last[0] as usize];
            let b = B64_LUT[last[1] as usize];
            if (a | b) & 0x80 != 0 || (b & 15) != 0 {
                return Err(VectorError::Encoding);
            }
            decoded.push((a << 2) | (b >> 4));
        }
        1 => {
            let a = B64_LUT[last[0] as usize];
            let b = B64_LUT[last[1] as usize];
            let c = B64_LUT[last[2] as usize];
            if (a | b | c) & 0x80 != 0 || (c & 3) != 0 {
                return Err(VectorError::Encoding);
            }
            decoded.push((a << 2) | (b >> 4));
            decoded.push((b << 4) | (c >> 2));
        }
        _ => {
            let a = B64_LUT[last[0] as usize];
            let b = B64_LUT[last[1] as usize];
            let c = B64_LUT[last[2] as usize];
            let e = B64_LUT[last[3] as usize];
            if (a | b | c | e) & 0x80 != 0 {
                return Err(VectorError::Encoding);
            }
            decoded.push((a << 2) | (b >> 4));
            decoded.push((b << 4) | (c >> 2));
            decoded.push((c << 6) | e);
        }
    }
    if decoded.len() != d * 4 {
        return Err(VectorError::Length);
    }
    parse_le_bytes(&decoded, d)
}

/// Normalize a raw or derived block (up to 8193 values) using stored f32 statistics.
/// JSON adapters must reject negative original sd values before narrowing to f32.
pub fn normalize_vector(
    vector: &ParsedVector,
    mu: &[f32],
    sd: &[f32],
) -> Result<ParsedVector, VectorError> {
    checked(vector, MAX_FIELD_WIDTH)?;
    let d = vector.values.len();
    if mu.len() != d || sd.len() != d {
        return Err(VectorError::Length);
    }
    for (&mean, &scale) in mu.iter().zip(sd) {
        finite(mean)?;
        finite(scale)?;
        if scale < 0.0 {
            return Err(VectorError::NotNumeric);
        }
    }
    if vector.missing {
        return Ok(ParsedVector {
            values: vec![0.0; d],
            missing: true,
        });
    }
    let mut values = Vec::with_capacity(d);
    for i in 0..d {
        let difference = finite((vector.values[i] as f64 - mu[i] as f64) as f32)?;
        values.push(finite((difference as f64 / sd[i].max(SD_FLOOR) as f64) as f32)?);
    }
    Ok(ParsedVector {
        values,
        missing: false,
    })
}

pub fn pair_vector(left: &ParsedVector, right: &ParsedVector) -> Result<ParsedVector, VectorError> {
    checked(left, MAX_DIMENSION)?;
    checked(right, MAX_DIMENSION)?;
    let d = left.values.len();
    if right.values.len() != d {
        return Err(VectorError::Length);
    }
    let mut values = vec![0.0; 2 * d + 1];
    if left.missing || right.missing {
        return Ok(ParsedVector {
            values,
            missing: true,
        });
    }
    let (mut dot, mut norm_a, mut norm_b) = (0.0_f64, 0.0_f64, 0.0_f64);
    for i in 0..d {
        values[i] = finite(left.values[i] * right.values[i])?;
        values[d + i] = finite((left.values[i] - right.values[i]).abs())?;
        let (a, b) = (left.values[i] as f64, right.values[i] as f64);
        // Ordinary products/additions, ordered by index; never `mul_add`.
        dot += a * b;
        norm_a += a * a;
        norm_b += b * b;
    }
    values[2 * d] = finite((dot / (norm_a.sqrt() * norm_b.sqrt() + 1e-12)) as f32)?;
    Ok(ParsedVector {
        values,
        missing: false,
    })
}
