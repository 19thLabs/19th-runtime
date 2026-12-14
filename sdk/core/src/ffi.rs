//! C ABI v1. Caller owns pointer validity, handle lifetimes and exclusive calls per handle.
use crate::Session;
use std::panic::{catch_unwind, AssertUnwindSafe};
use tfp_rt::{err, Point, Result};
#[repr(C)]
pub struct Buffer {
    pub data: *mut u8,
    pub len: usize,
}
impl Buffer {
    fn owned(v: Vec<u8>) -> Self {
        let mut b = v.into_boxed_slice();
        let out = Self {
            data: b.as_mut_ptr(),
            len: b.len(),
        };
        std::mem::forget(b);
        out
    }
    fn empty() -> Self {
        Self {
            data: std::ptr::null_mut(),
            len: 0,
        }
    }
}
unsafe fn bytes<'a>(p: *const u8, n: usize, limit: usize) -> Result<&'a [u8]> {
    if n > limit || n > isize::MAX as usize || (p.is_null() && n > 0) {
        return Err(err("null buffer or byte limit exceeded"));
    }
    Ok(if n == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(p, n)
    })
}
fn point_of(point: u32) -> Result<Option<Point>> {
    match point {
        0 => Ok(None),
        1 => Ok(Some(Point::Mean)),
        2 => Ok(Some(Point::Median)),
        _ => Err(err("unknown point enum")),
    }
}
fn guard<T>(f: impl FnOnce() -> Result<T>) -> Result<T> {
    catch_unwind(AssertUnwindSafe(f)).map_err(|_| err("internal runtime panic"))?
}
#[no_mangle]
pub extern "C" fn tfp_abi_version() -> u32 {
    1
}
/// Highest supported column packet descriptor version; older SDKs lack this symbol.
#[no_mangle]
pub extern "C" fn tfp_column_packet_version() -> u32 {
    2
}
/// Open a standalone `.tfpb` model without an external integrity receipt (verifies embedded CRC32 and serving contract).
/// out/error must be writable. Success initializes out; failure returns UTF-8 error owned by Rust.
#[no_mangle]
pub unsafe extern "C" fn tfp_open(
    model: *const u8,
    n: usize,
    out: *mut *mut Session,
    error: *mut Buffer,
) -> i32 {
    if out.is_null() || error.is_null() {
        return 1;
    }
    *out = std::ptr::null_mut();
    *error = Buffer::empty();
    match guard(|| Session::open(bytes(model, n, isize::MAX as usize)?)) {
        Ok(s) => {
            *out = Box::into_raw(Box::new(s));
            0
        }
        Err(e) => {
            *error = Buffer::owned(e.to_string().into_bytes());
            1
        }
    }
}
/// out/error must be writable. Success initializes out; failure returns UTF-8 error owned by Rust.
#[no_mangle]
pub unsafe extern "C" fn tfp_create(
    model: *const u8,
    n: usize,
    bundle: *const u8,
    bn: usize,
    out: *mut *mut Session,
    error: *mut Buffer,
) -> i32 {
    if out.is_null() || error.is_null() {
        return 1;
    }
    *out = std::ptr::null_mut();
    *error = Buffer::empty();
    match guard(|| {
        Session::load(
            bytes(model, n, isize::MAX as usize)?,
            bytes(bundle, bn, 65536)?,
        )
    }) {
        Ok(s) => {
            *out = Box::into_raw(Box::new(s));
            0
        }
        Err(e) => {
            *error = Buffer::owned(e.to_string().into_bytes());
            1
        }
    }
}
#[no_mangle]
pub unsafe extern "C" fn tfp_predict(
    handle: *mut Session,
    rows: *const u8,
    n: usize,
    point: u32,
    out: *mut Buffer,
) -> i32 {
    if out.is_null() {
        return 1;
    }
    *out = Buffer::empty();
    match guard(|| {
        let s = handle.as_mut().ok_or_else(|| err("null model handle"))?;
        let p = point_of(point)?;
        s.predict_json(bytes(rows, n, crate::MAX_REQUEST_BYTES)?, p)
    }) {
        Ok(v) => {
            *out = Buffer::owned(v);
            0
        }
        Err(e) => {
            *out = Buffer::owned(e.to_string().into_bytes());
            1
        }
    }
}
#[no_mangle]
pub unsafe extern "C" fn tfp_predict_columns(
    handle: *mut Session,
    rows: *const u8,
    n: usize,
    point: u32,
    out: *mut Buffer,
) -> i32 {
    if out.is_null() {
        return 1;
    }
    *out = Buffer::empty();
    match guard(|| {
        let s = handle.as_mut().ok_or_else(|| err("null model handle"))?;
        let p = point_of(point)?;
        s.predict_columns(bytes(rows, n, crate::MAX_REQUEST_BYTES)?, p)
    }) {
        Ok(v) => {
            *out = Buffer::owned(v);
            0
        }
        Err(e) => {
            *out = Buffer::owned(e.to_string().into_bytes());
            1
        }
    }
}
/// Request text in, answer out (`Session::predict_request`). Status 0: `out` is the answer `tfp_predict_columns`
/// returns for a packet of the same rows and `rows` their count. Status 1: `out` is a UTF-8 error, as from
/// `tfp_predict_columns`. Status 2: not handled; `out` stays empty (no text that could read as a refusal) and
/// nothing was predicted, so the caller runs its existing path. `model_id` may be null with length zero.
#[no_mangle]
pub unsafe extern "C" fn tfp_predict_request(
    handle: *mut Session,
    request: *const u8,
    n: usize,
    model_id: *const u8,
    model_id_len: usize,
    max_rows: u32,
    point: u32,
    out: *mut Buffer,
    rows: *mut u32,
) -> i32 {
    if out.is_null() || rows.is_null() {
        return 1;
    }
    *out = Buffer::empty();
    *rows = 0;
    match guard(|| {
        let s = handle.as_mut().ok_or_else(|| err("null model handle"))?;
        let p = point_of(point)?;
        // No byte limit here: a body over the SDK's bound is "not handled", so the refusal stays the caller's.
        let request = bytes(request, n, usize::MAX)?;
        let model_id = if model_id.is_null() && model_id_len == 0 {
            None
        } else {
            Some(bytes(model_id, model_id_len, usize::MAX)?)
        };
        s.predict_request(request, model_id, max_rows as usize, p)
    }) {
        Ok(Some((v, n))) => {
            *out = Buffer::owned(v);
            *rows = n as u32;
            0
        }
        Ok(None) => 2,
        Err(e) => {
            *out = Buffer::owned(e.to_string().into_bytes());
            1
        }
    }
}
#[no_mangle]
pub unsafe extern "C" fn tfp_info(handle: *const Session, out: *mut Buffer) -> i32 {
    if out.is_null() {
        return 1;
    }
    *out = Buffer::empty();
    match guard(|| {
        serde_json::to_vec(
            &handle
                .as_ref()
                .ok_or_else(|| err("null model handle"))?
                .info(),
        )
        .map_err(|e| err(e.to_string()))
    }) {
        Ok(v) => {
            *out = Buffer::owned(v);
            0
        }
        Err(e) => {
            *out = Buffer::owned(e.to_string().into_bytes());
            1
        }
    }
}
/// Owned TPA1 answer packet; errors still contain UTF-8 text.
#[no_mangle]
pub unsafe extern "C" fn tfp_predict_arrays(
    handle: *mut Session,
    rows: *const u8,
    n: usize,
    point: u32,
    out: *mut Buffer,
) -> i32 {
    if out.is_null() {
        return 1;
    }
    *out = Buffer::empty();
    match guard(|| {
        let s = handle.as_mut().ok_or_else(|| err("null model handle"))?;
        let p = point_of(point)?;
        s.predict_arrays(bytes(rows, n, crate::MAX_REQUEST_BYTES)?, p)
    }) {
        Ok(v) => {
            *out = Buffer::owned(v);
            0
        }
        Err(e) => {
            *out = Buffer::owned(e.to_string().into_bytes());
            1
        }
    }
}
/// Independent scratch/lifetime, sharing immutable model weights.
#[no_mangle]
pub unsafe extern "C" fn tfp_fork(
    handle: *const Session,
    out: *mut *mut Session,
    error: *mut Buffer,
) -> i32 {
    if out.is_null() || error.is_null() {
        return 1;
    }
    *out = std::ptr::null_mut();
    *error = Buffer::empty();
    match guard(|| {
        Ok(handle
            .as_ref()
            .ok_or_else(|| err("null model handle"))?
            .fork())
    }) {
        Ok(s) => {
            *out = Box::into_raw(Box::new(s));
            0
        }
        Err(e) => {
            *error = Buffer::owned(e.to_string().into_bytes());
            1
        }
    }
}
/// Replaces the handle's answer options (`Session::set_answer_options`); `tfp_fork` copies them. Status 0: applied,
/// `error` empty. Status 1: refused (null handle, unknown bits), options unchanged, `error` holds UTF-8 text; nothing
/// is written when `error` itself is null. Older SDKs lack this symbol.
#[no_mangle]
pub unsafe extern "C" fn tfp_set_answer_options(handle: *mut Session, flags: u32, error: *mut Buffer) -> i32 {
    if error.is_null() {
        return 1;
    }
    *error = Buffer::empty();
    match guard(|| {
        handle
            .as_mut()
            .ok_or_else(|| err("null model handle"))?
            .set_answer_options(flags)
    }) {
        Ok(()) => 0,
        Err(e) => {
            *error = Buffer::owned(e.to_string().into_bytes());
            1
        }
    }
}
/// Per-row local feature attributions (`Session::explain_json`). Zero extra bytes required in `.tfpb`.
#[no_mangle]
pub unsafe extern "C" fn tfp_explain(
    handle: *mut Session,
    request: *const u8,
    n: usize,
    out: *mut Buffer,
) -> i32 {
    if out.is_null() {
        return 1;
    }
    *out = Buffer::empty();
    match guard(|| {
        let s = handle.as_mut().ok_or_else(|| err("null model handle"))?;
        s.explain_json(bytes(request, n, crate::MAX_REQUEST_BYTES)?)
    }) {
        Ok(v) => {
            *out = Buffer::owned(v);
            0
        }
        Err(e) => {
            *out = Buffer::owned(e.to_string().into_bytes());
            1
        }
    }
}
/// Analytical reverse-mode input gradients (`Session::grad_json`). Zero extra bytes required in `.tfpb`.
#[no_mangle]
pub unsafe extern "C" fn tfp_grad(
    handle: *mut Session,
    request: *const u8,
    n: usize,
    out: *mut Buffer,
) -> i32 {
    if out.is_null() {
        return 1;
    }
    *out = Buffer::empty();
    match guard(|| {
        let s = handle.as_mut().ok_or_else(|| err("null model handle"))?;
        s.grad_json(bytes(request, n, crate::MAX_REQUEST_BYTES)?)
    }) {
        Ok(v) => {
            *out = Buffer::owned(v);
            0
        }
        Err(e) => {
            *out = Buffer::owned(e.to_string().into_bytes());
            1
        }
    }
}
/// Null-safe. A non-null handle must come from tfp_create and be destroyed exactly once.
#[no_mangle]
pub unsafe extern "C" fn tfp_destroy(handle: *mut Session) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}
/// Buffer must be an unmodified return value, freed once; never free it with the caller's allocator.
#[no_mangle]
pub unsafe extern "C" fn tfp_buffer_free(buffer: Buffer) {
    if !buffer.data.is_null() {
        drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(
            buffer.data,
            buffer.len,
        )));
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn model_slice_length_must_fit_rust_representation() {
        // Reject before dereferencing a deliberately non-backed pointer.
        let pointer = std::ptr::NonNull::<u8>::dangling().as_ptr();
        assert!(unsafe { super::bytes(pointer, isize::MAX as usize + 1, usize::MAX) }.is_err());
    }
}
