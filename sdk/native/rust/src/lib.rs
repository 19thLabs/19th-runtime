//! Zero-dependency Rust ownership wrapper around the packaged C inference ABI.
//! JSON and TPC/TPA bytes use the language SDKs' existing wire contracts.
use std::{ffi::c_void, ptr::NonNull};

#[repr(C)]
struct Buffer { data: *mut u8, len: usize }
impl Buffer { fn empty() -> Self { Self { data: std::ptr::null_mut(), len: 0 } } }
extern "C" {
    fn tfp_abi_version() -> u32;
    fn tfp_open(model: *const u8, model_len: usize, session: *mut *mut c_void, error: *mut Buffer) -> i32;
    fn tfp_create(model: *const u8, model_len: usize, receipt: *const u8, receipt_len: usize,
                  session: *mut *mut c_void, error: *mut Buffer) -> i32;
    fn tfp_predict(session: *mut c_void, rows: *const u8, len: usize, point: u32, out: *mut Buffer) -> i32;
    fn tfp_predict_columns(session: *mut c_void, packet: *const u8, len: usize, point: u32, out: *mut Buffer) -> i32;
    fn tfp_predict_arrays(session: *mut c_void, packet: *const u8, len: usize, point: u32, out: *mut Buffer) -> i32;
    fn tfp_explain(session: *mut c_void, request: *const u8, len: usize, out: *mut Buffer) -> i32;
    fn tfp_grad(session: *mut c_void, request: *const u8, len: usize, out: *mut Buffer) -> i32;
    fn tfp_info(session: *mut c_void, out: *mut Buffer) -> i32;
    fn tfp_fork(session: *const c_void, child: *mut *mut c_void, error: *mut Buffer) -> i32;
    fn tfp_destroy(session: *mut c_void);
    fn tfp_buffer_free(buffer: Buffer);
}

pub type Result<T> = std::result::Result<T, String>;
#[derive(Clone, Copy, Default)]
pub enum Point { #[default] Default = 0, Mean = 1, Median = 2 }

/// SDK-owned, immutable output bytes. Drop releases them through the SDK's
/// allocator; there is no output copy and no lifetime tie to the model.
pub struct Bytes(Buffer);
impl AsRef<[u8]> for Bytes {
    fn as_ref(&self) -> &[u8] {
        if self.0.len == 0 { &[] } else { unsafe { std::slice::from_raw_parts(self.0.data, self.0.len) } }
    }
}
impl std::ops::Deref for Bytes { type Target = [u8]; fn deref(&self) -> &[u8] { self.as_ref() } }
impl Drop for Bytes {
    fn drop(&mut self) { unsafe { tfp_buffer_free(std::mem::replace(&mut self.0, Buffer::empty())) } }
}
// Returned buffers are immutable and independently owned by the caller.
unsafe impl Send for Bytes {}
unsafe impl Sync for Bytes {}

/// Owns one exclusive session. Prediction methods require mutable access;
/// forks own independent scratch and survive their parent's destruction.
pub struct Model { handle: NonNull<c_void> }
// The native C ABI permits moving an exclusive owner between threads. There is
// no Sync implementation: concurrent calls through one handle are forbidden.
unsafe impl Send for Model {}

unsafe fn take(status: i32, buffer: Buffer) -> Result<Bytes> {
    let data = Bytes(buffer);
    if status == 0 { Ok(data) } else { Err(String::from_utf8_lossy(&data).into_owned()) }
}

impl Model {
    /// Open a standalone `.tfpb` model without an external receipt (verifies embedded CRC32 and serving contract).
    pub fn open(model: &[u8]) -> Result<Self> {
        unsafe {
            if tfp_abi_version() != 1 { return Err("unsupported TFP ABI".into()); }
            let mut handle = std::ptr::null_mut(); let mut error = Buffer::empty();
            let status = tfp_open(model.as_ptr(), model.len(), &mut handle, &mut error);
            take(status, error)?;
            Ok(Self { handle: NonNull::new(handle).ok_or("runtime returned an empty session")? })
        }
    }
    pub fn load(model: &[u8], receipt: &[u8]) -> Result<Self> {
        unsafe {
            if tfp_abi_version() != 1 { return Err("unsupported TFP ABI".into()); }
            let mut handle = std::ptr::null_mut(); let mut error = Buffer::empty();
            let status = tfp_create(model.as_ptr(), model.len(), receipt.as_ptr(), receipt.len(), &mut handle, &mut error);
            take(status, error)?;
            Ok(Self { handle: NonNull::new(handle).ok_or("runtime returned an empty session")? })
        }
    }
    pub fn info(&self) -> Result<Bytes> {
        unsafe { let mut out = Buffer::empty(); let status = tfp_info(self.handle.as_ptr(), &mut out); take(status, out) }
    }
    pub fn fork(&self) -> Result<Self> {
        unsafe {
            let mut child = std::ptr::null_mut(); let mut error = Buffer::empty();
            let status = tfp_fork(self.handle.as_ptr(), &mut child, &mut error);
            take(status, error)?;
            Ok(Self { handle: NonNull::new(child).ok_or("runtime returned an empty fork")? })
        }
    }
    pub fn predict_json(&mut self, rows: &[u8], point: Point) -> Result<Bytes> {
        unsafe { let mut out = Buffer::empty(); let status = tfp_predict(self.handle.as_ptr(), rows.as_ptr(), rows.len(), point as u32, &mut out); take(status, out) }
    }
    pub fn predict_columns(&mut self, packet: &[u8], point: Point) -> Result<Bytes> {
        unsafe { let mut out = Buffer::empty(); let status = tfp_predict_columns(self.handle.as_ptr(), packet.as_ptr(), packet.len(), point as u32, &mut out); take(status, out) }
    }
    pub fn predict_arrays(&mut self, packet: &[u8], point: Point) -> Result<Bytes> {
        unsafe { let mut out = Buffer::empty(); let status = tfp_predict_arrays(self.handle.as_ptr(), packet.as_ptr(), packet.len(), point as u32, &mut out); take(status, out) }
    }
    pub fn explain_json(&mut self, request: &[u8]) -> Result<Bytes> {
        unsafe { let mut out = Buffer::empty(); let status = tfp_explain(self.handle.as_ptr(), request.as_ptr(), request.len(), &mut out); take(status, out) }
    }
    pub fn grad_json(&mut self, request: &[u8]) -> Result<Bytes> {
        unsafe { let mut out = Buffer::empty(); let status = tfp_grad(self.handle.as_ptr(), request.as_ptr(), request.len(), &mut out); take(status, out) }
    }
}
impl Drop for Model { fn drop(&mut self) { unsafe { tfp_destroy(self.handle.as_ptr()) } } }
