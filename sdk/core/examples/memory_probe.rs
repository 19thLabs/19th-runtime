//! Requested allocation sizes, not RSS or an ESP32 measurement. One model per process.
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
struct Counted;
fn add(n: usize) { let live = LIVE.fetch_add(n, SeqCst) + n; PEAK.fetch_max(live, SeqCst); }
unsafe impl GlobalAlloc for Counted {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let p = System.alloc(l); if !p.is_null() { add(l.size()); } p
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        let p = System.alloc_zeroed(l); if !p.is_null() { add(l.size()); } p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        System.dealloc(p,l); LIVE.fetch_sub(l.size(), SeqCst);
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        let q = System.realloc(p,l,n);
        if !q.is_null() { if n >= l.size() { add(n-l.size()); } else { LIVE.fetch_sub(l.size()-n, SeqCst); } }
        q
    }
}
#[global_allocator] static ALLOC: Counted = Counted;
fn reset() -> usize { let base=LIVE.load(SeqCst); PEAK.store(base,SeqCst); base }
fn phase(base:usize) -> Value {
    json!({"live_bytes":LIVE.load(SeqCst)-base,"peak_bytes":PEAK.load(SeqCst)-base})
}
fn main() -> Result<(),Box<dyn std::error::Error>> {
    let args:Vec<_>=std::env::args().collect();
    let startup=reset();
    let bytes=std::fs::read(&args[1])?;
    let n=u32::from_le_bytes(bytes[8..12].try_into()?) as usize;
    let header:Value=serde_json::from_slice(&bytes[16..16+n])?;
    let manifest=header["manifest"].clone();
    let binary_format=header["format"].clone(); drop(header);
    let digest=format!("{:x}",Sha256::digest(&bytes));
    let receipt=serde_json::to_vec(&json!({"format":"tfp-bundle-v1","runtime_api":"tfp-runtime-0.4","model":{"format":binary_format,"bytes":bytes.len(),"sha256":digest}}))?;
    let base=reset();
    let mut session=tfp_sdk::Session::load(&bytes,&receipt)?;
    let load=phase(base);
    let file_bytes=bytes.len(); drop(bytes); drop(receipt);
    let info=session.info();
    let resident=LIVE.load(SeqCst)-startup;
    let mut batches=vec![];
    for rows in [1,8,64,512] {
        let mut row=serde_json::Map::new();
        for (i,c) in manifest["columns"].as_array().ok_or("columns missing")?.iter().enumerate() {
            let value=match c["kind"].as_str() {
                Some("categorical")=>c["vocab"].as_array().and_then(|v|v.first()).cloned().unwrap_or(json!("unseen")),
                Some("datetime")=>json!("2026-09-01T12:30:00Z"),
                _=>json!(i as f64 * 0.1)
            };
            row.insert(c["name"].as_str().ok_or("name missing")?.into(),value);
        }
        let request=serde_json::to_vec(&vec![row;rows])?;
        let base=reset();
        let result=session.predict_json(&request,None);
        let allocation=phase(base);
        match result {
            Ok(answer)=>batches.push(json!({"rows":rows,"request_bytes":request.len(),"answer_bytes":answer.len(),"incremental":allocation})),
            Err(e)=>batches.push(json!({"rows":rows,"request_bytes":request.len(),"error":e.to_string(),"incremental":allocation}))
        }
    }
    let base=reset(); let fork=session.fork(); let fork_memory=phase(base); drop(fork);
    println!("{}",json!({"model_bytes":file_bytes,"sha256":digest,"info":info,"load_excluding_source_buffer":load,"resident_including_probe_metadata":resident,"batches":batches,"fork":fork_memory,"scope":"host requested allocation bytes; excludes allocator overhead, stack, OS, application and ESP-IDF; not board qualification"}));
    Ok(())
}
