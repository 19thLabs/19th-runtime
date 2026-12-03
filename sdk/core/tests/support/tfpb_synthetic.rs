//! Synthetic tfpb-v1 writer for the SDK's tool 0.7.0 vector tests (generated parameters only).
#![allow(dead_code)]
use serde_json::{json, Value as J};
use std::collections::BTreeMap;
use tfp_rt::format::{Array, ArrayData};

fn b64(data: &[u8]) -> String {
    let alphabet=b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out=String::new();
    for q in data.chunks(3) {
        out.push(alphabet[(q[0]>>2) as usize] as char);
        out.push(alphabet[((q[0]&3)<<4 | q.get(1).copied().unwrap_or(0)>>4) as usize] as char);
        out.push(if q.len()>1 {alphabet[((q[1]&15)<<2 | q.get(2).copied().unwrap_or(0)>>6) as usize] as char} else {'='});
        out.push(if q.len()>2 {alphabet[(q[2]&63) as usize] as char} else {'='});
    }
    out
}

fn data(a: &Array) -> (&'static str,Vec<u8>) {
    match &a.data {
        ArrayData::F32(v)=> ("float32",v.iter().flat_map(|v|v.to_le_bytes()).collect()),
        ArrayData::I32(v)=> ("int32",v.iter().flat_map(|v|v.to_le_bytes()).collect()),
        _=>panic!("JSON fixture uses unquantized network weights"),
    }
}

fn crc(data:&[u8])->u32 {
    let mut crc=!0u32;for &b in data {crc^=b as u32;for _ in 0..8 {crc=if crc&1!=0 {(crc>>1)^0xedb88320} else {crc>>1};}}!crc
}

pub fn binary(m:&J,arrays:&BTreeMap<String,Array>,quant:bool)->Vec<u8> {
    let mut entries=serde_json::Map::new();let mut blob=vec![];
    for (name,a) in arrays {
        let (dt,bytes)=data(a);
        let mut entry=json!({"dtype":match dt {"float32"=>"f32","int32"=>"i32","int8"=>"i8",_=>"u8"},"shape":a.shape,"offset":blob.len(),"nbytes":bytes.len()});
        if quant && name.ends_with(".weight") && a.len()>0 && a.shape.len()==2 && matches!(&a.data,ArrayData::F32(v) if v.iter().all(|v|v.is_finite())) {
            let (q,s)=tfp_rt::kernels::quantize_rows(&a.to_f32().unwrap(),a.shape[0],a.shape[1]);
            entry["dtype"]=json!("i8");entry["nbytes"]=json!(q.len());blob.extend(q.into_iter().map(|v|v as u8));
            blob.resize(blob.len().div_ceil(64)*64,0);
            entry["scale"]=json!({"dtype":"f32","shape":[s.len()],"offset":blob.len(),"nbytes":s.len()*4});
            blob.extend(s.into_iter().flat_map(f32::to_le_bytes));
        } else {blob.extend(bytes);}
        blob.resize(blob.len().div_ceil(64)*64,0);entries.insert(name.clone(),entry);
    }
    let mut header=json!({"format":"tfpb-v1","manifest":m,"arrays":entries,"data_bytes":blob.len(),"data_crc32":crc(&blob)});
    if quant {
        let (q, kept): (Vec<String>, Vec<String>) = header["arrays"].as_object().unwrap().iter()
            .map(|(k, e)| (k.clone(), e["dtype"] == "i8")).fold((vec![], vec![]), |(mut q, mut k), (n, is_q)| { if is_q { q.push(n) } else { k.push(n) }; (q, k) });
        header["quantization"]=json!({"scheme":"int8-symmetric-per-output-row","arrays":q,"kept":kept});
    }
    let header=serde_json::to_vec(&header).unwrap();
    let off=(16+header.len()).div_ceil(64)*64;let mut out=b"TFPB".to_vec();out.extend(1u32.to_le_bytes());
    out.extend((header.len() as u32).to_le_bytes());out.extend((off as u32).to_le_bytes());out.extend(header);out.resize(off,0);out.extend(blob);out
}
