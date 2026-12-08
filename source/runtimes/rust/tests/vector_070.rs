//! Tool 0.7.0 embedding columns (tfp-model-v4) in tfp-rt: synthetic models only, no customer data (from PR #41).
use serde_json::{json, Value as J};
use std::collections::BTreeMap;
use tfp_rt::{format::{Array,ArrayData}, Mode,Model,Threads,VectorCell,VectorRecords};
fn f(shape:&[usize],v:Vec<f32>)->Array {Array{shape:shape.to_vec(),data:ArrayData::F32(v)}}
fn i(shape:&[usize],v:Vec<i32>)->Array {Array{shape:shape.to_vec(),data:ArrayData::I32(v)}}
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
fn json_doc(m:&J,arrays:&BTreeMap<String,Array>)->J {
    let mut entries=serde_json::Map::new();
    for (name,a) in arrays {let (dt,bytes)=data(a);entries.insert(name.clone(),json!({"dtype":dt,"shape":a.shape,"b64":b64(&bytes)}));}
    json!({"format":"tfp-json-v1","manifest":m,"arrays":entries})
}
fn crc(data:&[u8])->u32 {
    let mut crc=!0u32;for &b in data {crc^=b as u32;for _ in 0..8 {crc=if crc&1!=0 {(crc>>1)^0xedb88320} else {crc>>1};}}!crc
}
fn binary(m:&J,arrays:&BTreeMap<String,Array>,quant:bool)->Vec<u8> {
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
    let header=serde_json::to_vec(&json!({"format":"tfpb-v1","manifest":m,"arrays":entries,"data_bytes":blob.len(),"data_crc32":crc(&blob)})).unwrap();
    let off=(16+header.len()).div_ceil(64)*64;let mut out=b"TFPB".to_vec();out.extend(1u32.to_le_bytes());
    out.extend((header.len() as u32).to_le_bytes());out.extend((off as u32).to_le_bytes());out.extend(header);out.resize(off,0);out.extend(blob);out
}

fn synthetic(dimension:usize, pair:bool, networks:usize, indicator:bool)->(J,BTreeMap<String,Array>) {
    let raw=if pair {2} else {1};let count=raw+usize::from(pair);
    let mut fields=vec![];let mut a=BTreeMap::new();
    for j in 0..count {
        let d=if j==2 {2*dimension+1} else {dimension};
        let name=["query","document","query__pair__document"][j];
        let mut field=json!({"name":name,"kind":if j==2 {"pair"} else {"vector"},"dimension":d,"array_prefix":format!("vec{j}"),
            "spec":"tfp-vec-v1","projection_width":32,"missing_indicator":indicator});
        if j==2 {field["sources"]=json!(["query","document"]);}
        fields.push(field);
        a.insert(format!("vec{j}.mu"),f(&[d],(0..d).map(|k|k as f32/8.).collect()));
        a.insert(format!("vec{j}.sd"),f(&[d],vec![0.75;d]));
    }
    let m=json!({"format":"tfp-model-v4","task":"binary","classes":["no","yes"],"columns":[],"feature_layout":{"width":0},"networks":{"count":networks},
        "impute":{"numeric":[],"median":[],"indicators":[]},"vector_fields":fields,
        "student":{"depth":1,"continuous":[],"coded":[],"target_mean":0,"target_scale":1,"q9_levels":[0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]}});
    a.insert("knots".into(),f(&[0,2],vec![]));a.insert("counts".into(),i(&[0],vec![]));
    let embedded=count*(32+usize::from(indicator));
    for net in 0..networks {
        let pre=if net==0 {String::new()} else {format!("net{net}.")};
        a.insert(format!("{pre}spline"),f(&[0,2,1],vec![]));
        for j in 0..count {
            let d=if j==2 {2*dimension+1} else {dimension};
            a.insert(format!("{pre}vec{j}.weight"),f(&[32,d],(0..32*d).map(|k|(k%d) as f32/(d*16) as f32).collect()));
            a.insert(format!("{pre}vec{j}.bias"),f(&[32],(0..32).map(|k|k as f32/64.+net as f32/32.).collect()));
        }
        a.insert(format!("{pre}hidden0.weight"),f(&[2,embedded],(0..2*embedded).map(|k|(k%embedded) as f32/(embedded*8) as f32).collect()));
        a.insert(format!("{pre}hidden0.bias"),f(&[2],vec![0.1,-0.2]));
        a.insert(format!("{pre}head.weight"),f(&[2,2],vec![0.25,-0.125,-0.25,0.125]));
        a.insert(format!("{pre}head.bias"),f(&[2],vec![0.1,-0.1]));
    }
    (m,a)
}
fn rows()->VectorRecords {
    let encoded=b64(&[1f32.to_le_bytes(),(-2f32).to_le_bytes()].concat());
    VectorRecords{header:vec!["query".into(),"document".into()],rows:vec![
        vec![json!([1,-2]),json!([3,4])],vec![json!(" [1,-2] \n"),json!([3,4])],
        vec![json!(format!("base64:{encoded}")),json!([3,4])],vec![J::Null,json!([0,0])],vec![json!(""),json!([0,0])],vec![json!([0,0]),json!([0,0])]]}
}

#[test]
fn strict_carriers_pair_order_normalization_and_absence() {
    use tfp_rt::{vector_field as vf,Cell};
    let input=[1.,-2.];let raw=vf::parse(VectorCell::Array(&input),2).unwrap();
    assert_eq!(raw.values,vec![1.,-2.]);assert!(!raw.missing);
    for bad in [json!([true,1]),json!(["1",2]),json!([[1],2]),json!({"a":1}),json!([1]),json!([1,2,3]),json!(" "),json!("[NaN,1]"),json!("[1e100,2]"),json!("null"),json!("AAAAAB=="),json!("AAAAAA==\n"),json!("AAAA-A==")] {
        assert!(vf::parse(VectorCell::Json(&bad),2).is_err(),"{bad}");
    }
    // tool 0.11.12 / SDK 0.13.1: an absent cell is a missing vector (as null), not a refusal
    let absent=vf::parse(VectorCell::Absent,2).unwrap();assert!(absent.missing);assert!(absent.values.iter().all(|v|v.to_bits()==0));
    for carrier in [VectorCell::Scalar(Cell::Bool(true)),VectorCell::Scalar(Cell::Num(1.)),VectorCell::Array(&[f64::NAN,2.]),VectorCell::Array(&[1e100,2.])] {
        assert!(vf::parse(carrier,2).is_err());
    }
    // Canonical base64 including required pad bits; signed zero/subnormal survive.
    let bits=[0x80000000u32,1u32];let encoded=b64(&bits.iter().flat_map(|v|v.to_le_bytes()).collect::<Vec<_>>());
    let parsed=vf::parse(VectorCell::Scalar(Cell::Str(&encoded)),2).unwrap();
    assert_eq!(parsed.values.iter().map(|v|v.to_bits()).collect::<Vec<_>>(),bits);
    let (m,a)=synthetic(2,true,2,true);let model=Model::from_bytes(&binary(&m,&a,false),Mode::F32).unwrap();
    assert_eq!(model.prep.width,0);assert_eq!(model.columns(),["query","document"]);
    let rs=rows();let p=model.plan(&rs.header);let mut s=model.prep.scratch();
    model.prep.try_row(&p,&rs,0,&mut s,&mut []).unwrap();
    let blocks=s.vector_blocks();
    assert_eq!(blocks[0],vec![1f32/0.75,(-2f32-0.125)/0.75,0.]);
    // Pair is formed before normalizing either source, then uses its own statistics.
    let cosine=(-5f64/((5f64*25.).sqrt()+1e-12)) as f32;
    let pair=[3f32,-8.,2.,6.,cosine];
    let expected=pair.iter().enumerate().map(|(i,v)|((*v as f64-i as f64/8.) as f32 as f64/0.75) as f32).chain([0.]).collect::<Vec<_>>();
    assert_eq!(blocks[2],expected);
    for r in [3,4] {
        model.prep.try_row(&p,&rs,r,&mut s,&mut []).unwrap();
        for j in [0,2] {let b=&s.vector_blocks()[j];assert_eq!(b[b.len()-1],1.);assert!(b[..b.len()-1].iter().all(|v|v.to_bits()==0));}
    }
    model.prep.try_row(&p,&rs,5,&mut s,&mut []).unwrap();assert_eq!(s.vector_blocks()[0][2],0.);
    // tool 0.11.12 / SDK 0.13.1: a column left out, or a short row, reads as missing: the same answers as explicit nulls
    let nulls=model.try_logits(&VectorRecords{header:rs.header.clone(),rows:vec![vec![J::Null,J::Null]]},Threads::One).unwrap();
    for absent in [VectorRecords{header:vec!["query".into()],rows:vec![vec![J::Null]]},VectorRecords{header:rs.header.clone(),rows:vec![vec![J::Null]]},VectorRecords{header:vec![],rows:vec![vec![]]}] {
        assert_eq!(model.try_logits(&absent,Threads::One).unwrap(),nulls);
    }
    let invalid=VectorRecords{header:rs.header.clone(),rows:vec![vec![J::Null,json!([true,1])]]};
    assert!(model.try_logits(&invalid,Threads::One).is_err());
    let output=model.try_logits(&rs,Threads::One).unwrap();assert_eq!(&output[0..2],&output[2..4]);assert_eq!(&output[0..2],&output[4..6]);assert_eq!(&output[6..8],&output[8..10]);
    assert_ne!(&output[6..8],&output[10..12]); // Missing flag and normalization distinguish observed zeros.
}

#[test]
fn json_tfpb_and_all_modes_preserve_vectors_and_multinetworks() {
    for indicator in [false,true] {
        let (m,a)=synthetic(2,true,2,indicator);let rs=rows();
        for quant in [false,true] {
            let bytes=binary(&m,&a,quant);let deq=Model::from_bytes(&bytes,Mode::F32).unwrap().try_logits(&rs,Threads::One).unwrap();
            for mode in [Mode::F32,Mode::Int8Unpacked,Mode::Int8Computed,Mode::Int8Resident] {
                let model=Model::from_bytes(&bytes,mode).unwrap();assert_eq!(model.networks(),2);
                let out=model.try_logits(&rs,Threads::One).unwrap();assert!(out.iter().all(|v|v.is_finite()));
                assert_eq!(out,model.try_logits(&rs,Threads::All).unwrap());
                if mode==Mode::F32 || mode==Mode::Int8Resident || (quant && mode==Mode::Int8Unpacked) {assert_eq!(out,deq);} // Computed mode has its separate int8 reference.
                if quant {assert!(model.quantized().contains(&"net1.vec2.weight".to_string()));}
                if mode==Mode::Int8Resident {assert_eq!(model.quantized().is_empty(),!quant);}
            }
        }
        let json=Model::from_bytes(&serde_json::to_vec(&json_doc(&m,&a)).unwrap(),Mode::F32).unwrap();
        let binary=Model::from_bytes(&binary(&m,&a,false),Mode::F32).unwrap();
        assert_eq!(json.try_logits(&rs,Threads::One).unwrap(),binary.try_logits(&rs,Threads::One).unwrap());
        let mut injected=rs.clone();injected.header.push("query__pair__document".into());for row in &mut injected.rows {row.push(json!(vec![999;5]));}
        assert_eq!(binary.try_logits(&rs,Threads::One).unwrap(),binary.try_logits(&injected,Threads::One).unwrap());
    }
}

#[track_caller]
fn refused(m:&J,a:&BTreeMap<String,Array>) {
    for bytes in [serde_json::to_vec(&json_doc(m,a)).unwrap(),binary(m,a,false),binary(m,a,true)] {
        for mode in [Mode::F32,Mode::Int8Unpacked,Mode::Int8Computed,Mode::Int8Resident] {
            let r=std::panic::catch_unwind(||Model::from_bytes(&bytes,mode));assert!(r.is_ok());assert!(r.unwrap().is_err());
        }
    }
}
#[test]
fn malformed_metadata_stats_projections_and_inventories_are_refused() {
    let (m,a)=synthetic(2,true,2,true);
    for (key,value) in [("dimension",json!(0)),("dimension",json!(4097)),("dimension",json!(2.0)),("dimension",json!(true)),("name",json!("")),("name",json!("document")),("kind",json!("other")),("array_prefix",json!("vec00")),("spec",json!("future")),("projection_width",json!(31)),("missing_indicator",json!(1)),("extra",json!(1)),("encoder",json!({"name":1})),("encoder",json!({"unknown":"x"}))] {
        let mut m=m.clone();m["vector_fields"][0][key]=value;refused(&m,&a);
    }
    for change in 0..14 {
        let (mut m,mut a)=(m.clone(),a.clone());
        match change {
            0=>m["format"]=json!("tfp-model-v3"),1=>m["format"]=json!("tfp-model-v4.1"),2=>m["student"]["depth"]=json!(0),
            3=>m["vector_fields"][2]["sources"]=json!(["query","query"]),4=>m["vector_fields"][2]["sources"]=json!(["query","absent"]),
            5=>m["vector_fields"][2]["dimension"]=json!(4),6=>m["vector_fields"][2]["encoder"]=json!({}),
            7=>{m["vector_fields"][0]["encoder"]=json!({"name":"a"});m["vector_fields"][1]["encoder"]=json!({"name":"b"});},
            8=>{let f=m["vector_fields"][2].clone();m["vector_fields"].as_array_mut().unwrap().push(f);},
            9=>m["vector_fields"]=json!(null),10=>{a.insert("vec99.mu".into(),f(&[2],vec![0.;2]));},
            11=>{a.insert("net1.vec0.mu".into(),f(&[2],vec![0.;2]));},12=>{a.insert("net0.vec0.bias".into(),f(&[32],vec![0.;32]));},
            _=>{a.remove("net1.vec0.weight");},
        };refused(&m,&a);
    }
    for name in ["vec0.mu","vec0.sd","vec0.weight","vec0.bias","net1.vec2.weight"] {
        let mut bad=a.clone();bad.remove(name);refused(&m,&bad);
        let mut bad=a.clone();bad.insert(name.into(),f(&[1],vec![0.]));refused(&m,&bad);
    }
    for name in ["vec0.mu","vec0.sd","vec0.bias","vec0.weight"] {
        let mut bad=a.clone();let v=&mut bad.get_mut(name).unwrap();let ArrayData::F32(xs)=&mut v.data else {unreachable!()};xs[0]=f32::NAN;refused(&m,&bad);
        let mut bad=a.clone();let v=bad.get_mut(name).unwrap();v.data=ArrayData::I32(vec![0;v.len()]);refused(&m,&bad);
    }
    let mut bad=a.clone();bad.insert("vec0.sd".into(),f(&[2],vec![-1.,1.]));refused(&m,&bad);
    let mut bad=a.clone();bad.insert("vec0.extra".into(),f(&[1],vec![0.]));refused(&m,&bad);
}

#[test]
fn checked_vectors_refuse_preparation_affine_and_ensemble_overflow() {
    let (m,a)=synthetic(2,true,2,true);let rs=VectorRecords{header:vec!["query".into(),"document".into()],rows:vec![vec![json!([3e38,3e38]),json!([2,2])]]};
    let model=Model::from_bytes(&binary(&m,&a,false),Mode::F32).unwrap();assert!(model.try_logits(&rs,Threads::One).is_err()); // Pair product overflow.
    for target in ["vec0.weight","hidden0.weight","head.weight","head.bias"] {
        let (m,mut a)=synthetic(2,false,2,true);let v=a.get_mut(target).unwrap();let ArrayData::F32(xs)=&mut v.data else {unreachable!()};xs.fill(f32::MAX);
        // Positive observed inputs overflow affine; equal near-max head biases overflow the ensemble.
        if target=="head.bias" {a.insert("net1.head.bias".into(),f(&[2],vec![f32::MAX;2]));}
        let model=Model::from_bytes(&binary(&m,&a,false),Mode::F32).unwrap();
        let rs=VectorRecords{header:vec!["query".into()],rows:vec![vec![json!([1000,1000])]]};
        assert!(model.try_logits(&rs,Threads::One).is_err(),"{target}");
    }
}

#[test]
fn native_ci_matches_numpy_vector_goldens_without_external_fixtures() {
    // Independently emitted by tests/test_vector_runtime_070.vector_model and
    // ref_int8.Int8ComputedModel. Only synthetic scalar goldens are retained.
    let goldens=[(2,[(0.36769843f32,0.38315353f32),(0.36630642,0.38156393),(0.36633387,0.381949)]),
                 (4096,[(4517140.,21.277409),(4481798.,21.118809),(4565087.,21.085562)])];
    for (d,expected) in goldens {
        let (m,a)=synthetic(d,true,2,true);
        let raw=J::Array((0..d).map(|k|json!(0.5+k as f64/8.)).collect());
        let rows=VectorRecords{header:vec!["query".into(),"document".into()],rows:vec![vec![raw.clone(),raw.clone()],vec![J::Null,raw]]};
        for (j,(mode,quant)) in [(Mode::F32,false),(Mode::Int8Unpacked,true),(Mode::Int8Computed,true)].into_iter().enumerate() {
            let model=Model::from_bytes(&binary(&m,&a,quant),mode).unwrap();
            let out=model.try_logits(&rows,Threads::One).unwrap();let (observed,missing)=expected[j];
            let tol = if d > 2 { 2e-5 } else { 1e-6 };
            for (actual,expected) in out.iter().zip([observed,-observed,missing,-missing]) {assert!((actual-expected).abs()<=tol*expected.abs().max(1.0),"D{d}/{mode:?}: {actual} vs {expected}");}
        }
    }
}

#[test]
fn prepared_carriers_and_row_int8_projection_fail_cleanly() {
    let (m,a)=synthetic(2,true,2,true);let model=Model::from_bytes(&binary(&m,&a,false),Mode::F32).unwrap();
    let mut s=model.net.scratch(1);let good=vec![vec![0.,0.,0.],vec![0.,0.,0.],vec![0.,0.,0.,0.,0.,0.]];
    for bad in [vec![],vec![vec![0.;3]],vec![vec![0.;1],good[1].clone(),good[2].clone()]] {assert!(model.net.forward_vectors(&[],0,&bad,1,&mut s,&mut [0.;2]).is_err());}
    for (flag,coordinate) in [(0.5,0.),(1.,1.),(1.,-0.),(0.,f32::NAN)] {
        let mut bad=good.clone();bad[0][0]=coordinate;bad[0][2]=flag;
        assert!(model.net.forward_vectors(&[],0,&bad,1,&mut s,&mut [0.;2]).is_err());
    }
    assert!(model.net.forward_vectors(&[],0,&good,1,&mut s,&mut [0.;1]).is_err());
    assert!(model.net.forward_vectors(&[],0,&good,2,&mut s,&mut [0.;4]).is_err());
    model.net.forward_vectors(&[],0,&good,1,&mut s,&mut [0.;2]).unwrap();
    // Alter only a synthetic quantized file, keeping its CRC consistent so the
    // specific row-weight validation, rather than damaged-file detection, runs.
    let bytes=binary(&m,&a,true);let hlen=u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    let doff=u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let header:J=serde_json::from_slice(&bytes[16..16+hlen]).unwrap();let blob=&bytes[doff..];
    for change in 0..6 {
        let mut h=header.clone();let mut b=blob.to_vec();
        let e=&mut h["arrays"]["vec0.weight"];
        match change {
            0=>e["scale"]["shape"]=json!([31]),
            1=>e["scale"]["dtype"]=json!("i32"),
            2=>{let off=e["scale"]["offset"].as_u64().unwrap() as usize;b[off..off+4].copy_from_slice(&(-1f32).to_le_bytes());},
            3=>{let off=e["scale"]["offset"].as_u64().unwrap() as usize;b[off..off+4].copy_from_slice(&f32::NAN.to_le_bytes());},
            4=>{let off=e["offset"].as_u64().unwrap() as usize;b[off]=128;},
            _=>{e.as_object_mut().unwrap().remove("scale");},
        }
        h["data_crc32"]=json!(crc(&b));let h=serde_json::to_vec(&h).unwrap();let off=(16+h.len()).div_ceil(64)*64;
        let mut bytes=b"TFPB".to_vec();bytes.extend(1u32.to_le_bytes());bytes.extend((h.len() as u32).to_le_bytes());bytes.extend((off as u32).to_le_bytes());bytes.extend(h);bytes.resize(off,0);bytes.extend(b);
        for mode in [Mode::F32,Mode::Int8Unpacked,Mode::Int8Computed,Mode::Int8Resident] {
            let result=std::panic::catch_unwind(||Model::from_bytes(&bytes,mode));assert!(result.is_ok());assert!(result.unwrap().is_err(),"mutation{change}/{mode:?}");
        }
    }
}

#[test]
fn ordinary_and_vectors_keep_raw_input_order_and_shared_preparation() {
    let (mut m,mut a)=synthetic(2,false,2,false);
    m["columns"]=json!([{"name":"value","kind":"numeric"}]);
    m["feature_layout"]=json!({"width":1});m["impute"]=json!({"numeric":[0],"median":[0],"indicators":[]});m["student"]["continuous"]=json!([0]);
    a.insert("knots".into(),f(&[1,2],vec![0.,1.]));a.insert("counts".into(),i(&[1],vec![2]));
    for net in 0..2 {
        let pre=if net==0 {String::new()} else {format!("net{net}.")};
        a.insert(format!("{pre}spline"),f(&[1,2,1],vec![-1.,1.]));
        a.insert(format!("{pre}hidden0.weight"),f(&[2,33],vec![0.01;66]));
    }
    let model=Model::from_bytes(&binary(&m,&a,false),Mode::F32).unwrap();assert_eq!(model.columns(),["value","query"]);
    let rows=VectorRecords{header:model.columns(),rows:vec![vec![json!(0.25),json!([1,-2])],vec![json!(0.25),J::Null]]};
    let plan=model.plan(&rows.header);let mut scratch=model.prep.scratch();let mut ordinary=vec![0.;1];
    model.prep.try_row(&plan,&rows,0,&mut scratch,&mut ordinary).unwrap();assert_eq!(ordinary,vec![0.25]);
    assert!(model.try_logits(&rows,Threads::One).unwrap().iter().all(|v|v.is_finite()));
    let mut bad=rows.clone();bad.rows[0][0]=json!([1]);assert!(model.try_logits(&bad,Threads::One).is_err());
    let mut bad=rows.clone();bad.rows[0][1]=json!([1,2,3]);assert!(model.try_logits(&bad,Threads::One).is_err());
    let mut collision=m.clone();collision["vector_fields"][0]["name"]=json!("value");refused(&collision,&a);
    let mut too_many=m.clone();let field=too_many["vector_fields"][0].clone();too_many["vector_fields"]=J::Array(vec![field;17]);refused(&too_many,&a);
    let mut layout=m.clone();layout["feature_layout"]=json!({"width":2});refused(&layout,&a);
}

#[test]
fn split_columns_assemble_a_vector_when_the_field_is_absent() {
    let (mut m,a)=synthetic(2,false,2,true);
    m["vector_fields"][0]["columns"]=json!(["q0","q1"]);
    let model=Model::from_bytes(&binary(&m,&a,false),Mode::F32).unwrap();
    let whole=VectorRecords{header:vec!["query".into()],rows:vec![vec![json!([1.5,-2])],vec![J::Null]]};
    let split=VectorRecords{header:vec!["q0".into(),"q1".into()],rows:vec![vec![json!(1.5),json!(-2)],vec![J::Null,J::Null]]};
    assert_eq!(model.try_logits(&whole,Threads::One).unwrap(),model.try_logits(&split,Threads::One).unwrap());
    let partial=VectorRecords{header:vec!["q0".into(),"q1".into()],rows:vec![vec![json!(1.5),J::Null]]};
    assert!(model.try_logits(&partial,Threads::One).is_err());
    // tool 0.11.12 / SDK 0.13.1: neither the field's column nor all its split columns: a missing vector (the null row's answer)
    let neither=VectorRecords{header:vec!["q0".into()],rows:vec![vec![json!(1.5)]]};
    assert_eq!(model.try_logits(&neither,Threads::One).unwrap(),model.try_logits(&whole,Threads::One).unwrap()[2..4].to_vec());
}

/// External NumPy/TFPB reference fixtures are emitted outside Git. No reader may
/// increase the 1e-6 absolute gate, including D4096 / pair8193.
#[test]
fn shared_python_vector_fixture_parity() {
    let Ok(path)=std::env::var("TFP_VECTOR_MODEL_FIXTURES") else {return;};
    let doc:J=serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    assert_eq!(doc["format"],"tool070-vector-synthetic/1");
    let base=std::path::Path::new(&path).parent().unwrap();
    let (mut maximum_logit,mut maximum_probability)=(0f32,0f32);
    for case in doc["cases"].as_array().unwrap() {
        for (file,mode,key) in [("json",Mode::F32,"f32"),("f32_tfpb",Mode::F32,"f32"),("int8_tfpb",Mode::Int8Unpacked,"int8_unpacked"),("int8_tfpb",Mode::Int8Computed,"int8_computed")] {
            let model=Model::load(base.join(case[file].as_str().unwrap()),mode).unwrap();
            let header=model.columns();
            let rows=VectorRecords{header:header.clone(),rows:case["rows"].as_array().unwrap().iter().map(|r|header.iter().map(|h|r.get(h).expect("fixture raw cell absent").clone()).collect()).collect()};
            let plan=model.plan(&header);let mut scratch=model.prep.scratch();
            for r in 0..rows.rows.len() {
                let mut ordinary=vec![0.;model.prep.width];model.prep.try_row(&plan,&rows,r,&mut scratch,&mut ordinary).unwrap();
                for (j,b) in scratch.vector_blocks().iter().enumerate() {
                    let expected:Vec<u32>=case["normalized_bits"][j][r].as_array().unwrap().iter().map(|v|v.as_u64().unwrap() as u32).collect();
                    assert_eq!(b.iter().map(|v|v.to_bits()).collect::<Vec<_>>(),expected,"{} {file} block{j} row{r}",case["name"]);
                }
            }
            let expected:Vec<f32>=case["logits"][key].as_array().unwrap().iter().flat_map(|row|row.as_array().unwrap().iter().map(|v|v.as_f64().unwrap() as f32)).collect();
            let actual=model.try_logits(&rows,Threads::One).unwrap();assert_eq!(actual.len(),expected.len());
            let worst=actual.iter().zip(&expected).map(|(a,b)|(a-b).abs()).fold(0f32,f32::max);
            assert!(worst<=1e-6,"{} {file}/{mode:?}: absolute logit error {worst}",case["name"]);
            maximum_logit=maximum_logit.max(worst);
            let a=model.answer(actual,None).unwrap();let b=model.answer(expected,None).unwrap();
            let worst=a.probabilities.iter().zip(b.probabilities.iter()).map(|(a,b)|(a-b).abs()).fold(0f32,f32::max);
            assert!(worst<=1e-6,"{} {file}/{mode:?}: absolute probability error {worst}",case["name"]);
            maximum_probability=maximum_probability.max(worst);
        }
    }
    eprintln!("vector shared fixture: {} cases, max absolute logit={maximum_logit}, probability={maximum_probability}; gate=1e-6",doc["cases"].as_array().unwrap().len());
}

/// Tool 0.10.0: widen field j's projection to `width` rows. The added rows, bias and first-layer columns carry `pad`
/// (all zero = the same function as the 32-wide model).
fn widen(m:&mut J,a:&mut BTreeMap<String,Array>,networks:usize,j:usize,width:usize,pad:f32) {
    let fields=m["vector_fields"].as_array().unwrap().clone();
    let offset:usize=fields[..j].iter().map(|f|f["projection_width"].as_u64().unwrap() as usize+usize::from(f["missing_indicator"]==true)).sum();
    let (old,d)=(fields[j]["projection_width"].as_u64().unwrap() as usize,fields[j]["dimension"].as_u64().unwrap() as usize);
    let values=|a:&BTreeMap<String,Array>,k:&str|match &a[k].data {ArrayData::F32(v)=>(a[k].shape.clone(),v.clone()),_=>unreachable!()};
    m["vector_fields"][j]["projection_width"]=json!(width);
    for net in 0..networks {
        let pre=if net==0 {String::new()} else {format!("net{net}.")};
        let (_,mut w)=values(a,&format!("{pre}vec{j}.weight"));w.extend((0..(width-old)*d).map(|k|pad*((k%7) as f32-3.)/7.));
        a.insert(format!("{pre}vec{j}.weight"),f(&[width,d],w));
        let (_,mut b)=values(a,&format!("{pre}vec{j}.bias"));b.extend(vec![pad;width-old]);
        a.insert(format!("{pre}vec{j}.bias"),f(&[width],b));
        let (shape,h)=values(a,&format!("{pre}hidden0.weight"));let cut=offset+old;
        let rows:Vec<f32>=h.chunks(shape[1]).flat_map(|r|r[..cut].iter().copied().chain(vec![pad;width-old]).chain(r[cut..].iter().copied()).collect::<Vec<_>>()).collect();
        a.insert(format!("{pre}hidden0.weight"),f(&[shape[0],shape[1]+width-old],rows));
    }
}

#[test]
fn wide_projection_0100_matches_zero_padded_32_uses_its_columns_and_refuses_bad_widths() {
    let d=40;
    let rs=VectorRecords{header:vec!["query".into(),"document".into()],rows:vec![
        vec![json!((0..d).map(|k|k as f64/10.-1.).collect::<Vec<_>>()),json!((0..d).map(|k|((k*7)%11) as f64/5.).collect::<Vec<_>>())],
        vec![J::Null,json!(vec![0.5;d])],vec![json!(vec![-0.25;d]),json!((0..d).map(|k|(k%3) as f64).collect::<Vec<_>>())]]};
    for indicator in [false,true] {
        let (m,a)=synthetic(d,true,2,indicator);
        let (mut zm,mut za)=(m.clone(),a.clone());widen(&mut zm,&mut za,2,0,d,0.);widen(&mut zm,&mut za,2,2,2*d+1,0.);
        let (mut um,mut ua)=(m.clone(),a.clone());widen(&mut um,&mut ua,2,0,d,0.25);widen(&mut um,&mut ua,2,2,2*d+1,0.25);
        for quant in [false,true] {
            for mode in [Mode::F32,Mode::Int8Unpacked,Mode::Int8Computed] {
                let run=|m:&J,a:&BTreeMap<String,Array>|Model::from_bytes(&binary(m,a,quant),mode).unwrap().try_logits(&rs,Threads::One).unwrap();
                let (base,zero,used)=(run(&m,&a),run(&zm,&za),run(&um,&ua));
                assert!(base.iter().zip(&zero).all(|(x,y)|(x-y).abs()<=1e-5*(1.+x.abs())),"{indicator} {quant} {mode:?}: {base:?} {zero:?}");
                assert!(used.iter().all(|v|v.is_finite()));assert_ne!(base,used);
                let model=Model::from_bytes(&binary(&um,&ua,quant),mode).unwrap();assert_eq!(used,model.try_logits(&rs,Threads::All).unwrap());
            }
        }
        let json=Model::from_bytes(&serde_json::to_vec(&json_doc(&um,&ua)).unwrap(),Mode::F32).unwrap();
        assert_eq!(json.try_logits(&rs,Threads::One).unwrap(),Model::from_bytes(&binary(&um,&ua,false),Mode::F32).unwrap().try_logits(&rs,Threads::One).unwrap());
    }
    // W must be 32, or 32 < W <= min(D, 4096); arrays and first layer must follow the manifest width.
    let (m,a)=synthetic(32,false,1,true);
    for width in [0usize,31] {let mut m=m.clone();m["vector_fields"][0]["projection_width"]=json!(width);refused(&m,&a);}
    let (mut wm,mut wa)=(m.clone(),a.clone());widen(&mut wm,&mut wa,1,0,33,0.25);refused(&wm,&wa); // W=33 > D=32
    let (m,a)=synthetic(48,false,1,true);
    let (mut wm,mut wa)=(m.clone(),a.clone());widen(&mut wm,&mut wa,1,0,40,0.25);Model::from_bytes(&binary(&wm,&wa,true),Mode::Int8Computed).unwrap();
    let mut bad=wm.clone();bad["vector_fields"][0]["projection_width"]=json!(32);refused(&bad,&wa); // arrays wider than declared
    let mut bad=m.clone();bad["vector_fields"][0]["projection_width"]=json!(40);refused(&bad,&a); // declared wider than arrays
    let (mut wm,mut wa)=(m.clone(),a.clone());widen(&mut wm,&mut wa,1,0,49,0.25);refused(&wm,&wa); // W=49 > D=48
}

/// Tool 0.10.0 projection_width 0: no projection arrays, the standardised vector itself enters the first layer. It
/// answers as the same model with a stored D x D identity projection (zero bias), in every mode and container.
#[test]
fn no_projection_0100_matches_an_identity_projection_and_refuses_stored_arrays() {
    let d=40;
    let rs=VectorRecords{header:vec!["query".into(),"document".into()],rows:vec![
        vec![json!((0..d).map(|k|k as f64/10.-1.).collect::<Vec<_>>()),json!((0..d).map(|k|((k*7)%11) as f64/5.).collect::<Vec<_>>())],
        vec![J::Null,json!(vec![0.5;d])],vec![json!(vec![-0.25;d]),json!((0..d).map(|k|(k%3) as f64).collect::<Vec<_>>())]]};
    for indicator in [false,true] {
        let (m,a)=synthetic(d,true,2,indicator);
        // query (D 40) and the pair (D 81) without a projection; document keeps its 32-wide one
        let (mut zm,mut za)=(m.clone(),a.clone());
        let fields=m["vector_fields"].as_array().unwrap().clone();
        let dims:Vec<usize>=fields.iter().map(|f|f["dimension"].as_u64().unwrap() as usize).collect();
        let inputs:Vec<usize>=dims.iter().enumerate().map(|(j,&dj)|if j==1 {32} else {dj}).collect();
        let width0:usize=inputs.iter().map(|w|w+usize::from(indicator)).sum();
        for j in [0,2] {zm["vector_fields"][j]["projection_width"]=json!(0);}
        let mut im=zm.clone();
        for j in [0,2] {im["vector_fields"][j]["projection_width"]=json!(dims[j]);}
        let mut ia=za.clone();
        for net in 0..2 {
            let pre=if net==0 {String::new()} else {format!("net{net}.")};
            for j in [0,2] {
                za.remove(&format!("{pre}vec{j}.weight"));za.remove(&format!("{pre}vec{j}.bias"));
                let dj=dims[j];
                ia.insert(format!("{pre}vec{j}.weight"),f(&[dj,dj],(0..dj*dj).map(|k|if k/dj==k%dj {1.} else {0.}).collect()));
                ia.insert(format!("{pre}vec{j}.bias"),f(&[dj],vec![0.;dj]));
            }
            let h=f(&[2,width0],(0..2*width0).map(|k|((k*13)%17) as f32/(17.*8.)-0.05+net as f32/64.).collect());
            za.insert(format!("{pre}hidden0.weight"),h.clone());ia.insert(format!("{pre}hidden0.weight"),h);
        }
        for quant in [false,true] {
            for mode in [Mode::F32,Mode::Int8Unpacked,Mode::Int8Computed] {
                let zero=Model::from_bytes(&binary(&zm,&za,quant),mode).unwrap();
                let z=zero.try_logits(&rs,Threads::One).unwrap();
                assert!(z.iter().all(|v|v.is_finite()));
                assert_eq!(z,zero.try_logits(&rs,Threads::All).unwrap());
                if mode!=Mode::Int8Computed {      // int8-computed quantises the identity's input; width 0 has no such step
                    let id=Model::from_bytes(&binary(&im,&ia,quant),mode).unwrap().try_logits(&rs,Threads::One).unwrap();
                    assert!(z.iter().zip(&id).all(|(x,y)|(x-y).abs()<=1e-4*(1.+y.abs())),"{indicator} {quant} {mode:?}: {z:?} {id:?}");
                }
            }
        }
        let json=Model::from_bytes(&serde_json::to_vec(&json_doc(&zm,&za)).unwrap(),Mode::F32).unwrap();
        assert_eq!(json.try_logits(&rs,Threads::One).unwrap(),Model::from_bytes(&binary(&zm,&za,false),Mode::F32).unwrap().try_logits(&rs,Threads::One).unwrap());
        // width 0 with its arrays stored, or a first layer that does not take D + flag, is refused
        let mut bad=za.clone();bad.insert("vec0.weight".into(),f(&[d,d],vec![0.;d*d]));bad.insert("vec0.bias".into(),f(&[d],vec![0.;d]));refused(&zm,&bad);
        let mut bad=za.clone();bad.insert("net1.vec2.bias".into(),f(&[2*d+1],vec![0.;2*d+1]));refused(&zm,&bad);
        let mut bad=zm.clone();bad["vector_fields"][1]["projection_width"]=json!(0);refused(&bad,&za);   // document's arrays remain
    }
}

#[test]
fn encoder_descriptor_0_11_12_keys_load_answer_alike_and_bad_values_refuse() {
    // Tool 0.11.12 (tfp/text_embed.py): a hosted-text field's encoder adds pooling, max_tokens and reduce. The 6-key
    // form and the 3-key form both load and answer exactly as the same file without descriptors; bad values refuse.
    let (m,a)=synthetic(2,true,2,true);
    let rs=rows();
    let plain=Model::from_bytes(&binary(&m,&a,false),Mode::F32).unwrap().try_logits(&rs,Threads::One).unwrap();
    let full=json!({"name":"Qwen/Qwen3-Embedding-4B","revision":"5cf2132a","instruction":"Represent this q or d.",
                    "pooling":"last_token","max_tokens":2048,"reduce":"mrl"});
    for encoder in [
        full.clone(),
        json!({"name":"Qwen/Qwen3-Embedding-4B","revision":"5cf2132a","instruction":"x"}),
        json!({"name":"19th-Gen/tiny","pooling":"cls","max_tokens":512,"reduce":"none"}),
        json!({"name":"19th-Gen/tiny","pooling":"cls_mean","max_tokens":512,"reduce":"none"}),
    ] {
        let mut m=m.clone();m["vector_fields"][0]["encoder"]=encoder.clone();m["vector_fields"][1]["encoder"]=encoder;
        for bytes in [serde_json::to_vec(&json_doc(&m,&a)).unwrap(),binary(&m,&a,false)] {
            assert_eq!(Model::from_bytes(&bytes,Mode::F32).unwrap().try_logits(&rs,Threads::One).unwrap(),plain);
        }
    }
    for (key,value) in [("pooling",json!("max")),("pooling",json!(1)),("reduce",json!("umap")),("max_tokens",json!(0)),
                        ("max_tokens",json!(512.5)),("max_tokens",json!(2048.0)),("max_tokens",json!("512")),
                        ("max_tokens",json!(-1)),("max_tokens",json!(1048577)),("max_tokens",json!(true)),("dim",json!(256))] {
        let mut m=m.clone();let mut e=full.clone();e[key]=value;m["vector_fields"][0]["encoder"]=e;refused(&m,&a);
    }
    // a pair's sources must carry equal descriptors: differing max_tokens refuses
    let mut m=m.clone();let mut e=full.clone();m["vector_fields"][0]["encoder"]=full;e["max_tokens"]=json!(512);
    m["vector_fields"][1]["encoder"]=e;refused(&m,&a);
}

#[test]
fn hosted_text_field_refuses_text_without_its_vectors() {
    // Tool 0.11.12 (hosted-text refusal rule): a hosted-text field (`<col>__emb`, six-key encoder) missing on a row
    // that sends the raw text `<col>` refuses the request with TEXT_VECTOR_MISSING (predict.py's words); a row with
    // neither reads it as missing; a row with its vector answers unchanged; customer vectors keep absent = missing.
    use tfp_rt::prep::Records;
    use tfp_rt::text::Value;
    let full=json!({"name":"Qwen/Qwen3-Embedding-4B","revision":"5cf2132a","instruction":"Represent this desc.",
                    "pooling":"last_token","max_tokens":2048,"reduce":"mrl"});
    let msg="TEXT_VECTOR_MISSING: This model reads desc through its text vectors (desc__emb, 2 numbers). Send the text \
             through the hosted prediction API, or get the vectors from the encode endpoint and pass them as desc__emb.";
    let (mut m,a)=synthetic(2,false,2,true);m["vector_fields"][0]["name"]=json!("desc__emb");
    let rec=|header:&[&str],rows:Vec<Vec<J>>| VectorRecords{header:header.iter().map(|s|s.to_string()).collect(),rows};
    let mut hosted=m.clone();hosted["vector_fields"][0]["encoder"]=full.clone();
    let model=Model::from_bytes(&binary(&hosted,&a,false),Mode::F32).unwrap();
    assert_eq!(model.prep.vector_fields()[0].hosted_text.as_deref(),Some("desc"));
    for (header,rows) in [(vec!["desc"],vec![vec![json!("red shoes")]]),                                     // column left out
                          (vec!["desc","desc__emb"],vec![vec![json!("blue"),json!([1,2])],vec![json!("red")]]),   // cell absent
                          (vec!["desc__emb","desc"],vec![vec![J::Null],vec![json!([1,2]),json!("blue")],vec![J::Null,json!(" tan ")]]),
                          (vec!["desc","desc__emb"],vec![vec![json!("red"),J::Null]]),
                          (vec!["desc","desc__emb"],vec![vec![json!("red"),json!("")]]),
                          (vec!["desc","desc__emb"],vec![vec![json!(7),J::Null]])] {
        for threads in [Threads::One,Threads::All] {
            assert_eq!(model.try_logits(&rec(&header,rows.clone()),threads).unwrap_err().0,msg,"{header:?} {rows:?}");
        }
    }
    // CSV-style scalar rows: a row without its vector cell
    let csv=Records{header:vec!["desc".into(),"desc__emb".into()],rows:vec![vec![Value::Str("red".into())]]};
    assert_eq!(model.try_logits(&csv,Threads::One).unwrap_err().0,msg);
    // a blank " " vector is malformed, not missing: its own refusal
    let e=model.try_logits(&rec(&["desc","desc__emb"],vec![vec![json!("red"),json!(" ")]]),Threads::One).unwrap_err().0;
    assert!(e.contains("VECTOR_ENCODING"),"{e}");
    // a row with neither reads the field as missing; a row with its vector answers unchanged
    let nulls=model.try_logits(&rec(&["desc__emb"],vec![vec![J::Null]]),Threads::One).unwrap();
    for rs in [rec(&[],vec![vec![]]),rec(&["desc"],vec![vec![J::Null]]),rec(&["desc"],vec![vec![json!("  \u{1f} ")]]),
               rec(&["desc","desc__emb"],vec![vec![json!(""),json!("")]])] {
        assert_eq!(model.try_logits(&rs,Threads::One).unwrap(),nulls);
    }
    let one=model.try_logits(&rec(&["desc__emb"],vec![vec![json!([1,2])]]),Threads::One).unwrap();
    assert_eq!(model.try_logits(&rec(&["desc","desc__emb"],vec![vec![json!("red"),json!([1,2])]]),Threads::One).unwrap(),one);
    assert_ne!(one,nulls);
    // customer vectors (no encoder, the three-key form, or a partial descriptor) read absent as missing; a six-key
    // field not named `<col>__emb` is not a hosted-text field
    for (enc,name) in [(None,"desc__emb"),(Some(json!({"name":"e","revision":"1","instruction":"x"})),"desc__emb"),
                       (Some(json!({"name":"e","max_tokens":512})),"desc__emb"),(Some(full),"desc")] {
        let mut m=m.clone();m["vector_fields"][0]["name"]=json!(name);
        if let Some(e)=enc {m["vector_fields"][0]["encoder"]=e;}
        let model=Model::from_bytes(&binary(&m,&a,false),Mode::F32).unwrap();
        assert!(model.prep.vector_fields()[0].hosted_text.is_none());
        if name=="desc" {continue;}
        let nulls=model.try_logits(&rec(&[name],vec![vec![J::Null]]),Threads::One).unwrap();
        assert_eq!(model.try_logits(&rec(&["desc"],vec![vec![json!("red")]]),Threads::One).unwrap(),nulls);
    }
}

#[test]
fn shared_stem_vector_ensemble_matches_duplicated_across_modes() {
    let (d, p, h) = (4usize, 32usize, 4usize);
    let w0 = 1 + p + 1;
    let mut dup_a: BTreeMap<String, Array> = BTreeMap::new();
    let mut ss_a: BTreeMap<String, Array> = BTreeMap::new();
    for a in [&mut dup_a, &mut ss_a] {
        a.insert("knots".into(), Array { shape: vec![1, 2], data: ArrayData::F32(vec![-1.0, 1.0]) });
        a.insert("counts".into(), Array { shape: vec![1], data: ArrayData::I32(vec![2]) });
        a.insert("vec0.mu".into(), Array { shape: vec![d], data: ArrayData::F32(vec![0.0; d]) });
        a.insert("vec0.sd".into(), Array { shape: vec![d], data: ArrayData::F32(vec![1.0; d]) });
    }
    let vw: Vec<f32> = (0..p * d).map(|i| ((i as f32 * 0.43).sin()) * 0.3).collect();
    let vb: Vec<f32> = (0..p).map(|i| ((i as f32 * 0.17).cos()) * 0.03).collect();
    let h0w: Vec<f32> = (0..h * w0).map(|i| ((i as f32 * 0.31).cos()) * 0.4).collect();
    let h0b = vec![0.05f32, -0.05, 0.02, 0.04];
    let scales = [vec![1.0f32, 0.8, 1.2, 0.9], vec![0.7f32, 1.3, 0.85, 1.1]];
    for ni in 0..2usize {
        let pref = if ni == 0 { String::new() } else { format!("net{ni}.") };
        dup_a.insert(format!("{pref}spline"), Array { shape: vec![1, 2, 1], data: ArrayData::F32(vec![-0.3, 0.4]) });
        dup_a.insert(format!("{pref}vec0.weight"), Array { shape: vec![p, d], data: ArrayData::F32(vw.clone()) });
        dup_a.insert(format!("{pref}vec0.bias"), Array { shape: vec![p], data: ArrayData::F32(vb.clone()) });
        dup_a.insert(format!("{pref}hidden0.weight"), Array { shape: vec![h, w0], data: ArrayData::F32(h0w.clone()) });
        dup_a.insert(format!("{pref}hidden0.bias"), Array { shape: vec![h], data: ArrayData::F32(h0b.clone()) });
        if ni == 0 {
            ss_a.insert("spline".into(), Array { shape: vec![1, 2, 1], data: ArrayData::F32(vec![-0.3, 0.4]) });
            ss_a.insert("vec0.weight".into(), Array { shape: vec![p, d], data: ArrayData::F32(vw.clone()) });
            ss_a.insert("vec0.bias".into(), Array { shape: vec![p], data: ArrayData::F32(vb.clone()) });
            ss_a.insert("hidden0.weight".into(), Array { shape: vec![h, w0], data: ArrayData::F32(h0w.clone()) });
            ss_a.insert("hidden0.bias".into(), Array { shape: vec![h], data: ArrayData::F32(h0b.clone()) });
        }
        ss_a.insert(format!("{pref}stem_scale"), Array { shape: vec![h], data: ArrayData::F32(scales[ni].clone()) });
        let mut h1_ss = vec![0.0f32; h * h];
        let mut h1_dup = vec![0.0f32; h * h];
        for r in 0..h {
            for c in 0..h {
                let w = ((ni * 19 + r * 7 + c * 3) as f32 * 0.29).sin() * 0.5;
                h1_ss[r * h + c] = w;
                h1_dup[r * h + c] = w * scales[ni][c];
            }
        }
        let h1b = vec![0.02 * (ni as f32 + 1.0); h];
        ss_a.insert(format!("{pref}hidden1.weight"), Array { shape: vec![h, h], data: ArrayData::F32(h1_ss) });
        dup_a.insert(format!("{pref}hidden1.weight"), Array { shape: vec![h, h], data: ArrayData::F32(h1_dup) });
        ss_a.insert(format!("{pref}hidden1.bias"), Array { shape: vec![h], data: ArrayData::F32(h1b.clone()) });
        dup_a.insert(format!("{pref}hidden1.bias"), Array { shape: vec![h], data: ArrayData::F32(h1b) });
        let hw: Vec<f32> = (0..2 * h).map(|i| ((ni * 13 + i) as f32 * 0.53).cos() * 0.4).collect();
        let hb = vec![-0.03 * ni as f32, 0.06];
        for a in [&mut dup_a, &mut ss_a] {
            a.insert(format!("{pref}head.weight"), Array { shape: vec![2, h], data: ArrayData::F32(hw.clone()) });
            a.insert(format!("{pref}head.bias"), Array { shape: vec![2], data: ArrayData::F32(hb.clone()) });
        }
    }
    let dup_m = json!({
        "format": "tfp-model-v5", "task": "binary", "classes": ["0", "1"],
        "target_transform": "none", "point": "mean", "quantiles_trained": false,
        "columns": [{"name": "x", "kind": "numeric"}],
        "impute": {"numeric": [0], "median": [0.0], "indicators": []},
        "vector_fields": [{"name": "emb", "kind": "vector", "dimension": d, "array_prefix": "vec0",
                           "spec": "tfp-vec-v1", "projection_width": p, "missing_indicator": true}],
        "feature_layout": {"width": 1},
        "student": {"n_classes": 2, "depth": 2, "continuous": [0], "coded": [], "target_mean": 0.0, "target_scale": 1.0,
                    "q9_levels": [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]},
        "networks": {"count": 2, "nets": [{"layers": ["dense","dense"], "pbld": false}, {"layers": ["dense","dense"], "pbld": false}]}
    });
    let mut ss_m = dup_m.clone();
    ss_m["networks"]["shared_stem"] = json!(true);
    let rs = VectorRecords {
        header: vec!["x".into(), "emb".into()],
        rows: vec![
            vec![json!(0.5), json!([0.4, -0.7, 0.9, 0.2])],
            vec![json!(-0.2), J::Null],
            vec![json!(0.9), json!([-0.3, 0.5, -0.2, 0.8])],
        ],
    };
    for (mode, quant) in [(Mode::F32, false), (Mode::Int8Resident, true), (Mode::Int8Computed, true)] {
        let m_dup = Model::from_bytes(&binary(&dup_m, &dup_a, quant), mode).unwrap();
        let m_ss = Model::from_bytes(&binary(&ss_m, &ss_a, quant), mode).unwrap();
        assert_eq!(m_ss.networks(), 2);
        assert!(m_ss.weight_bytes() < m_dup.weight_bytes());
        let l_dup = m_dup.try_logits(&rs, Threads::One).unwrap();
        let l_ss = m_ss.try_logits(&rs, Threads::One).unwrap();
        // When `stem_scale != 1` is absorbed into `h1_dup`, int8 row-quantization grids differ slightly (~1e-5).
        let tol = if quant { 5e-3 } else { 1e-6 };
        for (a, b) in l_dup.iter().zip(&l_ss) {
            assert!((a - b).abs() < tol, "{mode:?} (scaled): dup={a} vs ss={b}");
        }
    }
    // Without stem_scale (unscaled): shared_stem matches duplicated-stem to < 1e-6 in EVERY mode (including Int8Resident & Int8Computed)!
    let mut ss_unscaled = ss_a.clone();
    ss_unscaled.remove("stem_scale");
    ss_unscaled.remove("net1.stem_scale");
    let mut dup_unscaled = dup_a.clone();
    dup_unscaled.insert("hidden1.weight".into(), ss_a["hidden1.weight"].clone());
    dup_unscaled.insert("net1.hidden1.weight".into(), ss_a["net1.hidden1.weight"].clone());
    for (mode, quant) in [(Mode::F32, false), (Mode::Int8Resident, true), (Mode::Int8Computed, true)] {
        let m_dup = Model::from_bytes(&binary(&dup_m, &dup_unscaled, quant), mode).unwrap();
        let m_ss = Model::from_bytes(&binary(&ss_m, &ss_unscaled, quant), mode).unwrap();
        let l_dup = m_dup.try_logits(&rs, Threads::One).unwrap();
        let l_ss = m_ss.try_logits(&rs, Threads::One).unwrap();
        for (a, b) in l_dup.iter().zip(&l_ss) {
            assert!((a - b).abs() < 1e-6, "{mode:?} (unscaled): dup={a} vs ss={b}");
        }
    }
}
