//! Tool 0.7.0 embedding-column transport checks (JSON rows, column packets, forks, limits); generated parameters only.
#[path = "support/tfpb_synthetic.rs"] mod synthetic;
use serde_json::{json, Value as J};
use sha2::{Digest,Sha256};
use std::collections::BTreeMap;
use tfp_rt::format::{Array,ArrayData};
use tfp_sdk::Session;
fn f(shape:&[usize],data:Vec<f32>)->Array { Array{shape:shape.to_vec(),data:ArrayData::F32(data)} }
fn i(shape:&[usize],data:Vec<i32>)->Array { Array{shape:shape.to_vec(),data:ArrayData::I32(data)} }
fn model(d:usize)->(J,BTreeMap<String,Array>) {model_named(d,"query",json!({}))}
/// The one-field model with the field named `name` and `extra` merged into its vector_fields entry (SDK 0.13.1 tests).
fn model_named(d:usize,name:&str,extra:J)->(J,BTreeMap<String,Array>) {
 let mut field=json!({"name":name,"kind":"vector","dimension":d,"array_prefix":"vec0","spec":"tfp-vec-v1","projection_width":32,"missing_indicator":true});
 for (k,v) in extra.as_object().unwrap() {field[k]=v.clone();}
 let m=json!({"format":"tfp-model-v4","task":"binary","classes":["no","yes"],"columns":[],"feature_layout":{"width":0},"networks":{"count":2},"vector_fields":[field],
 "impute":{"numeric":[],"median":[],"indicators":[]},"student":{"depth":1,"continuous":[],"coded":[],"n_classes":2,"target_mean":0,"target_scale":1,"q9_levels":[0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]},
 "serving":{"schema":"tfp-serving/3","runtime_api":"tfp-runtime-0.8","task":"binary","output_kind":"class_label","input_columns":[name],
 "classes":[{"index":0,"canonical":"no","label":{"type":"string","value":"no"}},{"index":1,"canonical":"yes","label":{"type":"string","value":"yes"}}],
 "preprocessing":{"schema":"tfp-preprocess/1","extra_columns":"ignore","columns":[{"name":name,"accepted_types":["array","string"],"absent":"error","null":"as_missing","invalid":"error","vector_spec":"tfp-vec-v1"}]}}});
 let mut a=BTreeMap::new();a.insert("knots".into(),f(&[0,2],vec![]));a.insert("counts".into(),i(&[0],vec![]));a.insert("vec0.mu".into(),f(&[d],vec![0.;d]));a.insert("vec0.sd".into(),f(&[d],vec![1.;d]));
 for pre in ["","net1."] {
  a.insert(format!("{pre}spline"),f(&[0,2,1],vec![]));a.insert(format!("{pre}vec0.weight"),f(&[32,d],vec![1.0/d as f32;32*d]));a.insert(format!("{pre}vec0.bias"),f(&[32],vec![0.01;32]));
  a.insert(format!("{pre}hidden0.weight"),f(&[2,33],vec![0.01;66]));a.insert(format!("{pre}hidden0.bias"),f(&[2],vec![0.1,-0.2]));a.insert(format!("{pre}head.weight"),f(&[2,2],vec![0.25,-0.125,-0.25,0.125]));a.insert(format!("{pre}head.bias"),f(&[2],vec![0.1,-0.1]));
 }
 (m,a)
}
fn load(d:usize,quant:bool)->Session {let (m,a)=model(d);load_model(m,a,quant,"tfp-runtime-0.8")}
fn load_model(m:J,a:BTreeMap<String,Array>,quant:bool,api:&str)->Session {let bytes=synthetic::binary(&m,&a,quant);let receipt=serde_json::to_vec(&json!({"format":"tfp-bundle-v1","runtime_api":api,"model":{"format":"tfpb-v1","bytes":bytes.len(),"sha256":format!("{:x}",Sha256::digest(&bytes))}})).unwrap();Session::load(&bytes,&receipt).unwrap()}
fn columns(values:J,present:Option<Vec<u8>>)->Vec<u8> {
 let data=serde_json::to_vec(&values).unwrap();let mut blob=data.clone();let mut d=json!({"name":"query","kind":"json","data":[0,data.len()]});
 if let Some(p)=present {d["present"]=json!([blob.len(),p.len()]);blob.extend(p);}
 let h=serde_json::to_vec(&json!({"rows":values.as_array().unwrap().len(),"columns":[d]})).unwrap();let mut out=b"TPC1".to_vec();out.extend((h.len() as u32).to_le_bytes());out.extend(h);out.extend(blob);out
}
#[test] fn arrays_strings_null_columns_and_forks_match() {
 for quant in [false,true] {let mut s=load(2,quant);let row=br#"[{"query":[1,2]},{"query":"[1,2]"},{"query":null},{"query":""}]"#;
 let expected=s.predict_json(row,None).unwrap();let col=columns(json!([[1,2],"[1,2]",null,""]),None);assert_eq!(s.predict_columns(&col,None).unwrap(),expected);assert_eq!(s.fork().predict_json(row,None).unwrap(),expected);
 assert_eq!(s.info()["columns"],json!(["query"]));assert_eq!(s.info()["vector_fields"][0]["dimension"],2);
 // Request text is never read for a model with raw vector inputs (tfp_predict_request: not handled).
 assert_eq!(s.info()["request_versions"],json!([]));assert!(s.predict_request(br#"{"records":[{"query":null}]}"#,None,0,None).unwrap().is_none());
 }
}
#[test] fn invalid_arrays_and_recovery_refuse() {
 let mut s=load(2,true);for row in [br#"[{"query":[true,2]}]"#.as_slice(),br#"[{"query":["1",2]}]"#,br#"[{"query":[1]}]"#,br#"[{"query":null,"other":[1,2]}]"#] {assert!(s.predict_json(row,None).is_err());}
 assert!(s.predict_columns(&columns(json!([[1,true]]),None),None).is_err());assert!(s.predict_json(br#"[{"query":null}]"#,None).is_ok());
}
/// The answer's predictions and diagnostics.
fn parts(out:&[u8])->(J,J) {let v:J=serde_json::from_slice(out).unwrap();(v["predictions"].clone(),v["diagnostics"].clone())}
/// A TPC1 packet of JSON-kind columns, each optionally with a presence mask.
fn packet(cols:&[(&str,J,Option<Vec<u8>>)])->Vec<u8> {
 let mut blob=Vec::new();let mut desc=Vec::new();let mut rows=0;
 for (name,values,present) in cols {rows=values.as_array().unwrap().len();let data=serde_json::to_vec(values).unwrap();let mut d=json!({"name":name,"kind":"json","data":[blob.len(),data.len()]});blob.extend(data);
  if let Some(p)=present {d["present"]=json!([blob.len(),p.len()]);blob.extend(p);} desc.push(d);}
 let h=serde_json::to_vec(&json!({"rows":rows,"columns":desc})).unwrap();let mut out=b"TPC1".to_vec();out.extend((h.len() as u32).to_le_bytes());out.extend(h);out.extend(blob);out
}
/// SDK 0.13.1 (tool 0.11.12, tool commit 54a6a168): an embedding cell left out of a row, or a column left out of the
/// request, reads as a missing vector: the same answers as explicit nulls, in JSON rows, column packets, forks, under the
/// serving contract and in a legacy file. 0.8.0-0.13.0 refused it ("absent required raw vector cell").
#[test] fn absent_vectors_read_as_null() {
 let (m,a)=model(2);let mut legacy=m.clone();legacy.as_object_mut().unwrap().remove("serving");
 for (quant,mut s) in [(true,load(2,true)),(false,load(2,false)),(true,load_model(legacy,a,true,"tfp-runtime-0.4"))] {
  let (nulls,_)=parts(&s.predict_json(br#"[{"query":[1,2]},{"query":null},{"query":null}]"#,None).unwrap());
  for rows in [br#"[{"query":[1,2]},{},{"other":1}]"#.as_slice(),br#"[{"query":[1,2]},{"query":null},{}]"#] {
   let (got,d)=parts(&s.predict_json(rows,None).unwrap());assert_eq!(got,nulls,"quant {quant}");assert_eq!(d["absent_columns"],json!(["query"]));
   assert!(d.get("notes").is_none());assert_eq!(parts(&s.fork().predict_json(rows,None).unwrap()).0,nulls);
  }
  let (one,_)=parts(&s.predict_json(br#"[{"query":null}]"#,None).unwrap());
  for rows in [br#"[{}]"#.as_slice(),br#"[{"other":1}]"#] {assert_eq!(parts(&s.predict_json(rows,None).unwrap()).0,one);}
  let masked=columns(json!([[1,2],[1,2],null]),Some(vec![1,0,0]));assert_eq!(parts(&s.predict_columns(&masked,None).unwrap()).0,nulls);
  let without=packet(&[("other",json!([1]),None)]);let (got,d)=parts(&s.predict_columns(&without,None).unwrap());assert_eq!(got,one);assert_eq!(d["absent_columns"],json!(["query"]));
  assert!(s.predict_arrays(&without,None).is_ok());
  // a malformed cell beside an absent one still refuses the whole request
  assert!(s.predict_json(br#"[{},{"query":[true,2]}]"#,None).is_err());
 }
}
/// A field built from split columns: sent as those columns with no cell of its own is refused (the tool assembles
/// them; this SDK reads only the field's own cell, so the missing flag would silently drop the vector sent); fewer
/// than all of them is a missing vector.
#[test] fn split_columns_without_the_field_refuse() {
 let (m,a)=model_named(2,"q",json!({"columns":["q0","q1"]}));let mut s=load_model(m,a,false,"tfp-runtime-0.8");
 let (one,_)=parts(&s.predict_json(br#"[{"q":null}]"#,None).unwrap());
 let e=s.predict_json(br#"[{"q0":1.5,"q1":-2}]"#,None).unwrap_err();assert!(e.0.contains("split columns"),"{}",e.0);
 let e=s.predict_columns(&packet(&[("q0",json!([1.5]),None),("q1",json!([-2]),None)]),None).unwrap_err();assert!(e.0.contains("split columns"),"{}",e.0);
 assert_eq!(parts(&s.predict_json(br#"[{"q0":1.5}]"#,None).unwrap()).0,one);
 assert!(s.predict_json(br#"[{"q":[1.5,-2],"q0":1.5,"q1":-2}]"#,None).is_ok());
}
/// Tool 0.11.12 / SDK 0.13.1 (hosted-text refusal rule): a hosted-text field `<col>__emb` (its encoder carries the
/// six-key descriptor) missing on a row whose raw text `<col>` holds a value refuses the whole request with
/// TEXT_VECTOR_MISSING in the tool's words (predict.py vector_field.text_vector_message); a row with neither reads the
/// field as missing; a row with its vector answers as before; customer vectors (no encoder, or the three-key form) keep
/// absent = missing. JSON rows, column packets and forks.
#[test] fn hosted_text_refuses_text_without_vectors() {
 let full=json!({"name":"Qwen/Qwen3-Embedding-4B","revision":"5cf2132a","instruction":"Represent this desc.","pooling":"last_token","max_tokens":2048,"reduce":"mrl"});
 let msg="TEXT_VECTOR_MISSING: This model reads desc through its text vectors (desc__emb, 2 numbers). Send the text through the hosted prediction API, or get the vectors from the encode endpoint and pass them as desc__emb.";
 let (m,a)=model_named(2,"desc__emb",json!({"encoder":full}));
 for quant in [true,false] {
  let mut s=load_model(m.clone(),a.clone(),quant,"tfp-runtime-0.8");
  // refused: the column left out, a row without the cell, null, "", a number as the text; whichever row carries it
  for rows in [br#"[{"desc":"red shoes"}]"#.as_slice(),br#"[{"desc":"blue","desc__emb":[1,2]},{"desc":"red"}]"#,
               br#"[{"desc":"red","desc__emb":null}]"#,br#"[{"desc":"red","desc__emb":""}]"#,br#"[{"desc":7,"desc__emb":null}]"#,
               br#"[{"desc__emb":null},{"desc":" tan "}]"#] {
   assert_eq!(s.predict_json(rows,None).unwrap_err().0,msg,"{}",String::from_utf8_lossy(rows));
   assert_eq!(s.fork().predict_json(rows,None).unwrap_err().0,msg);
  }
  for p in [packet(&[("desc",json!(["red"]),None)]),
            packet(&[("desc",json!(["blue","red"]),None),("desc__emb",json!([[1,2],null]),Some(vec![1,0]))]),
            packet(&[("desc",json!(["blue","red"]),None),("desc__emb",json!([[1,2],null]),None)]),
            packet(&[("desc",json!(["red"]),None),("desc__emb",json!([""]),None)])] {
   assert_eq!(s.predict_columns(&p,None).unwrap_err().0,msg);
  }
  // a blank " " vector is malformed, not missing: its own refusal
  let e=s.predict_json(br#"[{"desc":"red","desc__emb":" "}]"#,None).unwrap_err().0;assert!(e.contains("VECTOR_ENCODING"),"{e}");
  // answered: a row with neither (text absent, null, blank after str.strip) reads the field as missing
  let (nulls,_)=parts(&s.predict_json(br#"[{"desc__emb":null}]"#,None).unwrap());
  for rows in [br#"[{}]"#.as_slice(),br#"[{"desc":null}]"#,br#"[{"desc":"  \u001f "}]"#,br#"[{"desc":"","desc__emb":""}]"#] {
   assert_eq!(parts(&s.predict_json(rows,None).unwrap()).0,nulls,"{}",String::from_utf8_lossy(rows));
  }
  assert_eq!(parts(&s.predict_columns(&packet(&[("desc",json!([null,"  "]),Some(vec![1,1]))]),None).unwrap()).0,json!([nulls[0],nulls[0]]));
  // answered unchanged: rows with their vectors, the text sent or not
  let (one,_)=parts(&s.predict_json(br#"[{"desc__emb":[1,2]}]"#,None).unwrap());
  assert_eq!(parts(&s.predict_json(br#"[{"desc":"red","desc__emb":[1,2]}]"#,None).unwrap()).0,one);
  assert_eq!(parts(&s.predict_columns(&packet(&[("desc",json!(["red"]),None),("desc__emb",json!([[1,2]]),None)]),None).unwrap()).0,one);
  assert_ne!(one,nulls);
 }
 // customer vectors: no encoder, or the three-key form, read absent as missing whatever the text
 for extra in [json!({}),json!({"encoder":{"name":"synthetic-encoder","revision":"1","instruction":"x"}}),
               json!({"encoder":{"name":"e","revision":"1","instruction":"x","pooling":"mean"}})] {
  let (m,a)=model_named(2,"desc__emb",extra);let mut s=load_model(m,a,true,"tfp-runtime-0.8");
  let (nulls,_)=parts(&s.predict_json(br#"[{"desc__emb":null}]"#,None).unwrap());
  assert_eq!(parts(&s.predict_json(br#"[{"desc":"red"}]"#,None).unwrap()).0,nulls);
  assert_eq!(parts(&s.predict_columns(&packet(&[("desc",json!(["red"]),None)]),None).unwrap()).0,nulls);
 }
 // a six-key field not named `<col>__emb` is not a hosted-text field
 let (m,a)=model_named(2,"desc",json!({"encoder":full}));let mut s=load_model(m,a,true,"tfp-runtime-0.8");
 assert!(s.predict_json(br#"[{"d":"red"}]"#,None).is_ok());
}
#[test] fn encoded_width_counts_against_public_cell_limit() {
 let mut s=load(4096,false);let rows=serde_json::to_vec(&vec![json!({"query":null});257]).unwrap();assert!(s.predict_json(&rows,None).unwrap_err().0.contains("limit"));let columns=columns(json!(vec![J::Null;257]),None);assert!(s.predict_columns(&columns,None).unwrap_err().0.contains("limit"));assert!(s.predict_json(&serde_json::to_vec(&vec![json!({"query":null});256]).unwrap(),None).is_ok());
}
