use serde_json::{json, Value as J};
use sha2::{Digest, Sha256};
use tfp_sdk::ffi::*;
fn fixture() -> Vec<u8> {
    let c: J = serde_json::from_str(include_str!(
        "../../../source/runtimes/quant/fixtures/mini.json"
    ))
    .unwrap();
    c["cases"][0]["int8_hex"]
        .as_str()
        .unwrap()
        .as_bytes()
        .chunks(2)
        .map(|s| u8::from_str_radix(std::str::from_utf8(s).unwrap(), 16).unwrap())
        .collect()
}
unsafe fn release(out: &mut Buffer) {
    tfp_buffer_free(std::mem::replace(
        out,
        Buffer {
            data: std::ptr::null_mut(),
            len: 0,
        },
    ));
}
#[test]
fn ffi_lifetime_nulls_errors_and_results() {
    unsafe {
        assert_eq!(tfp_abi_version(), 1);
        let b = fixture();
        let receipt=serde_json::to_vec(&json!({"format":"tfp-bundle-v1","runtime_api":"tfp-runtime-0.3","model":{"format":"tfpb-v1","bytes":b.len(),"sha256":format!("{:x}",Sha256::digest(&b))}})).unwrap();
        let mut handle = std::ptr::null_mut();
        let mut out = Buffer {
            data: std::ptr::null_mut(),
            len: 0,
        };
        assert_eq!(
            tfp_create(
                std::ptr::null(),
                2,
                receipt.as_ptr(),
                receipt.len(),
                &mut handle,
                &mut out
            ),
            1
        );
        assert!(handle.is_null());
        release(&mut out);
        assert_eq!(
            tfp_create(
                b.as_ptr(),
                b.len(),
                receipt.as_ptr(),
                receipt.len(),
                &mut handle,
                &mut out
            ),
            0
        );
        release(&mut out);
        for _ in 0..20 {
            assert_eq!(tfp_predict(handle, b"[{}]".as_ptr(), 4, 0, &mut out), 0);
            let result: J =
                serde_json::from_slice(std::slice::from_raw_parts(out.data, out.len)).unwrap();
            assert_eq!(result["predictions"].as_array().unwrap().len(), 1);
            release(&mut out);
        }
        assert_eq!(tfp_predict(handle, b"[]".as_ptr(), 2, 99, &mut out), 1);
        release(&mut out);
        assert_eq!(tfp_info(handle, &mut out), 0);
        release(&mut out);
        let mut child = std::ptr::null_mut();
        assert_eq!(tfp_fork(std::ptr::null(), &mut child, &mut out), 1);
        release(&mut out);
        assert_eq!(tfp_fork(handle, &mut child, &mut out), 0);
        release(&mut out);
        tfp_destroy(handle);
        assert_eq!(tfp_predict(child, b"[{}]".as_ptr(), 4, 0, &mut out), 0);
        release(&mut out);
        assert_eq!(
            tfp_predict_arrays(child, std::ptr::null(), 1, 0, &mut out),
            1
        );
        release(&mut out);
        let header = br#"{"rows":1,"columns":[]}"#;
        let mut packet = b"TPC1".to_vec();
        packet.extend((header.len() as u32).to_le_bytes());
        packet.extend(header);
        assert_eq!(
            tfp_predict_arrays(child, packet.as_ptr(), packet.len(), 0, &mut out),
            0
        );
        assert_eq!(std::slice::from_raw_parts(out.data, 4), b"TPA1");
        release(&mut out);
        assert_eq!(
            tfp_predict_arrays(child, packet.as_ptr(), packet.len(), 99, &mut out),
            1
        );
        release(&mut out);
        assert_eq!(
            tfp_predict_arrays(
                child,
                packet.as_ptr(),
                packet.len(),
                0,
                std::ptr::null_mut()
            ),
            1
        );
        tfp_destroy(child);
        tfp_destroy(std::ptr::null_mut());
        assert_eq!(
            tfp_predict(std::ptr::null_mut(), b"[]".as_ptr(), 2, 0, &mut out),
            1
        );
        release(&mut out);
    }
}

#[test]
fn tfp_open_standalone_matches_receipt_and_checks_crc_and_datetime_v1() {
    unsafe {
        let model_bytes = std::fs::read(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../conformance/tfp-serving-2/binary_datetime_event/model.tfpb"),
        )
        .unwrap();
        let receipt_bytes = std::fs::read(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../conformance/tfp-serving-2/binary_datetime_event/bundle.json"),
        )
        .unwrap();
        let mut open_handle = std::ptr::null_mut();
        let mut create_handle = std::ptr::null_mut();
        let mut out = Buffer {
            data: std::ptr::null_mut(),
            len: 0,
        };
        // Null/invalid arguments fail cleanly.
        assert_eq!(
            tfp_open(std::ptr::null(), 4, &mut open_handle, &mut out),
            1
        );
        assert!(open_handle.is_null());
        release(&mut out);
        // Corrupted data byte is refused via embedded CRC32.
        let mut corrupt = model_bytes.clone();
        let last = corrupt.len() - 1;
        corrupt[last] ^= 0x01;
        assert_eq!(
            tfp_open(corrupt.as_ptr(), corrupt.len(), &mut open_handle, &mut out),
            1
        );
        assert!(open_handle.is_null());
        release(&mut out);
        // Valid standalone .tfpb opens without a receipt and matches tfp_create bit-for-bit.
        assert_eq!(
            tfp_open(
                model_bytes.as_ptr(),
                model_bytes.len(),
                &mut open_handle,
                &mut out
            ),
            0
        );
        release(&mut out);
        assert_eq!(
            tfp_create(
                model_bytes.as_ptr(),
                model_bytes.len(),
                receipt_bytes.as_ptr(),
                receipt_bytes.len(),
                &mut create_handle,
                &mut out
            ),
            0
        );
        release(&mut out);
        let mut open_info = Buffer {
            data: std::ptr::null_mut(),
            len: 0,
        };
        let mut create_info = Buffer {
            data: std::ptr::null_mut(),
            len: 0,
        };
        assert_eq!(tfp_info(open_handle, &mut open_info), 0);
        assert_eq!(tfp_info(create_handle, &mut create_info), 0);
        assert_eq!(
            std::slice::from_raw_parts(open_info.data, open_info.len),
            std::slice::from_raw_parts(create_info.data, create_info.len)
        );
        release(&mut open_info);
        release(&mut create_info);
        // Includes both standard date (2024-01-15 -> true, ~0.619889) and tfp-datetime/1 edge date (0000-01-01 -> true, ~0.595278).
        let rows = br#"[{"plan":"basic","reading":0.5,"signup":"2024-01-15"},{"plan":"basic","reading":4,"signup":"0000-01-01"}]"#;
        let mut open_ans = Buffer {
            data: std::ptr::null_mut(),
            len: 0,
        };
        let mut create_ans = Buffer {
            data: std::ptr::null_mut(),
            len: 0,
        };
        assert_eq!(
            tfp_predict(open_handle, rows.as_ptr(), rows.len(), 0, &mut open_ans),
            0
        );
        assert_eq!(
            tfp_predict(create_handle, rows.as_ptr(), rows.len(), 0, &mut create_ans),
            0
        );
        let open_slice = std::slice::from_raw_parts(open_ans.data, open_ans.len);
        let create_slice = std::slice::from_raw_parts(create_ans.data, create_ans.len);
        assert_eq!(open_slice, create_slice);
        let parsed: J = serde_json::from_slice(open_slice).unwrap();
        assert_eq!(parsed["predictions"][0]["label"], json!(true));
        assert!(
            (parsed["predictions"][0]["event_probability"].as_f64().unwrap() - 0.619889).abs()
                < 1e-5
        );
        assert_eq!(parsed["predictions"][1]["label"], json!(true));
        assert!(
            (parsed["predictions"][1]["event_probability"].as_f64().unwrap() - 0.595278).abs()
                < 1e-5
        );
        release(&mut open_ans);
        release(&mut create_ans);
        tfp_destroy(open_handle);
        tfp_destroy(create_handle);
    }
}
