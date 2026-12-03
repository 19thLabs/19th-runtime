use serde_json::Value;
use tfp_embedded_kernels::{activate, dense};
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let j: Value = serde_json::from_slice(&std::fs::read(&args[1]).unwrap()).unwrap();
    let mut cases = 0;
    for c in j.as_array().unwrap() {
        let input: Vec<i16> = c["input"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as i16)
            .collect();
        let weight: Vec<i8> = c["weight"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as i8)
            .collect();
        let scale: Vec<i64> = c["rescale"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap())
            .collect();
        let expected: Vec<i32> = c["expected"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as i32)
            .collect();
        let columns = c["columns"].as_u64().unwrap() as usize;
        let mut out = vec![0; expected.len()];
        dense(&input, &weight, &scale, columns, &mut out).unwrap();
        assert_eq!(out, expected);
        if columns == 5 {
            let table: Vec<i64> = c["gelu"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_i64().unwrap())
                .collect();
            let mut h = vec![0; out.len()];
            activate(
                &out,
                &scale,
                table.as_slice().try_into().unwrap(),
                c["hmax"].as_i64().unwrap() as i16,
                &mut h,
            )
            .unwrap();
            let expected: Vec<i16> = c["activated"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_i64().unwrap() as i16)
                .collect();
            assert_eq!(h, expected);
        }
        cases += 1;
    }
    println!("{{\"passed\":true,\"exact_integer_layers\":{cases},\"scope\":\"no_std primitives; not complete model predictions\"}}");
}
