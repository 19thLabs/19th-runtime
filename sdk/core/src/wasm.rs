//! WASM adapter uses the same Rust Session, single-threaded. Target/device qualification is separate.
use crate::Session;
use tfp_rt::Point;
use wasm_bindgen::prelude::*;
#[wasm_bindgen]
pub struct BrowserModel {
    session: Session,
}
#[wasm_bindgen]
impl BrowserModel {
    #[wasm_bindgen(constructor)]
    pub fn new(bytes: &[u8], bundle: &[u8]) -> std::result::Result<BrowserModel, JsValue> {
        Ok(Self {
            session: Session::load(bytes, bundle).map_err(|e| JsValue::from_str(&e.to_string()))?,
        })
    }
    pub fn predict(&mut self, rows: &str, point: u32) -> std::result::Result<String, JsValue> {
        let p = match point {
            0 => None,
            1 => Some(Point::Mean),
            2 => Some(Point::Median),
            _ => return Err(JsValue::from_str("invalid point")),
        };
        let bytes = self
            .session
            .predict_json(rows.as_bytes(), p)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        String::from_utf8(bytes).map_err(|e| JsValue::from_str(&e.to_string()))
    }
    pub fn predict_columns(
        &mut self,
        rows: &[u8],
        point: u32,
    ) -> std::result::Result<String, JsValue> {
        let p = match point {
            0 => None,
            1 => Some(Point::Mean),
            2 => Some(Point::Median),
            _ => return Err(JsValue::from_str("invalid point")),
        };
        let bytes = self
            .session
            .predict_columns(rows, p)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        String::from_utf8(bytes).map_err(|e| JsValue::from_str(&e.to_string()))
    }
    pub fn info(&self) -> String {
        self.session.info().to_string()
    }
    pub fn predict_arrays(
        &mut self,
        rows: &[u8],
        point: u32,
    ) -> std::result::Result<Vec<u8>, JsValue> {
        let p = match point {
            0 => None,
            1 => Some(Point::Mean),
            2 => Some(Point::Median),
            _ => return Err(JsValue::from_str("invalid point")),
        };
        self.session
            .predict_arrays(rows, p)
            .map_err(|e| JsValue::from_str(&e.to_string()))
    }
    pub fn explain(&mut self, request: &str) -> std::result::Result<String, JsValue> {
        let bytes = self
            .session
            .explain_json(request.as_bytes())
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        String::from_utf8(bytes).map_err(|e| JsValue::from_str(&e.to_string()))
    }
    pub fn grad(&mut self, request: &str) -> std::result::Result<String, JsValue> {
        let bytes = self
            .session
            .grad_json(request.as_bytes())
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        String::from_utf8(bytes).map_err(|e| JsValue::from_str(&e.to_string()))
    }
    pub fn fork(&self) -> BrowserModel {
        BrowserModel {
            session: self.session.fork(),
        }
    }
}
