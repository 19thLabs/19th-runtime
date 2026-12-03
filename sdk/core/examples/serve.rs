//! Persistent JSON-lines consumer. Not an HTTP listener; callers supply their transport.
use std::io::{BufRead, Write};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::path::PathBuf::from(std::env::args().nth(1).ok_or("bundle directory required")?);
    let mut model = tfp_sdk::Session::load(
        &std::fs::read(dir.join("model.tfpb"))?,
        &std::fs::read(dir.join("bundle.json"))?,
    )?;
    for line in std::io::stdin().lock().lines() {
        let output = model.predict_json(line?.as_bytes(), None)?;
        std::io::stdout().write_all(&output)?;
        println!();
    }
    Ok(())
}
