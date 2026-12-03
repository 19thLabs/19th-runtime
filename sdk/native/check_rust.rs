//! Private fixture files are passed by the maintainer consumer harness.
use std::{fs, io::Write};
use tfp_native_client::{Model, Point};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 7 { return Err("expected model, receipt, rows, columns, array-output and point".into()); }
    let data = fs::read(&args[1])?; let receipt = fs::read(&args[2])?;
    let rows = fs::read(&args[3])?; let columns = fs::read(&args[4])?;
    let reject = args[6] == "reject-request" || args[6] == "reject-load";
    let point = match args[6].as_str() { "default" | "reject-request" | "reject-load" => Point::Default, "mean" => Point::Mean, "median" => Point::Median,
                                       _ => return Err("bad point".into()) };
    let mut parent = Model::load(&data, &receipt)?;
    if reject {
        if args[6] == "reject-request" { parent.predict_json(&rows, point)?; }
        return Ok(());
    }
    let info = parent.info()?;
    let answer = parent.predict_json(&rows, point)?;
    let mut opened = Model::open(&data)?;
    assert_eq!(opened.info()?.as_ref(), info.as_ref());
    assert_eq!(opened.predict_json(&rows, point)?.as_ref(), answer.as_ref());
    assert_eq!(parent.predict_columns(&columns, point)?.as_ref(), answer.as_ref());
    let arrays = parent.predict_arrays(&columns, point)?;
    let mut child = parent.fork()?;
    drop(parent);
    let other = std::thread::spawn(move || child.predict_json(&rows, point)).join().unwrap()?;
    assert_eq!(other.as_ref(), answer.as_ref());
    // Output buffers remain readable after both parent and child are gone.
    fs::write(&args[5], arrays.as_ref())?;
    let mut output = std::io::stdout().lock();
    output.write_all(&info)?; output.write_all(b"\n")?;
    output.write_all(&answer)?; output.write_all(b"\n")?;
    Ok(())
}
