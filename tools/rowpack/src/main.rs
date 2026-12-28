//! Builds exlr8 row-form expert layers from cook files.

use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match tessera_rowpack::run(&args) {
        Ok(line) => {
            println!("{line}");
            ExitCode::SUCCESS
        }
        Err(why) => {
            eprintln!("ROWPACK-REFUSED {why}");
            ExitCode::from(2)
        }
    }
}
