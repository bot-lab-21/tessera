//! Builds exlr8 row-form expert layers from cook files.

mod args;
mod check;
#[cfg(test)]
mod check_test;
mod cook;
mod donor;
mod layer;
mod mix;
mod placed;
mod router;

#[cfg(test)]
mod donor_test;
#[cfg(test)]
mod layer_test;
#[cfg(test)]
mod mix_test;

use args::Flags;
use std::path::Path;

/// A step's report, or why the step was refused.
pub type Res<T> = Result<T, String>;

/// The name and version files record.
pub(crate) const WRITER: &str = concat!("tessera-rowpack ", env!("CARGO_PKG_VERSION"));

const USAGE: &str = "usage: tessera-rowpack <step> [flags]
  layer      --in <cook dir> --layer <n> --out <stage> [--cook-layer <n>]
             [--experts <count> | --expert-ids <a,b>] [--donor <pack>]
             [--expert-map <json | identity>] [--no-hash]
  mix        --donor <pack> --stage <stage> --out <new pack> --name <manifest>
             [--layers <a,b>] [--manifest <donor manifest>]
  expertmap  --donor <pack> --model <dir,dir> --router <tensor name>
             --match <cosine> --margin <cosine> --out <json>
  check      --pack <pack> --in <cook dir> --layer <n> --sample <count>
             --tolerance <relative> [--manifest <name>] [--cook-layer <n>]
             [--expert-map <json | identity>] [--donor <pack>]
             [--donor-manifest <name>]";

/// `Ok` when `ok` holds, else the refusal `why` gives.
pub(crate) fn need(ok: bool, why: impl FnOnce() -> String) -> Res<()> {
    if ok { Ok(()) } else { Err(why()) }
}

/// A checkpoint result, its error as text.
pub(crate) fn told<T>(result: Result<T, tessera_checkpoint::Error>) -> Res<T> {
    result.map_err(|e| e.to_string())
}

/// The last name of `path`, for records.
pub(crate) fn last_name(path: &Path) -> String {
    let name = path.file_name().unwrap_or(path.as_os_str());
    name.to_string_lossy().into_owned()
}

/// Runs the step `args` name. Returns its report line.
pub fn run(args: &[String]) -> Res<String> {
    let Some((step, rest)) = args.split_first() else {
        return Err(USAGE.into());
    };
    match step.as_str() {
        "layer" => layer::run(&Flags::parse(rest, layer::FLAGS, layer::BARE)?),
        "mix" => mix::run(&Flags::parse(rest, mix::FLAGS, &[])?),
        "expertmap" => router::run(&Flags::parse(rest, router::FLAGS, &[])?),
        "check" => check::run(&Flags::parse(rest, check::FLAGS, &[])?),
        _ => Err(USAGE.into()),
    }
}
