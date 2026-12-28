//! Command line flags of one step.

use crate::Res;
use std::collections::BTreeMap;
use std::str::FromStr;

/// One step's flags, by name.
pub struct Flags {
    values: BTreeMap<String, String>,
}

impl Flags {
    /// `args` as `--name value` pairs. `bare` names take none.
    pub fn parse(args: &[String], known: &[&str], bare: &[&str]) -> Res<Self> {
        let mut values = BTreeMap::new();
        let mut rest = args.iter();
        while let Some(arg) = rest.next() {
            let name = arg
                .strip_prefix("--")
                .ok_or_else(|| format!("unexpected argument {arg}"))?;
            if bare.contains(&name) {
                values.insert(name.to_string(), String::new());
                continue;
            }
            if !known.contains(&name) {
                return Err(format!("unknown flag --{name}"));
            }
            let value = rest
                .next()
                .ok_or_else(|| format!("--{name} needs a value"))?;
            values.insert(name.to_string(), value.clone());
        }
        Ok(Self { values })
    }

    /// The value of `--name`, if given.
    pub fn text(&self, name: &str) -> Option<&str> {
        self.values.get(name).map(String::as_str)
    }

    /// The required value of `--name`.
    pub fn required(&self, name: &str) -> Res<&str> {
        self.text(name)
            .ok_or_else(|| format!("--{name} is required"))
    }

    /// `--name` as a number, if given.
    pub fn number<T: FromStr>(&self, name: &str) -> Res<Option<T>> {
        let Some(text) = self.text(name) else {
            return Ok(None);
        };
        let parsed = text
            .parse()
            .map_err(|_| format!("--{name}: {text} is not a number"))?;
        Ok(Some(parsed))
    }

    /// The required `--name` as a number.
    pub fn count<T: FromStr>(&self, name: &str) -> Res<T> {
        self.number(name)?
            .ok_or_else(|| format!("--{name} is required"))
    }

    /// `--name` as a comma list of numbers, if given.
    pub fn list(&self, name: &str) -> Res<Option<Vec<usize>>> {
        let Some(text) = self.text(name) else {
            return Ok(None);
        };
        let one = |t: &str| {
            t.parse()
                .map_err(|_| format!("--{name}: {t} is not a number"))
        };
        text.split(',').map(one).collect::<Res<_>>().map(Some)
    }
}
