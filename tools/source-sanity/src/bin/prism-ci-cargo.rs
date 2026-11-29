//! Qualify Foundation's Cargo package selectors with exact workspace member IDs.
#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::io::Write as _;
use std::path::Path;
use std::process::{Command, ExitCode};
use std::{env, fs, io};

use serde_json::Value;

type Result<T> = std::result::Result<T, String>;

fn qualify_package_selectors(arguments: &mut [OsString], metadata: &Value) -> Result<()> {
    let members = metadata["workspace_members"]
        .as_array()
        .ok_or("Cargo metadata has no workspace member inventory.")?;
    let packages = metadata["packages"]
        .as_array()
        .ok_or("Cargo metadata has no package inventory.")?;
    let mut member_ids_by_name = BTreeMap::new();
    for package in packages {
        let id = package["id"].as_str().ok_or("Cargo package has no ID.")?;
        if members.iter().any(|member| member.as_str() == Some(id)) {
            let name = package["name"]
                .as_str()
                .ok_or("Cargo package has no name.")?;
            if !id.starts_with("path+file:") || member_ids_by_name.insert(name, id).is_some() {
                return Err(format!("Invalid or ambiguous workspace member {name}."));
            }
        }
    }
    let mut arguments = arguments.iter_mut();
    while let Some(argument) = arguments.next() {
        if argument == "--" {
            break;
        }
        if argument == "--package" || argument == "-p" {
            let selection = arguments.next().ok_or("Missing Cargo package selector.")?;
            let name = selection.to_str().ok_or("Invalid Cargo package name.")?;
            *selection = (*member_ids_by_name
                .get(name)
                .ok_or_else(|| format!("Unknown Foundation workspace package {name}."))?)
            .into();
        }
    }
    Ok(())
}

fn run() -> Result<ExitCode> {
    let cargo = env::var_os("PRISM_FOUNDATION_REAL_CARGO")
        .filter(|path| Path::new(path).is_absolute())
        .ok_or("Foundation requires the absolute original Cargo executable.")?;
    let path = env::var_os("PRISM_FOUNDATION_ORIGINAL_PATH")
        .ok_or("Foundation requires the original executable search path.")?;
    let mut arguments: Vec<_> = env::args_os().skip(1).collect();
    let command = arguments
        .iter()
        .filter_map(|argument| argument.to_str())
        .find(|argument| !argument.starts_with('+'));
    // Cargo fmt's own metadata selector accepts member names only.
    if matches!(command, Some("clippy" | "doc" | "test")) {
        let metadata = env::var_os("PRISM_FOUNDATION_CARGO_METADATA")
            .ok_or("Foundation requires pinned Cargo workspace metadata.")?;
        let bytes = fs::read(metadata).map_err(|error| error.to_string())?;
        let metadata = serde_json::from_slice(&bytes).map_err(|error| error.to_string())?;
        qualify_package_selectors(&mut arguments, &metadata)?;
    }
    let status = Command::new(cargo)
        .args(arguments)
        .env("PATH", path)
        .status()
        .map_err(|error| format!("Could not invoke Foundation Cargo: {error}"))?;
    Ok(status
        .code()
        .and_then(|code| u8::try_from(code).ok())
        .map_or(ExitCode::FAILURE, ExitCode::from))
}

fn main() -> ExitCode {
    match run() {
        Ok(status) => status,
        Err(error) => {
            let _ = writeln!(io::stderr().lock(), "{error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selects_local_package_alongside_older_registry_version() -> Result<()> {
        let local = "path+file:///checkout/tools/native-hash#bonsai-native-hash@0.1.11";
        let metadata = serde_json::json!({
            "workspace_members": [local],
            "packages": [
                { "id": local, "name": "bonsai-native-hash" },
                { "id": "registry+https://github.com/rust-lang/crates.io-index#bonsai-native-hash@0.1.10", "name": "bonsai-native-hash" }
            ]
        });
        let mut arguments =
            ["test", "-p", "bonsai-native-hash", "--", "-p", "verbatim"].map(OsString::from);
        qualify_package_selectors(&mut arguments, &metadata)?;
        assert_eq!(arguments, ["test", "-p", local, "--", "-p", "verbatim"]);
        Ok(())
    }
}
