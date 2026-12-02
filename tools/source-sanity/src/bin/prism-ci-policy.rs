//! Select and verify the hosted validation required by a Prism source change.
#![forbid(unsafe_code)]

#[path = "prism_ci_policy/routing.rs"]
#[expect(
    clippy::redundant_pub_crate,
    reason = "The routing entry points are private to this binary."
)]
mod routing;

use std::env;
use std::io::{self, Write as _};
use std::path::PathBuf;
use std::process::ExitCode;

fn run() -> Result<(), String> {
    let root = env::var_os("GITHUB_WORKSPACE")
        .map_or_else(env::current_dir, |path| Ok(PathBuf::from(path)))
        .map_err(|error| error.to_string())?;
    let args: Vec<_> = env::args().skip(1).collect();
    match args.as_slice() {
        [command, workflow] if command == "impact" => routing::impact(&root, workflow),
        [command, workflow] if command == "gate" => routing::gate(&root, workflow),
        [command] if command == "source-checks" => routing::source_checks(&root),
        _ => {
            Err("Usage: prism-ci-policy impact WORKFLOW.yml | gate WORKFLOW | source-checks".into())
        }
    }
}

fn main() -> ExitCode {
    if let Err(error) = run() {
        let _ = writeln!(io::stderr().lock(), "{error}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
