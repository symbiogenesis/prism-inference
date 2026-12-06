#![forbid(unsafe_code)]
//! Standalone server release-bundle controls.

#[cfg(windows)]
use std::{ffi::OsString, io, path::PathBuf};

#[cfg(windows)]
use bonsai_prism_runtime::swift_session::NON_CONTEXT_MEMORY_BYTES;
#[cfg(windows)]
use bonsai_windows_credentials::PrivateDirectory;
#[cfg(windows)]
use prism_inference_server::native_child::parse_capacity_for_control;

#[cfg(windows)]
fn files() -> io::Result<(PrivateDirectory, [OsString; 3])> {
    let directory = PrivateDirectory::create(&std::env::temp_dir())?;
    let paths =
        ["model.gguf", "backend.key", "adapter.gguf"].map(|name| directory.path().join(name));
    for path in &paths {
        std::fs::write(path, [])?;
    }
    Ok((directory, paths.map(PathBuf::into_os_string)))
}

#[cfg(windows)]
#[test]
fn native_child_capacity_uses_final_cache_selection_in_either_argument_order() -> io::Result<()> {
    let (_directory, [model, key, _adapter]) = files()?;
    let base = vec![
        OsString::from("--native-engine-child"),
        "--model".into(),
        model,
        "--key-file".into(),
        key,
        "--port".into(),
        "8081".into(),
        "--seed".into(),
        "42".into(),
    ];
    for context in [65_536_u64, 131_072, 262_144] {
        let memory = NON_CONTEXT_MEMORY_BYTES + context * 34_016;
        for cache_first in [false, true] {
            let capacity: [OsString; 4] = [
                "--context-tokens".into(),
                context.to_string().into(),
                "--memory-limit-bytes".into(),
                memory.to_string().into(),
            ];
            let cache = [OsString::from("--kv-cache"), "rsq4".into()];
            let mut args = base.clone();
            if cache_first {
                args.extend(cache);
                args.extend(capacity);
            } else {
                args.extend(capacity);
                args.extend(cache);
            }
            let selected = parse_capacity_for_control(args.clone())?;
            assert_eq!(
                selected,
                Some((usize::try_from(context).map_err(io::Error::other)?, memory))
            );
            let cache_index = if cache_first { 10 } else { 14 };
            args[cache_index] = "f16".into();
            assert!(parse_capacity_for_control(args).is_err());
        }
    }
    Ok(())
}
