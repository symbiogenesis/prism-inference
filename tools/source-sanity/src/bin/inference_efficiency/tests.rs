use super::*;

use std::time::{SystemTime, UNIX_EPOCH};

struct Fixture(PathBuf);

impl Fixture {
    fn from_source_inventory(root: &Path) -> Result<Self> {
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let path = env::temp_dir()
            .canonicalize()?
            .join(format!("prism-efficiency-{}-{stamp}", std::process::id()));
        fs::create_dir(&path)?;
        let fixture = Self(path);
        for source in source_inputs(root)? {
            let target = fixture.0.join(source.strip_prefix(root)?);
            fs::create_dir_all(target.parent().ok_or("Fixture input has no parent")?)?;
            fs::write(target, b"fixture")?;
        }
        Ok(fixture)
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn root() -> Result<&'static Path> {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .ok_or_else(|| "Efficiency crate is outside the expected workspace".into())
}

fn assert_hash_change_is_scoped(fixture: &Fixture, input: &str) -> Result<()> {
    let before = source_hashes(&fixture.0)?;
    let target = fixture.0.join(input);
    fs::write(&target, b"changed selected input")?;
    let after = source_hashes(&fixture.0)?;
    assert_eq!(
        before
            .iter()
            .filter_map(|(name, digest)| (&after[name] != digest).then_some(name.as_str()))
            .collect::<Vec<_>>(),
        [input]
    );
    fs::write(target, b"fixture")?;
    Ok(())
}

#[test]
fn source_identity_binds_runtime_controls_and_format_policy() -> Result<()> {
    let root = root()?;
    let original = source_inputs(root)?;
    let fixture = Fixture::from_source_inventory(root)?;
    for input in [
        ".cargo/config.toml",
        "tests/runtime.rs",
        "tests/runtime/timing.rs",
        "tests/tokenizer.rs",
        "rustfmt.toml",
        "tools/adreno-vulkan/Cargo.toml",
        "tools/adreno-vulkan/src/graph.rs",
        "tools/adreno-vulkan/tests/batched_graph_parity.rs",
        "tools/source-sanity/src/bin/prism-inference-efficiency.rs",
        "tools/source-sanity/src/bin/inference_efficiency/controls.rs",
        "tools/source-sanity/src/bin/inference_efficiency/tests.rs",
    ] {
        assert!(original.contains(&root.join(input)));
        assert_hash_change_is_scoped(&fixture, input)?;
    }
    Ok(())
}

#[test]
fn source_identity_binds_the_analyzer_dependency_policy() -> Result<()> {
    let root = root()?;
    let fixture = Fixture::from_source_inventory(root)?;
    assert_hash_change_is_scoped(&fixture, "clippy.toml")?;
    fs::remove_file(fixture.0.join("clippy.toml"))?;
    let error = source_hashes(&fixture.0)
        .err()
        .ok_or("missing analyzer policy was accepted")?;
    assert!(
        error
            .downcast_ref::<io::Error>()
            .is_some_and(|error| error.kind() == io::ErrorKind::NotFound)
    );
    let policy = fs::read_to_string(root.join("clippy.toml"))?;
    assert!(
        policy.contains("allowed-duplicate-crates = [\"windows-sys\", \"windows-link\", \"syn\"]")
    );
    Ok(())
}

#[test]
fn exact_control_rejects_zero_ignored_failed_or_duplicate_matches() {
    let output = concat!(
        "\nrunning 1 test\ntest selected ... ok\n\n",
        "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 7 filtered out; finished in 0.01s\n"
    );
    assert!(successful_exact_control(output, "selected"));
    assert!(successful_exact_control(
        &output.replace('\n', "\r\n"),
        "selected"
    ));
    for invalid in [
        output.replace("selected", "different"),
        output.replace("1 passed", "0 passed"),
        output.replace("0 ignored", "1 ignored"),
        output.repeat(2),
        output.replace("... ok", "... FAILED"),
        output.replace("7 filtered", "x filtered"),
    ] {
        assert!(!successful_exact_control(&invalid, "selected"));
    }
}

#[test]
fn artifacts_require_all_unique_selected_test_executables() -> Result<()> {
    let records: Vec<_> = GROUPS
        .iter()
        .map(|group| {
            json!({
                "reason": "compiler-artifact",
                "profile": {"test": true},
                "target": {"name": group.cargo_name, "kind": [group.cargo_kind]},
                "executable": format!("/tmp/{}", group.scope),
            })
            .to_string()
        })
        .collect();
    let encoded = records.join("\n");
    assert_eq!(
        test_artifacts(&encoded)?
            .into_keys()
            .collect::<BTreeSet<_>>(),
        GROUPS
            .iter()
            .map(|group| group.scope)
            .collect::<BTreeSet<_>>()
    );
    assert!(test_artifacts(&format!("{encoded}\n{}", records[0])).is_err());
    assert!(test_artifacts(&records[1..].join("\n")).is_err());
    Ok(())
}

#[test]
fn fixed_inventory_is_unique_and_all_controls_exist_in_source() -> Result<()> {
    let root = root()?;
    let mut names = BTreeSet::new();
    let mut files = BTreeSet::new();
    for directory in [
        "src",
        "tests",
        "server/src",
        "tools/hexagon-native/src",
        "tools/hexagon-runtime/src",
    ] {
        collect_files(&root.join(directory), Some(OsStr::new("rs")), &mut files)?;
    }
    let mut functions = BTreeSet::new();
    for file in files {
        let source = fs::read_to_string(file)?;
        for (offset, prefix) in source.match_indices("fn ") {
            let name = &source[offset + prefix.len()..];
            if let Some((name, _)) = name.split_once('(') {
                functions.insert(name.to_owned());
            }
        }
    }
    for group in GROUPS {
        for exact in group.controls(controls::WINDOWS_ARM64_TARGET) {
            assert!(names.insert(exact), "Duplicate control {exact}");
            let function = exact.rsplit("::").next().ok_or("Missing control name")?;
            assert!(functions.contains(function), "Missing source for {exact}");
        }
    }
    assert_eq!(names.len(), 200);
    Ok(())
}

#[test]
fn neon_controls_require_the_exact_supported_target_without_mutating_portable_gate() {
    for group in GROUPS {
        let portable: Vec<_> = group.controls("unknown").collect();
        let selected: Vec<_> = group.controls(controls::WINDOWS_ARM64_TARGET).collect();
        let added = match group.scope {
            "lib" => 19,
            "hexagon_native" => 13,
            _ => 0,
        };
        assert!(selected.starts_with(&portable));
        assert_eq!(selected.len(), portable.len() + added);
        for target in [
            "x86_64-pc-windows-msvc",
            "aarch64-unknown-linux-gnu",
            "unknown",
        ] {
            assert!(group.controls(target).eq(portable.iter().copied()));
        }
    }
}
