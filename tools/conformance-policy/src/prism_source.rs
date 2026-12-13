//! Deterministic ordinary Prism source partitioning and revision-bound fan-in.
//!
//! Artifacts accept UTF-8 and BOM-marked UTF-8, UTF-16 or UTF-32 JSON.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{File, OpenOptions};
use std::io::Read as _;
use std::path::{Component, Path, PathBuf};

use bonsai_native_hash::hash_bytes;
use serde_json::{Map, Value, json};

use crate::Result;

const BACKEND: &str = "tests/test-backend-ops.cpp";
const RECEIPT_LIMIT: u64 = 1024 * 1024;
const REPORT_LIMIT: u64 = 128 * 1024 * 1024;

fn require(condition: bool, message: &str) -> Result<()> {
    if condition {
        Ok(())
    } else {
        Err(message.into())
    }
}

fn require_object(value: &Value) -> Result<&Map<String, Value>> {
    value
        .as_object()
        .ok_or_else(|| "Prism source record must be an object.".into())
}

fn require_string<'a>(value: &'a Value, name: &str) -> Result<&'a str> {
    value
        .get(name)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("Prism source field {name} must be text."))
}

fn require_array<'a>(value: &'a Value, name: &str) -> Result<&'a Vec<Value>> {
    value
        .get(name)
        .and_then(Value::as_array)
        .ok_or_else(|| format!("Prism source field {name} must be an array."))
}

fn take_array(value: &mut Value, name: &str) -> Result<Vec<Value>> {
    value
        .get_mut(name)
        .and_then(Value::as_array_mut)
        .map(std::mem::take)
        .ok_or_else(|| format!("Prism source field {name} must be an array."))
}

fn validate_lower_hex(value: &str, length: usize) -> Result<()> {
    require(
        value.len() == length
            && value
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)),
        "Prism source revision or digest must be lowercase hexadecimal.",
    )
}

fn exact_fields(value: &Value, fields: &[&str]) -> Result<()> {
    let object = require_object(value)?;
    require(
        object.len() == fields.len() && fields.iter().all(|field| object.contains_key(*field)),
        "Prism source request fields differ from its operation.",
    )
}

fn source_partition(id: &str) -> u64 {
    match id {
        "tests/test-tokenizer-random.py" => 0,
        "tests/test-thread-safety.cpp" => 1,
        "tests/test-quantize-stats.cpp" | "tests/test-grammar-llguidance.cpp" => 2,
        _ => 3,
    }
}

fn select_partition_ordinals(request: &Value) -> Result<Value> {
    exact_fields(request, &["Operation", "Cases", "Index"])?;
    let index = request["Index"]
        .as_u64()
        .filter(|index| *index < 4)
        .ok_or("Prism source partition must be an integer from zero through three.")?;
    let mut ids = BTreeSet::new();
    let mut ordinals = BTreeSet::new();
    let mut selected = Vec::new();
    for case in require_array(request, "Cases")? {
        exact_fields(case, &["Id", "Ordinal"])?;
        let id = require_string(case, "Id")?;
        let ordinal = case["Ordinal"]
            .as_u64()
            .filter(|ordinal| i32::try_from(*ordinal).is_ok())
            .ok_or("Prism source ordinal must be a nonnegative 32-bit integer.")?;
        require(
            !id.trim().is_empty() && ids.insert(id) && ordinals.insert(ordinal),
            "Prism source IDs and ordinals must be nonempty and unique.",
        )?;
        if source_partition(id) == index {
            selected.push(ordinal);
        }
    }
    selected.sort_unstable();
    Ok(json!({"Ordinals": selected}))
}

fn expanded_path(path: &Path) -> Result<PathBuf> {
    let spelling = path.to_str().ok_or("Prism source path must be Unicode.")?;
    let namespace = spelling.replace('/', "\\");
    let positions: Vec<_> = spelling
        .match_indices('%')
        .map(|(index, _)| index)
        .collect();
    require(
        path.is_absolute()
            && !positions.array_windows().any(|&[a, b]| b > a + 1)
            && !namespace.starts_with("\\\\?\\")
            && !namespace.starts_with("\\\\.\\"),
        "Use an expanded absolute Prism source path without device syntax.",
    )?;
    let full = std::path::absolute(path).map_err(|error| error.to_string())?;
    require(
        !full.components().any(
            |part| matches!(part, Component::Normal(name) if name.to_string_lossy().contains(':')),
        ),
        "Alternate data stream paths are unsupported.",
    )?;
    Ok(full)
}

fn is_link_or_reparse_point(metadata: &std::fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt as _;
        metadata.file_attributes() & 0x400 != 0
    }
    #[cfg(not(windows))]
    {
        metadata.file_type().is_symlink()
    }
}

fn validate_external_path(path: &Path) -> Result<PathBuf> {
    let full = expanded_path(path)?;
    for ancestor in full.ancestors() {
        let metadata = ancestor
            .symlink_metadata()
            .map_err(|error| error.to_string())?;
        require(
            !is_link_or_reparse_point(&metadata),
            "Reparse-point Prism source storage is unsupported.",
        )?;
        if metadata.is_dir() {
            match ancestor.join(".git").symlink_metadata() {
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => return Err(error.to_string()),
                Ok(_) => {
                    return Err("Prism source storage must be outside Git repositories.".into());
                }
            }
        }
    }
    Ok(full)
}

// Keep every input and, on Windows, its ancestors stable until fan-in completes.
// Receipt hashes bind exactly the bytes parsed from these retained read handles.
struct RetainedArtifactInputs {
    handles: Vec<File>,
}

impl RetainedArtifactInputs {
    const fn new() -> Self {
        Self {
            handles: Vec::new(),
        }
    }

    fn read_artifact(&mut self, path: &Path, maximum: u64) -> Result<Vec<u8>> {
        let full = validate_external_path(path)?;
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt as _;
            for ancestor in full.ancestors().skip(1) {
                let directory = OpenOptions::new()
                    .read(true)
                    .access_mode(0x80)
                    .share_mode(1)
                    .custom_flags(0x0220_0000)
                    .open(ancestor)
                    .map_err(|error| {
                        format!(
                            "Cannot retain Prism source ancestor {}: {error}",
                            ancestor.display()
                        )
                    })?;
                let metadata = directory.metadata().map_err(|error| error.to_string())?;
                require(
                    metadata.is_dir() && !is_link_or_reparse_point(&metadata),
                    "Prism source ancestor changed.",
                )?;
                self.handles.push(directory);
            }
        }
        let mut options = OpenOptions::new();
        options.read(true);
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt as _;
            // FILE_SHARE_READ only; OPEN_REPARSE_POINT rejects a leaf redirect.
            options.share_mode(1).custom_flags(0x0020_0000);
        }
        let mut file = options.open(&full).map_err(|error| error.to_string())?;
        let metadata = file.metadata().map_err(|error| error.to_string())?;
        require(
            metadata.is_file() && !is_link_or_reparse_point(&metadata),
            "Prism source artifact is not an ordinary file.",
        )?;
        require(
            metadata.len() <= maximum,
            "Prism source artifact exceeds its byte bound.",
        )?;
        let mut bytes = Vec::new();
        file.by_ref()
            .take(maximum + 1)
            .read_to_end(&mut bytes)
            .map_err(|error| error.to_string())?;
        require(
            u64::try_from(bytes.len()).map_err(|error| error.to_string())? <= maximum,
            "Prism source artifact exceeds its byte bound.",
        )?;
        self.handles.push(file);
        Ok(bytes)
    }
}

fn parse_json_artifact(bytes: &[u8]) -> Result<Value> {
    let text = decode_text(bytes)?;
    let value: Value = serde_json::from_str(&text).map_err(|error| error.to_string())?;
    validate_json_depth(&value, 100)?;
    require_object(&value)?;
    Ok(value)
}

fn decode_text(bytes: &[u8]) -> Result<Cow<'_, str>> {
    // Get-Content recognizes these BOMs. Keep valid legacy encodings while
    // rejecting malformed text rather than replacing evidence bytes silently.
    if bytes.starts_with(&[0xff, 0xfe, 0, 0]) || bytes.starts_with(&[0, 0, 0xfe, 0xff]) {
        let little = bytes[0] == 0xff;
        let (units, trailing) = bytes[4..].as_chunks::<4>();
        require(
            trailing.is_empty(),
            "Truncated UTF-32 Prism source artifact.",
        )?;
        let text: Result<String> = units
            .iter()
            .map(|unit| {
                char::from_u32(if little {
                    u32::from_le_bytes(*unit)
                } else {
                    u32::from_be_bytes(*unit)
                })
                .ok_or_else(|| "Invalid UTF-32 Prism source artifact.".into())
            })
            .collect();
        return Ok(Cow::Owned(text?));
    }
    if bytes.starts_with(&[0xff, 0xfe]) || bytes.starts_with(&[0xfe, 0xff]) {
        let little = bytes[0] == 0xff;
        let (units, trailing) = bytes[2..].as_chunks::<2>();
        require(
            trailing.is_empty(),
            "Truncated UTF-16 Prism source artifact.",
        )?;
        let text: Result<String> = char::decode_utf16(units.iter().map(|unit| {
            if little {
                u16::from_le_bytes(*unit)
            } else {
                u16::from_be_bytes(*unit)
            }
        }))
        .map(|character| character.map_err(|error| error.to_string()))
        .collect();
        return Ok(Cow::Owned(text?));
    }
    let bytes = bytes.strip_prefix(&[0xef, 0xbb, 0xbf]).unwrap_or(bytes);
    Ok(Cow::Borrowed(
        std::str::from_utf8(bytes).map_err(|error| error.to_string())?,
    ))
}

fn validate_json_depth(value: &Value, remaining: usize) -> Result<()> {
    match value {
        Value::Array(items) => {
            require(
                remaining > 0,
                "Prism source artifact exceeds its depth bound.",
            )?;
            for child in items {
                validate_json_depth(child, remaining - 1)?;
            }
        }
        Value::Object(fields) => {
            require(
                remaining > 0,
                "Prism source artifact exceeds its depth bound.",
            )?;
            for child in fields.values() {
                validate_json_depth(child, remaining - 1)?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn ordinary_source_ids(catalog: &Value) -> Result<Vec<&str>> {
    require_object(catalog)?;
    validate_lower_hex(require_string(catalog, "UpstreamCommit")?, 40)?;
    validate_lower_hex(require_string(catalog, "ArchiveSha256")?, 64)?;
    let mut seen = BTreeSet::new();
    let mut ids = Vec::new();
    for value in require_array(catalog, "AdapterIds")? {
        let id = value
            .as_str()
            .filter(|id| !id.trim().is_empty())
            .ok_or("Prism adapter ID must be nonempty text.")?;
        require(seen.insert(id), "Prism adapter IDs must be unique.")?;
        if id != BACKEND {
            ids.push(id);
        }
    }
    Ok(ids)
}

fn validate_native_builds(receipt: &Value) -> Result<()> {
    let mut seen = BTreeSet::new();
    for build in require_array(receipt, "NativeBuilds")? {
        require_object(build)?;
        let family = require_string(build, "Family")?;
        require(
            !family.trim().is_empty() && seen.insert(family),
            "Prism source receipt repeats or omits a native build family.",
        )?;
        validate_lower_hex(require_string(build, "ExecutableSha256")?, 64)?;
    }
    Ok(())
}

fn validate_receipt(receipt: &Value, request: &Value, index: u64) -> Result<()> {
    require(
        receipt["SchemaVersion"].as_u64() == Some(1)
            && require_string(receipt, "ProjectRevision")?
                == require_string(request, "ProjectRevision")?
            && require_string(receipt, "SourceCommit")?
                == require_string(&request["Catalog"], "UpstreamCommit")?
            && require_string(receipt, "SourceArchiveSha256")?
                == require_string(&request["Catalog"], "ArchiveSha256")?
            && require_string(receipt, "Status")? == "awaiting-backend"
            && require_string(receipt, "Selection")? == "All"
            && receipt["SourcePartition"].as_u64() == Some(index)
            && receipt["SourcePartitionCount"].as_u64() == Some(4)
            && require_string(receipt, "NativePlatform")? == "ARM64"
            && require_string(receipt, "Architecture")? == "Arm64"
            && require_string(receipt, "DeferredSource")? == BACKEND,
        "Ordinary Prism source partition provenance differs.",
    )?;
    let harness = require_string(receipt, "HarnessSha256")?;
    validate_lower_hex(harness, 64)?;
    validate_native_builds(receipt)?;
    require_array(receipt, "CaseRuns")?;
    if index == 0 {
        require(
            harness == require_string(request, "HarnessSha256")?,
            "Ordinary partition zero differs from the backend tools.",
        )?;
    }
    Ok(())
}

fn merge_partition_reports(request: &Value) -> Result<Value> {
    exact_fields(
        request,
        &[
            "Operation",
            "InputDirectory",
            "Catalog",
            "ProjectRevision",
            "HarnessSha256",
        ],
    )?;
    validate_lower_hex(require_string(request, "ProjectRevision")?, 40)?;
    validate_lower_hex(require_string(request, "HarnessSha256")?, 64)?;
    let root = validate_external_path(Path::new(require_string(request, "InputDirectory")?))?;
    let ids = ordinary_source_ids(&request["Catalog"])?;
    let upstream = require_string(&request["Catalog"], "UpstreamCommit")?;
    let mut inputs = RetainedArtifactInputs::new();
    let mut combined = Value::Null;
    let mut receipts = Vec::new();
    let mut case_runs = Vec::new();
    let mut results = [BTreeMap::new(), BTreeMap::new()];
    for index in 0..4 {
        let directory = root.join(format!("prism-ordinary-results-{index}"));
        let bytes = inputs.read_artifact(&directory.join("receipt.json"), RECEIPT_LIMIT)?;
        let mut receipt = parse_json_artifact(&bytes)?;
        validate_receipt(&receipt, request, index)?;
        let digest = const_hex::encode(hash_bytes(&bytes).map_err(|error| error.to_string())?);
        let expected: BTreeSet<_> = ids
            .iter()
            .copied()
            .filter(|id| source_partition(id) == index)
            .collect();
        for (target, result) in ["cpp", "rust"].into_iter().zip(&mut results) {
            let mut report = parse_json_artifact(&inputs.read_artifact(
                &directory.join(format!("{target}-results.json")),
                REPORT_LIMIT,
            )?)?;
            let cases = take_array(&mut report, "Cases")?;
            require(
                report["SchemaVersion"].as_u64() == Some(1)
                    && require_string(&report, "UpstreamCommit")? == upstream
                    && cases.len() == expected.len(),
                "Ordinary Prism source result identity or count differs.",
            )?;
            for case in cases {
                require_object(&case)?;
                // Borrow the canonical ID from the catalog so the full case can move.
                let id = expected.get(require_string(&case, "Id")?).copied();
                require(
                    id.is_some_and(|id| result.insert(id, case).is_none()),
                    "Ordinary Prism source partition contains a duplicate or misplaced source.",
                )?;
            }
        }
        receipts.push(json!({
            "Index":index, "SourceCount":expected.len(), "HarnessSha256":require_string(&receipt,"HarnessSha256")?,
            "ReceiptSha256":digest, "CaseRuns":receipt["CaseRuns"]
        }));
        case_runs.extend(take_array(&mut receipt, "CaseRuns")?);
        if index == 0 {
            combined = receipt;
        }
    }
    combined["SourcePartition"] = json!(-1);
    combined["SourcePartitions"] = Value::Array(receipts);
    combined["CaseRuns"] = Value::Array(case_runs);
    let mut merged = Value::Object(Map::new());
    merged["Receipt"] = combined;
    for (target, mut result) in ["cpp", "rust"].into_iter().zip(results) {
        let cases: Result<Vec<_>> = ids
            .iter()
            .map(|id| {
                result
                    .remove(*id)
                    .ok_or_else(|| "Missing ordinary Prism source result.".into())
            })
            .collect();
        merged[target] = json!({"SchemaVersion":1, "UpstreamCommit":upstream});
        merged[target]["Cases"] = Value::Array(cases?);
    }
    Ok(merged)
}

/// Select original source ordinals or merge all four ordinary source partitions.
///
/// # Errors
/// Rejects malformed identities, unsafe or oversized artifacts, foreign receipts,
/// and missing, duplicate or misplaced source results.
#[expect(
    clippy::needless_pass_by_value,
    reason = "Maintenance command dispatch transfers ownership through the shared command API."
)]
pub fn run(request: Value) -> Result<Value> {
    require_object(&request)?;
    match require_string(&request, "Operation")? {
        "partition" => select_partition_ordinals(&request),
        "merge" => merge_partition_reports(&request),
        _ => Err("Unknown Prism source operation.".into()),
    }
}

#[cfg(test)]
#[path = "prism_source/tests.rs"]
mod tests;
