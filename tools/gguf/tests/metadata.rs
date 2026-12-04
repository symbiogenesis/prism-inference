#![forbid(unsafe_code)]
//! Focused native metadata representation, retention-budget and report regressions.

use std::fs;
use std::path::PathBuf;

use bonsai_gguf::{MetadataArray, MetadataValue, Result, VerifiedModel};

mod support;
use support::ScratchDirectory;

fn text(value: &str) -> Result<Vec<u8>> {
    let mut bytes = u64::try_from(value.len())?.to_le_bytes().to_vec();
    bytes.extend(value.as_bytes());
    Ok(bytes)
}

fn array(kind: u32, count: u64, payload: impl IntoIterator<Item = u8>) -> Vec<u8> {
    let mut bytes = kind.to_le_bytes().to_vec();
    bytes.extend(count.to_le_bytes());
    bytes.extend(payload);
    bytes
}

struct Artifact {
    directory: Option<ScratchDirectory>,
    path: PathBuf,
    bytes: Vec<u8>,
    hash: String,
}

impl Artifact {
    fn new(records: &[(&str, u32, Vec<u8>)]) -> Result<Self> {
        let directory = ScratchDirectory::new()?;
        let path = directory.path().join("metadata.gguf");
        let mut bytes = 0x4655_4747_u32.to_le_bytes().to_vec();
        bytes.extend(3_u32.to_le_bytes());
        bytes.extend(0_u64.to_le_bytes());
        bytes.extend(u64::try_from(records.len() + 1)?.to_le_bytes());
        bytes.extend(text("general.architecture")?);
        bytes.extend(8_u32.to_le_bytes());
        bytes.extend(text("synthetic")?);
        for (key, kind, value) in records {
            bytes.extend(text(key)?);
            bytes.extend(kind.to_le_bytes());
            bytes.extend(value);
        }
        fs::write(&path, &bytes)?;
        let hash = const_hex::encode(bonsai_native_hash::hash_bytes(&bytes)?);
        Ok(Self {
            directory: Some(directory),
            path,
            bytes,
            hash,
        })
    }

    fn open(&self, budget: usize) -> Result<VerifiedModel> {
        VerifiedModel::open(
            &self.path,
            "Stock",
            u64::try_from(self.bytes.len())?,
            &self.hash,
            budget,
        )
    }

    #[cfg(feature = "report")]
    fn report(&self) -> Result<serde_json::Value> {
        bonsai_gguf::inspect(
            &self.path,
            "Stock",
            false,
            u64::try_from(self.bytes.len())?,
            &self.hash,
        )
    }
}

impl Drop for Artifact {
    fn drop(&mut self) {
        if let Some(directory) = self.directory.take() {
            let _ = directory.close();
        }
    }
}

#[test]
fn typed_scalars_preserve_wire_width_extremes_and_native_float_bits() -> Result<()> {
    let artifact = Artifact::new(&[
        ("u8", 0, u8::MAX.to_le_bytes().to_vec()),
        ("i8", 1, i8::MIN.to_le_bytes().to_vec()),
        ("u16", 2, u16::MAX.to_le_bytes().to_vec()),
        ("i16", 3, i16::MIN.to_le_bytes().to_vec()),
        ("u32", 4, u32::MAX.to_le_bytes().to_vec()),
        ("i32", 5, i32::MIN.to_le_bytes().to_vec()),
        ("f32", 6, 0.1_f32.to_le_bytes().to_vec()),
        ("bool", 7, vec![1]),
        ("string", 8, text("wide λ 🦀")?),
        ("u64", 10, u64::MAX.to_le_bytes().to_vec()),
        ("i64", 11, i64::MIN.to_le_bytes().to_vec()),
        ("f64", 12, f64::MIN_POSITIVE.to_le_bytes().to_vec()),
        ("negative_zero", 6, (-0.0_f32).to_le_bytes().to_vec()),
    ])?;
    let model = artifact.open(16_384)?;
    let metadata = model.metadata();
    for (key, expected) in [
        ("u8", MetadataValue::U8(u8::MAX)),
        ("i8", MetadataValue::I8(i8::MIN)),
        ("u16", MetadataValue::U16(u16::MAX)),
        ("i16", MetadataValue::I16(i16::MIN)),
        ("u32", MetadataValue::U32(u32::MAX)),
        ("i32", MetadataValue::I32(i32::MIN)),
        ("bool", MetadataValue::Bool(true)),
        ("string", MetadataValue::String("wide λ 🦀".to_owned())),
        ("u64", MetadataValue::U64(u64::MAX)),
        ("i64", MetadataValue::I64(i64::MIN)),
    ] {
        assert_eq!(metadata[key], expected);
    }
    assert!(
        matches!(metadata["f32"], MetadataValue::F32(value) if value.to_bits() == 0.1_f32.to_bits())
    );
    assert!(
        matches!(metadata["negative_zero"], MetadataValue::F32(value) if value.to_bits() == (-0.0_f32).to_bits())
    );
    assert!(
        matches!(metadata["f64"], MetadataValue::F64(value) if value.to_bits() == f64::MIN_POSITIVE.to_bits())
    );
    assert_eq!(MetadataValue::I8(3).as_u64(), Some(3));
    assert_eq!(MetadataValue::I64(-1).as_u64(), None);
    assert_eq!(MetadataValue::U64(u64::MAX).as_i64(), None);
    assert_eq!(metadata["f32"].as_f64(), Some(f64::from(0.1_f32)));
    Ok(())
}

#[test]
fn typed_arrays_are_compact_and_preserve_strings_and_nested_arrays() -> Result<()> {
    let values = [0.1_f32, -0.0, f32::MIN_POSITIVE, f32::MAX];
    let strings = [text("first")?, text("λ")?].concat();
    let nested = [
        array(
            3,
            2,
            [i16::MIN, i16::MAX].into_iter().flat_map(i16::to_le_bytes),
        ),
        array(3, 0, []),
    ]
    .concat();
    let artifact = Artifact::new(&[
        ("u8s", 9, array(0, 5000, vec![u8::MAX; 5000])),
        (
            "signed",
            9,
            array(
                11,
                2,
                [i64::MIN, i64::MAX].into_iter().flat_map(i64::to_le_bytes),
            ),
        ),
        (
            "unsigned",
            9,
            array(10, 2, [0, u64::MAX].into_iter().flat_map(u64::to_le_bytes)),
        ),
        (
            "floats",
            9,
            array(6, 4, values.into_iter().flat_map(f32::to_le_bytes)),
        ),
        ("strings", 9, array(8, 2, strings)),
        ("nested", 9, array(9, 2, nested)),
        ("flags", 9, array(7, 3, [0, 1, 0])),
    ])?;
    // The byte array fits this budget in its native representation; a per-item
    // metadata enum for 5000 values would exceed the whole budget.
    let model = artifact.open(16_384)?;
    let metadata = model.metadata();
    assert!(
        matches!(&metadata["u8s"], MetadataValue::Array(MetadataArray::U8(values))
        if values.len() == 5000 && values[4999] == u8::MAX)
    );
    assert_eq!(
        metadata["signed"],
        MetadataValue::Array(MetadataArray::I64(vec![i64::MIN, i64::MAX]))
    );
    assert_eq!(
        metadata["unsigned"],
        MetadataValue::Array(MetadataArray::U64(vec![0, u64::MAX]))
    );
    let Some(MetadataArray::F32(floats)) = metadata["floats"].as_array() else {
        return Err("F32 array lost its native representation".into());
    };
    assert_eq!(
        floats
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        values
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    );
    assert_eq!(
        metadata["strings"],
        MetadataValue::Array(MetadataArray::String(vec![
            "first".to_owned(),
            "λ".to_owned()
        ]))
    );
    assert_eq!(
        metadata["nested"],
        MetadataValue::Array(MetadataArray::Array(vec![
            MetadataArray::I16(vec![i16::MIN, i16::MAX]),
            MetadataArray::I16(Vec::new())
        ]))
    );
    assert_eq!(
        metadata["flags"],
        MetadataValue::Array(MetadataArray::Bool(vec![false, true, false]))
    );
    let charged = model.retained_bytes();
    assert!(charged < 16_384);
    drop(model);
    assert_eq!(artifact.open(charged)?.retained_bytes(), charged);
    assert!(artifact.open(charged - 1).is_err());
    Ok(())
}

#[test]
fn typed_array_budget_is_checked_before_reservation_and_payload_reads() -> Result<()> {
    // The truncated payload is deliberate. A retained-size failure must occur
    // before trying to allocate or read this declared two-million-item array.
    let artifact = Artifact::new(&[("huge", 9, array(12, 2_000_000, []))])?;
    let Err(error) = artifact.open(1024) else {
        return Err("over-budget array was accepted".into());
    };
    assert!(error.to_string().contains("exceeds memory budget"));
    Ok(())
}

#[test]
fn typed_retention_rejects_nonfinite_values_invalid_booleans_and_excessive_nesting() -> Result<()> {
    for (kind, payload) in [
        (6, f32::NAN.to_le_bytes().to_vec()),
        (12, f64::INFINITY.to_le_bytes().to_vec()),
        (7, vec![2]),
        (9, array(6, 1, f32::NEG_INFINITY.to_le_bytes())),
        (9, array(7, 1, [2])),
    ] {
        assert!(
            Artifact::new(&[("invalid", kind, payload)])?
                .open(4096)
                .is_err()
        );
    }
    let mut nested = array(0, 1, [0]);
    for _ in 0..4 {
        nested = array(9, 1, nested);
    }
    assert!(Artifact::new(&[("nested", 9, nested)])?.open(4096).is_err());
    Ok(())
}

#[cfg(feature = "report")]
#[test]
fn report_schema_preserves_short_f32_decimals_and_array_summaries() -> Result<()> {
    let artifact = Artifact::new(&[
        ("f32", 6, 0.1_f32.to_le_bytes().to_vec()),
        ("f64", 12, f64::from(0.1_f32).to_le_bytes().to_vec()),
        ("u64", 10, u64::MAX.to_le_bytes().to_vec()),
        ("i64", 11, i64::MIN.to_le_bytes().to_vec()),
        (
            "floats",
            9,
            array(6, 2, [0.1_f32, 0.2].into_iter().flat_map(f32::to_le_bytes)),
        ),
        ("strings", 9, array(8, 1, text("token")?)),
        ("large", 9, array(0, 4097, vec![0; 4097])),
    ])?;
    let report = artifact.report()?;
    assert_eq!(report["SchemaVersion"], 1);
    assert_eq!(report["Scalars"]["f32"], serde_json::json!(0.1));
    assert_eq!(
        report["Scalars"]["f64"],
        serde_json::json!(f64::from(0.1_f32))
    );
    assert_eq!(report["Scalars"]["u64"], serde_json::json!(u64::MAX));
    assert_eq!(report["Scalars"]["i64"], serde_json::json!(i64::MIN));
    assert_eq!(report["Arrays"]["floats"], serde_json::json!([0.1, 0.2]));
    assert_eq!(
        report["Arrays"]["strings"],
        serde_json::json!({"ElementTypeId":8,"Count":1})
    );
    assert_eq!(
        report["Arrays"]["large"],
        serde_json::json!({"ElementTypeId":0,"Count":4097})
    );
    assert_eq!(report["TensorCount"], 0);
    assert_eq!(report["TensorPayloadRead"], false);
    Ok(())
}

#[test]
fn architecture_count_conversion_uses_native_floats_and_existing_rounding_rules() -> Result<()> {
    for (kind, payload) in [
        (7, vec![0]),
        (8, text(" \t-000\r\n")?),
        (8, text("+000")?),
        (6, (-0.5_f32).to_le_bytes().to_vec()),
        (12, (-0.0_f64).to_le_bytes().to_vec()),
    ] {
        assert!(
            Artifact::new(&[("synthetic.block_count", kind, payload)])?
                .open(4096)
                .is_ok()
        );
    }
    // 2.5 rounds to 2, whereas 3.5 rounds to 4.
    for (count, accepted) in [(2.5_f32, false), (3.5_f32, true)] {
        let artifact = Artifact::new(&[
            ("synthetic.block_count", 6, count.to_le_bytes().to_vec()),
            (
                "synthetic.nextn_predict_layers",
                4,
                3_u32.to_le_bytes().to_vec(),
            ),
        ])?;
        assert_eq!(artifact.open(4096).is_ok(), accepted);
    }
    for (kind, payload) in [
        (11, (-1_i64).to_le_bytes().to_vec()),
        (12, 18_446_744_073_709_551_616.0_f64.to_le_bytes().to_vec()),
    ] {
        assert!(
            Artifact::new(&[("synthetic.block_count", kind, payload)])?
                .open(4096)
                .is_err()
        );
    }
    Ok(())
}

#[test]
fn verified_model_rejects_trailing_bytes_gaps_and_dirty_padding() -> Result<()> {
    let dir = ScratchDirectory::new()?;
    let build = |tensors: &[(&str, &[u64], u32, u64)],
                 extra_tail: &[u8],
                 dirty_header_pad: bool|
     -> Result<Vec<u8>> {
        let mut bytes = 0x4655_4747_u32.to_le_bytes().to_vec();
        bytes.extend(3_u32.to_le_bytes());
        bytes.extend(u64::try_from(tensors.len())?.to_le_bytes());
        bytes.extend(1_u64.to_le_bytes());
        bytes.extend(text("general.architecture")?);
        bytes.extend(8_u32.to_le_bytes());
        bytes.extend(text("qwen35")?);
        for &(name, dims, kind, offset) in tensors {
            bytes.extend(text(name)?);
            bytes.extend(u32::try_from(dims.len())?.to_le_bytes());
            for &d in dims {
                bytes.extend(d.to_le_bytes());
            }
            bytes.extend(kind.to_le_bytes());
            bytes.extend(offset.to_le_bytes());
        }
        let header_end = bytes.len();
        let data_start = header_end.next_multiple_of(32);
        bytes.resize(data_start, 0);
        if dirty_header_pad && data_start > header_end {
            bytes[header_end] = 0x7E;
        }
        if let Some(&(_, dims, _, offset)) = tensors.last() {
            let elems: u64 = dims.iter().product();
            let last_end = usize::try_from(offset)? + usize::try_from(elems)? * 4;
            bytes.resize(data_start + last_end, 0);
        }
        bytes.extend_from_slice(extra_tail);
        Ok(bytes)
    };
    let check_err = |name: &str, bytes: &[u8]| -> Result<()> {
        let path = dir.path().join(name);
        fs::write(&path, bytes)?;
        let len = u64::try_from(bytes.len())?;
        let hash = const_hex::encode(bonsai_native_hash::hash_bytes(bytes)?);
        assert!(
            VerifiedModel::open(&path, "Stock", len, &hash, 16_384).is_err(),
            "expected VerifiedModel::open to reject {name}"
        );
        #[cfg(feature = "report")]
        assert!(
            bonsai_gguf::inspect(&path, "Stock", false, len, &hash).is_err(),
            "expected inspect to reject {name}"
        );
        Ok(())
    };

    // Valid exact and zero-padded-to-alignment GGUFs succeed.
    let exact = build(&[("w", &[1], 0, 0)], &[], false)?;
    let exact_path = dir.path().join("exact.gguf");
    fs::write(&exact_path, &exact)?;
    let exact_hash = const_hex::encode(bonsai_native_hash::hash_bytes(&exact)?);
    let _ = VerifiedModel::open(
        &exact_path,
        "Stock",
        u64::try_from(exact.len())?,
        &exact_hash,
        16_384,
    )?;

    let zero_padded = build(&[("w", &[1], 0, 0)], &[0_u8; 28], false)?;
    let padded_path = dir.path().join("padded.gguf");
    fs::write(&padded_path, &zero_padded)?;
    let padded_hash = const_hex::encode(bonsai_native_hash::hash_bytes(&zero_padded)?);
    let _ = VerifiedModel::open(
        &padded_path,
        "Stock",
        u64::try_from(zero_padded.len())?,
        &padded_hash,
        16_384,
    )?;

    // Reject trailing bytes (>= alignment), non-zero tail pad byte, dirty header pad, and gap.
    check_err(
        "trailing-rat.gguf",
        &build(
            &[("w", &[1], 0, 0)],
            b"MZ_FAKE_RAT_LONGER_THAN_32_BYTES_012345",
            false,
        )?,
    )?;
    check_err(
        "dirty-tail.gguf",
        &build(&[("w", &[1], 0, 0)], &[0, 0, 0xCC], false)?,
    )?;
    check_err(
        "dirty-header-pad.gguf",
        &build(&[("w", &[1], 0, 0)], &[], true)?,
    )?;
    check_err(
        "gap.gguf",
        &build(&[("a", &[1], 0, 0), ("b", &[1], 0, 64)], &[], false)?,
    )?;

    dir.close()?;
    Ok(())
}

#[test]
fn verified_model_tight_layout_covers_empty_tensors_first_offset_mid_pad_and_multichunk()
-> Result<()> {
    let dir = ScratchDirectory::new()?;
    let build_aligned = |alignment: u32,
                         tensors: &[(&str, &[u64], u32, u64)],
                         extra_tail: &[u8]|
     -> Result<(Vec<u8>, usize)> {
        let align_usize = usize::try_from(alignment)?;
        let mut bytes = 0x4655_4747_u32.to_le_bytes().to_vec();
        bytes.extend(3_u32.to_le_bytes());
        bytes.extend(u64::try_from(tensors.len())?.to_le_bytes());
        let kv_count = if alignment == 32 { 1_u64 } else { 2_u64 };
        bytes.extend(kv_count.to_le_bytes());
        bytes.extend(text("general.architecture")?);
        bytes.extend(8_u32.to_le_bytes());
        bytes.extend(text("qwen35")?);
        if alignment != 32 {
            bytes.extend(text("general.alignment")?);
            bytes.extend(4_u32.to_le_bytes());
            bytes.extend(alignment.to_le_bytes());
        }
        for &(name, dims, kind, offset) in tensors {
            bytes.extend(text(name)?);
            bytes.extend(u32::try_from(dims.len())?.to_le_bytes());
            for &d in dims {
                bytes.extend(d.to_le_bytes());
            }
            bytes.extend(kind.to_le_bytes());
            bytes.extend(offset.to_le_bytes());
        }
        let data_start = if tensors.is_empty() {
            bytes.len()
        } else {
            bytes.len().next_multiple_of(align_usize)
        };
        bytes.resize(data_start, 0);
        if let Some(&(_, dims, _, offset)) = tensors.last() {
            let elems: u64 = dims.iter().product();
            let last_end = usize::try_from(offset)? + usize::try_from(elems)? * 4;
            bytes.resize(data_start + last_end, 0);
        }
        bytes.extend_from_slice(extra_tail);
        Ok((bytes, data_start))
    };
    let check_ok = |name: &str, bytes: &[u8]| -> Result<()> {
        let path = dir.path().join(name);
        fs::write(&path, bytes)?;
        let len = u64::try_from(bytes.len())?;
        let hash = const_hex::encode(bonsai_native_hash::hash_bytes(bytes)?);
        let _ = VerifiedModel::open(&path, "Stock", len, &hash, 16_384)?;
        Ok(())
    };
    let check_err = |name: &str, bytes: &[u8]| -> Result<()> {
        let path = dir.path().join(name);
        fs::write(&path, bytes)?;
        let len = u64::try_from(bytes.len())?;
        let hash = const_hex::encode(bonsai_native_hash::hash_bytes(bytes)?);
        assert!(
            VerifiedModel::open(&path, "Stock", len, &hash, 16_384).is_err(),
            "expected VerifiedModel::open to reject {name}"
        );
        #[cfg(feature = "report")]
        assert!(
            bonsai_gguf::inspect(&path, "Stock", false, len, &hash).is_err(),
            "expected inspect to reject {name}"
        );
        Ok(())
    };

    // Empty-tensor GGUF: exact header and zero-padded-to-alignment succeed; dirty/trailing fail.
    let (empty_exact, header_end) = build_aligned(32, &[], &[])?;
    check_ok("empty-exact.gguf", &empty_exact)?;
    let align_pad = header_end.next_multiple_of(32) - header_end;
    assert!(align_pad > 0);
    let (empty_padded, _) = build_aligned(32, &[], &vec![0_u8; align_pad])?;
    check_ok("empty-padded.gguf", &empty_padded)?;
    let mut empty_dirty = empty_padded.clone();
    let dirty_pos = empty_dirty.len() - 1;
    empty_dirty[dirty_pos] = 0x11;
    check_err("empty-dirty.gguf", &empty_dirty)?;
    let mut empty_trailing = empty_padded;
    empty_trailing.push(0);
    check_err("empty-trailing.gguf", &empty_trailing)?;

    // Non-zero first tensor offset is rejected.
    let (shifted_first, _) = build_aligned(32, &[("w", &[1], 0, 32)], &[])?;
    check_err("shifted-first.gguf", &shifted_first)?;

    // Inter-tensor zero padding succeeds, dirty mid padding fails.
    let (two_clean, two_data_start) =
        build_aligned(32, &[("a", &[1], 0, 0), ("b", &[1], 0, 32)], &[])?;
    check_ok("two-clean.gguf", &two_clean)?;
    let mut two_dirty = two_clean;
    two_dirty[two_data_start + 15] = 0x55;
    check_err("two-dirty-mid.gguf", &two_dirty)?;

    // Multi-chunk verify_zero_range (> 4096 bytes) via 8192-byte alignment.
    let (wide_clean, wide_data_start) =
        build_aligned(8192, &[("a", &[1], 0, 0), ("b", &[1], 0, 8192)], &[])?;
    check_ok("wide-clean.gguf", &wide_clean)?;
    let mut wide_dirty = wide_clean;
    wide_dirty[wide_data_start + 5000] = 0x7F;
    check_err("wide-dirty-second-chunk.gguf", &wide_dirty)?;

    dir.close()?;
    Ok(())
}
