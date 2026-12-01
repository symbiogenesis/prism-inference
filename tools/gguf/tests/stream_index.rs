//! Integration tests for bounded cancellable `Read + Seek` GGUF index parsing.
#![expect(
    clippy::unwrap_used,
    reason = "Integration tests construct synthetic GGUF streams and assert expected fields."
)]

use std::io::{self, Cursor};

use bonsai_gguf::{
    IndexPolicy, IndexValue, MetadataArray, MetadataValue, ParsedIndex, read_index,
    read_index_cancellable,
};

#[cfg(all(windows, target_pointer_width = "64"))]
mod support;

fn push_bytes_str(out: &mut Vec<u8>, bytes: &[u8]) {
    out.extend_from_slice(&u64::try_from(bytes.len()).unwrap().to_le_bytes());
    out.extend_from_slice(bytes);
}

fn kv_u32(val: u32) -> Vec<u8> {
    [4_u32.to_le_bytes().as_slice(), &val.to_le_bytes()].concat()
}

fn kv_i32(val: i32) -> Vec<u8> {
    [5_u32.to_le_bytes().as_slice(), &val.to_le_bytes()].concat()
}

fn kv_bool(val: u8) -> Vec<u8> {
    [7_u32.to_le_bytes().as_slice(), &[val]].concat()
}

fn kv_str_array(items: &[&[u8]]) -> Vec<u8> {
    let mut out = [9_u32.to_le_bytes(), 8_u32.to_le_bytes()].concat();
    out.extend_from_slice(&u64::try_from(items.len()).unwrap().to_le_bytes());
    for item in items {
        push_bytes_str(&mut out, item);
    }
    out
}

fn kv_i32_array(items: &[i32]) -> Vec<u8> {
    let mut out = [9_u32.to_le_bytes(), 5_u32.to_le_bytes()].concat();
    out.extend_from_slice(&u64::try_from(items.len()).unwrap().to_le_bytes());
    for &item in items {
        out.extend_from_slice(&item.to_le_bytes());
    }
    out
}

fn build_gguf(
    version: u32,
    alignment: usize,
    kv: &[(&[u8], Vec<u8>)],
    tensors: &[(&[u8], &[u64], u32, u64)],
    data_bytes: usize,
) -> Vec<u8> {
    let mut out = b"GGUF".to_vec();
    out.extend_from_slice(&version.to_le_bytes());
    out.extend_from_slice(&u64::try_from(tensors.len()).unwrap().to_le_bytes());
    out.extend_from_slice(&u64::try_from(kv.len()).unwrap().to_le_bytes());
    for (k, v) in kv {
        push_bytes_str(&mut out, k);
        out.extend_from_slice(v);
    }
    for &(name, shape, kind, offset) in tensors {
        push_bytes_str(&mut out, name);
        out.extend_from_slice(&u32::try_from(shape.len()).unwrap().to_le_bytes());
        for &dim in shape {
            out.extend_from_slice(&dim.to_le_bytes());
        }
        out.extend_from_slice(&kind.to_le_bytes());
        out.extend_from_slice(&offset.to_le_bytes());
    }
    if !tensors.is_empty() {
        out.resize(out.len().next_multiple_of(alignment) + data_bytes, 0);
    }
    out
}

#[cfg(all(windows, target_pointer_width = "64"))]
#[allow(
    unsafe_code,
    reason = "The Windows fixture must be marked sparse before extending it."
)]
fn mark_sparse(file: &std::fs::File) -> io::Result<()> {
    use std::os::windows::io::AsRawHandle;
    use std::ptr::{null, null_mut};
    use windows_sys::Win32::System::IO::DeviceIoControl;
    use windows_sys::Win32::System::Ioctl::FSCTL_SET_SPARSE;

    let mut returned = 0;
    // SAFETY: The fixture's handle is open for synchronous writing. This
    // control needs no buffers to enable sparsity, and `returned` stays writable.
    if unsafe {
        DeviceIoControl(
            file.as_raw_handle(),
            FSCTL_SET_SPARSE,
            null(),
            0,
            null_mut(),
            0,
            &raw mut returned,
            null_mut(),
        )
    } == 0
    {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(all(windows, target_pointer_width = "64"))]
#[test]
fn stream_index_reads_sparse_gguf_across_four_gib() -> io::Result<()> {
    use std::fs::{File, OpenOptions};
    use std::io::{Read, Seek, SeekFrom, Write};

    use bonsai_native_hash::mmap::MappedReadOnlyFile;

    const FOUR_GIB: u64 = 1 << 32;
    const DATA_START: u64 = 160;
    const CROSSING_START: u64 = FOUR_GIB - 32;

    let mut crossing = [0x3C_u8; 256];
    crossing[31] = 0x21;
    crossing[32] = 0x43;
    let after = [0x42_u8; 32];
    let crossing_bytes = u64::try_from(crossing.len()).unwrap();
    let after_bytes = u64::try_from(after.len()).unwrap();
    let after_start = CROSSING_START + crossing_bytes;
    let file_bytes = after_start + after_bytes;

    // A real preceding tensor fills the logical span without relaxing GGUF's
    // tight-layout rule. Its all-zero payload occupies a sparse hole.
    let header = build_gguf(
        3,
        32,
        &[],
        &[
            (b"padding", &[(CROSSING_START - DATA_START) / 4], 0, 0),
            (
                b"crossing",
                &[crossing_bytes / 4],
                0,
                CROSSING_START - DATA_START,
            ),
            (b"after", &[after_bytes / 4], 0, after_start - DATA_START),
        ],
        0,
    );
    assert_eq!(u64::try_from(header.len()).unwrap(), DATA_START);
    let scratch = support::ScratchDirectory::new()?;
    let path = scratch.path().join("offset-boundary.gguf");
    let mut fixture = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)?;
    mark_sparse(&fixture)?;
    fixture.set_len(file_bytes)?;
    fixture.write_all(&header)?;
    fixture.seek(SeekFrom::Start(CROSSING_START))?;
    fixture.write_all(&crossing)?;
    fixture.write_all(&after)?;
    drop(fixture);

    let mut file = File::open(&path)?;
    let actual_bytes = file.metadata()?.len();
    assert_eq!(actual_bytes, file_bytes);
    let policy = IndexPolicy::new();
    let index = read_index(&mut file, actual_bytes, &policy)?;
    assert_eq!(index.data_offset, DATA_START);
    let map = MappedReadOnlyFile::try_map(&file, actual_bytes)?.ok_or_else(|| {
        io::Error::other("native Windows mapping unavailable for sparse GGUF fixture")
    })?;
    for (name, absolute_offset, expected) in [
        ("crossing", CROSSING_START, crossing.as_slice()),
        ("after", after_start, after.as_slice()),
    ] {
        let tensor = &index.tensors[name];
        assert_eq!(tensor.relative_offset, absolute_offset - DATA_START);
        assert_eq!(tensor.offset, absolute_offset);
        let len = usize::try_from(tensor.bytes).unwrap();
        assert_eq!(len, expected.len());
        let mapped = map.slice(usize::try_from(tensor.offset).unwrap(), len)?;
        let mut buffered = vec![0_u8; len];
        file.seek(SeekFrom::Start(tensor.offset))?;
        file.read_exact(&mut buffered)?;
        assert_eq!(buffered, expected);
        assert_eq!(mapped.as_slice(), expected);
    }
    drop((map, file));

    let mut truncated = OpenOptions::new().read(true).write(true).open(&path)?;
    truncated.set_len(file_bytes - 1)?;
    let actual_bytes = truncated.metadata()?.len();
    assert_eq!(actual_bytes, file_bytes - 1);
    let error = read_index(&mut truncated, actual_bytes, &policy).unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    drop(truncated);
    scratch.close()
}

const fn asr_policy<'a>() -> IndexPolicy<'a> {
    IndexPolicy {
        allow_v2: false,
        allow_zero_tensors: false,
        allow_zero_metadata: false,
        max_file_bytes: 8 * 1024 * 1024 * 1024,
        max_tensors: 8192,
        max_metadata: 65_536,
        metadata_budget: 64 * 1024 * 1024,
        max_key_bytes: 1024,
        max_string_bytes: 65_536,
        max_array_string_bytes: 4096,
        max_retained_string_array_bytes: None,
        max_array_items: 262_144,
        max_alignment: 4096,
        allow_positive_i32_alignment: false,
        reject_nonfinite_floats: false,
        reject_interior_nul_keys: true,
        reject_interior_nul_strings: false,
        kv_overhead_bytes: 128,
        string_overhead_bytes: 32,
        tensor_overhead_bytes: 512,
        charge_string_array_slots: true,
        charge_skipped_scalar_arrays: true,
        prism_dialect: false,
        allowed_tensor_types: Some(&[0, 1, 2, 3, 6, 7, 8, 12, 13, 14, 30]),
        ..IndexPolicy::new()
    }
}

fn tts_retain(key: &str) -> bool {
    matches!(key, "tokenizer.ggml.tokens" | "tokenizer.ggml.merges")
}

const fn tts_scalar_array(_key: &str, element_type_id: u32) -> bool {
    matches!(element_type_id, 4 | 5)
}

fn tts_policy<'a>() -> IndexPolicy<'a> {
    IndexPolicy {
        allow_v2: true,
        allow_zero_tensors: false,
        allow_zero_metadata: true,
        max_file_bytes: 16 * 1024 * 1024 * 1024,
        max_tensors: 131_072,
        max_metadata: 131_072,
        metadata_budget: 128 * 1024 * 1024,
        max_key_bytes: 65_536,
        max_string_bytes: 16 * 1024 * 1024,
        max_array_string_bytes: 16 * 1024 * 1024,
        max_retained_string_array_bytes: Some(64 * 1024 * 1024),
        max_array_items: 1_000_000,
        max_alignment: 1_048_576,
        allow_positive_i32_alignment: true,
        reject_nonfinite_floats: true,
        reject_interior_nul_keys: true,
        reject_interior_nul_strings: true,
        kv_overhead_bytes: 0,
        string_overhead_bytes: 0,
        tensor_overhead_bytes: 0,
        charge_string_array_slots: false,
        charge_skipped_scalar_arrays: false,
        prism_dialect: false,
        allowed_tensor_types: Some(&[0, 1, 8, 12, 14]),
        retain_string_array: tts_retain,
        retain_scalar_array: tts_scalar_array,
    }
}

#[test]
fn stream_index_preserves_precancelled_cursor_and_recovers_after_interruption() -> io::Result<()> {
    let mut source = Cursor::new(vec![0_u8; 32]);
    source.set_position(7);
    let policy = asr_policy();
    let err = read_index_cancellable(&mut source, 32, &policy, &mut || true).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::Interrupted);
    assert_eq!(source.position(), 7);

    let tokens = vec![b"literal".as_slice(); 200];
    let bytes = build_gguf(
        3,
        32,
        &[(b"tokens", kv_str_array(&tokens))],
        &[(b"weight", &[1], 0, 0)],
        4,
    );
    let len = u64::try_from(bytes.len()).unwrap();
    let mut stream = Cursor::new(bytes);
    let mut polls = 0_usize;
    let interrupted = read_index_cancellable(&mut stream, len, &policy, &mut || {
        polls += 1;
        polls == 50
    })
    .unwrap_err();
    assert_eq!(interrupted.kind(), io::ErrorKind::Interrupted);
    assert_eq!(polls, 50);

    let parsed: ParsedIndex = read_index(&mut stream, len, &policy)?;
    assert_eq!(parsed.tensors["weight"].bytes, 4);
    assert!(matches!(
        parsed.metadata.get("tokens").and_then(IndexValue::as_metadata),
        Some(MetadataValue::Array(MetadataArray::String(items))) if items.len() == 200
    ));
    Ok(())
}

#[test]
fn stream_index_validates_layout_skips_arrays_and_enforces_budgets() -> io::Result<()> {
    let bytes = build_gguf(
        3,
        32,
        &[
            (b"unrelated", kv_u32(7)),
            (b"skipped_i32", kv_i32_array(&[1, 2, 3, 4])),
        ],
        &[(b"q8", &[32, 2], 8, 32), (b"f32", &[3], 0, 0)],
        100,
    );
    let policy = asr_policy();
    let parsed = read_index(
        &mut Cursor::new(&bytes),
        u64::try_from(bytes.len()).unwrap(),
        &policy,
    )?;
    assert_eq!(parsed.tensors["q8"].bytes, 68);
    assert_eq!(parsed.tensors["f32"].bytes, 12);
    assert_eq!(
        parsed.tensors["q8"].offset - parsed.tensors["f32"].offset,
        32
    );
    assert_eq!(parsed.metadata["skipped_i32"].skipped_array(), Some((5, 4)));

    // Charges empty string arrays and skipped scalar arrays against remaining_budget.
    let small_budget = IndexPolicy {
        metadata_budget: 63,
        allow_zero_metadata: true,
        ..asr_policy()
    };
    let empty_strs = build_gguf(
        3,
        32,
        &[(b"t", kv_str_array(&[b"", b""]))],
        &[(b"w", &[1], 0, 0)],
        4,
    );
    assert!(
        read_index(
            &mut Cursor::new(&empty_strs),
            u64::try_from(empty_strs.len()).unwrap(),
            &small_budget
        )
        .is_err()
    );

    // Rejects overlapping, unaligned, truncated, fractional, disallowed type, duplicate key, nested array.
    for bad in [
        build_gguf(
            3,
            32,
            &[(b"k", kv_u32(1))],
            &[(b"a", &[2], 0, 0), (b"b", &[32], 8, 0)],
            100,
        ),
        build_gguf(3, 32, &[(b"k", kv_u32(1))], &[(b"b", &[32], 8, 1)], 100),
        build_gguf(3, 32, &[(b"k", kv_u32(1))], &[(b"b", &[32], 8, 32)], 65),
        build_gguf(3, 32, &[(b"k", kv_u32(1))], &[(b"b", &[31], 8, 32)], 100),
        build_gguf(3, 32, &[(b"k", kv_u32(1))], &[(b"b", &[128], 142, 0)], 100),
        build_gguf(
            3,
            32,
            &[(b"k", kv_u32(1)), (b"k", kv_u32(2))],
            &[(b"w", &[1], 0, 0)],
            4,
        ),
        build_gguf(
            3,
            32,
            &[(
                b"nested",
                [
                    9_u32.to_le_bytes().as_slice(),
                    &9_u32.to_le_bytes(),
                    &0_u64.to_le_bytes(),
                ]
                .concat(),
            )],
            &[(b"w", &[1], 0, 0)],
            4,
        ),
    ] {
        assert!(
            read_index(
                &mut Cursor::new(&bad),
                u64::try_from(bad.len()).unwrap(),
                &policy
            )
            .is_err()
        );
    }
    Ok(())
}

#[test]
fn stream_index_tts_policy_retains_selectively_and_validates_skipped_values() -> io::Result<()> {
    let policy = tts_policy();
    let tokens = kv_str_array(&[b"alpha", b"beta"]);
    let ignored = kv_str_array(&[b"ignored"]);
    let i32_arr = kv_i32_array(&[8, 5, 4, 3]);
    let g2 = build_gguf(
        2,
        1_048_576,
        &[
            (b"general.alignment", kv_i32(1_048_576)),
            (b"tokenizer.ggml.tokens", tokens),
            (b"other.strings", ignored),
            (b"codec.rates", i32_arr),
            (b"flag", kv_bool(1)),
        ],
        &[(b"w", &[1], 0, 0)],
        4,
    );
    let parsed = read_index(
        &mut Cursor::new(&g2),
        u64::try_from(g2.len()).unwrap(),
        &policy,
    )?;
    assert_eq!(parsed.version, 2);
    assert_eq!(parsed.alignment, 1_048_576);
    assert_eq!(
        parsed.metadata["other.strings"].skipped_array(),
        Some((8, 1))
    );
    assert!(matches!(
        parsed.metadata["tokenizer.ggml.tokens"].as_metadata(),
        Some(MetadataValue::Array(MetadataArray::String(v))) if v == &["alpha", "beta"]
    ));
    assert!(matches!(
        parsed.metadata["codec.rates"].as_metadata(),
        Some(MetadataValue::Array(MetadataArray::I32(v))) if v == &[8, 5, 4, 3]
    ));

    // Skipped string arrays still reject interior NUL and invalid UTF-8.
    for bad_item in [b"bad\0nul".as_slice(), b"\xfe\xff".as_slice()] {
        let bad = build_gguf(
            3,
            32,
            &[(b"other.strings", kv_str_array(&[bad_item]))],
            &[(b"w", &[1], 0, 0)],
            4,
        );
        assert!(
            read_index(
                &mut Cursor::new(&bad),
                u64::try_from(bad.len()).unwrap(),
                &policy
            )
            .is_err()
        );
    }
    Ok(())
}

#[test]
fn stream_index_rejects_bad_booleans_alignment_and_zero_tensors() -> io::Result<()> {
    let policy = tts_policy();
    // Bad booleans (scalar and skipped array) and invalid alignment are rejected.
    let bad_bool_arr = [
        9_u32.to_le_bytes().as_slice(),
        &7_u32.to_le_bytes(),
        &2_u64.to_le_bytes(),
        &[0_u8, 255],
    ]
    .concat();
    for bad in [
        build_gguf(3, 32, &[(b"flag", kv_bool(2))], &[(b"w", &[1], 0, 0)], 4),
        build_gguf(3, 32, &[(b"flags", bad_bool_arr)], &[(b"w", &[1], 0, 0)], 4),
        build_gguf(
            3,
            32,
            &[(b"general.alignment", kv_i32(-32))],
            &[(b"w", &[1], 0, 0)],
            4,
        ),
        build_gguf(
            3,
            32,
            &[(b"general.alignment", kv_u32(3))],
            &[(b"w", &[1], 0, 0)],
            4,
        ),
        build_gguf(
            3,
            32,
            &[(b"general.alignment", kv_u32(2_097_152))],
            &[(b"w", &[1], 0, 0)],
            4,
        ),
    ] {
        assert!(
            read_index(
                &mut Cursor::new(&bad),
                u64::try_from(bad.len()).unwrap(),
                &policy
            )
            .is_err()
        );
    }

    // 24-byte zero-tensor GGUF rejected by default, admitted with allow_zero_tensors.
    let zero_tensor = build_gguf(3, 32, &[], &[], 0);
    assert_eq!(zero_tensor.len(), 24);
    assert!(read_index(&mut Cursor::new(&zero_tensor), 24, &policy).is_err());
    let allow_zero = IndexPolicy {
        allow_zero_tensors: true,
        ..policy
    };
    let z = read_index(&mut Cursor::new(&zero_tensor), 24, &allow_zero)?;
    assert!(z.tensors.is_empty());
    assert_eq!(z.data_offset, 24);
    Ok(())
}

#[test]
fn read_index_cancellable_accepts_concrete_closure_and_dyn_callback() -> io::Result<()> {
    let bytes = build_gguf(3, 32, &[(b"k", kv_u32(1))], &[(b"weight", &[1], 0, 0)], 4);
    let len = u64::try_from(bytes.len()).unwrap();
    let policy = asr_policy();

    let mut concrete_polls = 0_usize;
    let parsed_concrete =
        read_index_cancellable(&mut Cursor::new(&bytes), len, &policy, &mut || {
            concrete_polls += 1;
            false
        })?;
    assert_eq!(parsed_concrete.tensors["weight"].bytes, 4);
    assert!(concrete_polls > 0);

    let mut dyn_polls = 0_usize;
    let mut dyn_cb = || {
        dyn_polls += 1;
        false
    };
    let cancel_dyn: &mut dyn FnMut() -> bool = &mut dyn_cb;
    let parsed_dyn = read_index_cancellable(&mut Cursor::new(&bytes), len, &policy, cancel_dyn)?;
    assert_eq!(parsed_dyn.tensors["weight"].bytes, 4);
    assert!(dyn_polls > 0);
    Ok(())
}

#[test]
fn stream_index_rejects_trailing_bytes_gaps_and_dirty_padding() {
    let policy = asr_policy();
    // Valid exact and alignment-padded streams succeed.
    let exact = build_gguf(3, 32, &[(b"k", kv_u32(1))], &[(b"w", &[1], 0, 0)], 4);
    assert!(
        read_index(
            &mut Cursor::new(&exact),
            u64::try_from(exact.len()).unwrap(),
            &policy
        )
        .is_ok()
    );

    let padded = build_gguf(3, 32, &[(b"k", kv_u32(1))], &[(b"w", &[1], 0, 0)], 32);
    assert!(
        read_index(
            &mut Cursor::new(&padded),
            u64::try_from(padded.len()).unwrap(),
            &policy
        )
        .is_ok()
    );

    // Non-zero byte in < alignment tail padding is rejected.
    let mut dirty_tail = padded.clone();
    let last = dirty_tail.len() - 1;
    dirty_tail[last] = 0xAA;
    assert!(
        read_index(
            &mut Cursor::new(&dirty_tail),
            u64::try_from(dirty_tail.len()).unwrap(),
            &policy
        )
        .is_err()
    );

    // Appended trailing payload past alignment boundary is rejected.
    let mut appended = padded;
    appended.extend_from_slice(b"MZ_RAT");
    assert!(
        read_index(
            &mut Cursor::new(&appended),
            u64::try_from(appended.len()).unwrap(),
            &policy
        )
        .is_err()
    );

    // Unreferenced inter-tensor gap (offset 64 instead of 32) is rejected.
    let gapped = build_gguf(
        3,
        32,
        &[(b"k", kv_u32(1))],
        &[(b"a", &[1], 0, 0), (b"b", &[1], 0, 64)],
        68,
    );
    assert!(
        read_index(
            &mut Cursor::new(&gapped),
            u64::try_from(gapped.len()).unwrap(),
            &policy
        )
        .is_err()
    );

    // Non-zero byte in header-to-data_offset padding is rejected.
    let mut dirty_header_pad = exact;
    let header_pad_pos = dirty_header_pad.len() - 4 - 1;
    dirty_header_pad[header_pad_pos] = 0x77;
    assert!(
        read_index(
            &mut Cursor::new(&dirty_header_pad),
            u64::try_from(dirty_header_pad.len()).unwrap(),
            &policy
        )
        .is_err()
    );

    // Non-zero byte in inter-tensor alignment padding is rejected.
    let mut dirty_mid = build_gguf(
        3,
        32,
        &[(b"k", kv_u32(1))],
        &[(b"a", &[1], 0, 0), (b"b", &[1], 0, 32)],
        36,
    );
    assert!(
        read_index(
            &mut Cursor::new(&dirty_mid),
            u64::try_from(dirty_mid.len()).unwrap(),
            &policy
        )
        .is_ok()
    );
    let mid_pad = dirty_mid.len() - 36 + 15;
    dirty_mid[mid_pad] = 0x5A;
    assert!(
        read_index(
            &mut Cursor::new(&dirty_mid),
            u64::try_from(dirty_mid.len()).unwrap(),
            &policy
        )
        .is_err()
    );
}

#[test]
fn stream_index_tight_layout_covers_empty_tensors_first_offset_multichunk_and_cancel() {
    let empty_policy = IndexPolicy {
        allow_zero_tensors: true,
        allow_zero_metadata: true,
        ..asr_policy()
    };
    let empty_exact = build_gguf(3, 32, &[], &[], 0);
    assert_eq!(empty_exact.len(), 24);
    assert!(read_index(&mut Cursor::new(&empty_exact), 24, &empty_policy).is_ok());

    let mut empty_padded = empty_exact;
    empty_padded.resize(32, 0);
    assert!(read_index(&mut Cursor::new(&empty_padded), 32, &empty_policy).is_ok());

    let mut empty_dirty = empty_padded.clone();
    empty_dirty[31] = 0x11;
    assert!(read_index(&mut Cursor::new(&empty_dirty), 32, &empty_policy).is_err());

    let mut empty_trailing = empty_padded;
    empty_trailing.push(0);
    assert!(read_index(&mut Cursor::new(&empty_trailing), 33, &empty_policy).is_err());

    // Non-zero first tensor offset is rejected.
    let shifted_first = build_gguf(3, 32, &[(b"k", kv_u32(1))], &[(b"w", &[1], 0, 32)], 36);
    assert!(
        read_index(
            &mut Cursor::new(&shifted_first),
            u64::try_from(shifted_first.len()).unwrap(),
            &asr_policy(),
        )
        .is_err()
    );

    // Multi-chunk verify_zero_range (> 4096 bytes) + cooperative cancellation inside verify_zero_range.
    let wide_policy = IndexPolicy {
        max_alignment: 8192,
        ..asr_policy()
    };
    let wide_clean = build_gguf(
        3,
        8192,
        &[(b"general.alignment", kv_u32(8192))],
        &[(b"a", &[1], 0, 0), (b"b", &[1], 0, 8192)],
        8196,
    );
    let wide_len = u64::try_from(wide_clean.len()).unwrap();
    let mut polls = 0_usize;
    assert!(
        read_index_cancellable(
            &mut Cursor::new(&wide_clean),
            wide_len,
            &wide_policy,
            &mut || {
                polls += 1;
                false
            }
        )
        .is_ok()
    );
    assert!(polls >= 6);

    let mut wide_dirty = wide_clean.clone();
    let second_chunk_pos = wide_dirty.len() - 8196 + 5000;
    wide_dirty[second_chunk_pos] = 0x5A;
    assert_eq!(
        read_index(&mut Cursor::new(&wide_dirty), wide_len, &wide_policy)
            .err()
            .map(|err| err.kind()),
        Some(io::ErrorKind::InvalidData)
    );

    let mut cancel_polls = 0_usize;
    let cancel_at = polls - 2;
    assert_eq!(
        read_index_cancellable(
            &mut Cursor::new(&wide_clean),
            wide_len,
            &wide_policy,
            &mut || {
                cancel_polls += 1;
                cancel_polls >= cancel_at
            }
        )
        .err()
        .map(|err| err.kind()),
        Some(io::ErrorKind::Interrupted)
    );
}
