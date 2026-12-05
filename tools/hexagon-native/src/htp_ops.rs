//! Signed `libggml-htp-v81.so` operation codes, pass flags and `kparams` solvers.
//!
//! All V1 layouts and solver formulas match `ggml-hexagon.dll` / `libggml-htp-v81.so`
//! from the signed package (`19cce6919992fdffd92e0ac152caaf1e2b8f254e`). V2 wire
//! IDs, guard sizes, `vrmpy` tile layouts, Rudin-Shapiro FWHT-32 constants, and
//! INT-HMX / GDN replay descriptors match upstream `ggml-org/llama.cpp` `ggml-hexagon 2.0`.

use crate::{Error, HMX_Q2_VTCM_REQUEST_BYTES};

/// Trailing DDR guard page appended to shared buffers so HVX `vmemu` tail loads
/// never overrun mapped host allocations (`ggml-org/llama.cpp` PR `#32582`).
pub const HTP_DDR_GUARD_BYTES: usize = 4096;

/// Trailing VTCM guard reserved at the end of usable Hexagon scratchpad memory so
/// full-width 128-byte HVX vector loads never cross physical VTCM boundaries.
pub const HTP_VTCM_GUARD_BYTES: u32 = 128;

/// Standard 2D tile row count (`N_rows = 32`) for packed Hexagon weight matrices.
pub const HTP_TENSOR_TILE_N_ROWS: usize = 32;

/// Packed column count per 2D tile for `HTP_TYPE_Q2_0` (`K_cols = 64`).
pub const HTP_TENSOR_TILE_K_Q2_0: usize = 64;

/// Packed column count per 2D tile for `HTP_TYPE_Q1_0` (`K_cols = 128`).
pub const HTP_TENSOR_TILE_K_Q1_0: usize = 128;

/// Byte size of one packed 32x64 `HTP_TYPE_Q2_0` tile (512B quants + 64B FP16 scales).
pub const HTP_TENSOR_TILE_SIZE_Q2_0: usize = 576;

/// Byte size of one packed 32x128 `HTP_TYPE_Q1_0` tile (512B quants + 64B FP16 scales).
pub const HTP_TENSOR_TILE_SIZE_Q1_0: usize = 576;

/// Rudin-Shapiro-32 sign sequence (`max |H_32(D)| = 8` vs `32`) used by online
/// FWHT-32 in `W8A8` INT-HMX matmul to avoid DC spikes on one-sided activations
/// (`ggml-org/llama.cpp` PR `#33347`).
pub const RUDIN_SHAPIRO_32_SIGNS: [i8; 32] = [
    1, 1, 1, -1, 1, 1, -1, 1, 1, 1, 1, -1, -1, -1, 1, -1, 1, 1, 1, -1, 1, 1, -1, 1, -1, -1, -1, 1,
    1, 1, -1, 1,
];

/// Compute a 4 KiB-aligned DDR allocation extent, optionally adding a trailing
/// 4 KiB guard page (`HTP_DDR_GUARD_BYTES`).
///
/// # Errors
/// Rejects arithmetic overflow.
pub fn padded_ddr_allocation_bytes(
    payload_bytes: usize,
    include_guard_page: bool,
) -> Result<usize, Error> {
    let aligned = payload_bytes
        .checked_add(HTP_DDR_GUARD_BYTES - 1)
        .map(|v| (v / HTP_DDR_GUARD_BYTES) * HTP_DDR_GUARD_BYTES)
        .ok_or(Error::Contract)?;
    if include_guard_page {
        aligned
            .checked_add(HTP_DDR_GUARD_BYTES)
            .ok_or(Error::Contract)
    } else {
        Ok(aligned)
    }
}

/// Wire ABI generation for `libggml-htp-v{73|81}.so`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HtpAbiVersion {
    /// Pinned `GenieX` `v0.10.0` (`19cce691`) wire opcodes and HVX/HMX-FP16 solvers.
    #[default]
    V1GenieX010,
    /// Source-only upstream `ggml-hexagon 2.0` wire definitions.
    V2Hexagon20,
}

impl HtpAbiVersion {
    pub(crate) const fn require_signed_native_q2(self) -> Result<(), Error> {
        match self {
            Self::V1GenieX010 => Ok(()),
            Self::V2Hexagon20 => Err(Error::Contract),
        }
    }
}

/// Matrix multiplication engine selector (`GGML_HEXAGON_MM_SELECT` + `FWHT32`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum HtpMatmulEngine {
    /// HVX vector kernels only (`MMSEL=1`).
    #[default]
    HvxOnly = 1,
    /// FP16 HMX matrix engine for `M > 4`, HVX fallback for `M <= 4` (`MMSEL=2`).
    HmxFp16 = 2,
    /// Hybrid `W8A8` integer HMX matrix engine for `M > 4`, HVX for `M <= 4` (`MMSEL=3`).
    HmxW8A8 = 3,
    /// `W8A8` integer HMX with online Rudin-Shapiro FWHT-32 rotation (`MMSEL=3, FWHT=1`).
    HmxW8A8Fwht32 = 4,
}

impl HtpMatmulEngine {
    /// Numeric engine selector ID.
    #[must_use]
    pub const fn id(self) -> u32 {
        match self {
            Self::HvxOnly => 1,
            Self::HmxFp16 => 2,
            Self::HmxW8A8 => 3,
            Self::HmxW8A8Fwht32 => 4,
        }
    }
}

/// Element / quantization types recognized on the HTP tensor wire descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum HtpTensorType {
    /// 32-bit IEEE float (`HTP_TYPE_F32 = 0`).
    F32 = 0,
    /// 16-bit IEEE float (`HTP_TYPE_F16 = 1`).
    F16 = 1,
    /// 4-bit block-32 symmetric quant (`HTP_TYPE_Q4_0 = 2`).
    Q4_0 = 2,
    /// 8-bit block-32 symmetric quant (`HTP_TYPE_Q8_0 = 8`).
    Q8_0 = 8,
    /// 1-bit block-128 quant (`HTP_TYPE_Q1_0 = 41`).
    Q1_0 = 41,
    /// 2-bit block-64 quant (`HTP_TYPE_Q2_0 = 42`).
    Q2_0 = 42,
    /// 8-bit FP8 E4M3 (`HTP_TYPE_F8_E4M3 = 43`).
    F8E4M3 = 43,
}

impl HtpTensorType {
    /// Raw 32-bit type identifier written at offset `16` of `htp_tensor`.
    #[must_use]
    pub const fn id(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q8_0 => 8,
            Self::Q1_0 => 41,
            Self::Q2_0 => 42,
            Self::F8E4M3 => 43,
        }
    }
}

/// Operation codes supported by the signed `libggml-htp-v81.so` CDSP binary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HtpOpCode {
    /// Elementwise multiplication (`HTP_OP_MUL`).
    Mul,
    /// Elementwise addition (`HTP_OP_ADD`).
    Add,
    /// Elementwise subtraction (`HTP_OP_SUB`).
    Sub,
    /// Elementwise division (`HTP_OP_DIV`).
    Div,
    /// Matrix multiplication (`HTP_OP_MUL_MAT`).
    MulMat,
    /// Matrix multiplication with bias/residual addition (`HTP_OP_MUL_MAT_ADD`).
    MulMatAdd,
    /// Root-mean-square layer normalization (`HTP_OP_RMS_NORM`).
    RmsNorm,
    /// Fused root-mean-square normalization and scale multiply (`HTP_OP_RMS_NORM_MUL`).
    RmsNormMul,
    /// Fused RMS norm, scale multiply, and residual add (`HTP_OP_RMS_NORM_MUL_ADD`, V2 only).
    RmsNormMulAdd,
    /// Unary `SiLU` activation (`HTP_OP_UNARY_SILU`).
    UnarySilu,
    /// Gated Linear Unit with `SwiGLU` activation (`HTP_OP_GLU_SWIGLU`).
    GluSwiglu,
    /// Rotary position embedding (`HTP_OP_ROPE`).
    Rope,
    /// Extended `FlashAttention` (`HTP_OP_FLASH_ATTN_EXT`).
    FlashAttnExt,
    /// State-space causal 1D convolution (`HTP_OP_SSM_CONV`).
    SsmConv,
    /// Gated `DeltaNet` recurrent state update (`HTP_OP_GATED_DELTA_NET`).
    GatedDeltaNet,
    /// Fast Walsh-Hadamard transform (`HTP_OP_HADAMARD`).
    Hadamard,
    /// Fused multi-projection matrix multiplication and GLU activation (`HTP_OP_MUL_MAT_NX_GLU`, V2 only).
    MulMatNxGlu,
}

impl HtpOpCode {
    /// Raw 32-bit opcode for the pinned `GenieX` `v0.10.0` (`V1GenieX010`) wire layout,
    /// or `None` when the operation is V2-only (`RmsNormMulAdd`, `MulMatNxGlu`).
    #[must_use]
    pub const fn v1_id(self) -> Option<u32> {
        self.wire_id(HtpAbiVersion::V1GenieX010)
    }

    /// Raw 32-bit opcode for the selected [`HtpAbiVersion`] written at offset `0` of `htp_op_desc`.
    ///
    /// Returns `None` when the operation does not exist in that ABI generation.
    #[must_use]
    pub const fn wire_id(self, abi: HtpAbiVersion) -> Option<u32> {
        match abi {
            HtpAbiVersion::V1GenieX010 => match self {
                Self::Mul => Some(0),
                Self::Add => Some(1),
                Self::Sub => Some(2),
                Self::Div => Some(3),
                Self::MulMat => Some(4),
                Self::MulMatAdd => Some(8),
                Self::RmsNorm => Some(9),
                Self::RmsNormMul => Some(10),
                Self::UnarySilu => Some(11),
                Self::GluSwiglu => Some(22),
                Self::Rope => Some(28),
                Self::FlashAttnExt => Some(29),
                Self::SsmConv => Some(41),
                Self::GatedDeltaNet => Some(48),
                Self::Hadamard => Some(69),
                Self::RmsNormMulAdd | Self::MulMatNxGlu => None,
            },
            HtpAbiVersion::V2Hexagon20 => match self {
                Self::Mul => Some(0),
                Self::Add => Some(1),
                Self::Sub => Some(2),
                Self::Div => Some(3),
                Self::MulMat => Some(4),
                Self::MulMatAdd => Some(8),
                Self::RmsNorm => Some(9),
                Self::RmsNormMul => Some(10),
                Self::RmsNormMulAdd => Some(11),
                Self::UnarySilu => Some(12),
                Self::GluSwiglu => Some(23),
                Self::Rope => Some(29),
                Self::FlashAttnExt => Some(30),
                Self::SsmConv => Some(42),
                Self::GatedDeltaNet => Some(49),
                Self::Hadamard => Some(72),
                Self::MulMatNxGlu => Some(85),
            },
        }
    }
}

/// VTCM resident-chaining pass flags written at offset `4` of `htp_op_desc`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HtpOpPassFlags(u32);

impl HtpOpPassFlags {
    /// No VTCM residency chaining (`0`).
    pub const NONE: Self = Self(0);
    /// Keep `dst` in VTCM after this operation completes (`OP_PASS_KEEP_DST_IN_VTCM = 1`).
    pub const KEEP_DST_IN_VTCM: Self = Self(1);
    /// Read `src0` directly from VTCM (`OP_PASS_READ_SRC0_FROM_VTCM = 2`).
    pub const READ_SRC0_FROM_VTCM: Self = Self(2);
    /// Read `src1` directly from VTCM (`OP_PASS_READ_SRC1_FROM_VTCM = 4`).
    pub const READ_SRC1_FROM_VTCM: Self = Self(4);

    /// Combine two pass flag masks.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Raw 32-bit flags field for `htp_op_desc.flags`.
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.0
    }
}

/// Maximum unsigned byte stride representable in a standard 24-bit Hexagon DMA descriptor (`16 MiB - 1`).
///
/// Strides exceeding `0x00ff_ffff` require 64-bit DMA descriptors (`DMA64`, per `ggml-org/llama.cpp` PR `#31442`)
/// or must be rejected before 32-bit descriptor assembly to prevent silent upper-byte truncation.
pub const HTP_DMA32_MAX_STRIDE_BYTES: u32 = 0x00ff_ffff;

/// Returns `true` when `stride_bytes` exceeds the 24-bit stride limit of a 32-bit Hexagon DMA descriptor.
#[must_use]
#[expect(
    clippy::as_conversions,
    reason = "u32 -> u64 widening is lossless and const-compatible."
)]
pub const fn requires_dma64_stride(stride_bytes: u64) -> bool {
    stride_bytes > (HTP_DMA32_MAX_STRIDE_BYTES as u64)
}

fn dma32_aligned_f32_row_bytes(columns: u32) -> Result<u32, Error> {
    columns
        .checked_mul(4)
        .and_then(|bytes| bytes.checked_next_multiple_of(128))
        .filter(|&stride| !requires_dma64_stride(u64::from(stride)))
        .ok_or(Error::Contract)
}

/// Compute the 64-bit `(shift << 32) | magic` fast-division constant used by `htp_kparams_solve`.
#[must_use]
#[expect(
    clippy::as_conversions,
    reason = "u64::from(u32) is not yet usable in const fn on stable Rust; u32 -> u64 widening is lossless"
)]
pub const fn htp_fastdiv(divisor: u32) -> u64 {
    if divisor <= 1 {
        return 1;
    }
    let mut shift = 0_u32;
    while shift < 31 && (1_u32 << shift) < divisor {
        shift += 1;
    }
    let divisor_u64 = divisor as u64;
    let numerator = ((1_u64 << shift) - divisor_u64) << 32;
    let magic = (numerator / divisor_u64) + 1;
    ((shift as u64) << 32) | (magic & 0xffff_ffff)
}

/// Solve the 64-byte `kparams` block (`op_desc[72..136]`) for `HTP_OP_RMS_NORM` (`9`),
/// `HTP_OP_RMS_NORM_MUL` (`10`), `HTP_OP_UNARY_SILU` (`11`) and `HTP_OP_HADAMARD` (`69`)
/// using the active [`HtpArchProfile`](crate::HtpArchProfile).
///
/// # Errors
/// Rejects zero extents or configurations that exceed the profile's VTCM budget or DMA32 stride limits.
pub fn solve_unary_kparams_for_profile(
    profile: crate::HtpArchProfile,
    op: HtpOpCode,
    columns: u32,
    rows: u32,
    src1_rows: u32,
) -> Result<[u8; 64], Error> {
    if !matches!(
        op,
        HtpOpCode::RmsNorm
            | HtpOpCode::RmsNormMul
            | HtpOpCode::RmsNormMulAdd
            | HtpOpCode::UnarySilu
            | HtpOpCode::Hadamard
    ) || columns == 0
        || rows == 0
    {
        return Err(Error::Contract);
    }
    if op == HtpOpCode::Hadamard && (columns < 32 || !columns.is_power_of_two()) {
        return Err(Error::Contract);
    }
    let aligned_row = dma32_aligned_f32_row_bytes(columns)?;
    let n_threads = rows.clamp(1, profile.hvx_workers.max(1));
    let nrows_per_thread = rows.div_ceil(n_threads);
    let has_weight = matches!(op, HtpOpCode::RmsNormMul | HtpOpCode::RmsNormMulAdd);
    if has_weight && src1_rows == 0 {
        return Err(Error::Contract);
    }
    let bcast_src1 = u32::from(has_weight && src1_rows == 1);
    if op == HtpOpCode::RmsNormMulAdd && bcast_src1 == 0 {
        return Err(Error::Contract);
    }
    let buffers_per_row = match op {
        HtpOpCode::RmsNormMul if bcast_src1 == 0 => 3_u32,
        HtpOpCode::RmsNormMulAdd => 3_u32,
        _ => 2_u32,
    };
    let bcast_vtcm = if bcast_src1 != 0 { aligned_row } else { 0 };
    let per_thread_vtcm = aligned_row
        .checked_mul(buffers_per_row)
        .and_then(|bytes| bytes.checked_mul(nrows_per_thread))
        .and_then(|bytes| bytes.checked_mul(n_threads))
        .and_then(|bytes| bytes.checked_add(bcast_vtcm))
        .ok_or(Error::Contract)?;
    let vtcm_limit = profile
        .vtcm_bytes
        .min(HMX_Q2_VTCM_REQUEST_BYTES)
        .saturating_sub(HTP_VTCM_GUARD_BYTES);
    if per_thread_vtcm > vtcm_limit {
        return Err(Error::Contract);
    }
    let mut kp = [0_u8; 64];
    write_u32_le(&mut kp, 0, n_threads);
    write_u32_le(&mut kp, 4, 0); // nrows_per_chunk = 0 when all rows fit in VTCM.
    write_u32_le(&mut kp, 8, nrows_per_thread);
    write_u32_le(&mut kp, 12, bcast_src1);
    write_u32_le(&mut kp, 16, 1); // contiguous src0.
    write_u32_le(&mut kp, 20, 1); // contiguous dst/src1.
    write_u32_le(&mut kp, 24, per_thread_vtcm);
    write_u32_le(&mut kp, 28, 1); // n_chunks = 1.
    write_u64_le(&mut kp, 32, htp_fastdiv(rows));
    write_u64_le(&mut kp, 40, htp_fastdiv(1));
    write_u64_le(&mut kp, 48, htp_fastdiv(rows));
    write_u64_le(&mut kp, 56, htp_fastdiv(1));
    Ok(kp)
}

/// Solve the 64-byte `kparams` block (`op_desc[72..136]`) for `HTP_OP_RMS_NORM` (`9`),
/// `HTP_OP_RMS_NORM_MUL` (`10`), `HTP_OP_UNARY_SILU` (`11`) and `HTP_OP_HADAMARD` (`69`).
///
/// Matches `htp_kparams_solve_unary` (`0x18002A41C`) in `ggml-hexagon.dll`.
///
/// # Errors
/// Rejects zero extents or configurations that exceed the 2 MiB VTCM budget.
pub fn solve_unary_kparams(
    op: HtpOpCode,
    columns: u32,
    rows: u32,
    src1_rows: u32,
) -> Result<[u8; 64], Error> {
    solve_unary_kparams_for_profile(crate::HtpArchProfile::v81(), op, columns, rows, src1_rows)
}

/// Solve the 12-byte `kparams` block (`op_desc[72..84]`) for `HTP_OP_GLU_SWIGLU` (`22`)
/// using the active [`HtpArchProfile`](crate::HtpArchProfile).
///
/// # Errors
/// Rejects zero extents or row sizes that cannot fit at least 2 rows in the profile's VTCM budget.
pub fn solve_glu_kparams_for_profile(
    profile: crate::HtpArchProfile,
    columns: u32,
    rows: u32,
) -> Result<[u8; 12], Error> {
    if columns == 0 || rows == 0 {
        return Err(Error::Contract);
    }
    let aligned_row = dma32_aligned_f32_row_bytes(columns)?;
    let n_threads = rows.clamp(1, profile.hvx_workers.max(1));
    let per_step_bytes = aligned_row
        .checked_mul(n_threads)
        .and_then(|bytes| bytes.checked_mul(3))
        .ok_or(Error::Contract)?;
    let vtcm_limit = profile
        .vtcm_bytes
        .min(HMX_Q2_VTCM_REQUEST_BYTES)
        .saturating_sub(HTP_VTCM_GUARD_BYTES);
    let max_chunk_rows = vtcm_limit / per_step_bytes;
    if max_chunk_rows < 2 {
        return Err(Error::Contract);
    }
    let nrows_per_thread = rows.div_ceil(n_threads);
    let chunk_rows = if nrows_per_thread < 2 {
        max_chunk_rows
    } else {
        let half_even = (nrows_per_thread >> 1).max(2) & !1;
        if nrows_per_thread >= max_chunk_rows {
            max_chunk_rows
        } else {
            half_even.min(max_chunk_rows).max(2)
        }
    };
    let vtcm_size = per_step_bytes
        .checked_mul(chunk_rows)
        .ok_or(Error::Contract)?;
    let mut kp = [0_u8; 12];
    write_u32_le(&mut kp, 0, n_threads);
    write_u32_le(&mut kp, 4, chunk_rows);
    write_u32_le(&mut kp, 8, vtcm_size);
    Ok(kp)
}

/// Solve the 12-byte `kparams` block (`op_desc[72..84]`) for `HTP_OP_GLU_SWIGLU` (`22`).
///
/// Matches `htp_kparams_solve_glu` (`0x18002AE5C`) in `ggml-hexagon.dll`.
///
/// # Errors
/// Rejects zero extents or row sizes that cannot fit at least 2 rows in VTCM.
pub fn solve_glu_kparams(columns: u32, rows: u32) -> Result<[u8; 12], Error> {
    solve_glu_kparams_for_profile(crate::HtpArchProfile::v81(), columns, rows)
}

/// Solve the 96-byte `kparams` block (`op_desc[72..168]`) for contiguous same-shape `F32`
/// binary operations (`HTP_OP_MUL = 0`, `HTP_OP_ADD = 1`, `HTP_OP_SUB = 2`, `HTP_OP_DIV = 3`)
/// using the active [`HtpArchProfile`](crate::HtpArchProfile).
///
/// # Errors
/// Rejects non-binary opcodes, zero extents or VTCM overflow.
pub fn solve_binary_kparams_for_profile(
    profile: crate::HtpArchProfile,
    op: HtpOpCode,
    columns: u32,
    rows: u32,
) -> Result<[u8; 96], Error> {
    if !matches!(
        op,
        HtpOpCode::Mul | HtpOpCode::Add | HtpOpCode::Sub | HtpOpCode::Div
    ) || columns == 0
        || rows == 0
    {
        return Err(Error::Contract);
    }
    let row_bytes = dma32_aligned_f32_row_bytes(columns)?;
    let worker_cap = profile.hvx_workers.max(1);
    let total_elems = columns.checked_mul(rows).ok_or(Error::Contract)?;
    let max_chunk_elems = 32_768_u32 / 4;
    let target = total_elems
        .div_ceil(worker_cap.saturating_mul(2))
        .next_multiple_of(32)
        .max(256)
        .min(max_chunk_elems);
    let n_chunks = total_elems.div_ceil(target);
    let n_threads = n_chunks.clamp(1, worker_cap);
    let chunk_bytes = (target * 4).next_multiple_of(128);
    let vtcm_size = chunk_bytes
        .checked_mul(3)
        .and_then(|bytes| bytes.checked_mul(n_threads))
        .ok_or(Error::Contract)?;
    let vtcm_limit = profile
        .vtcm_bytes
        .min(HMX_Q2_VTCM_REQUEST_BYTES)
        .saturating_sub(HTP_VTCM_GUARD_BYTES);
    if vtcm_size > vtcm_limit {
        return Err(Error::Contract);
    }
    let mut kp = [0_u8; 96];
    kp[0] = 6; // Flat contiguous F32 binary kernel.
    kp[4] = 2;
    kp[5] = u8::from(total_elems == 1);
    write_u32_le(&mut kp, 8, if n_chunks > 1 { n_threads } else { 1 });
    write_u32_le(&mut kp, 12, 1);
    write_u32_le(&mut kp, 16, row_bytes);
    write_u32_le(&mut kp, 20, if total_elems == 1 { 0 } else { row_bytes });
    write_u32_le(&mut kp, 24, row_bytes);
    write_u32_le(&mut kp, 28, 0);
    write_u32_le(&mut kp, 36, vtcm_size);
    write_u32_le(&mut kp, 40, target);
    write_u32_le(&mut kp, 44, chunk_bytes);
    for offset in [48, 56, 64, 72, 80, 88] {
        write_u64_le(&mut kp, offset, htp_fastdiv(1));
    }
    Ok(kp)
}

/// Solve the 96-byte `kparams` block (`op_desc[72..168]`) for contiguous same-shape `F32`
/// binary operations (`HTP_OP_MUL = 0`, `HTP_OP_ADD = 1`, `HTP_OP_SUB = 2`, `HTP_OP_DIV = 3`).
///
/// Matches `htp_kparams_solve_binary` (`0x18002CB00`) in `ggml-hexagon.dll`.
///
/// # Errors
/// Rejects non-binary opcodes, zero extents or VTCM overflow.
pub fn solve_binary_kparams(op: HtpOpCode, columns: u32, rows: u32) -> Result<[u8; 96], Error> {
    solve_binary_kparams_for_profile(crate::HtpArchProfile::v81(), op, columns, rows)
}

/// Solve the 64-byte `kparams` block (`op_desc[72..136]`) for `HTP_OP_RMS_NORM_MUL_ADD`
/// (`dst = rms_norm(x) * weight + residual`, `ggml-org/llama.cpp` PR `#31822`).
///
/// # Errors
/// Rejects zero extents or configurations exceeding the guarded VTCM budget.
pub fn solve_rms_norm_mul_add_kparams_for_profile(
    profile: crate::HtpArchProfile,
    columns: u32,
    rows: u32,
) -> Result<[u8; 64], Error> {
    solve_unary_kparams_for_profile(profile, HtpOpCode::RmsNormMulAdd, columns, rows, 1)
}

/// Source-only V2 fused RMSNorm/multiply/residual-add descriptor fields.
///
/// This candidate binds the required contiguous F32 geometry and source
/// profile; it is **not** a signed queue operation. The pinned V1 native
/// session cannot admit it. Full queue layout, signed implementation,
/// catalog/session identity and numerical replay still require qualification.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HtpRmsNormMulAddCandidate {
    profile: crate::HtpArchProfile,
    input: [u32; 2],
    opcode: u32,
    kparams: [u8; 64],
}

impl HtpRmsNormMulAddCandidate {
    /// Admit contiguous F32 shapes `[columns, rows]`, including a single
    /// broadcast weight row and a same-shape residual and destination.
    ///
    /// # Errors
    /// Rejects V1, unsupported profile geometry, missing/mismatched operands,
    /// and shapes that cannot fit the guarded source solver's VTCM policy.
    pub fn new(
        abi: HtpAbiVersion,
        profile: crate::HtpArchProfile,
        input: [u32; 2],
        weight: [u32; 2],
        residual: [u32; 2],
        output: [u32; 2],
    ) -> Result<Self, Error> {
        if abi != HtpAbiVersion::V2Hexagon20
            || !crate::is_supported_htp_architecture(profile.architecture)
            || !(1..=crate::HMX_Q2_HVX_WORKERS).contains(&profile.hvx_workers)
            || profile.vtcm_bytes > crate::NATIVE_Q2_VTCM_REQUEST_BYTES
            || profile.dma64_capable != (profile.architecture == 81)
            || input[0] == 0
            || input[1] == 0
            || weight != [input[0], 1]
            || residual != input
            || output != input
        {
            return Err(Error::Contract);
        }
        let kparams = solve_rms_norm_mul_add_kparams_for_profile(profile, input[0], input[1])?;
        let opcode = HtpOpCode::RmsNormMulAdd
            .wire_id(abi)
            .ok_or(Error::Contract)?;
        Ok(Self {
            profile,
            input,
            opcode,
            kparams,
        })
    }

    /// Source profile for independent descriptor review.
    #[must_use]
    pub const fn profile(self) -> crate::HtpArchProfile {
        self.profile
    }

    /// Admitted common input/residual/output shape.
    #[must_use]
    pub const fn input_shape(self) -> [u32; 2] {
        self.input
    }

    /// The source V2 wire opcode, never the V1 code at the same position.
    #[must_use]
    pub const fn opcode(self) -> u32 {
        self.opcode
    }

    /// Exact source-solved 64-byte `kparams` block for independent replay.
    #[must_use]
    pub const fn kparams(&self) -> &[u8; 64] {
        &self.kparams
    }
}

/// Host-solved parameters for `ggml-hexagon 2.0` `W8A8` INT-HMX matrix multiplication
/// (`ggml-org/llama.cpp` PR `#32582` / `#33347`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HtpHmxW8A8Params {
    /// Selected matmul engine (`HmxW8A8` or `HmxW8A8Fwht32`).
    pub engine: HtpMatmulEngine,
    /// Number of 32-column K tiles (`K / 32`).
    pub n_k_tiles: u32,
    /// Number of 32-row N tiles (`ceil(rows / 32)`).
    pub n_col_tiles: u32,
    /// Number of 2048-element K-groups (`ceil(K / 2048)`).
    pub n_k_groups: u32,
    /// Enable online block-32 Rudin-Shapiro FWHT rotation (`#33347`).
    pub fwht32: bool,
    /// Lower internal FP32 intermediates to FP16 (`--hex-oplower 1`).
    pub lower_f16: bool,
}

impl HtpHmxW8A8Params {
    /// Construct validated `W8A8` INT-HMX parameters for a projection of `[columns, rows]`.
    ///
    /// # Errors
    /// Rejects zero extents or non-32-aligned dimensions.
    pub const fn new(
        columns: u32,
        rows: u32,
        fwht32: bool,
        lower_f16: bool,
    ) -> Result<Self, Error> {
        if columns == 0 || rows == 0 || !columns.is_multiple_of(32) || !rows.is_multiple_of(32) {
            return Err(Error::Contract);
        }
        Ok(Self {
            engine: if fwht32 {
                HtpMatmulEngine::HmxW8A8Fwht32
            } else {
                HtpMatmulEngine::HmxW8A8
            },
            n_k_tiles: columns / 32,
            n_col_tiles: rows / 32,
            n_k_groups: columns.div_ceil(2048),
            fwht32,
            lower_f16,
        })
    }

    /// Encode the 128-byte `kparams` descriptor slice (`op_desc[72..200]`).
    #[must_use]
    pub fn encode_kparams(&self) -> [u8; 128] {
        let mut kp = [0_u8; 128];
        write_u32_le(&mut kp, 0, self.engine.id());
        write_u32_le(&mut kp, 4, self.n_k_tiles);
        write_u32_le(&mut kp, 8, self.n_col_tiles);
        write_u32_le(&mut kp, 12, self.n_k_groups);
        write_u32_le(&mut kp, 16, u32::from(self.fwht32));
        write_u32_le(&mut kp, 20, u32::from(self.lower_f16));
        kp
    }
}

/// Host-solved parameters for `ggml-hexagon 2.0` `HTP_OP_GATED_DELTA_NET`
/// (`ggml-org/llama.cpp` PR `#32582` / `#31669`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HtpGdnKernelParams {
    /// Worker HVX thread count requested for the GDN kernel.
    pub n_threads: u32,
    /// Head state dimension `S_v` (`128` for Qwen3.5).
    pub s_v: u32,
    /// Attention query scale `1 / sqrt(d_k)`.
    pub scale: f32,
    /// Replay speculative suffix tokens against retained state (`#31669`).
    pub replay: bool,
    /// Keep updated recurrent state resident across replay segments.
    pub keep: bool,
    /// Guarded VTCM budget in bytes.
    pub vtcm_bytes: u32,
}

impl HtpGdnKernelParams {
    /// Construct validated GDN parameters against an active [`HtpArchProfile`](crate::HtpArchProfile).
    ///
    /// # Errors
    /// Rejects non-finite scales, zero dimensions, or unaligned state sizes.
    pub fn for_profile(
        profile: crate::HtpArchProfile,
        s_v: u32,
        scale: f32,
        replay: bool,
        keep: bool,
    ) -> Result<Self, Error> {
        if s_v == 0 || !s_v.is_multiple_of(32) || !scale.is_finite() {
            return Err(Error::Contract);
        }
        let vtcm_bytes = profile
            .vtcm_bytes
            .min(crate::NATIVE_Q2_VTCM_REQUEST_BYTES)
            .saturating_sub(HTP_VTCM_GUARD_BYTES);
        Ok(Self {
            n_threads: profile.hvx_workers.max(1),
            s_v,
            scale,
            replay,
            keep,
            vtcm_bytes,
        })
    }

    /// Encode the 128-byte `kparams` descriptor slice (`op_desc[72..200]`).
    #[must_use]
    pub fn encode_kparams(&self) -> [u8; 128] {
        let mut kp = [0_u8; 128];
        write_u32_le(&mut kp, 0, self.n_threads);
        write_u32_le(&mut kp, 4, self.s_v);
        write_u32_le(&mut kp, 8, self.scale.to_bits());
        write_u32_le(&mut kp, 12, u32::from(self.replay));
        write_u32_le(&mut kp, 16, u32::from(self.keep));
        write_u32_le(&mut kp, 20, self.vtcm_bytes);
        kp
    }
}

/// Pack a 32x64 tile of `Q2_0` codes (`0..=3`) and 32 FP16 row scales into the
/// exact 576-byte 4-K-grouped `vrmpy` Hexagon tile layout (`ggml-org/llama.cpp` PR `#30122`/`#32582`).
///
/// # Errors
/// Rejects any code `> 3`.
pub fn pack_q2_0_vrmpy_tile(
    rows_q2_codes: &[[u8; HTP_TENSOR_TILE_K_Q2_0]; HTP_TENSOR_TILE_N_ROWS],
    row_scales_f16_le: &[u16; HTP_TENSOR_TILE_N_ROWS],
) -> Result<[u8; HTP_TENSOR_TILE_SIZE_Q2_0], Error> {
    let mut tile = [0_u8; HTP_TENSOR_TILE_SIZE_Q2_0];
    for (row_idx, row) in rows_q2_codes.iter().enumerate() {
        for (col_idx, &code) in row.iter().enumerate() {
            if code > 3 {
                return Err(Error::Contract);
            }
            let group = col_idx / 4;
            let vec_idx = group >> 2;
            let bit_shift = (group & 3) * 2;
            let col_byte = col_idx & 3;
            let offset = vec_idx * 128 + row_idx * 4 + col_byte;
            tile[offset] |= code << bit_shift;
        }
        let scale_off = 512 + row_idx * 2;
        tile[scale_off..scale_off + 2].copy_from_slice(&row_scales_f16_le[row_idx].to_le_bytes());
    }
    Ok(tile)
}

/// Transpose the 32 packed code bytes of one 128-value `PQ2_0` block into
/// the four planes of each of the two consecutive Hexagon `vrmpy` tiles.
#[must_use]
#[inline]
#[allow(
    unsafe_code,
    reason = "The native branch requires the NEON target feature."
)]
pub fn pq2_vrmpy_planes(codes: &[u8; 32]) -> [[u8; 4]; 8] {
    #[cfg(all(windows, target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: this branch is built only when baseline NEON is a target feature.
        unsafe { pq2_vrmpy_planes_neon(codes) }
    }
    #[cfg(not(all(windows, target_arch = "aarch64", target_feature = "neon")))]
    {
        pq2_vrmpy_planes_scalar(codes)
    }
}

#[cfg(any(
    test,
    not(all(windows, target_arch = "aarch64", target_feature = "neon"))
))]
fn pq2_vrmpy_planes_scalar(codes: &[u8; 32]) -> [[u8; 4]; 8] {
    let mut planes = [[0; 4]; 8];
    for (&code_word, pair) in codes
        .as_chunks::<8>()
        .0
        .iter()
        .zip(planes.as_chunks_mut::<2>().0)
    {
        let mut packed = u64::from_le_bytes(code_word);
        let swap = (packed ^ (packed >> 6)) & 0x00cc_00cc_00cc_00cc;
        packed ^= swap ^ (swap << 6);
        let swap = (packed ^ (packed >> 12)) & 0x0000_f0f0_0000_f0f0;
        packed ^= swap ^ (swap << 12);
        let [b0, b1, b2, b3, b4, b5, b6, b7] = packed.to_le_bytes();
        pair[0] = [b0, b1, b2, b3];
        pair[1] = [b4, b5, b6, b7];
    }
    planes
}

#[cfg(all(windows, target_arch = "aarch64", target_feature = "neon"))]
#[inline]
#[target_feature(enable = "neon")]
#[allow(
    unsafe_code,
    reason = "The fixed-size array loads and stores use baseline Windows ARM64 NEON."
)]
fn pq2_vrmpy_planes_neon(codes: &[u8; 32]) -> [[u8; 4]; 8] {
    use std::arch::aarch64::{
        vandq_u64, vdupq_n_u64, veorq_u64, vld1q_u8, vreinterpretq_u8_u64, vreinterpretq_u64_u8,
        vshlq_n_u64, vshrq_n_u64, vst1q_u8,
    };

    let mut planes = [[0; 4]; 8];
    let destination = planes.as_mut_ptr().cast::<u8>();
    for offset in [0, 16] {
        // SAFETY: both unaligned 16-byte loads stay inside the 32-byte input array.
        let raw = unsafe { vld1q_u8(codes.as_ptr().wrapping_add(offset)) };
        let packed = vreinterpretq_u64_u8(raw);
        let swap = vandq_u64(
            veorq_u64(packed, vshrq_n_u64::<6>(packed)),
            vdupq_n_u64(0x00cc_00cc_00cc_00cc),
        );
        let packed = veorq_u64(packed, veorq_u64(swap, vshlq_n_u64::<6>(swap)));
        let swap = vandq_u64(
            veorq_u64(packed, vshrq_n_u64::<12>(packed)),
            vdupq_n_u64(0x0000_f0f0_0000_f0f0),
        );
        let packed = veorq_u64(packed, veorq_u64(swap, vshlq_n_u64::<12>(swap)));
        let raw = vreinterpretq_u8_u64(packed);
        // SAFETY: both unaligned 16-byte stores stay inside the unique 32-byte output array.
        unsafe { vst1q_u8(destination.wrapping_add(offset), raw) };
    }
    planes
}

/// Pack a 32x128 tile of `Q1_0` 1-bit codes (`0..=1`) and 32 FP16 row scales into the
/// exact 576-byte 4-K-grouped `vrmpy` Hexagon tile layout (`ggml-org/llama.cpp` PR `#30122`).
///
/// # Errors
/// Rejects any code `> 1`.
pub fn pack_q1_0_vrmpy_tile(
    rows_q1_bits: &[[u8; HTP_TENSOR_TILE_K_Q1_0]; HTP_TENSOR_TILE_N_ROWS],
    row_scales_f16_le: &[u16; HTP_TENSOR_TILE_N_ROWS],
) -> Result<[u8; HTP_TENSOR_TILE_SIZE_Q1_0], Error> {
    let mut tile = [0_u8; HTP_TENSOR_TILE_SIZE_Q1_0];
    for (row_idx, row) in rows_q1_bits.iter().enumerate() {
        for (col_idx, &bit_val) in row.iter().enumerate() {
            if bit_val > 1 {
                return Err(Error::Contract);
            }
            let quarter = col_idx / 32;
            let kq = col_idx % 32;
            let bit_idx = kq / 4;
            let offset = quarter * 128 + row_idx * 4 + (kq % 4);
            tile[offset] |= bit_val << bit_idx;
        }
        let scale_off = 512 + row_idx * 2;
        tile[scale_off..scale_off + 2].copy_from_slice(&row_scales_f16_le[row_idx].to_le_bytes());
    }
    Ok(tile)
}

fn write_u32_le(bytes: &mut [u8], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}
fn write_u64_le(bytes: &mut [u8], offset: usize, value: u64) {
    bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pq2_block_transpose_matches_scalar_at_every_bit() {
        for position in 0..256 {
            let mut codes = [0; 32];
            codes[position / 8] = 1 << (position % 8);
            assert_eq!(pq2_vrmpy_planes(&codes), pq2_vrmpy_planes_scalar(&codes));
        }
    }

    #[test]
    fn htp_fastdiv_matches_ggml_hexagon_dll_values() {
        assert_eq!(htp_fastdiv(1), 1);
        assert_eq!(htp_fastdiv(8), (3_u64 << 32) | 1);
        assert_eq!(htp_fastdiv(128), (7_u64 << 32) | 1);
        assert_eq!(htp_fastdiv(5120), (13_u64 << 32) | 0x9999_999a);
    }

    #[test]
    fn v2_rms_norm_mul_add_candidate_binds_geometry_and_wire_fields() -> Result<(), Error> {
        let input = [5120, 5];
        let weight = [5120, 1];
        for (profile, threads, rows_per_thread, total_vtcm) in [
            (crate::HtpArchProfile::v73_default(), 4_u32, 2, 512_000),
            (crate::HtpArchProfile::v81(), 5_u32, 1, 327_680),
        ] {
            let candidate = HtpRmsNormMulAddCandidate::new(
                HtpAbiVersion::V2Hexagon20,
                profile,
                input,
                weight,
                input,
                input,
            )?;
            assert_eq!(candidate.profile(), profile);
            assert_eq!(candidate.input_shape(), input);
            assert_eq!(candidate.opcode(), 11);
            // Independent literal layout: threads, unchunked, rows/thread,
            // broadcast, contiguous flags, VTCM, one chunk, and 5/1 fastdiv pairs.
            let words = [
                threads,
                0,
                rows_per_thread,
                1,
                1,
                1,
                total_vtcm,
                1,
                0x9999_999a,
                3,
                1,
                0,
                0x9999_999a,
                3,
                1,
                0,
            ];
            let mut expected = [0_u8; 64];
            for (word, field) in words.into_iter().zip(expected.as_chunks_mut::<4>().0) {
                field.copy_from_slice(&word.to_le_bytes());
            }
            assert_eq!(candidate.kparams(), &expected);
        }
        Ok(())
    }

    #[test]
    fn v2_rms_norm_mul_add_candidate_rejects_incompatible_admission() {
        let input = [5120, 5];
        let weight = [5120, 1];
        assert!(
            HtpAbiVersion::V2Hexagon20
                .require_signed_native_q2()
                .is_err()
        );
        for (profile, total_vtcm) in [
            (crate::HtpArchProfile::v73_default(), 512_000),
            (crate::HtpArchProfile::v81(), 327_680),
        ] {
            assert!(
                HtpRmsNormMulAddCandidate::new(
                    HtpAbiVersion::V1GenieX010,
                    profile,
                    input,
                    weight,
                    input,
                    input,
                )
                .is_err()
            );
            for (w, r, out) in [
                ([5120, 0], input, input),
                (input, input, input),
                (weight, [5120, 1], input),
                (weight, input, [5119, 5]),
            ] {
                assert!(
                    HtpRmsNormMulAddCandidate::new(
                        HtpAbiVersion::V2Hexagon20,
                        profile,
                        input,
                        w,
                        r,
                        out,
                    )
                    .is_err()
                );
            }
            assert!(
                solve_unary_kparams_for_profile(
                    profile,
                    HtpOpCode::RmsNormMulAdd,
                    input[0],
                    input[1],
                    0,
                )
                .is_err()
            );
            let short_vtcm = crate::HtpArchProfile {
                vtcm_bytes: total_vtcm,
                ..profile
            };
            assert!(
                HtpRmsNormMulAddCandidate::new(
                    HtpAbiVersion::V2Hexagon20,
                    short_vtcm,
                    input,
                    weight,
                    input,
                    input,
                )
                .is_err()
            );
        }
    }

    #[test]
    fn unary_glu_and_binary_kparams_solve_for_qwen35_dimensions() -> Result<(), Error> {
        let rms_kp = solve_unary_kparams(HtpOpCode::RmsNormMul, 5120, 1, 1)?;
        assert_eq!(
            u32::from_le_bytes([rms_kp[0], rms_kp[1], rms_kp[2], rms_kp[3]]),
            1
        );
        assert_eq!(
            u32::from_le_bytes([rms_kp[12], rms_kp[13], rms_kp[14], rms_kp[15]]),
            1
        );

        let hadamard_kp = solve_unary_kparams(HtpOpCode::Hadamard, 1024, 5, 1)?;
        assert_eq!(
            u32::from_le_bytes([
                hadamard_kp[0],
                hadamard_kp[1],
                hadamard_kp[2],
                hadamard_kp[3]
            ]),
            5
        );

        let glu_kp = solve_glu_kparams(17_408, 1)?;
        assert_eq!(
            u32::from_le_bytes([glu_kp[0], glu_kp[1], glu_kp[2], glu_kp[3]]),
            1
        );

        let mul_kp = solve_binary_kparams(HtpOpCode::Mul, 17_408, 1)?;
        assert_eq!(mul_kp[0], 6);
        assert_eq!(
            u32::from_le_bytes([mul_kp[8], mul_kp[9], mul_kp[10], mul_kp[11]]),
            8
        );
        assert!(!requires_dma64_stride(u64::from(
            HTP_DMA32_MAX_STRIDE_BYTES
        )));
        assert!(requires_dma64_stride(
            u64::from(HTP_DMA32_MAX_STRIDE_BYTES) + 1
        ));
        assert!(solve_binary_kparams(HtpOpCode::Add, 4_194_304, 1).is_err());

        let v73 = crate::HtpArchProfile::v73_default();
        let mul_v73 = solve_binary_kparams_for_profile(v73, HtpOpCode::Mul, 17_408, 1)?;
        assert_eq!(mul_v73[0], 6);
        assert_eq!(
            u32::from_le_bytes([mul_v73[8], mul_v73[9], mul_v73[10], mul_v73[11]]),
            4
        );
        let mul_vtcm = u32::from_le_bytes([mul_v73[36], mul_v73[37], mul_v73[38], mul_v73[39]]);
        assert!(mul_vtcm > 0 && mul_vtcm <= v73.vtcm_bytes);
        let glu_v73 = solve_glu_kparams_for_profile(v73, 32, 160)?;
        let rms_v73 = solve_unary_kparams_for_profile(v73, HtpOpCode::RmsNormMul, 5120, 8, 1)?;
        assert_eq!(
            u32::from_le_bytes([glu_v73[0], glu_v73[1], glu_v73[2], glu_v73[3]]),
            4
        );
        let glu_vtcm = u32::from_le_bytes([glu_v73[8], glu_v73[9], glu_v73[10], glu_v73[11]]);
        assert!(glu_vtcm > 0 && glu_vtcm <= v73.vtcm_bytes);
        assert_eq!(
            u32::from_le_bytes([rms_v73[0], rms_v73[1], rms_v73[2], rms_v73[3]]),
            4
        );
        let rms_vtcm = u32::from_le_bytes([rms_v73[24], rms_v73[25], rms_v73[26], rms_v73[27]]);
        assert!(rms_vtcm > 0 && rms_vtcm <= v73.vtcm_bytes);
        Ok(())
    }

    #[test]
    fn dma32_f32_stride_rejects_padding_overflow_before_descriptor_assembly() -> Result<(), Error> {
        assert_eq!(dma32_aligned_f32_row_bytes(4_194_272)?, 16_777_088);
        assert!(dma32_aligned_f32_row_bytes(4_194_273).is_err());
        let overflow_on_alignment = u32::MAX / 4;
        assert!(solve_unary_kparams(HtpOpCode::RmsNorm, overflow_on_alignment, 1, 0).is_err());
        assert!(solve_glu_kparams(overflow_on_alignment, 1).is_err());
        assert!(solve_binary_kparams(HtpOpCode::Mul, overflow_on_alignment, 1).is_err());
        Ok(())
    }

    #[test]
    fn v1_and_v2_abi_opcodes_guards_and_vrmpy_tiles_match_upstream_spec() -> Result<(), Error> {
        assert!(
            HtpAbiVersion::V1GenieX010
                .require_signed_native_q2()
                .is_ok()
        );
        assert!(matches!(
            HtpAbiVersion::V2Hexagon20.require_signed_native_q2(),
            Err(Error::Contract)
        ));
        assert_eq!(
            HtpOpCode::RmsNormMul.wire_id(HtpAbiVersion::V1GenieX010),
            Some(10)
        );
        assert_eq!(
            HtpOpCode::GluSwiglu.wire_id(HtpAbiVersion::V1GenieX010),
            Some(22)
        );
        assert_eq!(
            HtpOpCode::Hadamard.wire_id(HtpAbiVersion::V1GenieX010),
            Some(69)
        );
        assert_eq!(
            HtpOpCode::RmsNormMulAdd.wire_id(HtpAbiVersion::V1GenieX010),
            None
        );
        assert_eq!(
            HtpOpCode::MulMatNxGlu.wire_id(HtpAbiVersion::V1GenieX010),
            None
        );

        assert_eq!(
            HtpOpCode::RmsNormMul.wire_id(HtpAbiVersion::V2Hexagon20),
            Some(10)
        );
        assert_eq!(
            HtpOpCode::RmsNormMulAdd.wire_id(HtpAbiVersion::V2Hexagon20),
            Some(11)
        );
        assert_eq!(
            HtpOpCode::GluSwiglu.wire_id(HtpAbiVersion::V2Hexagon20),
            Some(23)
        );
        assert_eq!(
            HtpOpCode::GatedDeltaNet.wire_id(HtpAbiVersion::V2Hexagon20),
            Some(49)
        );
        assert_eq!(
            HtpOpCode::Hadamard.wire_id(HtpAbiVersion::V2Hexagon20),
            Some(72)
        );
        assert_eq!(
            HtpOpCode::MulMatNxGlu.wire_id(HtpAbiVersion::V2Hexagon20),
            Some(85)
        );
        assert_eq!(padded_ddr_allocation_bytes(1, false)?, 4096);
        assert_eq!(padded_ddr_allocation_bytes(4096, true)?, 8192);

        let v81 = crate::HtpArchProfile::v81();
        let norm_add = solve_rms_norm_mul_add_kparams_for_profile(v81, 5120, 1)?;
        assert_eq!(
            u32::from_le_bytes([norm_add[12], norm_add[13], norm_add[14], norm_add[15]]),
            1
        );
        let w8a8 = HtpHmxW8A8Params::new(5120, 17_408, true, true)?.encode_kparams();
        assert_eq!(u32::from_le_bytes([w8a8[0], w8a8[1], w8a8[2], w8a8[3]]), 4);
        assert_eq!(
            u32::from_le_bytes([w8a8[16], w8a8[17], w8a8[18], w8a8[19]]),
            1
        );
        let gdn =
            HtpGdnKernelParams::for_profile(v81, 128, 0.088_388_35, true, true)?.encode_kparams();
        assert_eq!(u32::from_le_bytes([gdn[12], gdn[13], gdn[14], gdn[15]]), 1);
        assert_eq!(u32::from_le_bytes([gdn[16], gdn[17], gdn[18], gdn[19]]), 1);

        let rs_sum: i32 = RUDIN_SHAPIRO_32_SIGNS.iter().map(|&v| i32::from(v)).sum();
        assert!(rs_sum.abs() <= 8);

        let mut q2_rows = [[0_u8; HTP_TENSOR_TILE_K_Q2_0]; HTP_TENSOR_TILE_N_ROWS];
        q2_rows[2][17] = 3; // group=4 (vec=1, bit_shift=0), col_byte=1
        q2_rows[2][21] = 2; // group=5 (vec=1, bit_shift=2), col_byte=1
        let scales = [0x3c00_u16; HTP_TENSOR_TILE_N_ROWS];
        let q2_tile = pack_q2_0_vrmpy_tile(&q2_rows, &scales)?;
        assert_eq!(q2_tile[128 + 2 * 4 + 1], 3 | (2 << 2));
        assert_eq!(&q2_tile[512..514], &0x3c00_u16.to_le_bytes());

        let mut q1_rows = [[0_u8; HTP_TENSOR_TILE_K_Q1_0]; HTP_TENSOR_TILE_N_ROWS];
        q1_rows[3][32 + 9] = 1; // quarter=1, kq=9 -> g=2, col_byte=1
        let q1_tile = pack_q1_0_vrmpy_tile(&q1_rows, &scales)?;
        assert_eq!(q1_tile[128 + 3 * 4 + 1], 1 << 2);
        assert!(pack_q2_0_vrmpy_tile(&[[4_u8; 64]; 32], &scales).is_err());
        assert!(pack_q1_0_vrmpy_tile(&[[2_u8; 128]; 32], &scales).is_err());
        Ok(())
    }

    #[test]
    fn v1_and_v2_abi_opcodes_have_zero_collision_and_distinct_v1_id() -> Result<(), Error> {
        let all_ops = [
            HtpOpCode::Mul,
            HtpOpCode::Add,
            HtpOpCode::Sub,
            HtpOpCode::Div,
            HtpOpCode::MulMat,
            HtpOpCode::MulMatAdd,
            HtpOpCode::RmsNorm,
            HtpOpCode::RmsNormMul,
            HtpOpCode::RmsNormMulAdd,
            HtpOpCode::UnarySilu,
            HtpOpCode::GluSwiglu,
            HtpOpCode::Rope,
            HtpOpCode::FlashAttnExt,
            HtpOpCode::SsmConv,
            HtpOpCode::GatedDeltaNet,
            HtpOpCode::Hadamard,
            HtpOpCode::MulMatNxGlu,
        ];
        let mut v1_ids = std::collections::BTreeSet::new();
        let mut v2_ids = std::collections::BTreeSet::new();
        for op in all_ops {
            assert_eq!(op.v1_id(), op.wire_id(HtpAbiVersion::V1GenieX010));
            if let Some(id) = op.wire_id(HtpAbiVersion::V1GenieX010) {
                assert!(v1_ids.insert(id), "duplicate V1 wire ID {id} for {op:?}");
            }
            let v2 = op
                .wire_id(HtpAbiVersion::V2Hexagon20)
                .ok_or(Error::Contract)?;
            assert!(v2_ids.insert(v2), "duplicate V2 wire ID {v2} for {op:?}");
        }
        assert_eq!(HtpOpCode::UnarySilu.v1_id(), Some(11));
        assert_eq!(HtpOpCode::RmsNormMulAdd.v1_id(), None);
        assert_eq!(HtpOpCode::MulMatNxGlu.v1_id(), None);
        Ok(())
    }
}
