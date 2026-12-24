//! v0.10.0 `N > 1` multi-token prefill `kparams` solver and resident packet builder
//! for already-resident `HTP_TYPE_Q2_0 (42)` weights and contiguous `[K, N]` `F32`
//! activations.
//!
//! # Signed V1 vs V2 Binary Status
//!
//! The pinned signed `GenieX v0.10.0` (`19cce6919992fdffd92e0ac152caaf1e2b8f254e`)
//! binaries already contain:
//! - `HTP_MM_KERNEL_HMX_2D (1)` on `v81` (device-verified at `K=128, N=8` in
//!   [`crate::hmx_projection`]), and
//! - `HTP_MM_KERNEL_HVX_QUANT_ROW (6)` on `v81`/`v73` (device-verified at
//!   `K=256, N=2` in [`crate::compute`]).
//!
//! However:
//! - Full-`K` unguarded `F32` `N > 1` `Q2_0` execution uses the signed binary's
//!   internal `FP16`-scale `Q8_1` activation quantizer (`hvx-mm-kernels-tiled.h`),
//!   which is **not** bit-exact with Swift's `Q8_K` / 0-ULP CPU contract and still
//!   requires separate device numerical qualification before default serving admission.
//! - Upstream `ggml-hexagon 2.0` (`HtpAbiVersion::V2Hexagon20`) `W8A8` INT-HMX and
//!   `HTP_OP_MUL_MAT_NX_GLU` paths remain **blocked on a missing signed V2 binary**
//!   and are explicitly rejected by [`solve_prefill_kparams`].

use std::fmt;

use crate::{
    Error, HMX_Q2_VTCM_REQUEST_BYTES, HTP_TENSOR_TILE_SIZE_Q2_0, HTP_VTCM_GUARD_BYTES,
    HtpAbiVersion, HtpArchProfile, HtpOpCode, HtpTensorType, NATIVE_Q2_MAX_COLUMNS,
    NATIVE_Q2_MAX_ROWS, NATIVE_Q2_VTCM_REQUEST_BYTES, NativeQ2WeightHandle, NativeQ2WeightRegistry,
    htp_fastdiv, is_supported_htp_architecture, native_q2, requires_dma64_stride,
};

/// Admitted multi-token prefill batch sizes (`N`) for v0.10.0 `Q2_0` matmul packets.
pub const PREFILL_SUPPORTED_N: [usize; 5] = [2, 4, 8, 16, 32];

/// Fixed command-header bytes reserved before activation payloads in a single-op packet.
pub const PREFILL_COMMAND_BYTES: usize = 1024;

/// Host byte size of one packed 32x64 `HTP_TYPE_Q2_0` tile (`576` bytes).
pub const PREFILL_Q2_HOST_TILE_BYTES: u32 = 576;

/// VTCM byte size of one aligned 32x64 `HTP_TYPE_Q2_0` destination tile (`640` bytes).
pub const PREFILL_Q2_VTCM_TILE_BYTES: u32 = 640;

/// Quiet-NaN sentinel written over output buffers before queue submission.
pub const PREFILL_OUTPUT_POISON_BITS: u32 = 0x7fc0_ae51;

/// Signed `19cce691` kernel ID for `HTP_MM_KERNEL_HMX_2D`.
pub const PREFILL_HMX_2D_KERNEL_ID: u8 = 1;

/// Signed `19cce691` kernel ID for `HTP_MM_KERNEL_HVX_QUANT_ROW`.
pub const PREFILL_HVX_QUANT_ROW_KERNEL_ID: u8 = 6;

const PREFILL_WEIGHT_FLAGS: u32 = 3; // HTP_TENSOR_WEIGHT | HTP_TENSOR_TILED.
const PREFILL_Q2_TYPE_ID: u32 = HtpTensorType::Q2_0.id();
const PREFILL_F32_TYPE_ID: u32 = HtpTensorType::F32.id();
const PREFILL_HMX_MC_PAD: usize = 32;
const PREFILL_HMX_OVERHEAD_BYTES: usize = 2048 + 8192;
const PREFILL_HMX_ACT_TEMP_MIN: usize = 4096;
const PREFILL_HMX_ACT_TEMP_MAX: usize = 131_072;
const PREFILL_MAX_HVX_THREADS: u32 = 8;
const PREFILL_Q8_1_GROUP_BYTES: usize = 1280;
const PREFILL_OP_DESC_BYTES: usize = 232;
const PREFILL_TENSOR_DESC_BYTES: usize = 56;
const PREFILL_BUF_DESC_BYTES: usize = 24;

/// Selected signed V1 matrix multiplication kernel for `N > 1` `HTP_TYPE_Q2_0` prefill.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PrefillMatmulKernel {
    /// `HTP_MM_KERNEL_HMX_2D (1)` — used on `v81` when `N > 4` (`N ∈ {8, 16, 32}`).
    Hmx2d = PREFILL_HMX_2D_KERNEL_ID,
    /// `HTP_MM_KERNEL_HVX_QUANT_ROW (6)` — used on `v73` and on `v81` when `N ∈ {2, 4}`.
    HvxQuantRow = PREFILL_HVX_QUANT_ROW_KERNEL_ID,
}

impl PrefillMatmulKernel {
    /// Wire kernel identifier written at `kparams[0]`.
    #[must_use]
    pub const fn id(self) -> u8 {
        match self {
            Self::Hmx2d => PREFILL_HMX_2D_KERNEL_ID,
            Self::HvxQuantRow => PREFILL_HVX_QUANT_ROW_KERNEL_ID,
        }
    }

    /// Choose the signed V1 kernel for `profile` and admitted `tokens` (`N`).
    ///
    /// Matches pinned `19cce691` `htp-kparams.cpp`: HMX requires `v81` and `N > 4`.
    #[must_use]
    pub const fn select(profile: HtpArchProfile, tokens: usize) -> Option<Self> {
        if !is_supported_htp_architecture(profile.architecture) || !is_supported_prefill_n(tokens) {
            return None;
        }
        if profile.architecture == 81 && tokens > 4 {
            Some(Self::Hmx2d)
        } else {
            Some(Self::HvxQuantRow)
        }
    }
}

/// Returns `true` when `tokens` is one of [`PREFILL_SUPPORTED_N`] (`2, 4, 8, 16, 32`).
#[must_use]
pub const fn is_supported_prefill_n(tokens: usize) -> bool {
    matches!(tokens, 2 | 4 | 8 | 16 | 32)
}

/// Explicit admission rejection for an `N > 1` native `Q2_0` prefill operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillAdmissionError {
    /// The requested ABI generation is not supported by signed V1 binaries (e.g. `V2Hexagon20`).
    UnsupportedAbi(HtpAbiVersion),
    /// The architecture is outside `{73, 81}`.
    UnsupportedArchitecture(u32),
    /// Token count `N` is outside `{2, 4, 8, 16, 32}`.
    UnsupportedTokenCount(usize),
    /// `K` or `M` is zero, exceeds native limits, or violates 128/32 alignment.
    InvalidGeometry {
        /// Requested input columns (`K`).
        columns: usize,
        /// Requested output rows (`M`).
        rows: usize,
    },
    /// A tensor stride exceeds the 24-bit DMA32 limit on a non-DMA64 profile (`v73`).
    Dma32StrideExceeded {
        /// offending stride in bytes.
        stride_bytes: u64,
    },
    /// Even the smallest legal tile exceeds the profile's guarded VTCM budget.
    VtcmExceeded {
        /// Minimum required VTCM bytes (including HMX overhead or minimum prefetch).
        required_bytes: u32,
        /// Guarded VTCM budget available to the solver.
        budget_bytes: u32,
    },
    /// Resident weight reference dimensions or packed byte length do not match the operation.
    InvalidWeightRef,
    /// Caller buffer or arena offset overflows or cannot hold the packet layout.
    BufferOutOfBounds,
    /// One or more activation elements are `NaN` or infinite.
    NonFiniteActivation,
    /// Integer conversion overflowed a wire field width.
    ArithmeticOverflow,
}

impl fmt::Display for PrefillAdmissionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedAbi(abi) => write!(f, "unsupported-prefill-abi:{abi:?}"),
            Self::UnsupportedArchitecture(arch) => write!(f, "unsupported-prefill-arch:{arch}"),
            Self::UnsupportedTokenCount(n) => write!(f, "unsupported-prefill-n:{n}"),
            Self::InvalidGeometry { columns, rows } => {
                write!(f, "invalid-prefill-geometry:k={columns},m={rows}")
            }
            Self::Dma32StrideExceeded { stride_bytes } => {
                write!(f, "prefill-dma32-stride-exceeded:{stride_bytes}")
            }
            Self::VtcmExceeded {
                required_bytes,
                budget_bytes,
            } => write!(f, "prefill-vtcm-exceeded:{required_bytes}>{budget_bytes}"),
            Self::InvalidWeightRef => f.write_str("invalid-prefill-weight-ref"),
            Self::BufferOutOfBounds => f.write_str("prefill-buffer-out-of-bounds"),
            Self::NonFiniteActivation => f.write_str("prefill-nonfinite-activation"),
            Self::ArithmeticOverflow => f.write_str("prefill-arithmetic-overflow"),
        }
    }
}

impl std::error::Error for PrefillAdmissionError {}

impl PrefillAdmissionError {
    /// Convert any admission rejection into the crate's fixed [`Error::Contract`].
    #[must_use]
    pub const fn into_error(self) -> Error {
        Error::Contract
    }
}

/// Solved signed-V1 `kparams` fields for one `N > 1` `HTP_TYPE_Q2_0` matmul operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefillKparams {
    /// Selected signed V1 kernel (`Hmx2d` or `HvxQuantRow`).
    pub kernel: PrefillMatmulKernel,
    /// Number of HMX units requested (`1` for `Hmx2d`, `0` for `HvxQuantRow`).
    pub n_hmx: u8,
    /// HVX worker threads assigned to the kernel (`1..=8`).
    pub hvx_workers: u8,
    /// `F32 -> F16` activation conversion workers (`min(hvx_workers, K / 32)` for `Hmx2d`, `0` for `HvxQuantRow`).
    pub act_workers: u8,
    /// Row prefetch count for `HvxQuantRow` (`1, 2, 4, 8, 16`); `0` for `Hmx2d`.
    pub n_prefetch: u8,
    /// Padded token-chunk height for `Hmx2d` (`32`); `0` for `HvxQuantRow`.
    pub mc: u32,
    /// Output-row chunk width (`M_chunk`, multiple of `32`) for `Hmx2d`; `0` for `HvxQuantRow`.
    pub n_chunk: u32,
    /// Host tile size in bytes (`576`).
    pub tile_host_bytes: u32,
    /// Aligned VTCM tile size in bytes (`640`).
    pub tile_vtcm_bytes: u32,
    /// Quantized `Q8_1` activation row size in bytes (`(round_up(K, 128) / 32) * 1280`).
    pub src1_row_bytes: u32,
    /// Exact VTCM reservation in bytes, verified `<= guarded budget`.
    pub vtcm_bytes: u32,
    /// Input column count (`K`).
    pub columns: usize,
    /// Output row count (`M`).
    pub rows: usize,
    /// Multi-token batch size (`N ∈ {2, 4, 8, 16, 32}`).
    pub tokens: usize,
}

impl PrefillKparams {
    /// Encode the exact 128-byte `kparams` descriptor written at `op_desc[72..200]`.
    #[must_use]
    pub fn encode_kparams(&self) -> [u8; 128] {
        let mut kp = [0_u8; 128];
        kp[0] = self.kernel.id();
        kp[3] = self.n_hmx;
        kp[4] = self.hvx_workers;
        match self.kernel {
            PrefillMatmulKernel::Hmx2d => {
                kp[5] = self.act_workers;
                write_u32_le(&mut kp, 8, self.mc);
                write_u32_le(&mut kp, 12, self.n_chunk);
            }
            PrefillMatmulKernel::HvxQuantRow => {
                kp[6] = self.n_prefetch;
            }
        }
        write_u32_le(&mut kp, 16, self.tile_host_bytes);
        write_u32_le(&mut kp, 20, self.tile_vtcm_bytes);
        write_u32_le(&mut kp, 24, self.src1_row_bytes);
        write_u32_le(&mut kp, 28, self.vtcm_bytes);

        let tokens_u32 = u32::try_from(self.tokens).unwrap_or(1);
        write_fastdiv(&mut kp, 36, tokens_u32);
        write_fastdiv(&mut kp, 44, tokens_u32);
        for offset in [52, 60, 68] {
            write_fastdiv(&mut kp, offset, 1);
        }
        if self.kernel == PrefillMatmulKernel::Hmx2d {
            let act_div = u32::from(self.act_workers.max(1));
            let cols_u32 = u32::try_from(self.columns).unwrap_or(1);
            write_fastdiv(&mut kp, 76, act_div);
            write_fastdiv(&mut kp, 84, cols_u32);
        }
        kp
    }
}

/// Reference to an already-resident `HTP_TYPE_Q2_0` weight extent inside one session arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefillWeightRef {
    /// Zero-based session arena index (`0` = primary working+weight buffer, `1..` = extra arena).
    pub arena_index: u16,
    /// Byte offset from the start of the weight arena (`arena_start`-relative for arena `0`).
    pub offset: usize,
    /// Input column count (`K`).
    pub columns: usize,
    /// Output row count (`M`).
    pub rows: usize,
    /// Exact packed `HTP_TYPE_Q2_0` byte size (`(M / 32) * (K / 64) * 576`).
    pub packed_bytes: usize,
}

impl PrefillWeightRef {
    /// Recover a validated [`PrefillWeightRef`] from an owner-checked [`NativeQ2WeightHandle`].
    ///
    /// # Errors
    /// Rejects foreign or out-of-bounds handles.
    pub fn from_registry_handle(
        registry: &NativeQ2WeightRegistry,
        handle: &NativeQ2WeightHandle,
    ) -> Result<Self, Error> {
        let range = registry.range(handle)?;
        Ok(Self {
            arena_index: handle.arena_index(),
            offset: range.start,
            columns: handle.columns(),
            rows: handle.rows(),
            packed_bytes: handle.packed_bytes(),
        })
    }
}

/// Host/DSP buffer descriptor corresponding to one 24-byte `htp_buf_desc` entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefillBufferDesc {
    /// Mapped DSP/host virtual base address.
    pub base: u64,
    /// Total mapped buffer byte length.
    pub size: usize,
    /// `FastRPC` buffer file descriptor.
    pub fd: u32,
}

/// Byte offsets and descriptor counts produced by [`build_resident_prefill_packet`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefillPacketLayout {
    /// Solved kernel parameters encoded into the packet.
    pub kparams: PrefillKparams,
    /// Byte offset of contiguous `[K, N]` `F32` input activations inside the working buffer.
    pub activation_offset: usize,
    /// Exact byte length of `[K, N]` `F32` input activations (`K * N * 4`).
    pub activation_bytes: usize,
    /// Byte offset of contiguous `[M, N]` `F32` outputs inside the working buffer.
    pub output_offset: usize,
    /// Exact byte length of `[M, N]` `F32` outputs (`M * N * 4`).
    pub output_bytes: usize,
    /// Minimum working buffer bytes required (`output_offset + output_bytes`).
    pub working_bytes: usize,
    /// Number of `htp_buf_desc` entries written at the head of the command buffer (`1` or `2`).
    pub n_bufs: u32,
}

impl PrefillPacketLayout {
    /// Compute the deterministic working-buffer layout for `kparams` without touching memory.
    ///
    /// # Errors
    /// Rejects arithmetic overflow.
    pub fn compute(kparams: PrefillKparams) -> Result<Self, PrefillAdmissionError> {
        let activation_bytes = kparams
            .columns
            .checked_mul(kparams.tokens)
            .and_then(|elems| elems.checked_mul(4))
            .ok_or(PrefillAdmissionError::ArithmeticOverflow)?;
        let output_bytes = kparams
            .rows
            .checked_mul(kparams.tokens)
            .and_then(|elems| elems.checked_mul(4))
            .ok_or(PrefillAdmissionError::ArithmeticOverflow)?;
        let activation_offset = PREFILL_COMMAND_BYTES;
        let output_offset = activation_offset
            .checked_add(activation_bytes)
            .and_then(|end| end.checked_next_multiple_of(128))
            .ok_or(PrefillAdmissionError::ArithmeticOverflow)?;
        let working_bytes = output_offset
            .checked_add(output_bytes)
            .ok_or(PrefillAdmissionError::ArithmeticOverflow)?;
        Ok(Self {
            kparams,
            activation_offset,
            activation_bytes,
            output_offset,
            output_bytes,
            working_bytes,
            n_bufs: 1,
        })
    }
}

/// Exact packed `HTP_TYPE_Q2_0` weight byte size for `[columns, rows]`.
///
/// # Errors
/// Rejects invalid geometry or arithmetic overflow.
pub fn expected_q2_weight_bytes(
    columns: usize,
    rows: usize,
) -> Result<usize, PrefillAdmissionError> {
    if !valid_q2_geometry(columns, rows) {
        return Err(PrefillAdmissionError::InvalidGeometry { columns, rows });
    }
    (rows / 32)
        .checked_mul(columns / 64)
        .and_then(|tiles| tiles.checked_mul(HTP_TENSOR_TILE_SIZE_Q2_0))
        .ok_or(PrefillAdmissionError::ArithmeticOverflow)
}

const fn valid_q2_geometry(columns: usize, rows: usize) -> bool {
    columns > 0
        && columns <= NATIVE_Q2_MAX_COLUMNS
        && columns.is_multiple_of(128)
        && rows > 0
        && rows <= NATIVE_Q2_MAX_ROWS
        && rows.is_multiple_of(32)
}

fn validate_dma_stride(
    profile: HtpArchProfile,
    stride_bytes: usize,
) -> Result<(), PrefillAdmissionError> {
    let stride_u64 =
        u64::try_from(stride_bytes).map_err(|_| PrefillAdmissionError::ArithmeticOverflow)?;
    if !profile.dma64_capable && requires_dma64_stride(stride_u64) {
        return Err(PrefillAdmissionError::Dma32StrideExceeded {
            stride_bytes: stride_u64,
        });
    }
    Ok(())
}

/// Compute the guarded VTCM byte budget available for `profile` and `columns`.
fn guarded_vtcm_budget(
    profile: HtpArchProfile,
    columns: usize,
    kernel: PrefillMatmulKernel,
) -> Result<u32, PrefillAdmissionError> {
    let desired = match kernel {
        PrefillMatmulKernel::Hmx2d => {
            if columns > 128 {
                NATIVE_Q2_VTCM_REQUEST_BYTES
            } else {
                HMX_Q2_VTCM_REQUEST_BYTES
            }
        }
        PrefillMatmulKernel::HvxQuantRow => {
            if columns > 6144 {
                NATIVE_Q2_VTCM_REQUEST_BYTES
            } else {
                HMX_Q2_VTCM_REQUEST_BYTES
            }
        }
    };
    let clamped = desired.min(profile.vtcm_bytes);
    clamped
        .checked_sub(HTP_VTCM_GUARD_BYTES)
        .ok_or(PrefillAdmissionError::VtcmExceeded {
            required_bytes: HTP_VTCM_GUARD_BYTES,
            budget_bytes: clamped,
        })
}

/// Solve `kparams` and verify strict VTCM and DMA32 bounds for an `N > 1` `Q2_0` matmul.
///
/// # Errors
/// Rejects `V2Hexagon20` (missing signed V2 binary), unsupported architectures,
/// `N` outside `{2, 4, 8, 16, 32}`, unaligned or out-of-range `K`/`M`, DMA32
/// stride overflow on `v73`, and VTCM overflow.
pub fn solve_prefill_kparams(
    abi: HtpAbiVersion,
    profile: HtpArchProfile,
    columns: usize,
    rows: usize,
    tokens: usize,
) -> Result<PrefillKparams, PrefillAdmissionError> {
    if abi.require_signed_native_q2().is_err() {
        return Err(PrefillAdmissionError::UnsupportedAbi(abi));
    }
    if !is_supported_htp_architecture(profile.architecture) {
        return Err(PrefillAdmissionError::UnsupportedArchitecture(
            profile.architecture,
        ));
    }
    if !is_supported_prefill_n(tokens) {
        return Err(PrefillAdmissionError::UnsupportedTokenCount(tokens));
    }
    if !valid_q2_geometry(columns, rows) {
        return Err(PrefillAdmissionError::InvalidGeometry { columns, rows });
    }
    let weight_bytes = expected_q2_weight_bytes(columns, rows)?;
    let act_bytes = columns
        .checked_mul(tokens)
        .and_then(|elems| elems.checked_mul(4))
        .ok_or(PrefillAdmissionError::ArithmeticOverflow)?;
    let out_bytes = rows
        .checked_mul(tokens)
        .and_then(|elems| elems.checked_mul(4))
        .ok_or(PrefillAdmissionError::ArithmeticOverflow)?;
    validate_dma_stride(profile, weight_bytes)?;
    validate_dma_stride(profile, act_bytes)?;
    validate_dma_stride(profile, out_bytes)?;
    let kernel = PrefillMatmulKernel::select(profile, tokens)
        .ok_or(PrefillAdmissionError::UnsupportedTokenCount(tokens))?;
    let budget_u32 = guarded_vtcm_budget(profile, columns, kernel)?;
    let budget =
        usize::try_from(budget_u32).map_err(|_| PrefillAdmissionError::ArithmeticOverflow)?;
    let src1_row_bytes_usize = (((columns + 127) >> 5) & !3)
        .checked_mul(PREFILL_Q8_1_GROUP_BYTES)
        .ok_or(PrefillAdmissionError::ArithmeticOverflow)?;
    let src1_row_bytes = u32::try_from(src1_row_bytes_usize)
        .map_err(|_| PrefillAdmissionError::ArithmeticOverflow)?;

    match kernel {
        PrefillMatmulKernel::Hmx2d => solve_hmx_2d(
            profile,
            columns,
            rows,
            tokens,
            src1_row_bytes,
            budget,
            budget_u32,
        ),
        PrefillMatmulKernel::HvxQuantRow => solve_hvx_quant_row(
            profile,
            columns,
            rows,
            tokens,
            src1_row_bytes_usize,
            src1_row_bytes,
            budget,
            budget_u32,
        ),
    }
}

/// Specialization of pinned `19cce691` `htp_mm_hmx_compute_chunks` / `solve_2d_params`
/// for arbitrary `K` (multiple of 128), `M` (multiple of 32), and `N ∈ {8, 16, 32}`.
///
/// Reproduces `hmx_projection::chunks` exactly at `K=128, N=8, vtcm=2 MiB`.
fn solve_hmx_2d(
    profile: HtpArchProfile,
    columns: usize,
    rows: usize,
    tokens: usize,
    src1_row_bytes: u32,
    budget: usize,
    budget_u32: u32,
) -> Result<PrefillKparams, PrefillAdmissionError> {
    let hvx_workers_u32 = profile.hvx_workers.clamp(1, PREFILL_MAX_HVX_THREADS);
    let hvx_workers =
        u8::try_from(hvx_workers_u32).map_err(|_| PrefillAdmissionError::ArithmeticOverflow)?;
    let act_workers_usize = (columns / 32).max(1).min(
        usize::try_from(hvx_workers_u32).map_err(|_| PrefillAdmissionError::ArithmeticOverflow)?,
    );
    let act_workers =
        u8::try_from(act_workers_usize).map_err(|_| PrefillAdmissionError::ArithmeticOverflow)?;
    let k_tiles = columns / 64;
    let vtcm_tile = usize::try_from(PREFILL_Q2_VTCM_TILE_BYTES)
        .map_err(|_| PrefillAdmissionError::ArithmeticOverflow)?;
    // Per-N cost matches hmx_projection.rs: k_tiles*640/32 + K*2 (at K=128: 40 + 256 = 296).
    let per_n = (k_tiles * vtcm_tile) / 32 + columns * 2;
    let per_m = 256_usize;
    let per_tile_pair = 2_usize;
    let estimate_overhead = PREFILL_HMX_OVERHEAD_BYTES + 256;
    let usable = budget.checked_sub(estimate_overhead).ok_or_else(|| {
        PrefillAdmissionError::VtcmExceeded {
            required_bytes: u32::try_from(estimate_overhead).unwrap_or(u32::MAX),
            budget_bytes: budget_u32,
        }
    })?;
    let mut best: Option<(usize, usize, usize, usize)> = None;
    let max_nc = rows.min(usable / per_n.max(1));
    let mut nc = 32_usize;
    while nc <= max_nc {
        let Some(remaining) = usable.checked_sub(nc * per_n) else {
            break;
        };
        let mc = (remaining / (per_m + nc * per_tile_pair) / 32 * 32).min(PREFILL_HMX_MC_PAD);
        if mc > 0 {
            let exact_bytes = hmx_2d_exact_vtcm_bytes(k_tiles, columns, nc)?;
            if exact_bytes <= budget {
                let blocks = rows.div_ceil(nc);
                let waste = if rows.is_multiple_of(nc) {
                    0
                } else {
                    nc - rows % nc
                };
                if best.is_none_or(|(best_blocks, best_waste, best_nc, _)| {
                    (blocks, waste, std::cmp::Reverse(nc))
                        < (best_blocks, best_waste, std::cmp::Reverse(best_nc))
                }) {
                    best = Some((blocks, waste, nc, exact_bytes));
                }
            }
        }
        nc += 32;
    }
    let Some((_, _, n_chunk_usize, vtcm_usize)) = best else {
        let min_required = hmx_2d_exact_vtcm_bytes(k_tiles, columns, 32)?;
        return Err(PrefillAdmissionError::VtcmExceeded {
            required_bytes: u32::try_from(min_required).unwrap_or(u32::MAX),
            budget_bytes: budget_u32,
        });
    };
    let n_chunk =
        u32::try_from(n_chunk_usize).map_err(|_| PrefillAdmissionError::ArithmeticOverflow)?;
    let vtcm_bytes =
        u32::try_from(vtcm_usize).map_err(|_| PrefillAdmissionError::ArithmeticOverflow)?;
    let mc =
        u32::try_from(PREFILL_HMX_MC_PAD).map_err(|_| PrefillAdmissionError::ArithmeticOverflow)?;
    Ok(PrefillKparams {
        kernel: PrefillMatmulKernel::Hmx2d,
        n_hmx: 1,
        hvx_workers,
        act_workers,
        n_prefetch: 0,
        mc,
        n_chunk,
        tile_host_bytes: PREFILL_Q2_HOST_TILE_BYTES,
        tile_vtcm_bytes: PREFILL_Q2_VTCM_TILE_BYTES,
        src1_row_bytes,
        vtcm_bytes,
        columns,
        rows,
        tokens,
    })
}

fn hmx_2d_exact_vtcm_bytes(
    k_tiles: usize,
    columns: usize,
    nc: usize,
) -> Result<usize, PrefillAdmissionError> {
    let vtcm_tile = usize::try_from(PREFILL_Q2_VTCM_TILE_BYTES)
        .map_err(|_| PrefillAdmissionError::ArithmeticOverflow)?;
    let weight = (nc / 32)
        .checked_mul(k_tiles)
        .and_then(|v| v.checked_mul(vtcm_tile))
        .and_then(|v| v.checked_next_multiple_of(2048))
        .ok_or(PrefillAdmissionError::ArithmeticOverflow)?;
    let output = PREFILL_HMX_MC_PAD
        .checked_mul(nc)
        .and_then(|v| v.checked_mul(2))
        .and_then(|v| v.checked_next_multiple_of(2048))
        .ok_or(PrefillAdmissionError::ArithmeticOverflow)?;
    let scratch = nc
        .checked_mul(columns)
        .and_then(|v| v.checked_mul(2))
        .and_then(|v| v.checked_next_multiple_of(2048))
        .ok_or(PrefillAdmissionError::ArithmeticOverflow)?;
    let compute_group = weight
        .checked_add(output)
        .and_then(|v| v.checked_add(scratch))
        .ok_or(PrefillAdmissionError::ArithmeticOverflow)?;
    let activation_temp = compute_group
        .clamp(PREFILL_HMX_ACT_TEMP_MIN, PREFILL_HMX_ACT_TEMP_MAX)
        .next_multiple_of(128);
    PREFILL_HMX_OVERHEAD_BYTES
        .checked_add(compute_group.max(activation_temp))
        .ok_or(PrefillAdmissionError::ArithmeticOverflow)
}

/// Specialization of pinned `19cce691` `HTP_MM_KERNEL_HVX_QUANT_ROW (6)` solver.
///
/// Reproduces `compute.rs::Q2_VTCM_BYTES` (`61_440`) exactly at `K=256, M=32, N=2, 1 HVX`.
#[expect(
    clippy::too_many_arguments,
    reason = "Keep VTCM budget and precomputed Q8_1 row size explicit without redundant recomputation"
)]
fn solve_hvx_quant_row(
    profile: HtpArchProfile,
    columns: usize,
    rows: usize,
    tokens: usize,
    src1_row_bytes_usize: usize,
    src1_row_bytes: u32,
    budget: usize,
    budget_u32: u32,
) -> Result<PrefillKparams, PrefillAdmissionError> {
    let max_workers = usize::try_from(profile.hvx_workers.clamp(1, PREFILL_MAX_HVX_THREADS))
        .map_err(|_| PrefillAdmissionError::ArithmeticOverflow)?;
    let n_threads = tokens.min(max_workers).max(1);
    let hvx_workers =
        u8::try_from(n_threads).map_err(|_| PrefillAdmissionError::ArithmeticOverflow)?;
    let k_tiles = columns / 64;
    let vtcm_tile = usize::try_from(PREFILL_Q2_VTCM_TILE_BYTES)
        .map_err(|_| PrefillAdmissionError::ArithmeticOverflow)?;
    let src1_vtcm = tokens
        .checked_mul(src1_row_bytes_usize)
        .ok_or(PrefillAdmissionError::ArithmeticOverflow)?;
    let raw_act_vtcm = tokens
        .checked_mul(columns)
        .and_then(|v| v.checked_mul(4))
        .and_then(|v| v.checked_next_multiple_of(128))
        .ok_or(PrefillAdmissionError::ArithmeticOverflow)?;
    let mut n_prefetch = 16_usize;
    let mut min_required = usize::MAX;
    while n_prefetch > 0 {
        let src0_per_thread = n_prefetch
            .checked_mul(k_tiles)
            .and_then(|v| v.checked_mul(vtcm_tile))
            .ok_or(PrefillAdmissionError::ArithmeticOverflow)?;
        let src0_vtcm = src0_per_thread
            .checked_mul(n_threads)
            .ok_or(PrefillAdmissionError::ArithmeticOverflow)?;
        let total = src1_vtcm
            .checked_add(src0_vtcm.max(raw_act_vtcm))
            .ok_or(PrefillAdmissionError::ArithmeticOverflow)?;
        min_required = total;
        if total <= budget {
            return Ok(PrefillKparams {
                kernel: PrefillMatmulKernel::HvxQuantRow,
                n_hmx: 0,
                hvx_workers,
                act_workers: 0,
                n_prefetch: u8::try_from(n_prefetch)
                    .map_err(|_| PrefillAdmissionError::ArithmeticOverflow)?,
                mc: 0,
                n_chunk: 0,
                tile_host_bytes: PREFILL_Q2_HOST_TILE_BYTES,
                tile_vtcm_bytes: PREFILL_Q2_VTCM_TILE_BYTES,
                src1_row_bytes,
                vtcm_bytes: u32::try_from(total)
                    .map_err(|_| PrefillAdmissionError::ArithmeticOverflow)?,
                columns,
                rows,
                tokens,
            });
        }
        n_prefetch >>= 1;
    }
    Err(PrefillAdmissionError::VtcmExceeded {
        required_bytes: u32::try_from(min_required).unwrap_or(u32::MAX),
        budget_bytes: budget_u32,
    })
}

/// Build one single-op resident `N > 1` `HTP_TYPE_Q2_0` matmul packet over an
/// already-resident weight extent and contiguous `[K, N]` `F32` activations.
///
/// The caller owns the destination buffer and guarantees `arena_start <= bytes.len()`.
/// All `[M, N]` output elements are poisoned with [`PREFILL_OUTPUT_POISON_BITS`] before
/// submission so partial writes cannot masquerade as valid results.
///
/// # Errors
/// Rejects unsupported ABI/architecture/`N`/geometry, VTCM overflow, DMA32 stride
/// overflow, non-finite activations, mismatched or out-of-bounds resident weight
/// references, or insufficient working-buffer capacity.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Explicitly binds ABI, hardware profile, primary/extra buffer descriptors, resident weight handle and activations in one cohesive wire writer"
)]
pub fn build_resident_prefill_packet(
    abi: HtpAbiVersion,
    profile: HtpArchProfile,
    bytes: &mut [u8],
    primary: PrefillBufferDesc,
    arena_start: usize,
    extra_arenas: &[PrefillBufferDesc],
    weight: PrefillWeightRef,
    activations: &[f32],
    tokens: usize,
) -> Result<PrefillPacketLayout, PrefillAdmissionError> {
    let kparams = solve_prefill_kparams(abi, profile, weight.columns, weight.rows, tokens)?;
    let expected_weight_bytes = expected_q2_weight_bytes(weight.columns, weight.rows)?;
    if weight.packed_bytes != expected_weight_bytes {
        return Err(PrefillAdmissionError::InvalidWeightRef);
    }
    let expected_act_elems = weight
        .columns
        .checked_mul(tokens)
        .ok_or(PrefillAdmissionError::ArithmeticOverflow)?;
    if activations.len() != expected_act_elems {
        return Err(PrefillAdmissionError::InvalidGeometry {
            columns: weight.columns,
            rows: weight.rows,
        });
    }
    if !native_q2::is_finite_f32_slice(activations) {
        return Err(PrefillAdmissionError::NonFiniteActivation);
    }
    let mut layout = PrefillPacketLayout::compute(kparams)?;
    if arena_start > bytes.len() || layout.working_bytes > arena_start {
        return Err(PrefillAdmissionError::BufferOutOfBounds);
    }
    let allocation_bytes = bytes.len();
    let (weight_offset, extra_buf) = if weight.arena_index == 0 {
        let start = arena_start
            .checked_add(weight.offset)
            .ok_or(PrefillAdmissionError::BufferOutOfBounds)?;
        let end = start
            .checked_add(weight.packed_bytes)
            .ok_or(PrefillAdmissionError::BufferOutOfBounds)?;
        if end > allocation_bytes {
            return Err(PrefillAdmissionError::BufferOutOfBounds);
        }
        (start, None)
    } else {
        let extra_idx = usize::from(weight.arena_index - 1);
        let extra = extra_arenas
            .get(extra_idx)
            .copied()
            .ok_or(PrefillAdmissionError::BufferOutOfBounds)?;
        let end = weight
            .offset
            .checked_add(weight.packed_bytes)
            .ok_or(PrefillAdmissionError::BufferOutOfBounds)?;
        if end > extra.size {
            return Err(PrefillAdmissionError::BufferOutOfBounds);
        }
        (weight.offset, Some(extra))
    };

    let weight_bi = u16::from(extra_buf.is_some());
    let n_bufs_usize = usize::from(weight_bi) + 1;
    layout.n_bufs =
        u32::try_from(n_bufs_usize).map_err(|_| PrefillAdmissionError::ArithmeticOverflow)?;
    let tensors_base = n_bufs_usize * PREFILL_BUF_DESC_BYTES;
    let op_desc = tensors_base + 3 * PREFILL_TENSOR_DESC_BYTES;
    if op_desc + PREFILL_OP_DESC_BYTES > PREFILL_COMMAND_BYTES {
        return Err(PrefillAdmissionError::BufferOutOfBounds);
    }

    let op_id = HtpOpCode::MulMat
        .wire_id(abi)
        .ok_or(PrefillAdmissionError::UnsupportedAbi(abi))?;
    let working = bytes
        .get_mut(..arena_start)
        .ok_or(PrefillAdmissionError::BufferOutOfBounds)?;
    working[..PREFILL_COMMAND_BYTES].fill(0);

    // Primary buffer descriptor.
    write_u64_le(working, 0, primary.base);
    write_u64_le(
        working,
        8,
        u64::try_from(allocation_bytes).map_err(|_| PrefillAdmissionError::ArithmeticOverflow)?,
    );
    write_u32_le(working, 20, primary.fd);
    if let Some(extra) = extra_buf {
        write_u64_le(working, 24, extra.base);
        write_u64_le(
            working,
            32,
            u64::try_from(extra.size).map_err(|_| PrefillAdmissionError::ArithmeticOverflow)?,
        );
        write_u32_le(working, 44, extra.fd);
    }

    let weight_row_bytes = 36 * (weight.columns / 128);
    let act_row_bytes = weight.columns * 4;
    let out_row_bytes = weight.rows * 4;

    // Tensor 0: resident HTP_TYPE_Q2_0 weight [K, M, 1, 1].
    write_tensor_desc(
        working,
        tensors_base,
        weight_offset,
        weight.packed_bytes,
        PREFILL_WEIGHT_FLAGS,
        PREFILL_Q2_TYPE_ID,
        weight_bi,
        0,
        [weight.columns, weight.rows, 1, 1],
        [
            18,
            weight_row_bytes,
            weight.packed_bytes,
            weight.packed_bytes,
        ],
    )?;
    // Tensor 1: contiguous F32 activation [K, N, 1, 1].
    write_tensor_desc(
        working,
        tensors_base + PREFILL_TENSOR_DESC_BYTES,
        layout.activation_offset,
        layout.activation_bytes,
        0,
        PREFILL_F32_TYPE_ID,
        0,
        1,
        [weight.columns, tokens, 1, 1],
        [
            4,
            act_row_bytes,
            layout.activation_bytes,
            layout.activation_bytes,
        ],
    )?;
    // Tensor 2: contiguous F32 output [M, N, 1, 1].
    write_tensor_desc(
        working,
        tensors_base + 2 * PREFILL_TENSOR_DESC_BYTES,
        layout.output_offset,
        layout.output_bytes,
        0,
        PREFILL_F32_TYPE_ID,
        0,
        2,
        [weight.rows, tokens, 1, 1],
        [4, out_row_bytes, layout.output_bytes, layout.output_bytes],
    )?;

    // Operation descriptor.
    write_u32_le(working, op_desc, op_id);
    let encoded_kp = kparams.encode_kparams();
    working[op_desc + 72..op_desc + 200].copy_from_slice(&encoded_kp);
    working[op_desc + 200..op_desc + 228].fill(0xff);
    write_u16_le(working, op_desc + 200, 0);
    write_u16_le(working, op_desc + 202, 1);
    write_u16_le(working, op_desc + 220, 2);

    // Copy contiguous [K, N] F32 activations.
    let act_slice =
        &mut working[layout.activation_offset..layout.activation_offset + layout.activation_bytes];
    for (dst, &value) in act_slice.as_chunks_mut::<4>().0.iter_mut().zip(activations) {
        *dst = value.to_bits().to_le_bytes();
    }
    // NaN-poison entire [M, N] output region.
    let out_slice = &mut working[layout.output_offset..layout.output_offset + layout.output_bytes];
    out_slice
        .as_chunks_mut::<4>()
        .0
        .fill(PREFILL_OUTPUT_POISON_BITS.to_le_bytes());

    Ok(layout)
}

#[expect(
    clippy::too_many_arguments,
    reason = "Maps directly onto the 56-byte htp_tensor wire layout"
)]
fn write_tensor_desc(
    bytes: &mut [u8],
    desc: usize,
    offset: usize,
    size: usize,
    flags: u32,
    tensor_type: u32,
    bi: u16,
    ti: u16,
    ne: [usize; 4],
    nb: [usize; 4],
) -> Result<(), PrefillAdmissionError> {
    write_u64_le(
        bytes,
        desc,
        u64::try_from(offset).map_err(|_| PrefillAdmissionError::ArithmeticOverflow)?,
    );
    write_u32_le(
        bytes,
        desc + 8,
        u32::try_from(size).map_err(|_| PrefillAdmissionError::ArithmeticOverflow)?,
    );
    write_u32_le(bytes, desc + 12, flags);
    write_u32_le(bytes, desc + 16, tensor_type);
    write_u16_le(bytes, desc + 20, bi);
    write_u16_le(bytes, desc + 22, ti);
    for (idx, value) in ne.into_iter().enumerate() {
        write_u32_le(
            bytes,
            desc + 24 + idx * 4,
            u32::try_from(value).map_err(|_| PrefillAdmissionError::ArithmeticOverflow)?,
        );
    }
    for (idx, value) in nb.into_iter().enumerate() {
        write_u32_le(
            bytes,
            desc + 40 + idx * 4,
            u32::try_from(value).map_err(|_| PrefillAdmissionError::ArithmeticOverflow)?,
        );
    }
    Ok(())
}

fn write_fastdiv(kp: &mut [u8; 128], offset: usize, divisor: u32) {
    let packed = htp_fastdiv(divisor);
    let magic = u32::try_from(packed & 0xffff_ffff).unwrap_or(1);
    let shift = u32::try_from(packed >> 32).unwrap_or(0);
    write_u32_le(kp, offset, magic);
    write_u32_le(kp, offset + 4, shift);
}

fn write_u16_le(bytes: &mut [u8], offset: usize, value: u16) {
    bytes[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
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

    fn read_u16_le(bytes: &[u8], offset: usize) -> Result<u16, PrefillAdmissionError> {
        let raw = bytes
            .get(offset..offset + 2)
            .ok_or(PrefillAdmissionError::BufferOutOfBounds)?;
        Ok(u16::from_le_bytes([raw[0], raw[1]]))
    }

    fn read_u32_le(bytes: &[u8], offset: usize) -> Result<u32, PrefillAdmissionError> {
        let raw = bytes
            .get(offset..offset + 4)
            .ok_or(PrefillAdmissionError::BufferOutOfBounds)?;
        Ok(u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]))
    }

    fn read_u64_le(bytes: &[u8], offset: usize) -> Result<u64, PrefillAdmissionError> {
        let raw = bytes
            .get(offset..offset + 8)
            .ok_or(PrefillAdmissionError::BufferOutOfBounds)?;
        let arr: [u8; 8] = raw
            .try_into()
            .map_err(|_| PrefillAdmissionError::BufferOutOfBounds)?;
        Ok(u64::from_le_bytes(arr))
    }

    #[test]
    fn hvx_quant_row_matches_verified_compute_fixture_exact_vtcm()
    -> Result<(), PrefillAdmissionError> {
        let single_hvx_v81 = HtpArchProfile {
            architecture: 81,
            hvx_workers: 1,
            vtcm_bytes: HMX_Q2_VTCM_REQUEST_BYTES,
            dma64_capable: true,
        };
        let kp = solve_prefill_kparams(HtpAbiVersion::V1GenieX010, single_hvx_v81, 256, 32, 2)?;
        assert_eq!(kp.kernel, PrefillMatmulKernel::HvxQuantRow);
        assert_eq!(kp.hvx_workers, 1);
        assert_eq!(kp.n_prefetch, 16);
        assert_eq!(kp.src1_row_bytes, 10_240);
        // Matches compute.rs Q2_VTCM_BYTES exactly: 2 * 10240 + max(16 * 4 * 640, 2048).
        assert_eq!(kp.vtcm_bytes, 61_440);
        let encoded = kp.encode_kparams();
        assert_eq!(encoded[0], 6);
        assert_eq!(encoded[4], 1);
        assert_eq!(encoded[6], 16);
        assert_eq!(read_u32_le(&encoded, 16)?, 576);
        assert_eq!(read_u32_le(&encoded, 20)?, 640);
        assert_eq!(read_u32_le(&encoded, 24)?, 10_240);
        assert_eq!(read_u32_le(&encoded, 28)?, 61_440);
        // init_fastdiv_values(2) = (1, 1), (1) = (1, 0).
        assert_eq!(read_u32_le(&encoded, 36)?, 1);
        assert_eq!(read_u32_le(&encoded, 40)?, 1);
        assert_eq!(read_u32_le(&encoded, 44)?, 1);
        assert_eq!(read_u32_le(&encoded, 48)?, 1);
        assert_eq!(read_u32_le(&encoded, 52)?, 1);
        assert_eq!(read_u32_le(&encoded, 56)?, 0);
        Ok(())
    }

    #[test]
    fn hmx_2d_matches_verified_hmx_projection_exact_chunks_and_vtcm()
    -> Result<(), PrefillAdmissionError> {
        let v81_2m = HtpArchProfile {
            architecture: 81,
            hvx_workers: 8,
            vtcm_bytes: HMX_Q2_VTCM_REQUEST_BYTES,
            dma64_capable: true,
        };
        for (rows, expected_chunk, expected_vtcm) in [
            (32_usize, 32_u32, 22_528_u32),
            (64, 64, 34_816),
            (17_408, 4_352, 1_576_960),
        ] {
            let kp = solve_prefill_kparams(HtpAbiVersion::V1GenieX010, v81_2m, 128, rows, 8)?;
            assert_eq!(kp.kernel, PrefillMatmulKernel::Hmx2d);
            assert_eq!(kp.n_hmx, 1);
            assert_eq!(kp.hvx_workers, 8);
            assert_eq!(kp.act_workers, 4);
            assert_eq!(kp.mc, 32);
            assert_eq!(kp.n_chunk, expected_chunk);
            assert_eq!(kp.src1_row_bytes, 5_120);
            assert_eq!(kp.vtcm_bytes, expected_vtcm);
            let encoded = kp.encode_kparams();
            assert_eq!(encoded[0], 1);
            assert_eq!(encoded[3], 1);
            assert_eq!(encoded[4], 8);
            assert_eq!(encoded[5], 4);
            assert_eq!(read_u32_le(&encoded, 76)?, 1);
            assert_eq!(read_u32_le(&encoded, 80)?, 2);
            assert_eq!(read_u32_le(&encoded, 84)?, 1);
            assert_eq!(read_u32_le(&encoded, 88)?, 7);
        }
        Ok(())
    }

    #[test]
    fn solver_selects_kernel_by_arch_and_n_and_enforces_v73_vtcm()
    -> Result<(), PrefillAdmissionError> {
        let v81 = HtpArchProfile::v81();
        let v73 = HtpArchProfile::v73_default();
        for n in [2, 4] {
            let kp = solve_prefill_kparams(HtpAbiVersion::V1GenieX010, v81, 5120, 17_408, n)?;
            assert_eq!(kp.kernel, PrefillMatmulKernel::HvxQuantRow);
            assert!(kp.vtcm_bytes <= v81.vtcm_bytes - HTP_VTCM_GUARD_BYTES);
        }
        for n in [8, 16, 32] {
            let kp = solve_prefill_kparams(HtpAbiVersion::V1GenieX010, v81, 5120, 17_408, n)?;
            assert_eq!(kp.kernel, PrefillMatmulKernel::Hmx2d);
            assert!(kp.vtcm_bytes <= v81.vtcm_bytes - HTP_VTCM_GUARD_BYTES);
            assert!(kp.n_chunk >= 32 && kp.n_chunk.is_multiple_of(32));
        }
        // v73 always chooses HVX_QUANT_ROW and rejects N=16/32 at K=5120 (exceeds 2 MiB VTCM).
        for n in [2, 4] {
            let kp = solve_prefill_kparams(HtpAbiVersion::V1GenieX010, v73, 5120, 4096, n)?;
            assert_eq!(kp.kernel, PrefillMatmulKernel::HvxQuantRow);
            assert!(kp.vtcm_bytes <= v73.vtcm_bytes - HTP_VTCM_GUARD_BYTES);
        }
        assert!(matches!(
            solve_prefill_kparams(HtpAbiVersion::V1GenieX010, v73, 5120, 4096, 16),
            Err(PrefillAdmissionError::VtcmExceeded { .. })
        ));
        assert!(matches!(
            solve_prefill_kparams(HtpAbiVersion::V1GenieX010, v73, 5120, 4096, 32),
            Err(PrefillAdmissionError::VtcmExceeded { .. })
        ));
        Ok(())
    }

    #[test]
    fn admission_rejects_v2_invalid_n_bad_geometry_and_dma32_overflow() {
        let v81 = HtpArchProfile::v81();
        assert_eq!(
            solve_prefill_kparams(HtpAbiVersion::V2Hexagon20, v81, 128, 32, 8),
            Err(PrefillAdmissionError::UnsupportedAbi(
                HtpAbiVersion::V2Hexagon20
            ))
        );
        for bad_n in [0, 1, 3, 5, 7, 12, 33, 64] {
            assert_eq!(
                solve_prefill_kparams(HtpAbiVersion::V1GenieX010, v81, 128, 32, bad_n),
                Err(PrefillAdmissionError::UnsupportedTokenCount(bad_n))
            );
        }
        for (cols, rows) in [(0, 32), (64, 32), (128, 0), (128, 16), (17_536, 32)] {
            assert_eq!(
                solve_prefill_kparams(HtpAbiVersion::V1GenieX010, v81, cols, rows, 8),
                Err(PrefillAdmissionError::InvalidGeometry {
                    columns: cols,
                    rows
                })
            );
        }
        let v73 = HtpArchProfile::v73_default();
        // K=5120, M=17408 -> weight_bytes = 25,067,520 > 16 MiB DMA32 limit.
        assert!(matches!(
            solve_prefill_kparams(HtpAbiVersion::V1GenieX010, v73, 5120, 17_408, 2),
            Err(PrefillAdmissionError::Dma32StrideExceeded { .. })
        ));
        const {
            assert!(crate::HTP_DMA32_MAX_STRIDE_BYTES < 25_067_520);
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Verifies all buffer, tensor, op, payload and poison fields plus nonfinite rejection in one fixture"
    )]
    fn resident_packet_builder_encodes_primary_and_extra_arena_descriptors()
    -> Result<(), PrefillAdmissionError> {
        let v81 = HtpArchProfile::v81();
        let columns = 256_usize;
        let rows = 64_usize;
        let tokens = 8_usize;
        let weight_bytes = expected_q2_weight_bytes(columns, rows)?;
        let kparams =
            solve_prefill_kparams(HtpAbiVersion::V1GenieX010, v81, columns, rows, tokens)?;
        let expected_layout = PrefillPacketLayout::compute(kparams)?;
        let arena_start = expected_layout.working_bytes.next_multiple_of(4096);
        let mut buf = vec![0_u8; arena_start + weight_bytes + 4096];
        let activations: Vec<f32> = (0..columns * tokens)
            .map(|i| f32::from(i16::try_from(i % 17).unwrap_or(0)) * 0.25)
            .collect();

        // Extra arena (arena_index = 1 -> bi = 1, n_bufs = 2).
        let extra = PrefillBufferDesc {
            base: 0x0040_0000,
            size: weight_bytes + 1024,
            fd: 9,
        };
        let weight = PrefillWeightRef {
            arena_index: 1,
            offset: 256,
            columns,
            rows,
            packed_bytes: weight_bytes,
        };
        let buf_len = buf.len();
        let built = build_resident_prefill_packet(
            HtpAbiVersion::V1GenieX010,
            v81,
            &mut buf,
            PrefillBufferDesc {
                base: 0x0010_0000,
                size: buf_len,
                fd: 7,
            },
            arena_start,
            &[extra],
            weight,
            &activations,
            tokens,
        )?;
        assert_eq!(built.n_bufs, 2);
        assert_eq!(read_u64_le(&buf, 0)?, 0x0010_0000);
        assert_eq!(read_u32_le(&buf, 20)?, 7);
        assert_eq!(read_u64_le(&buf, 24)?, 0x0040_0000);
        assert_eq!(read_u32_le(&buf, 44)?, 9);

        let tensors_base = 48_usize;
        // Weight tensor: Q2_0 (42), flags=3, bi=1, ti=0, ne=[256, 64, 1, 1].
        assert_eq!(read_u64_le(&buf, tensors_base)?, 256);
        assert_eq!(read_u32_le(&buf, tensors_base + 12)?, 3);
        assert_eq!(read_u32_le(&buf, tensors_base + 16)?, 42);
        assert_eq!(read_u16_le(&buf, tensors_base + 20)?, 1);
        assert_eq!(read_u32_le(&buf, tensors_base + 24)?, 256);
        assert_eq!(read_u32_le(&buf, tensors_base + 28)?, 64);

        // Activation tensor: F32 (0), ne=[256, 8, 1, 1].
        let act_desc = tensors_base + 56;
        assert_eq!(read_u32_le(&buf, act_desc + 16)?, 0);
        assert_eq!(read_u32_le(&buf, act_desc + 24)?, 256);
        assert_eq!(read_u32_le(&buf, act_desc + 28)?, 8);
        assert_eq!(read_u32_le(&buf, act_desc + 44)?, 256 * 4);

        // Output tensor: F32 (0), ne=[64, 8, 1, 1].
        let out_desc = act_desc + 56;
        assert_eq!(read_u32_le(&buf, out_desc + 24)?, 64);
        assert_eq!(read_u32_le(&buf, out_desc + 28)?, 8);
        assert_eq!(read_u32_le(&buf, out_desc + 44)?, 64 * 4);

        // Operation descriptor: HTP_OP_MUL_MAT = 4, HMX_2D = 1.
        let op_desc = out_desc + 56;
        assert_eq!(read_u32_le(&buf, op_desc)?, 4);
        assert_eq!(buf[op_desc + 72], 1);
        assert_eq!(read_u16_le(&buf, op_desc + 200)?, 0);
        assert_eq!(read_u16_le(&buf, op_desc + 202)?, 1);
        assert_eq!(read_u16_le(&buf, op_desc + 220)?, 2);

        // Verify activations copied bit-for-bit and output NaN-poisoned.
        assert_eq!(
            read_u32_le(&buf, built.activation_offset)?,
            activations[0].to_bits()
        );
        assert_eq!(
            read_u32_le(&buf, built.output_offset)?,
            PREFILL_OUTPUT_POISON_BITS
        );
        assert_eq!(
            read_u32_le(&buf, built.output_offset + built.output_bytes - 4)?,
            PREFILL_OUTPUT_POISON_BITS
        );

        // Non-finite activation rejects before mutating the output buffer.
        let mut bad_act = activations;
        bad_act[3] = f32::NAN;
        assert_eq!(
            build_resident_prefill_packet(
                HtpAbiVersion::V1GenieX010,
                v81,
                &mut buf,
                PrefillBufferDesc {
                    base: 0x0010_0000,
                    size: buf_len,
                    fd: 7,
                },
                arena_start,
                &[extra],
                weight,
                &bad_act,
                tokens,
            ),
            Err(PrefillAdmissionError::NonFiniteActivation)
        );
        Ok(())
    }
}
