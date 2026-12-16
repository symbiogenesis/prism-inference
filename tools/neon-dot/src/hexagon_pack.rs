//! Byte-exact ARM64 NEON `PQ2_0` and `PTQ1_0` to Hexagon HVX 32x64 tile packers
//! with portable scalar fallbacks.
//!
//! Each `128`-weight source block (`34` bytes for `PQ2_0`, `28` bytes for `PTQ1_0`)
//! maps to one row across two consecutive `576`-byte Hexagon `HTP_TYPE_Q2_0` tiles
//! (`1,152` bytes total per tile pair), repeating the validated binary16 scale in
//! both tiles and rejecting nonfinite scales (`(scale_bits & 0x7c00) == 0x7c00`).

use core::fmt;

/// Encoded byte length of one `PQ2_0` block (`128` weights).
pub const PQ2_BLOCK_BYTES: usize = 34;

/// Encoded byte length of one `PTQ1_0` block (`128` weights).
pub const PTQ1_BLOCK_BYTES: usize = 28;

/// Number of rows in one Hexagon HVX `32x64` tile.
pub const HTP_Q2_TILE_ROWS: usize = 32;

/// Combined byte length of two consecutive `32x64` Hexagon `HTP_TYPE_Q2_0` tiles (`128` weights x `32` rows).
pub const HTP_Q2_TILE_PAIR_BYTES: usize = 1152;

/// Geometry identifying one `32`-row group inside a packed `PQ2_0` or `PTQ1_0` tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HexagonRowGroupGeometry {
    /// Total `128`-weight blocks per tensor row (`columns / 128`).
    pub total_blocks: usize,
    /// First active row in the chunk.
    pub row_start: usize,
    /// Row offset of the current `32`-row group relative to `row_start`.
    pub group_row_start: usize,
    /// Active rows in this group (`0..=32`).
    pub group_rows: usize,
    /// First `128`-weight column block in the chunk.
    pub block_start: usize,
}

/// Rejection reasons for Hexagon HVX tile packing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HexagonPackError {
    /// Source block or destination tile-pair slice length or geometry was invalid.
    InvalidExtent,
    /// Row index or active row count exceeded `HTP_Q2_TILE_ROWS` (`32`).
    InvalidRow,
    /// Source block binary16 scale was nonfinite (`(scale_bits & 0x7c00) == 0x7c00`).
    NonfiniteScale,
}

impl fmt::Display for HexagonPackError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidExtent => formatter.write_str("invalid Hexagon tile pack extent"),
            Self::InvalidRow => formatter.write_str("invalid Hexagon tile row index"),
            Self::NonfiniteScale => formatter.write_str("nonfinite Hexagon Q2 scale"),
        }
    }
}

impl std::error::Error for HexagonPackError {}

#[inline]
const fn is_finite_f16_bits(scale_bytes: [u8; 2]) -> bool {
    (u16::from_le_bytes(scale_bytes) & 0x7c00) != 0x7c00
}

#[inline]
fn validate_row_group_geometry(
    geometry: HexagonRowGroupGeometry,
    tile_pair_count: usize,
) -> Result<(), HexagonPackError> {
    if geometry.group_rows > HTP_Q2_TILE_ROWS {
        return Err(HexagonPackError::InvalidRow);
    }
    if geometry
        .block_start
        .checked_add(tile_pair_count)
        .is_none_or(|end| end > geometry.total_blocks)
    {
        return Err(HexagonPackError::InvalidExtent);
    }
    Ok(())
}

#[inline]
fn row_block_slice(
    tensor_data: &[u8],
    geometry: HexagonRowGroupGeometry,
    row_in_tile: usize,
    chunk_blocks: usize,
    block_bytes: usize,
) -> Result<&[u8], HexagonPackError> {
    let local_row = geometry
        .group_row_start
        .checked_add(row_in_tile)
        .ok_or(HexagonPackError::InvalidExtent)?;
    let full_row = geometry
        .row_start
        .checked_add(local_row)
        .ok_or(HexagonPackError::InvalidExtent)?;
    let row_block_base = full_row
        .checked_mul(geometry.total_blocks)
        .and_then(|base| base.checked_add(geometry.block_start))
        .ok_or(HexagonPackError::InvalidExtent)?;
    let byte_start = row_block_base
        .checked_mul(block_bytes)
        .ok_or(HexagonPackError::InvalidExtent)?;
    let byte_len = chunk_blocks
        .checked_mul(block_bytes)
        .ok_or(HexagonPackError::InvalidExtent)?;
    let byte_end = byte_start
        .checked_add(byte_len)
        .ok_or(HexagonPackError::InvalidExtent)?;
    tensor_data
        .get(byte_start..byte_end)
        .ok_or(HexagonPackError::InvalidExtent)
}

/// Pack one `34`-byte `PQ2_0` block into `row_in_tile` of a `1,152`-byte Hexagon HVX tile pair.
///
/// Uses baseline ARM64 NEON when compiled for little-endian `aarch64` with `neon`,
/// and exact scalar arithmetic elsewhere.
///
/// # Errors
/// Rejects wrong slice lengths (`original.len() != 34` or `pair_buf.len() != 1152`),
/// `row_in_tile >= 32`, or nonfinite binary16 scales (`(scale_bits & 0x7c00) == 0x7c00`).
#[inline]
pub fn pack_pq2_tile_neon(
    original: &[u8],
    row_in_tile: usize,
    pair_buf: &mut [u8],
) -> Result<(), HexagonPackError> {
    let original: &[u8; PQ2_BLOCK_BYTES] = original
        .try_into()
        .map_err(|_| HexagonPackError::InvalidExtent)?;
    if row_in_tile >= HTP_Q2_TILE_ROWS {
        return Err(HexagonPackError::InvalidRow);
    }
    let pair_buf: &mut [u8; HTP_Q2_TILE_PAIR_BYTES] = pair_buf
        .try_into()
        .map_err(|_| HexagonPackError::InvalidExtent)?;
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    {
        aarch64::pack_pq2_block(original, row_in_tile, pair_buf)
    }
    #[cfg(not(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    )))]
    {
        portable::pack_pq2_block(original, row_in_tile, pair_buf)
    }
}

/// Pack one `28`-byte `PTQ1_0` block into `row_in_tile` of a `1,152`-byte Hexagon HVX tile pair.
///
/// Uses baseline ARM64 NEON when compiled for little-endian `aarch64` with `neon`,
/// and exact scalar arithmetic elsewhere.
///
/// # Errors
/// Rejects wrong slice lengths (`original.len() != 28` or `pair_buf.len() != 1152`),
/// `row_in_tile >= 32`, or nonfinite binary16 scales (`(scale_bits & 0x7c00) == 0x7c00`).
#[inline]
pub fn pack_ptq1_tile_neon(
    original: &[u8],
    row_in_tile: usize,
    pair_buf: &mut [u8],
) -> Result<(), HexagonPackError> {
    let original: &[u8; PTQ1_BLOCK_BYTES] = original
        .try_into()
        .map_err(|_| HexagonPackError::InvalidExtent)?;
    if row_in_tile >= HTP_Q2_TILE_ROWS {
        return Err(HexagonPackError::InvalidRow);
    }
    let pair_buf: &mut [u8; HTP_Q2_TILE_PAIR_BYTES] = pair_buf
        .try_into()
        .map_err(|_| HexagonPackError::InvalidExtent)?;
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    {
        aarch64::pack_ptq1_block(original, row_in_tile, pair_buf)
    }
    #[cfg(not(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    )))]
    {
        portable::pack_ptq1_block(original, row_in_tile, pair_buf)
    }
}

/// Pack a `PQ2_0` `32`-row group into `tile_pairs` using baseline ARM64 NEON 4-row
/// vector transposes when available, or exact scalar fallback otherwise.
///
/// # Errors
/// Rejects `group_rows > 32`, out-of-bounds source slices, or nonfinite binary16 scales.
pub fn pack_pq2_row_group_neon(
    tensor_data: &[u8],
    geometry: HexagonRowGroupGeometry,
    tile_pairs: &mut [[u8; HTP_Q2_TILE_PAIR_BYTES]],
) -> Result<(), HexagonPackError> {
    validate_row_group_geometry(geometry, tile_pairs.len())?;
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    {
        aarch64::pack_pq2_row_group(tensor_data, geometry, tile_pairs)
    }
    #[cfg(not(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    )))]
    {
        portable::pack_pq2_row_group(tensor_data, geometry, tile_pairs)
    }
}

/// Pack a `PTQ1_0` `32`-row group into `tile_pairs` using baseline ARM64 NEON 4-row
/// vector trit decoding and transposes when available, or exact scalar fallback otherwise.
///
/// # Errors
/// Rejects `group_rows > 32`, out-of-bounds source slices, or nonfinite binary16 scales.
pub fn pack_ptq1_row_group_neon(
    tensor_data: &[u8],
    geometry: HexagonRowGroupGeometry,
    tile_pairs: &mut [[u8; HTP_Q2_TILE_PAIR_BYTES]],
) -> Result<(), HexagonPackError> {
    validate_row_group_geometry(geometry, tile_pairs.len())?;
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    {
        aarch64::pack_ptq1_row_group(tensor_data, geometry, tile_pairs)
    }
    #[cfg(not(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    )))]
    {
        portable::pack_ptq1_row_group(tensor_data, geometry, tile_pairs)
    }
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
#[allow(
    unsafe_code,
    reason = "Baseline ARM64 NEON intrinsics stay behind checked fixed-size array and slice boundaries."
)]
mod aarch64 {
    use core::arch::aarch64::{
        uint8x8_t, uint8x16_t, uint32x4_t, vaddq_u16, vandq_u16, vandq_u64, vdupq_n_u16,
        vdupq_n_u32, vdupq_n_u64, veorq_u64, vget_high_u8, vget_lane_u32, vget_low_u8,
        vgetq_lane_u32, vld1_u8, vld1q_u8, vld1q_u32, vmovl_u8, vmovn_u16, vorrq_u32,
        vreinterpret_u32_u8, vreinterpretq_u8_u16, vreinterpretq_u8_u64, vreinterpretq_u32_u8,
        vreinterpretq_u32_u64, vreinterpretq_u64_u8, vreinterpretq_u64_u32, vshlq_n_u16,
        vshlq_n_u32, vshlq_n_u64, vshrq_n_u16, vshrq_n_u64, vst1q_u8, vtrn1q_u32, vtrn1q_u64,
        vtrn2q_u32, vtrn2q_u64, vuzp1q_u8,
    };

    use super::{
        HTP_Q2_TILE_PAIR_BYTES, HexagonPackError, HexagonRowGroupGeometry, PQ2_BLOCK_BYTES,
        PTQ1_BLOCK_BYTES, is_finite_f16_bits, row_block_slice,
    };

    const fn ptq1_tail_u32_table() -> [u32; 256] {
        let mut table = [0_u32; 256];
        let mut index = 0_usize;
        let mut byte = 0_u16;
        while byte < 256 {
            let mut fraction = byte;
            let mut digits = [0_u32; 4];
            let mut digit = 0_usize;
            while digit < 4 {
                fraction *= 3;
                digits[digit] = match fraction >> 8 {
                    0 => 0,
                    1 => 1,
                    _ => 2,
                };
                fraction &= 255;
                digit += 1;
            }
            let byte0 = (digits[0] << 4) | (digits[2] << 6);
            let byte2 = (digits[1] << 4) | (digits[3] << 6);
            table[index] = byte0 | (byte2 << 16);
            byte += 1;
            index += 1;
        }
        table
    }

    const PTQ1_TAIL_U32: [u32; 256] = ptq1_tail_u32_table();

    #[inline]
    #[target_feature(enable = "neon")]
    fn load_u8x16(src: &[u8; 16]) -> uint8x16_t {
        // SAFETY: `&[u8; 16]` guarantees 16 readable bytes; NEON supports unaligned loads.
        unsafe { vld1q_u8(src.as_ptr()) }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn load_u8x8(src: &[u8; 8]) -> uint8x8_t {
        // SAFETY: `&[u8; 8]` guarantees 8 readable bytes; NEON supports unaligned loads.
        unsafe { vld1_u8(src.as_ptr()) }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn store_u8x16(dst: &mut [u8; 16], val: uint8x16_t) {
        // SAFETY: `&mut [u8; 16]` guarantees 16 exclusive writable bytes; NEON supports unaligned stores.
        unsafe { vst1q_u8(dst.as_mut_ptr(), val) }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn load_u32x4(words: &[u32; 4]) -> uint32x4_t {
        // SAFETY: `&[u32; 4]` guarantees 16 readable bytes; NEON supports unaligned loads.
        unsafe { vld1q_u32(words.as_ptr()) }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn transpose_pq2_16(raw: uint8x16_t) -> uint32x4_t {
        let packed = vreinterpretq_u64_u8(raw);
        let swap6 = vandq_u64(
            veorq_u64(packed, vshrq_n_u64::<6>(packed)),
            vdupq_n_u64(0x00cc_00cc_00cc_00cc),
        );
        let packed = veorq_u64(packed, veorq_u64(swap6, vshlq_n_u64::<6>(swap6)));
        let swap12 = vandq_u64(
            veorq_u64(packed, vshrq_n_u64::<12>(packed)),
            vdupq_n_u64(0x0000_f0f0_0000_f0f0),
        );
        let packed = veorq_u64(packed, veorq_u64(swap12, vshlq_n_u64::<12>(swap12)));
        vreinterpretq_u32_u64(packed)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn pq2_block_planes(codes: &[u8; 32]) -> [uint32x4_t; 2] {
        let (lo_bytes, hi_bytes) = codes.split_at(16);
        let lo = lo_bytes.first_chunk::<16>().map_or_else(
            || vdupq_n_u32(0),
            |chunk| transpose_pq2_16(load_u8x16(chunk)),
        );
        let hi = hi_bytes.first_chunk::<16>().map_or_else(
            || vdupq_n_u32(0),
            |chunk| transpose_pq2_16(load_u8x16(chunk)),
        );
        [lo, hi]
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn transpose_4x4_u32(rows: [uint32x4_t; 4]) -> [uint8x16_t; 4] {
        let m0 = vtrn1q_u32(rows[0], rows[1]);
        let m1 = vtrn2q_u32(rows[0], rows[1]);
        let m2 = vtrn1q_u32(rows[2], rows[3]);
        let m3 = vtrn2q_u32(rows[2], rows[3]);
        [
            vreinterpretq_u8_u64(vtrn1q_u64(
                vreinterpretq_u64_u32(m0),
                vreinterpretq_u64_u32(m2),
            )),
            vreinterpretq_u8_u64(vtrn1q_u64(
                vreinterpretq_u64_u32(m1),
                vreinterpretq_u64_u32(m3),
            )),
            vreinterpretq_u8_u64(vtrn2q_u64(
                vreinterpretq_u64_u32(m0),
                vreinterpretq_u64_u32(m2),
            )),
            vreinterpretq_u8_u64(vtrn2q_u64(
                vreinterpretq_u64_u32(m1),
                vreinterpretq_u64_u32(m3),
            )),
        ]
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn ptq1_block_planes(original: &[u8; PTQ1_BLOCK_BYTES]) -> [uint32x4_t; 2] {
        let Some(wide_bytes) = original[..16].first_chunk::<16>() else {
            return [vdupq_n_u32(0); 2];
        };
        let raw_wide = load_u8x16(wide_bytes);
        let mut lo = vmovl_u8(vget_low_u8(raw_wide));
        let mut hi = vmovl_u8(vget_high_u8(raw_wide));
        let mask_ff = vdupq_n_u16(0x00ff);
        let mut wide_trits = [vdupq_n_u32(0); 5];
        for slot in &mut wide_trits {
            lo = vaddq_u16(lo, vshlq_n_u16::<1>(lo));
            hi = vaddq_u16(hi, vshlq_n_u16::<1>(hi));
            let trit_lo = vshrq_n_u16::<8>(lo);
            let trit_hi = vshrq_n_u16::<8>(hi);
            lo = vandq_u16(lo, mask_ff);
            hi = vandq_u16(hi, mask_ff);
            *slot = vreinterpretq_u32_u8(vuzp1q_u8(
                vreinterpretq_u8_u16(trit_lo),
                vreinterpretq_u8_u16(trit_hi),
            ));
        }
        let m0 = vtrn1q_u32(wide_trits[0], wide_trits[1]);
        let m1 = vtrn2q_u32(wide_trits[0], wide_trits[1]);
        let m2 = vtrn1q_u32(wide_trits[2], wide_trits[3]);
        let m3 = vtrn2q_u32(wide_trits[2], wide_trits[3]);
        let row0 = vreinterpretq_u32_u64(vtrn1q_u64(
            vreinterpretq_u64_u32(m0),
            vreinterpretq_u64_u32(m2),
        ));
        let row1 = vreinterpretq_u32_u64(vtrn1q_u64(
            vreinterpretq_u64_u32(m1),
            vreinterpretq_u64_u32(m3),
        ));
        let row2 = vreinterpretq_u32_u64(vtrn2q_u64(
            vreinterpretq_u64_u32(m0),
            vreinterpretq_u64_u32(m2),
        ));
        let row3 = vreinterpretq_u32_u64(vtrn2q_u64(
            vreinterpretq_u64_u32(m1),
            vreinterpretq_u64_u32(m3),
        ));
        let planes0_3 = vorrq_u32(
            vorrq_u32(row0, vshlq_n_u32::<2>(row1)),
            vorrq_u32(vshlq_n_u32::<4>(row2), vshlq_n_u32::<6>(row3)),
        );
        let plane4 = vgetq_lane_u32::<0>(wide_trits[4])
            | (vgetq_lane_u32::<1>(wide_trits[4]) << 2)
            | (vgetq_lane_u32::<2>(wide_trits[4]) << 4)
            | (vgetq_lane_u32::<3>(wide_trits[4]) << 6);

        let Some(mid_bytes) = original[16..24].first_chunk::<8>() else {
            return [planes0_3, vdupq_n_u32(0)];
        };
        let mut mid = vmovl_u8(load_u8x8(mid_bytes));
        let mut mid_pairs = [0_u32; 5];
        for slot in &mut mid_pairs {
            mid = vaddq_u16(mid, vshlq_n_u16::<1>(mid));
            let trit = vshrq_n_u16::<8>(mid);
            mid = vandq_u16(mid, mask_ff);
            let packed = vreinterpret_u32_u8(vmovn_u16(trit));
            let lo_u32 = vget_lane_u32::<0>(packed);
            let hi_u32 = vget_lane_u32::<1>(packed);
            *slot = lo_u32 | (hi_u32 << 2);
        }
        let plane5 = mid_pairs[0] | (mid_pairs[1] << 4);
        let plane6 = mid_pairs[2] | (mid_pairs[3] << 4);
        let plane7 = mid_pairs[4]
            | PTQ1_TAIL_U32[usize::from(original[24])]
            | (PTQ1_TAIL_U32[usize::from(original[25])] << 8);
        let planes4_7 = load_u32x4(&[plane4, plane5, plane6, plane7]);
        [planes0_3, planes4_7]
    }

    #[inline]
    fn write_row_planes(
        pair_buf: &mut [u8; HTP_Q2_TILE_PAIR_BYTES],
        row_in_tile: usize,
        scale_bytes: [u8; 2],
        lo_planes: [u8; 16],
        hi_planes: [u8; 16],
    ) {
        let row_masked = row_in_tile & 31;
        let q_off = row_masked * 4;
        let s_off = row_masked * 2;
        pair_buf[512 + s_off..514 + s_off].copy_from_slice(&scale_bytes);
        pair_buf[1088 + s_off..1090 + s_off].copy_from_slice(&scale_bytes);
        pair_buf[q_off..q_off + 4].copy_from_slice(&lo_planes[0..4]);
        pair_buf[128 + q_off..132 + q_off].copy_from_slice(&lo_planes[4..8]);
        pair_buf[256 + q_off..260 + q_off].copy_from_slice(&lo_planes[8..12]);
        pair_buf[384 + q_off..388 + q_off].copy_from_slice(&lo_planes[12..16]);
        pair_buf[576 + q_off..580 + q_off].copy_from_slice(&hi_planes[0..4]);
        pair_buf[704 + q_off..708 + q_off].copy_from_slice(&hi_planes[4..8]);
        pair_buf[832 + q_off..836 + q_off].copy_from_slice(&hi_planes[8..12]);
        pair_buf[960 + q_off..964 + q_off].copy_from_slice(&hi_planes[12..16]);
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn write_four_rows_transposed(
        pair_buf: &mut [u8; HTP_Q2_TILE_PAIR_BYTES],
        row_base: usize,
        scales: [u8; 8],
        lo_rows: [uint32x4_t; 4],
        hi_rows: [uint32x4_t; 4],
    ) {
        let row_masked = row_base & 0x1c;
        let q_off = row_masked * 4;
        let s_off = row_masked * 2;
        let lo_planes = transpose_4x4_u32(lo_rows);
        let hi_planes = transpose_4x4_u32(hi_rows);
        pair_buf[512 + s_off..520 + s_off].copy_from_slice(&scales);
        pair_buf[1088 + s_off..1096 + s_off].copy_from_slice(&scales);
        for (plane_idx, plane_vec) in lo_planes.into_iter().enumerate() {
            let offset = plane_idx * 128 + q_off;
            if let Some(dst) = pair_buf[offset..offset + 16].first_chunk_mut::<16>() {
                store_u8x16(dst, plane_vec);
            }
        }
        for (plane_idx, plane_vec) in hi_planes.into_iter().enumerate() {
            let offset = 576 + plane_idx * 128 + q_off;
            if let Some(dst) = pair_buf[offset..offset + 16].first_chunk_mut::<16>() {
                store_u8x16(dst, plane_vec);
            }
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn pack_pq2_block_neon(
        original: &[u8; PQ2_BLOCK_BYTES],
        row_in_tile: usize,
        pair_buf: &mut [u8; HTP_Q2_TILE_PAIR_BYTES],
    ) -> Result<(), HexagonPackError> {
        let scale_bytes = [original[0], original[1]];
        if !is_finite_f16_bits(scale_bytes) {
            return Err(HexagonPackError::NonfiniteScale);
        }
        let Some(codes) = original[2..].first_chunk::<32>() else {
            return Err(HexagonPackError::InvalidExtent);
        };
        let [lo, hi] = pq2_block_planes(codes);
        let mut lo_bytes = [0_u8; 16];
        let mut hi_bytes = [0_u8; 16];
        store_u8x16(
            &mut lo_bytes,
            vreinterpretq_u8_u64(vreinterpretq_u64_u32(lo)),
        );
        store_u8x16(
            &mut hi_bytes,
            vreinterpretq_u8_u64(vreinterpretq_u64_u32(hi)),
        );
        write_row_planes(pair_buf, row_in_tile, scale_bytes, lo_bytes, hi_bytes);
        Ok(())
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn pack_ptq1_block_neon(
        original: &[u8; PTQ1_BLOCK_BYTES],
        row_in_tile: usize,
        pair_buf: &mut [u8; HTP_Q2_TILE_PAIR_BYTES],
    ) -> Result<(), HexagonPackError> {
        let scale_bytes = [original[26], original[27]];
        if !is_finite_f16_bits(scale_bytes) {
            return Err(HexagonPackError::NonfiniteScale);
        }
        let [lo, hi] = ptq1_block_planes(original);
        let mut lo_bytes = [0_u8; 16];
        let mut hi_bytes = [0_u8; 16];
        store_u8x16(
            &mut lo_bytes,
            vreinterpretq_u8_u64(vreinterpretq_u64_u32(lo)),
        );
        store_u8x16(
            &mut hi_bytes,
            vreinterpretq_u8_u64(vreinterpretq_u64_u32(hi)),
        );
        write_row_planes(pair_buf, row_in_tile, scale_bytes, lo_bytes, hi_bytes);
        Ok(())
    }

    #[target_feature(enable = "neon")]
    fn pack_pq2_row_group_neon(
        tensor_data: &[u8],
        geometry: HexagonRowGroupGeometry,
        tile_pairs: &mut [[u8; HTP_Q2_TILE_PAIR_BYTES]],
    ) -> Result<(), HexagonPackError> {
        let chunk_blocks = tile_pairs.len();
        let quad_rows = geometry.group_rows - (geometry.group_rows % 4);
        let mut row_in_tile = 0_usize;
        while row_in_tile < quad_rows {
            let r0 = row_block_slice(
                tensor_data,
                geometry,
                row_in_tile,
                chunk_blocks,
                PQ2_BLOCK_BYTES,
            )?
            .as_chunks::<PQ2_BLOCK_BYTES>()
            .0;
            let r1 = row_block_slice(
                tensor_data,
                geometry,
                row_in_tile + 1,
                chunk_blocks,
                PQ2_BLOCK_BYTES,
            )?
            .as_chunks::<PQ2_BLOCK_BYTES>()
            .0;
            let r2 = row_block_slice(
                tensor_data,
                geometry,
                row_in_tile + 2,
                chunk_blocks,
                PQ2_BLOCK_BYTES,
            )?
            .as_chunks::<PQ2_BLOCK_BYTES>()
            .0;
            let r3 = row_block_slice(
                tensor_data,
                geometry,
                row_in_tile + 3,
                chunk_blocks,
                PQ2_BLOCK_BYTES,
            )?
            .as_chunks::<PQ2_BLOCK_BYTES>()
            .0;
            for (block_idx, pair_buf) in tile_pairs.iter_mut().enumerate() {
                let b0 = &r0[block_idx];
                let b1 = &r1[block_idx];
                let b2 = &r2[block_idx];
                let b3 = &r3[block_idx];
                if !is_finite_f16_bits([b0[0], b0[1]])
                    || !is_finite_f16_bits([b1[0], b1[1]])
                    || !is_finite_f16_bits([b2[0], b2[1]])
                    || !is_finite_f16_bits([b3[0], b3[1]])
                {
                    return Err(HexagonPackError::NonfiniteScale);
                }
                let (Some(c0), Some(c1), Some(c2), Some(c3)) = (
                    b0[2..].first_chunk::<32>(),
                    b1[2..].first_chunk::<32>(),
                    b2[2..].first_chunk::<32>(),
                    b3[2..].first_chunk::<32>(),
                ) else {
                    return Err(HexagonPackError::InvalidExtent);
                };
                let [lo0, hi0] = pq2_block_planes(c0);
                let [lo1, hi1] = pq2_block_planes(c1);
                let [lo2, hi2] = pq2_block_planes(c2);
                let [lo3, hi3] = pq2_block_planes(c3);
                let scales = [b0[0], b0[1], b1[0], b1[1], b2[0], b2[1], b3[0], b3[1]];
                write_four_rows_transposed(
                    pair_buf,
                    row_in_tile,
                    scales,
                    [lo0, lo1, lo2, lo3],
                    [hi0, hi1, hi2, hi3],
                );
            }
            row_in_tile += 4;
        }
        while row_in_tile < geometry.group_rows {
            let row_slice = row_block_slice(
                tensor_data,
                geometry,
                row_in_tile,
                chunk_blocks,
                PQ2_BLOCK_BYTES,
            )?;
            for (original, pair_buf) in row_slice
                .as_chunks::<PQ2_BLOCK_BYTES>()
                .0
                .iter()
                .zip(tile_pairs.iter_mut())
            {
                pack_pq2_block_neon(original, row_in_tile, pair_buf)?;
            }
            row_in_tile += 1;
        }
        Ok(())
    }

    #[target_feature(enable = "neon")]
    fn pack_ptq1_row_group_neon(
        tensor_data: &[u8],
        geometry: HexagonRowGroupGeometry,
        tile_pairs: &mut [[u8; HTP_Q2_TILE_PAIR_BYTES]],
    ) -> Result<(), HexagonPackError> {
        let chunk_blocks = tile_pairs.len();
        let quad_rows = geometry.group_rows - (geometry.group_rows % 4);
        let mut row_in_tile = 0_usize;
        while row_in_tile < quad_rows {
            let r0 = row_block_slice(
                tensor_data,
                geometry,
                row_in_tile,
                chunk_blocks,
                PTQ1_BLOCK_BYTES,
            )?
            .as_chunks::<PTQ1_BLOCK_BYTES>()
            .0;
            let r1 = row_block_slice(
                tensor_data,
                geometry,
                row_in_tile + 1,
                chunk_blocks,
                PTQ1_BLOCK_BYTES,
            )?
            .as_chunks::<PTQ1_BLOCK_BYTES>()
            .0;
            let r2 = row_block_slice(
                tensor_data,
                geometry,
                row_in_tile + 2,
                chunk_blocks,
                PTQ1_BLOCK_BYTES,
            )?
            .as_chunks::<PTQ1_BLOCK_BYTES>()
            .0;
            let r3 = row_block_slice(
                tensor_data,
                geometry,
                row_in_tile + 3,
                chunk_blocks,
                PTQ1_BLOCK_BYTES,
            )?
            .as_chunks::<PTQ1_BLOCK_BYTES>()
            .0;
            for (block_idx, pair_buf) in tile_pairs.iter_mut().enumerate() {
                let b0 = &r0[block_idx];
                let b1 = &r1[block_idx];
                let b2 = &r2[block_idx];
                let b3 = &r3[block_idx];
                if !is_finite_f16_bits([b0[26], b0[27]])
                    || !is_finite_f16_bits([b1[26], b1[27]])
                    || !is_finite_f16_bits([b2[26], b2[27]])
                    || !is_finite_f16_bits([b3[26], b3[27]])
                {
                    return Err(HexagonPackError::NonfiniteScale);
                }
                let [lo0, hi0] = ptq1_block_planes(b0);
                let [lo1, hi1] = ptq1_block_planes(b1);
                let [lo2, hi2] = ptq1_block_planes(b2);
                let [lo3, hi3] = ptq1_block_planes(b3);
                let scales = [
                    b0[26], b0[27], b1[26], b1[27], b2[26], b2[27], b3[26], b3[27],
                ];
                write_four_rows_transposed(
                    pair_buf,
                    row_in_tile,
                    scales,
                    [lo0, lo1, lo2, lo3],
                    [hi0, hi1, hi2, hi3],
                );
            }
            row_in_tile += 4;
        }
        while row_in_tile < geometry.group_rows {
            let row_slice = row_block_slice(
                tensor_data,
                geometry,
                row_in_tile,
                chunk_blocks,
                PTQ1_BLOCK_BYTES,
            )?;
            for (original, pair_buf) in row_slice
                .as_chunks::<PTQ1_BLOCK_BYTES>()
                .0
                .iter()
                .zip(tile_pairs.iter_mut())
            {
                pack_ptq1_block_neon(original, row_in_tile, pair_buf)?;
            }
            row_in_tile += 1;
        }
        Ok(())
    }

    #[inline]
    pub(super) fn pack_pq2_block(
        original: &[u8; PQ2_BLOCK_BYTES],
        row_in_tile: usize,
        pair_buf: &mut [u8; HTP_Q2_TILE_PAIR_BYTES],
    ) -> Result<(), HexagonPackError> {
        // SAFETY: This module is compiled only on little-endian aarch64 with baseline NEON enabled.
        unsafe { pack_pq2_block_neon(original, row_in_tile, pair_buf) }
    }

    #[inline]
    pub(super) fn pack_ptq1_block(
        original: &[u8; PTQ1_BLOCK_BYTES],
        row_in_tile: usize,
        pair_buf: &mut [u8; HTP_Q2_TILE_PAIR_BYTES],
    ) -> Result<(), HexagonPackError> {
        // SAFETY: This module is compiled only on little-endian aarch64 with baseline NEON enabled.
        unsafe { pack_ptq1_block_neon(original, row_in_tile, pair_buf) }
    }

    #[inline]
    pub(super) fn pack_pq2_row_group(
        tensor_data: &[u8],
        geometry: HexagonRowGroupGeometry,
        tile_pairs: &mut [[u8; HTP_Q2_TILE_PAIR_BYTES]],
    ) -> Result<(), HexagonPackError> {
        // SAFETY: This module is compiled only on little-endian aarch64 with baseline NEON enabled.
        unsafe { pack_pq2_row_group_neon(tensor_data, geometry, tile_pairs) }
    }

    #[inline]
    pub(super) fn pack_ptq1_row_group(
        tensor_data: &[u8],
        geometry: HexagonRowGroupGeometry,
        tile_pairs: &mut [[u8; HTP_Q2_TILE_PAIR_BYTES]],
    ) -> Result<(), HexagonPackError> {
        // SAFETY: This module is compiled only on little-endian aarch64 with baseline NEON enabled.
        unsafe { pack_ptq1_row_group_neon(tensor_data, geometry, tile_pairs) }
    }
}

#[cfg(any(
    test,
    not(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))
))]
mod portable {
    use super::{
        HTP_Q2_TILE_PAIR_BYTES, HexagonPackError, HexagonRowGroupGeometry, PQ2_BLOCK_BYTES,
        PTQ1_BLOCK_BYTES, is_finite_f16_bits, row_block_slice,
    };

    const fn ptq1_symbol_table() -> [[u8; 5]; 256] {
        let mut table = [[0_u8; 5]; 256];
        let mut index = 0_usize;
        let mut byte = 0_u16;
        while byte < 256 {
            let mut fraction = byte;
            let mut digit = 0_usize;
            while digit < 5 {
                fraction *= 3;
                let trit = fraction >> 8;
                table[index][digit] = trit.to_le_bytes()[0];
                fraction &= 255;
                digit += 1;
            }
            byte += 1;
            index += 1;
        }
        table
    }

    const PTQ1_SYMBOLS: [[u8; 5]; 256] = ptq1_symbol_table();

    const fn widen_u8_to_u32(byte: u8) -> u32 {
        u32::from_le_bytes([byte, 0, 0, 0])
    }

    const fn widen_u8_to_u64(byte: u8) -> u64 {
        u64::from_le_bytes([byte, 0, 0, 0, 0, 0, 0, 0])
    }

    const fn ptq1_wide_u64_table() -> [u64; 256] {
        let mut table = [0_u64; 256];
        let mut index = 0_usize;
        while index < 256 {
            let [d0, d1, d2, d3, d4] = PTQ1_SYMBOLS[index];
            table[index] = widen_u8_to_u64(d0)
                | (widen_u8_to_u64(d1) << 8)
                | (widen_u8_to_u64(d2) << 16)
                | (widen_u8_to_u64(d3) << 24)
                | (widen_u8_to_u64(d4) << 32);
            index += 1;
        }
        table
    }

    const fn ptq1_mid_u32_table() -> [u32; 256] {
        let mut table = [0_u32; 256];
        let mut index = 0_usize;
        while index < 256 {
            let [d0, d1, d2, d3, d4] = PTQ1_SYMBOLS[index];
            let byte0 = widen_u8_to_u32(d0) | (widen_u8_to_u32(d1) << 4);
            let byte1 = widen_u8_to_u32(d2) | (widen_u8_to_u32(d3) << 4);
            table[index] = byte0 | (byte1 << 8) | (widen_u8_to_u32(d4) << 16);
            index += 1;
        }
        table
    }

    const fn ptq1_tail_u32_table() -> [u32; 256] {
        let mut table = [0_u32; 256];
        let mut index = 0_usize;
        while index < 256 {
            let [d0, d1, d2, d3, _] = PTQ1_SYMBOLS[index];
            let byte0 = (widen_u8_to_u32(d0) << 4) | (widen_u8_to_u32(d2) << 6);
            let byte2 = (widen_u8_to_u32(d1) << 4) | (widen_u8_to_u32(d3) << 6);
            table[index] = byte0 | (byte2 << 16);
            index += 1;
        }
        table
    }

    const PTQ1_WIDE_U64: [u64; 256] = ptq1_wide_u64_table();
    const PTQ1_MID_U32: [u32; 256] = ptq1_mid_u32_table();
    const PTQ1_TAIL_U32: [u32; 256] = ptq1_tail_u32_table();

    #[inline]
    const fn u64_lo_le_bytes(word: u64) -> [u8; 4] {
        let [b0, b1, b2, b3, ..] = word.to_le_bytes();
        [b0, b1, b2, b3]
    }

    #[inline]
    fn write_tile_pair_row(
        pair_buf: &mut [u8; HTP_Q2_TILE_PAIR_BYTES],
        row_in_tile: usize,
        scale_bytes: [u8; 2],
        planes: [[u8; 4]; 8],
    ) {
        let row_masked = row_in_tile & 31;
        let q_off = row_masked * 4;
        let s_off = row_masked * 2;
        pair_buf[512 + s_off..514 + s_off].copy_from_slice(&scale_bytes);
        pair_buf[1088 + s_off..1090 + s_off].copy_from_slice(&scale_bytes);
        pair_buf[q_off..q_off + 4].copy_from_slice(&planes[0]);
        pair_buf[128 + q_off..132 + q_off].copy_from_slice(&planes[1]);
        pair_buf[256 + q_off..260 + q_off].copy_from_slice(&planes[2]);
        pair_buf[384 + q_off..388 + q_off].copy_from_slice(&planes[3]);
        pair_buf[576 + q_off..580 + q_off].copy_from_slice(&planes[4]);
        pair_buf[704 + q_off..708 + q_off].copy_from_slice(&planes[5]);
        pair_buf[832 + q_off..836 + q_off].copy_from_slice(&planes[6]);
        pair_buf[960 + q_off..964 + q_off].copy_from_slice(&planes[7]);
    }

    #[inline]
    fn pack_ptq1_wide_col(b0: u8, b1: u8, b2: u8, b3: u8) -> u64 {
        PTQ1_WIDE_U64[usize::from(b0)]
            | (PTQ1_WIDE_U64[usize::from(b1)] << 2)
            | (PTQ1_WIDE_U64[usize::from(b2)] << 4)
            | (PTQ1_WIDE_U64[usize::from(b3)] << 6)
    }

    #[inline]
    fn pack_ptq1_mid_col(b0: u8, b1: u8) -> u32 {
        PTQ1_MID_U32[usize::from(b0)] | (PTQ1_MID_U32[usize::from(b1)] << 2)
    }

    pub(super) fn pack_pq2_block(
        original: &[u8; PQ2_BLOCK_BYTES],
        row_in_tile: usize,
        pair_buf: &mut [u8; HTP_Q2_TILE_PAIR_BYTES],
    ) -> Result<(), HexagonPackError> {
        let scale_bytes = [original[0], original[1]];
        if !is_finite_f16_bits(scale_bytes) {
            return Err(HexagonPackError::NonfiniteScale);
        }
        let Some(codes) = original[2..].first_chunk::<32>() else {
            return Err(HexagonPackError::InvalidExtent);
        };
        let mut planes = [[0_u8; 4]; 8];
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
        write_tile_pair_row(pair_buf, row_in_tile, scale_bytes, planes);
        Ok(())
    }

    pub(super) fn pack_ptq1_block(
        original: &[u8; PTQ1_BLOCK_BYTES],
        row_in_tile: usize,
        pair_buf: &mut [u8; HTP_Q2_TILE_PAIR_BYTES],
    ) -> Result<(), HexagonPackError> {
        let scale_bytes = [original[26], original[27]];
        if !is_finite_f16_bits(scale_bytes) {
            return Err(HexagonPackError::NonfiniteScale);
        }

        let q0 = pack_ptq1_wide_col(original[0], original[4], original[8], original[12]);
        let q1 = pack_ptq1_wide_col(original[1], original[5], original[9], original[13]);
        let q2 = pack_ptq1_wide_col(original[2], original[6], original[10], original[14]);
        let q3 = pack_ptq1_wide_col(original[3], original[7], original[11], original[15]);

        let mask_even = 0x00ff_00ff_00ff_00ff_u64;
        let t01_even = (q0 & mask_even) | ((q1 & mask_even) << 8);
        let t23_even = (q2 & mask_even) | ((q3 & mask_even) << 8);
        let t01_odd = ((q0 >> 8) & 0x00ff_00ff) | (q1 & 0xff00_ff00);
        let t23_odd = ((q2 >> 8) & 0x00ff_00ff) | (q3 & 0xff00_ff00);

        let word0 = (t01_even & 0xffff) | ((t23_even & 0xffff) << 16);
        let word1 = (t01_odd & 0xffff) | ((t23_odd & 0xffff) << 16);
        let word2 = ((t01_even >> 16) & 0xffff) | (t23_even & 0xffff_0000);
        let word3 = (t01_odd >> 16) | (t23_odd & 0xffff_0000);
        let word4 = (t01_even >> 32) | ((t23_even >> 16) & 0xffff_0000);

        let mc0 = pack_ptq1_mid_col(original[16], original[20]);
        let mc1 = pack_ptq1_mid_col(original[17], original[21]);
        let mc2 = pack_ptq1_mid_col(original[18], original[22]);
        let mc3 = pack_ptq1_mid_col(original[19], original[23]);

        let m01_even = (mc0 & 0x00ff_00ff) | ((mc1 & 0x00ff_00ff) << 8);
        let m23_even = (mc2 & 0x00ff_00ff) | ((mc3 & 0x00ff_00ff) << 8);
        let m01_odd = ((mc0 >> 8) & 0x00ff) | (mc1 & 0xff00);
        let m23_odd = ((mc2 >> 8) & 0x00ff) | (mc3 & 0xff00);

        let word5 = (m01_even & 0xffff) | ((m23_even & 0xffff) << 16);
        let word6 = m01_odd | (m23_odd << 16);
        let word7 = (m01_even >> 16)
            | (m23_even & 0xffff_0000)
            | PTQ1_TAIL_U32[usize::from(original[24])]
            | (PTQ1_TAIL_U32[usize::from(original[25])] << 8);

        write_tile_pair_row(
            pair_buf,
            row_in_tile,
            scale_bytes,
            [
                u64_lo_le_bytes(word0),
                u64_lo_le_bytes(word1),
                u64_lo_le_bytes(word2),
                u64_lo_le_bytes(word3),
                u64_lo_le_bytes(word4),
                word5.to_le_bytes(),
                word6.to_le_bytes(),
                word7.to_le_bytes(),
            ],
        );
        Ok(())
    }

    pub(super) fn pack_pq2_row_group(
        tensor_data: &[u8],
        geometry: HexagonRowGroupGeometry,
        tile_pairs: &mut [[u8; HTP_Q2_TILE_PAIR_BYTES]],
    ) -> Result<(), HexagonPackError> {
        let chunk_blocks = tile_pairs.len();
        for row_in_tile in 0..geometry.group_rows {
            let row_slice = row_block_slice(
                tensor_data,
                geometry,
                row_in_tile,
                chunk_blocks,
                PQ2_BLOCK_BYTES,
            )?;
            for (original, pair_buf) in row_slice
                .as_chunks::<PQ2_BLOCK_BYTES>()
                .0
                .iter()
                .zip(tile_pairs.iter_mut())
            {
                pack_pq2_block(original, row_in_tile, pair_buf)?;
            }
        }
        Ok(())
    }

    pub(super) fn pack_ptq1_row_group(
        tensor_data: &[u8],
        geometry: HexagonRowGroupGeometry,
        tile_pairs: &mut [[u8; HTP_Q2_TILE_PAIR_BYTES]],
    ) -> Result<(), HexagonPackError> {
        let chunk_blocks = tile_pairs.len();
        for row_in_tile in 0..geometry.group_rows {
            let row_slice = row_block_slice(
                tensor_data,
                geometry,
                row_in_tile,
                chunk_blocks,
                PTQ1_BLOCK_BYTES,
            )?;
            for (original, pair_buf) in row_slice
                .as_chunks::<PTQ1_BLOCK_BYTES>()
                .0
                .iter()
                .zip(tile_pairs.iter_mut())
            {
                pack_ptq1_block(original, row_in_tile, pair_buf)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn verify_single_blocks(scales: &[u16]) -> Result<(), HexagonPackError> {
        for bit_pos in 0..256_usize {
            let row_in_tile = bit_pos & 31;
            let scale = scales[bit_pos % scales.len()];
            let mut block = [0_u8; PQ2_BLOCK_BYTES];
            block[..2].copy_from_slice(&scale.to_le_bytes());
            block[2 + bit_pos / 8] = 1_u8 << (bit_pos % 8);
            let mut actual = [0xa5_u8; HTP_Q2_TILE_PAIR_BYTES];
            let mut expected = [0xa5_u8; HTP_Q2_TILE_PAIR_BYTES];
            pack_pq2_tile_neon(&block, row_in_tile, &mut actual)?;
            portable::pack_pq2_block(&block, row_in_tile, &mut expected)?;
            assert_eq!(actual, expected);
        }

        for seed in 0_u16..256 {
            let row_in_tile = usize::from(seed) & 31;
            let mut block = [0_u8; PTQ1_BLOCK_BYTES];
            for (slot, byte) in block[..26].iter_mut().enumerate() {
                *byte = u8::try_from((usize::from(seed) + slot * 37) & 0xff)
                    .map_err(|_| HexagonPackError::InvalidExtent)?;
            }
            let scale = scales[usize::from(seed) % scales.len()];
            block[26..28].copy_from_slice(&scale.to_le_bytes());
            let mut actual = [0x5a_u8; HTP_Q2_TILE_PAIR_BYTES];
            let mut expected = [0x5a_u8; HTP_Q2_TILE_PAIR_BYTES];
            pack_ptq1_tile_neon(&block, row_in_tile, &mut actual)?;
            portable::pack_ptq1_block(&block, row_in_tile, &mut expected)?;
            assert_eq!(actual, expected);
        }
        Ok(())
    }

    fn verify_row_groups(scales: &[u16]) -> Result<(Vec<u8>, Vec<u8>), HexagonPackError> {
        let total_blocks = 5_usize;
        let total_rows = 70_usize;
        let chunk_blocks = 3_usize;

        let mut pq2_data = vec![0_u8; total_rows * total_blocks * PQ2_BLOCK_BYTES];
        for (idx, block) in pq2_data
            .as_chunks_mut::<PQ2_BLOCK_BYTES>()
            .0
            .iter_mut()
            .enumerate()
        {
            let scale = scales[idx % scales.len()];
            block[..2].copy_from_slice(&scale.to_le_bytes());
            for (slot, byte) in block[2..].iter_mut().enumerate() {
                *byte = u8::try_from((idx * 17 + slot * 13) & 0xff)
                    .map_err(|_| HexagonPackError::InvalidExtent)?;
            }
        }
        let mut ptq1_data = vec![0_u8; total_rows * total_blocks * PTQ1_BLOCK_BYTES];
        for (idx, block) in ptq1_data
            .as_chunks_mut::<PTQ1_BLOCK_BYTES>()
            .0
            .iter_mut()
            .enumerate()
        {
            let scale = scales[idx % scales.len()];
            block[26..28].copy_from_slice(&scale.to_le_bytes());
            for (slot, byte) in block[..26].iter_mut().enumerate() {
                *byte = u8::try_from((idx * 29 + slot * 41) & 0xff)
                    .map_err(|_| HexagonPackError::InvalidExtent)?;
            }
        }

        for group_rows in [1_usize, 2, 3, 4, 5, 15, 16, 17, 31, 32] {
            let geom = HexagonRowGroupGeometry {
                total_blocks,
                row_start: 5,
                group_row_start: 3,
                group_rows,
                block_start: 1,
            };
            let mut pq2_actual = vec![0xcc_u8; chunk_blocks * HTP_Q2_TILE_PAIR_BYTES];
            let mut pq2_expected = vec![0xcc_u8; chunk_blocks * HTP_Q2_TILE_PAIR_BYTES];
            pack_pq2_row_group_neon(
                &pq2_data,
                geom,
                pq2_actual.as_chunks_mut::<HTP_Q2_TILE_PAIR_BYTES>().0,
            )?;
            portable::pack_pq2_row_group(
                &pq2_data,
                geom,
                pq2_expected.as_chunks_mut::<HTP_Q2_TILE_PAIR_BYTES>().0,
            )?;
            assert_eq!(pq2_actual, pq2_expected);

            let mut ptq1_actual = vec![0x33_u8; chunk_blocks * HTP_Q2_TILE_PAIR_BYTES];
            let mut ptq1_expected = vec![0x33_u8; chunk_blocks * HTP_Q2_TILE_PAIR_BYTES];
            pack_ptq1_row_group_neon(
                &ptq1_data,
                geom,
                ptq1_actual.as_chunks_mut::<HTP_Q2_TILE_PAIR_BYTES>().0,
            )?;
            portable::pack_ptq1_row_group(
                &ptq1_data,
                geom,
                ptq1_expected.as_chunks_mut::<HTP_Q2_TILE_PAIR_BYTES>().0,
            )?;
            assert_eq!(ptq1_actual, ptq1_expected);
        }
        Ok((pq2_data, ptq1_data))
    }

    #[test]
    fn neon_hexagon_pq2_and_ptq1_pack_matches_scalar_byte_exact() -> Result<(), HexagonPackError> {
        let scales = [
            0x3c00_u16, 0xbc00, 0x0001, 0x8001, 0x03ff, 0x7bff, 0xfbff, 0x0000, 0x8000, 0xb555,
        ];
        verify_single_blocks(&scales)?;
        let (mut bad_group_pq2, mut bad_group_ptq1) = verify_row_groups(&scales)?;

        let mut pair = [0_u8; HTP_Q2_TILE_PAIR_BYTES];
        for bad_scale in [0x7c00_u16, 0xfc00, 0x7e00, 0x7c01, 0xffff] {
            let mut bad_pq2 = [0_u8; PQ2_BLOCK_BYTES];
            bad_pq2[..2].copy_from_slice(&bad_scale.to_le_bytes());
            assert_eq!(
                pack_pq2_tile_neon(&bad_pq2, 0, &mut pair),
                Err(HexagonPackError::NonfiniteScale)
            );
            let mut bad_ptq1 = [0_u8; PTQ1_BLOCK_BYTES];
            bad_ptq1[26..28].copy_from_slice(&bad_scale.to_le_bytes());
            assert_eq!(
                pack_ptq1_tile_neon(&bad_ptq1, 0, &mut pair),
                Err(HexagonPackError::NonfiniteScale)
            );
        }
        assert_eq!(
            pack_pq2_tile_neon(&[0_u8; 33], 0, &mut pair),
            Err(HexagonPackError::InvalidExtent)
        );
        assert_eq!(
            pack_pq2_tile_neon(&[0_u8; 34], 32, &mut pair),
            Err(HexagonPackError::InvalidRow)
        );
        assert_eq!(
            pack_ptq1_tile_neon(&[0_u8; 27], 0, &mut pair),
            Err(HexagonPackError::InvalidExtent)
        );
        assert_eq!(
            pack_ptq1_tile_neon(&[0_u8; 28], 32, &mut pair),
            Err(HexagonPackError::InvalidRow)
        );
        assert_eq!(
            pack_ptq1_tile_neon(&[0_u8; 28], 0, &mut [0_u8; 1151]),
            Err(HexagonPackError::InvalidExtent)
        );

        let geom = HexagonRowGroupGeometry {
            total_blocks: 5,
            row_start: 0,
            group_row_start: 0,
            group_rows: 4,
            block_start: 0,
        };
        let mut one_pair = [[0_u8; HTP_Q2_TILE_PAIR_BYTES]; 1];
        bad_group_pq2[0..2].copy_from_slice(&0x7e00_u16.to_le_bytes());
        assert_eq!(
            pack_pq2_row_group_neon(&bad_group_pq2, geom, &mut one_pair),
            Err(HexagonPackError::NonfiniteScale)
        );
        bad_group_ptq1[26..28].copy_from_slice(&0xfc00_u16.to_le_bytes());
        assert_eq!(
            pack_ptq1_row_group_neon(&bad_group_ptq1, geom, &mut one_pair),
            Err(HexagonPackError::NonfiniteScale)
        );
        Ok(())
    }
}
