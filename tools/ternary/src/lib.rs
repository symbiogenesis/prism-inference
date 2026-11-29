//! Validated PQ2 and PTQ1 codecs and shared numerical utilities.
//!
//! PQ2 stores a little-endian FP16 scale followed by 128 two-bit symbols
//! (`0 = -1`, `1 = 0`, `2 = +1`). Native PTQ1 stores 26 packed trit bytes
//! followed by that same scale. Packing preserves every valid source bit;
//! unpacking accepts only the canonical native encoding.
//!
//! The crate also supplies exact binary16 conversion and the native `Q8_K`
//! activation layout used by the Prism runtime. It has no model loader or
//! inference kernels.

#![forbid(unsafe_code)]

use std::error;
use std::fmt;

/// Largest integer magnitude `2^24` represented without rounding error in IEEE 754 `binary32`.
pub const FP32_EXACT_INT_CEILING: i64 = 1_i64 << 24;

/// Order in which multi-group or multi-channel low-bit dot products are reduced and combined.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EpilogueOrder {
    /// Reduce each group/channel into `[0, m)` or its scaled form before combining across groups.
    ReduceThenCombine,
    /// Combine unreduced integer group sums with their weights before reducing/scaling at the end.
    CombineThenReduce,
}

/// Exact tight `[min, max]` integer range certified for a bounded low-bit dot product.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CertifiedDotRange {
    /// Tight inclusive lower bound.
    pub min: i64,
    /// Tight inclusive upper bound.
    pub max: i64,
}

impl CertifiedDotRange {
    /// Largest absolute magnitude `max(|min|, |max|)` inside the certified range.
    #[must_use]
    pub const fn max_abs(self) -> u64 {
        let min_abs = self.min.unsigned_abs();
        let max_abs = self.max.unsigned_abs();
        if min_abs > max_abs { min_abs } else { max_abs }
    }

    /// Returns `true` when every representable dot product fits inside signed `i16`.
    #[must_use]
    pub const fn fits_i16(self) -> bool {
        self.min >= -32_768 && self.max <= 32_767
    }

    /// Returns `true` when every representable dot product fits inside signed `i32`.
    #[must_use]
    pub const fn fits_i32(self) -> bool {
        self.min >= -2_147_483_648 && self.max <= 2_147_483_647
    }

    /// Returns `true` when every representable integer dot product is exact in IEEE 754 `binary32`.
    #[must_use]
    pub const fn fits_f32_exact_int(self) -> bool {
        self.min >= -FP32_EXACT_INT_CEILING && self.max <= FP32_EXACT_INT_CEILING
    }
}

#[expect(
    clippy::as_conversions,
    clippy::cast_possible_wrap,
    reason = "Const-checked usize to i64 conversion guarded by explicit bit-width and range checks."
)]
const fn usize_to_i64(value: usize) -> Option<i64> {
    if usize::BITS > 63 && value > 9_223_372_036_854_775_807_usize {
        None
    } else {
        Some(value as i64)
    }
}

#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "Const-checked u64 to usize conversion guarded by usize::MAX bound."
)]
const fn u64_to_usize(value: u64) -> Option<usize> {
    if value > usize::MAX as u64 {
        None
    } else {
        Some(value as usize)
    }
}

/// Asymmetric per-operand exactness specification for a length-`k` integer dot product.
///
/// Separates per-product bounds, accumulation capacity (`kappa_acc`), slab splitting (`K_t`),
/// and epilogue ordering (`R |> C` vs `C |> R`) directly from operand intervals.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ExactDotBounds {
    /// Minimum signed integer weight value.
    pub weight_min: i64,
    /// Maximum signed integer weight value.
    pub weight_max: i64,
    /// Minimum signed integer activation value.
    pub activation_min: i64,
    /// Maximum signed integer activation value.
    pub activation_max: i64,
    /// Inner product length `K`.
    pub k: usize,
}

impl ExactDotBounds {
    /// Constructs a validated asymmetric dot-product bound specification.
    ///
    /// Returns `None` if either operand interval is inverted or `k == 0`.
    #[must_use]
    pub const fn new(
        weight_min: i64,
        weight_max: i64,
        activation_min: i64,
        activation_max: i64,
        k: usize,
    ) -> Option<Self> {
        if weight_min > weight_max || activation_min > activation_max || k == 0 {
            return None;
        }
        Some(Self {
            weight_min,
            weight_max,
            activation_min,
            activation_max,
            k,
        })
    }

    /// Tight single-term product range `[min(w*a), max(w*a)]` across all four interval corners.
    #[must_use]
    pub const fn product_range(self) -> Option<CertifiedDotRange> {
        let Some(p00) = self.weight_min.checked_mul(self.activation_min) else {
            return None;
        };
        let Some(p01) = self.weight_min.checked_mul(self.activation_max) else {
            return None;
        };
        let Some(p10) = self.weight_max.checked_mul(self.activation_min) else {
            return None;
        };
        let Some(p11) = self.weight_max.checked_mul(self.activation_max) else {
            return None;
        };
        let mut min = p00;
        let mut max = p00;
        if p01 < min {
            min = p01;
        }
        if p10 < min {
            min = p10;
        }
        if p11 < min {
            min = p11;
        }
        if p01 > max {
            max = p01;
        }
        if p10 > max {
            max = p10;
        }
        if p11 > max {
            max = p11;
        }
        Some(CertifiedDotRange { min, max })
    }

    /// Tight `k`-term integer dot-product range `[k * min_prod, k * max_prod]`.
    #[must_use]
    pub const fn dot_range(self) -> Option<CertifiedDotRange> {
        let Some(prod) = self.product_range() else {
            return None;
        };
        let Some(k_i64) = usize_to_i64(self.k) else {
            return None;
        };
        let Some(min) = prod.min.checked_mul(k_i64) else {
            return None;
        };
        let Some(max) = prod.max.checked_mul(k_i64) else {
            return None;
        };
        Some(CertifiedDotRange { min, max })
    }

    /// Maximum inner dimension `kappa_acc` guaranteed exact inside `[lambda_neg, lambda_pos]`.
    ///
    /// Returns `None` if `lambda_neg > 0`, `lambda_pos < 0`, or products overflow `i64`.
    #[must_use]
    pub const fn accumulation_cap(self, lambda_neg: i64, lambda_pos: i64) -> Option<usize> {
        if lambda_neg > 0 || lambda_pos < 0 {
            return None;
        }
        let Some(prod) = self.product_range() else {
            return None;
        };
        let neg_cap = if prod.min < 0 {
            Some(lambda_neg.unsigned_abs() / prod.min.unsigned_abs())
        } else {
            None
        };
        let pos_cap = if prod.max > 0 {
            Some(lambda_pos.unsigned_abs() / prod.max.unsigned_abs())
        } else {
            None
        };
        let cap = match (neg_cap, pos_cap) {
            (Some(a), Some(b)) => {
                if a < b {
                    a
                } else {
                    b
                }
            }
            (Some(a), None) | (None, Some(a)) => a,
            (None, None) => return Some(usize::MAX),
        };
        u64_to_usize(cap)
    }

    /// Largest slab width `K_t <= self.k` guaranteed exact inside `[lambda_neg, lambda_pos]`.
    ///
    /// Returns `None` when even a single term (`K_t = 1`) cannot fit the accumulator bounds.
    #[must_use]
    pub const fn slab_k(self, lambda_neg: i64, lambda_pos: i64) -> Option<usize> {
        let Some(cap) = self.accumulation_cap(lambda_neg, lambda_pos) else {
            return None;
        };
        if cap == 0 {
            return None;
        }
        if self.k < cap {
            Some(self.k)
        } else {
            Some(cap)
        }
    }

    /// Checks whether an epilogue combining `group_count` groups with weights up to
    /// `max_group_weight` stays exact within `[lambda_neg, lambda_pos]`.
    #[must_use]
    pub const fn epilogue_fits(
        self,
        order: EpilogueOrder,
        group_count: usize,
        max_group_weight: i64,
        lambda_neg: i64,
        lambda_pos: i64,
    ) -> bool {
        if group_count == 0 || max_group_weight < 0 || lambda_neg > 0 || lambda_pos < 0 {
            return false;
        }
        let Some(groups_i64) = usize_to_i64(group_count) else {
            return false;
        };
        match order {
            EpilogueOrder::ReduceThenCombine => {
                let Some(max_mag) = groups_i64.checked_mul(max_group_weight) else {
                    return false;
                };
                max_mag <= lambda_pos && -max_mag >= lambda_neg
            }
            EpilogueOrder::CombineThenReduce => {
                let Some(range) = self.dot_range() else {
                    return false;
                };
                let Some(total_scale) = groups_i64.checked_mul(max_group_weight) else {
                    return false;
                };
                let Some(min_sum) = range.min.checked_mul(total_scale) else {
                    return false;
                };
                let Some(max_sum) = range.max.checked_mul(total_scale) else {
                    return false;
                };
                min_sum >= lambda_neg && max_sum <= lambda_pos
            }
        }
    }
}

/// Exactness specification for generic 128-weight `PQ2_0` (`-1..=2`) x `Q8_K` (`-128..=127`).
pub const PQ2_Q8K_BLOCK_BOUNDS: ExactDotBounds = ExactDotBounds {
    weight_min: -1,
    weight_max: 2,
    activation_min: -128,
    activation_max: 127,
    k: 128,
};

/// Exactness specification for ternary-only 128-weight `PQ2_0` / `PTQ1_0` (`-1..=1`) x `Q8_K`.
pub const PQ2_TERNARY_Q8K_BLOCK_BOUNDS: ExactDotBounds = ExactDotBounds {
    weight_min: -1,
    weight_max: 1,
    activation_min: -128,
    activation_max: 127,
    k: 128,
};

/// Exactness specification for generic 32-weight `PQ2_0` (`-1..=2`) x `Q8_0` (`-128..=127`) group.
pub const PQ2_Q8_0_GROUP_BOUNDS: ExactDotBounds = ExactDotBounds {
    weight_min: -1,
    weight_max: 2,
    activation_min: -128,
    activation_max: 127,
    k: 32,
};

/// Exactness specification for 32-weight `Q8_0` (`-128..=127`) x `Q8_0` (`-128..=127`) block.
pub const Q8_0_Q8_0_BLOCK_BOUNDS: ExactDotBounds = ExactDotBounds {
    weight_min: -128,
    weight_max: 127,
    activation_min: -128,
    activation_max: 127,
    k: 32,
};

/// Exactness specification for uncorrected 128-weight `0..=3` unsigned codes x `Q8_K`.
pub const PQ2_UNCORRECTED_CODE_Q8K_BOUNDS: ExactDotBounds = ExactDotBounds {
    weight_min: 0,
    weight_max: 3,
    activation_min: -128,
    activation_max: 127,
    k: 128,
};

const _: () = {
    let Some(pq2_q8k) = PQ2_Q8K_BLOCK_BOUNDS.dot_range() else {
        panic!("PQ2_Q8K_BLOCK_BOUNDS overflow");
    };
    assert!(pq2_q8k.min == -32_768 && pq2_q8k.max == 32_512);
    assert!(pq2_q8k.fits_i16() && pq2_q8k.fits_i32() && pq2_q8k.fits_f32_exact_int());

    let Some(ternary_q8k) = PQ2_TERNARY_Q8K_BLOCK_BOUNDS.dot_range() else {
        panic!("PQ2_TERNARY_Q8K_BLOCK_BOUNDS overflow");
    };
    assert!(ternary_q8k.min == -16_384 && ternary_q8k.max == 16_384);
    assert!(ternary_q8k.fits_i16());

    let Some(pq2_q8_0) = PQ2_Q8_0_GROUP_BOUNDS.dot_range() else {
        panic!("PQ2_Q8_0_GROUP_BOUNDS overflow");
    };
    assert!(pq2_q8_0.min == -8_192 && pq2_q8_0.max == 8_128);
    assert!(pq2_q8_0.fits_i16());

    let Some(q8_q8) = Q8_0_Q8_0_BLOCK_BOUNDS.dot_range() else {
        panic!("Q8_0_Q8_0_BLOCK_BOUNDS overflow");
    };
    assert!(q8_q8.min == -520_192 && q8_q8.max == 524_288);
    assert!(!q8_q8.fits_i16() && q8_q8.fits_i32() && q8_q8.fits_f32_exact_int());

    let Some(uncorrected) = PQ2_UNCORRECTED_CODE_Q8K_BOUNDS.dot_range() else {
        panic!("PQ2_UNCORRECTED_CODE_Q8K_BOUNDS overflow");
    };
    assert!(uncorrected.min == -49_152 && uncorrected.max == 48_768);
    assert!(!uncorrected.fits_i16() && uncorrected.fits_i32());
};

/// One native PQ2 group: a scale and 128 two-bit ternary symbols.
pub type Pq2Block = [u8; 34];

/// One native PTQ group: packed trits followed by an FP16 scale.
pub type PtqBlock = [u8; 28];

/// Native `Q8_K` activation layout, shared by two 128-weight groups.
///
/// The group sums are retained for layout compatibility but are not used by
/// the runtime scalar kernels. Values cover the entire `i8` range.
#[derive(Clone, Debug, PartialEq)]
#[repr(C)]
pub struct Q8KBlock {
    /// Activation scale; the consuming kernel validates its supported range.
    pub scale: f32,
    /// Quantized activations, in weight order.
    pub values: [i8; 256],
    /// Native group sums, retained for layout compatibility.
    pub sums: [i16; 16],
}

const _: () = assert!(size_of::<Q8KBlock>() == 292);
const _: () = assert!(std::mem::offset_of!(Q8KBlock, values) == 4);

/// A rejected weight encoding or unsupported packed value.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Error {
    /// Weight scales must be finite and nonzero FP16 values.
    InvalidWeightScale,
    /// A PQ2 block contains the reserved `+2` symbol.
    NonTernarySymbol,
    /// PTQ bytes do not use the unique encoding emitted by `pack_ptq`.
    NoncanonicalPtq,
    /// A packed value exceeds the supported integer range.
    SizeOverflow,
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::InvalidWeightScale => "finite nonzero FP16 scale required",
            Self::NonTernarySymbol => "PQ2 +2 symbol is not ternary",
            Self::NoncanonicalPtq => "noncanonical PTQ encoding",
            Self::SizeOverflow => "packed value capacity exceeded",
        })
    }
}

impl error::Error for Error {}

/// Converts every IEEE 754 binary16 bit pattern to binary32, preserving zero
/// signs and shifting NaN payload bits exactly as the C++ reference does.
#[must_use]
pub fn half_to_float(value: u16) -> f32 {
    let sign = u32::from(value & 0x8000) << 16;
    let mut mantissa = u32::from(value & 1023);
    let mut exponent = u32::from((value >> 10) & 31);
    if exponent == 0 {
        if mantissa == 0 {
            return f32::from_bits(sign);
        }
        exponent = 113;
        while mantissa & 1024 == 0 {
            mantissa <<= 1;
            exponent -= 1;
        }
        mantissa &= 1023;
    } else if exponent == 31 {
        exponent = 255;
    } else {
        exponent += 112;
    }
    f32::from_bits(sign | (exponent << 23) | (mantissa << 13))
}

/// Converts `binary32` to IEEE 754 `binary16` bits using round-ties-to-even,
/// preserving signed zero, subnormals, infinities, and canonical GGML quiet `NaN`s.
#[inline]
#[must_use]
pub fn float_to_half(value: f32) -> u16 {
    // Port of ggml_compute_fp32_to_fp16; the shift/add path rounds ties to
    // even via native f32 arithmetic and includes subnormals and signed zero.
    let mut base = (value.abs() * f32::from_bits(0x7780_0000)) * f32::from_bits(0x0880_0000);
    let bits = value.to_bits();
    let doubled = bits.wrapping_add(bits);
    let exponent_bias = (doubled & 0xff00_0000).max(0x7100_0000);
    base += f32::from_bits((exponent_bias >> 1) + 0x0780_0000);
    let rounded = base.to_bits();
    let magnitude = if doubled > 0xff00_0000 {
        0x7e00_u32
    } else {
        ((rounded >> 13) & 0x7c00) + (rounded & 0x0fff)
    };
    let word = ((bits >> 16) & 0x8000) | magnitude;
    let [lo, hi, _, _] = word.to_le_bytes();
    u16::from_le_bytes([lo, hi])
}

/// Narrows a finite `binary32` value to IEEE 754 `binary16` bits using round-ties-to-even,
/// returning `None` for nonfinite inputs or magnitudes that round to infinity (`|value| >= 65520.0`).
#[inline]
#[must_use]
pub fn checked_float_to_half(value: f32) -> Option<u16> {
    ((value.to_bits() & 0x7fff_ffff) < 0x477f_f000).then(|| float_to_half(value))
}

/// Unpacks the 6-bit sub-block scale and minimum `(scale, min)` pair for `group` (`0..8`)
/// from a 12-byte GGML `Q4_K` scales slice (`scales.len() >= 12`).
#[inline]
#[must_use]
pub const fn unpack_q4_k_scale_min(group: usize, scales: &[u8]) -> (u8, u8) {
    if group < 4 {
        (scales[group] & 63, scales[group + 4] & 63)
    } else {
        (
            (scales[group + 4] & 15) | ((scales[group - 4] >> 6) << 4),
            (scales[group + 4] >> 4) | ((scales[group] >> 6) << 4),
        )
    }
}

const fn validate_weight_scale(bytes: &[u8]) -> Result<(), Error> {
    let scale = u16::from_le_bytes([bytes[0], bytes[1]]);
    if matches!(scale, 0 | 0x8000) || scale & 0x7c00 == 0x7c00 {
        return Err(Error::InvalidWeightScale);
    }
    Ok(())
}

const fn pq2_symbol(block: &Pq2Block, index: usize) -> u8 {
    (block[2 + index / 4] >> (2 * (index % 4))) & 3
}

fn validate_pq2_block(block: &Pq2Block) -> Result<(), Error> {
    validate_weight_scale(block)?;
    if block[2..].iter().any(|byte| byte & (byte >> 1) & 0x55 != 0) {
        return Err(Error::NonTernarySymbol);
    }
    Ok(())
}

/// Packs one PQ2 group into the native PTQ byte layout.
///
/// # Errors
/// Returns an error for a zero or nonfinite weight scale or a reserved PQ2
/// symbol. All valid source bytes match the C++ reference.
pub fn pack_ptq(source: &Pq2Block) -> Result<PtqBlock, Error> {
    validate_pq2_block(source)?;
    let mut packed = [0; 28];
    let mut symbol_start = 0;
    for width in [16, 8] {
        let packed_start = symbol_start / 5;
        for lane in 0..width {
            let mut word = 0_u16;
            for digit in 0..5 {
                word =
                    word * 3 + u16::from(pq2_symbol(source, symbol_start + lane + digit * width));
            }
            packed[packed_start + lane] =
                u8::try_from((word * 256).div_ceil(243)).map_err(|_| Error::SizeOverflow)?;
        }
        symbol_start += width * 5;
    }
    for lane in 0..2 {
        let mut word = 0_u16;
        for digit in 0..4 {
            word = word * 3 + u16::from(pq2_symbol(source, 120 + lane + digit * 2));
        }
        packed[24 + lane] =
            u8::try_from((word * 3 * 256).div_ceil(243)).map_err(|_| Error::SizeOverflow)?;
    }
    packed[26..].copy_from_slice(&source[..2]);
    Ok(packed)
}

// Each packed byte represents five base-three digits. The final two bytes
// represent four digits followed by zero. Store decoded digits and whether
// encoding them again would reproduce the input, so unpacking does not need
// a second full pass through pack_ptq to reject alternate encodings.
#[derive(Clone, Copy)]
struct DecodedPtqByte {
    digits: [u8; 5],
    canonical_five: bool,
    canonical_four: bool,
}

const fn build_ptq_decode_table() -> [DecodedPtqByte; 256] {
    let mut table = [DecodedPtqByte {
        digits: [0; 5],
        canonical_five: false,
        canonical_four: false,
    }; 256];
    let mut index = 0;
    let mut byte = 0_u16;
    while byte < 256 {
        let mut fraction = byte;
        let mut value = 0;
        let mut digit = 0;
        while digit < 5 {
            fraction *= 3;
            let trit = fraction >> 8;
            // A trit is at most two, so its high byte is always zero.
            table[index].digits[digit] = trit.to_le_bytes()[0];
            value = value * 3 + trit;
            fraction &= 255;
            digit += 1;
        }
        table[index].canonical_five = (value * 256).div_ceil(243) == byte;
        table[index].canonical_four = (value / 3 * 3 * 256).div_ceil(243) == byte;
        byte += 1;
        index += 1;
    }
    table
}

const PTQ_DECODE_TABLE: [DecodedPtqByte; 256] = build_ptq_decode_table();

/// Decodes the 128 signed trits in a native PTQ block.
///
/// Every packed byte has defined native decoder semantics, including alternate
/// fractional encodings. The scale bytes are not read. Use [`unpack_ptq`] when
/// validating a lossless, canonical wire conversion instead of a runtime tensor.
#[must_use]
pub fn decode_ptq_trits(source: &PtqBlock) -> [i16; 128] {
    std::array::from_fn(|index| {
        let (lane, digit) = if index < 80 {
            (index % 16, index / 16)
        } else if index < 120 {
            (16 + (index - 80) % 8, (index - 80) / 8)
        } else {
            (24 + (index - 120) % 2, (index - 120) / 2)
        };
        i16::from(PTQ_DECODE_TABLE[usize::from(source[lane])].digits[digit]) - 1
    })
}

/// Unpacks one native PTQ group to PQ2.
///
/// Unlike the C++ reference, this boundary rejects alternate encodings that
/// decode to the same ternary values: repacking must reproduce every byte.
///
/// # Errors
/// Returns an error if the stored weight scale is zero or nonfinite, or if
/// the encoding is noncanonical.
pub fn unpack_ptq(source: &PtqBlock) -> Result<Pq2Block, Error> {
    validate_weight_scale(&source[26..])?;
    let mut unpacked = [0; 34];
    unpacked[..2].copy_from_slice(&source[26..]);
    let mut symbol_start = 0;
    for width in [16, 8] {
        let packed_start = symbol_start / 5;
        for lane in 0..width {
            let decoded = &PTQ_DECODE_TABLE[usize::from(source[packed_start + lane])];
            if !decoded.canonical_five {
                return Err(Error::NoncanonicalPtq);
            }
            for (digit, symbol) in decoded.digits.iter().enumerate() {
                let index = symbol_start + digit * width + lane;
                unpacked[2 + index / 4] |= symbol << (2 * (index % 4));
            }
        }
        symbol_start += width * 5;
    }
    for lane in 0..2 {
        let decoded = &PTQ_DECODE_TABLE[usize::from(source[24 + lane])];
        if !decoded.canonical_four {
            return Err(Error::NoncanonicalPtq);
        }
        for (digit, symbol) in decoded.digits[..4].iter().enumerate() {
            let index = 120 + digit * 2 + lane;
            unpacked[2 + index / 4] |= symbol << (2 * (index % 4));
        }
    }
    Ok(unpacked)
}
