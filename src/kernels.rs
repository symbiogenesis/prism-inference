//! Safe reference kernels and automatic baseline NEON packed integer arithmetic.
//!
//! The reference basis is PrismML-Eng/llama.cpp revision
//! `73bfe6cc485554822f80c473a3c0c4f25e80f41b`, `ggml/src/ggml-quants.c`
//! (SHA256 `46dd353f30e7f1c42c7d82d88d91fad64dbe5d6e680b234de25355d9fb482d13`)
//! and `ggml/src/ggml-cpu/quants.c`
//! (SHA256 `b8dd3a7c7da1ff702908d5b71c7c7791eb11e2481f6ce3d0ca91e4705f33bb65`).
//! These reference semantics do not establish full-model bit parity with Prism.
//! PQ2 uses signed `Q8_K` activations for rows divisible by 256, retaining the
//! pinned `Q8_0` fallback for odd numbers of 128-element groups. PTQ1 uses
//! `Q8_0` activations in groups of 32. Neither path expands a matrix to floats.

pub use bonsai_ternary::Q8KBlock;
use bonsai_ternary::{decode_ptq_trits, half_to_float};

use crate::model::Tensor;
use crate::{Result, invalid};

mod f32_siblings;
mod fp4;
mod iq1;
mod iq2;
mod iq3;
mod iqfit;
mod iquants;
mod kquants;
mod legacy;
mod lora_fast;
mod parallel_rows;
pub(crate) mod trellis;
pub use parallel_rows::{MAX_ROW_WORKERS, RowParallelism};
#[cfg(any(
    test,
    all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    )
))]
mod packed_pq2;
mod projection;
pub use projection::{Pq2ProjectionExecutor, PrefillTileEvent};
mod pq2_lut;
pub use pq2_lut::Pq2LutExecutor;
pub(crate) mod pinned_activations;
pub(crate) mod pinned_attention;
pub(crate) mod pinned_convolution;
pub(crate) mod pinned_gdn;
pub(crate) mod prefill;
mod siblings;
mod signquants;
mod tquants;
pub use tquants::Tl1BlockLut;

#[cfg(test)]
mod pinned_float_tests;

#[cfg(test)]
mod pinned_q8_tests;

#[cfg(test)]
mod finite_activation_tests;

mod rms_weights;
pub(crate) use rms_weights::RmsNormWeights;

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
mod neon;

pub(crate) const F32: u32 = 0;
pub(crate) const F16: u32 = 1;
pub(crate) const Q4_0: u32 = 2;
const Q4_1: u32 = 3;
const Q5_0: u32 = 6;
const Q5_1: u32 = 7;
pub(crate) const Q8_0: u32 = 8;
const Q8_1: u32 = 9;
const Q8_K: u32 = 15;
pub(crate) const BF16: u32 = 30;
pub(crate) const I32: u32 = 26;
pub(crate) const TRL1: u32 = 44;
pub(crate) const TRL6: u32 = 49;
pub(crate) const PQ2: u32 = 142;
pub(crate) const PTQ1: u32 = 143;

pub(crate) const fn is_trellis_kind(kind: u32) -> bool {
    matches!(kind, TRL1..=TRL6)
}

pub(crate) const fn trellis_bits(kind: u32) -> Option<usize> {
    match kind {
        44 => Some(1),
        45 => Some(2),
        46 => Some(3),
        47 => Some(4),
        48 => Some(5),
        49 => Some(6),
        _ => None,
    }
}

fn layout(kind: u32) -> Result<(usize, usize)> {
    if let Some(layout) = fp4::layout(kind)
        .or_else(|| iquants::layout(kind))
        .or_else(|| signquants::layout(kind))
        .or_else(|| iq1::layout(kind))
        .or_else(|| iq2::layout(kind))
        .or_else(|| iq3::layout(kind))
    {
        return Ok(layout);
    }
    if let Some(bytes) = tquants::block_bytes(kind) {
        return Ok((256, bytes));
    }
    match kind {
        F32 => Ok((1, 4)),
        F16 | BF16 => Ok((1, 2)),
        Q4_0 => Ok((32, 18)),
        Q4_1 => Ok((32, 20)),
        Q5_0 => Ok((32, 22)),
        Q5_1 => Ok((32, 24)),
        Q8_0 => Ok((32, 34)),
        Q8_1 => Ok((32, 36)),
        Q8_K => Ok((256, 292)),
        10..=14 => Ok((
            256,
            kquants::block_bytes(kind).ok_or_else(|| invalid("unknown K quantization type"))?,
        )),
        I32 => Ok((1, 4)),
        44 => Ok((16, 2)),
        45 => Ok((16, 4)),
        46 => Ok((16, 6)),
        47 => Ok((16, 8)),
        48 => Ok((16, 10)),
        49 => Ok((16, 12)),
        PQ2 => Ok((128, 34)),
        PTQ1 => Ok((128, 28)),
        _ => Err(invalid(format!("unsupported runtime tensor type {kind}"))),
    }
}

pub(crate) fn dimensions_geometry(tensor: &Tensor) -> Result<(usize, usize, usize)> {
    let Some(&columns) = tensor.dimensions.first() else {
        return Err(invalid("tensor requires at least one dimension"));
    };
    let rows = tensor.dimensions[1..]
        .iter()
        .try_fold(1_usize, |count, &dimension| count.checked_mul(dimension))
        .ok_or_else(|| invalid("tensor row count overflow"))?;
    let (group, bytes) = layout(tensor.kind)?;
    if columns == 0 || rows == 0 || !columns.is_multiple_of(group) {
        return Err(invalid(
            "tensor dimensions do not contain complete nonempty blocks",
        ));
    }
    let row_bytes = (columns / group)
        .checked_mul(bytes)
        .ok_or_else(|| invalid("tensor row byte length overflow"))?;
    if row_bytes.checked_mul(rows).is_none() {
        return Err(invalid("tensor byte length overflow"));
    }
    Ok((columns, rows, row_bytes))
}

fn dimensions(tensor: &Tensor) -> Result<(usize, usize, usize)> {
    let (columns, rows, row_bytes) = dimensions_geometry(tensor)?;
    if row_bytes.checked_mul(rows) != Some(tensor.data.len()) {
        return Err(invalid("tensor data length does not match its dimensions"));
    }
    Ok((columns, rows, row_bytes))
}

fn finite(value: f32) -> Result<f32> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(invalid("nonfinite tensor or activation value"))
    }
}

fn scale(bytes: &[u8]) -> Result<f32> {
    finite(half_to_float(u16::from_le_bytes([bytes[0], bytes[1]])))
}

fn fill_into<T>(output: &mut Vec<T>, fill: impl FnOnce(&mut Vec<T>) -> Result<()>) -> Result<()> {
    output.clear();
    let result = fill(output);
    if result.is_err() {
        output.clear();
    }
    result
}

fn collect_into<T>(
    values: impl ExactSizeIterator<Item = Result<T>>,
    output: &mut Vec<T>,
) -> Result<()> {
    fill_into(output, |output| {
        output.try_reserve_exact(values.len())?;
        for value in values {
            output.push(value?);
        }
        Ok(())
    })
}

fn pq2_values(block: &[u8]) -> [i16; 128] {
    std::array::from_fn(|index| i16::from((block[2 + index / 4] >> (2 * (index % 4))) & 3) - 1)
}

fn ptq1_values(block: &[u8]) -> Result<[i16; 128]> {
    Ok(decode_ptq_trits(<&[u8; 28]>::try_from(block)?))
}

/// Validates tensor dimensions and byte extents without rescanning payload elements.
///
/// # Errors
/// Rejects unsupported kinds, malformed dimensions, incomplete blocks, or byte
/// extent mismatches.
pub(crate) fn validate_tensor_dimensions(tensor: &Tensor) -> Result<()> {
    dimensions(tensor)?;
    Ok(())
}

/// Validates a supported tensor without retaining decoded rows or matrices.
///
/// # Errors
/// Rejects unsupported kinds, malformed dimensions and byte extents, nonfinite
/// scalar values or scales. Every native PTQ1 trit byte is decodable.
pub fn validate_tensor(tensor: &Tensor) -> Result<()> {
    dimensions(tensor)?;
    match tensor.kind {
        I32 | TRL1..=TRL6 => return Ok(()),
        16 | 17 | 22 => return iq2::validate(tensor.kind, &tensor.data),
        18 | 21 => return iq3::validate(tensor.kind, &tensor.data),
        19 | 29 => return iq1::validate(tensor.kind, &tensor.data),
        20 | 23 => return iquants::validate(tensor.kind, &tensor.data),
        34 | 35 => return tquants::validate(tensor.kind, &tensor.data),
        39 | 40 => return fp4::validate(tensor.kind, &tensor.data),
        41 | 42 => return signquants::validate(tensor.kind, &tensor.data),
        _ => {}
    }
    match tensor.kind {
        F32 => {
            for chunk in tensor.data.as_chunks::<4>().0 {
                finite(f32::from_le_bytes(*chunk))?;
            }
        }
        F16 | BF16 => {
            for chunk in tensor.data.as_chunks::<2>().0 {
                let bits = u16::from_le_bytes(*chunk);
                finite(if tensor.kind == F16 {
                    half_to_float(bits)
                } else {
                    f32::from_bits(u32::from(bits) << 16)
                })?;
            }
        }
        PTQ1 => {
            for block in tensor.data.as_chunks::<28>().0 {
                scale(&block[26..])?;
                // Every packed byte has native fractional-trit semantics.
                // Extents were checked above; decoding and discarding 128
                // trits cannot reject anything beyond the finite scale check.
            }
        }
        Q8_K => {
            for block in tensor.data.as_chunks::<292>().0 {
                finite(f32::from_le_bytes(block[..4].try_into()?))?;
            }
        }
        10..=14 => {
            for block in tensor.data.chunks_exact(layout(tensor.kind)?.1) {
                kquants::validate(tensor.kind, block)?;
            }
        }
        _ => {
            let (_, block_bytes) = layout(tensor.kind)?;
            for block in tensor.data.chunks_exact(block_bytes) {
                scale(block)?;
                if matches!(tensor.kind, Q4_1 | Q5_1 | Q8_1) {
                    scale(&block[2..])?;
                }
            }
        }
    }
    Ok(())
}

/// Decodes a single contiguous row, including row zero of a vector tensor.
///
/// Only the selected row is expanded; the packed tensor remains immutable.
///
/// # Errors
/// Rejects unsupported kinds, incomplete blocks,
/// nonfinite values, malformed byte extents, and an out-of-range row.
pub fn row(tensor: &Tensor, index: usize) -> Result<Vec<f32>> {
    let mut output = Vec::new();
    row_into(tensor, index, &mut output)?;
    Ok(output)
}

/// Decodes a single row into reusable caller-owned storage.
///
/// Existing elements are discarded. Capacity is retained, including on error;
/// the output is empty whenever decoding fails. Only the selected row expands.
///
/// # Errors
/// Rejects the same malformed tensors and row indices as [`row`], and returns
/// an error if the output cannot be allocated.
pub fn row_into(tensor: &Tensor, index: usize, output: &mut Vec<f32>) -> Result<()> {
    fill_into(output, |output| row_impl(tensor, index, output))
}

fn row_impl(tensor: &Tensor, index: usize, output: &mut Vec<f32>) -> Result<()> {
    let (columns, rows, row_bytes) = dimensions(tensor)?;
    if index >= rows {
        return Err(invalid("tensor row index out of bounds"));
    }
    let bytes = &tensor.data[index * row_bytes..(index + 1) * row_bytes];
    decode_row_impl(tensor.kind, columns, bytes, output)
}

/// Decodes one complete contiguous row from borrowed packed bytes.
///
/// Byte alignment is unrestricted. The packed input is never copied into an
/// owned tensor. Existing output elements are discarded, capacity is retained,
/// and the output is empty on every error, including invalid layout or extent.
///
/// # Errors
/// Rejects unsupported kinds, empty or incomplete blocks, byte extent mismatch,
/// nonfinite stored values or scales, and output allocation failures.
pub fn decode_row_into(kind: u32, count: usize, bytes: &[u8], output: &mut Vec<f32>) -> Result<()> {
    fill_into(output, |output| {
        let (group, block_bytes) = layout(kind)?;
        if count == 0
            || !count.is_multiple_of(group)
            || (count / group).checked_mul(block_bytes) != Some(bytes.len())
        {
            return Err(invalid("packed row byte extent mismatch"));
        }
        decode_row_impl(kind, count, bytes, output)
    })
}

fn decode_row_impl(kind: u32, columns: usize, bytes: &[u8], output: &mut Vec<f32>) -> Result<()> {
    output.try_reserve_exact(columns)?;
    match kind {
        16 | 17 | 22 => return iq2::decode(kind, bytes, output),
        18 | 21 => return iq3::decode(kind, bytes, output),
        19 | 29 => return iq1::decode(kind, bytes, output),
        20 | 23 => return iquants::decode(kind, bytes, output),
        34 | 35 => return tquants::decode(kind, bytes, output),
        39 | 40 => return fp4::decode(kind, bytes, output),
        41 | 42 => return signquants::decode(kind, bytes, output),
        _ => {}
    }
    if matches!(kind, 10..=14) {
        return kquants::decode(kind, bytes, output);
    }
    match kind {
        F32 => {
            for chunk in bytes.as_chunks::<4>().0 {
                output.push(finite(f32::from_le_bytes(*chunk))?);
            }
        }
        F16 | BF16 => {
            for chunk in bytes.as_chunks::<2>().0 {
                let bits = u16::from_le_bytes(*chunk);
                output.push(finite(if kind == F16 {
                    half_to_float(bits)
                } else {
                    f32::from_bits(u32::from(bits) << 16)
                })?);
            }
        }
        PQ2 | PTQ1 => {
            let (_, block_bytes) = layout(kind)?;
            for block in bytes.chunks_exact(block_bytes) {
                let (values, d) = if kind == PQ2 {
                    (pq2_values(block), scale(block)?)
                } else {
                    (ptq1_values(block)?, scale(&block[26..])?)
                };
                output.extend(values.map(|value| f32::from(value) * d));
            }
        }
        Q4_0 => {
            for block in bytes.as_chunks::<18>().0 {
                let d = scale(block)?;
                for shift in [0, 4] {
                    output.extend(
                        block[2..]
                            .iter()
                            .map(|&byte| f32::from(i16::from((byte >> shift) & 15) - 8) * d),
                    );
                }
            }
        }
        Q8_0 => {
            for block in bytes.as_chunks::<34>().0 {
                let d = scale(block)?;
                output.extend(
                    block[2..]
                        .iter()
                        .map(|&byte| f32::from(i8::from_ne_bytes([byte])) * d),
                );
            }
        }
        Q8_K => {
            for block in bytes.as_chunks::<292>().0 {
                let d = finite(f32::from_le_bytes(block[..4].try_into()?))?;
                output.extend(
                    block[4..260]
                        .iter()
                        .map(|&byte| f32::from(i8::from_ne_bytes([byte])) * d),
                );
            }
        }
        Q4_1 | Q5_0 | Q5_1 | Q8_1 => {
            for block in bytes.chunks_exact(layout(kind)?.1) {
                legacy::decode(kind, block, output)?;
            }
        }
        I32 => return Err(invalid("cannot decode I32 tensor as f32 row")),
        TRL1..=TRL6 => {
            return Err(invalid(
                "trellis row decoding requires trellis side metadata",
            ));
        }
        _ => return Err(invalid("unsupported row decoder")),
    }
    Ok(())
}

// Bounded casts implement the native float quantizers, with checked finite
// inputs and an explicit integer range check before conversion.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "The finite rounded activation is range checked before conversion to i8."
)]
fn quantized(value: f32) -> Result<i8> {
    if value.is_finite() && (-127.0..=127.0).contains(&value) {
        Ok(value as i8)
    } else {
        Err(invalid(
            "activation quantization exceeded its finite i8 range",
        ))
    }
}

fn q8k_into(input: &[f32], output: &mut Vec<Q8KBlock>) -> Result<()> {
    q8k_with_rounding::<false>(input, output)
}

fn pinned_q8k_integer(value: f32, inverse_scale: f32) -> Result<i8> {
    // The pinned binary inlines nearest_int(iscale * value) and fuses the
    // product with its rounding magic. Rounding the product first can change
    // a code at a half-integer boundary and then every projection using it.
    let rounded = finite(inverse_scale.mul_add(value, 12_582_912.0))?;
    let integer = i32::try_from(rounded.to_bits() & 0x007f_ffff)? - 0x0040_0000;
    Ok(i8::try_from(integer.min(127))?)
}

// A scoped immutable proof, created only after the original complete-input
// preflight. Quantizers still validate their scales, codes and rounded outputs.
// Keeping preflight ahead of quantization preserves failure precedence when a
// later input is nonfinite and an earlier block would overflow its scale.
#[derive(Clone, Copy)]
struct FiniteActivations<'a>(&'a [f32]);

impl<'a> FiniteActivations<'a> {
    fn new(input: &'a [f32]) -> Result<Self> {
        if !is_finite_slice(input) {
            return Err(invalid(
                "matvec requires a matching finite activation vector",
            ));
        }
        Ok(Self(input))
    }

    fn q8k<const PINNED: bool>(self, output: &mut Vec<Q8KBlock>) -> Result<()> {
        q8k_with_input::<PINNED, true>(self.0, output)
    }

    fn q8<const PINNED: bool, const NATIVE_SCALE: bool>(
        self,
        output: &mut Vec<Q8Block>,
    ) -> Result<()> {
        q8_with_input::<PINNED, NATIVE_SCALE, true>(self.0, output)
    }
}

fn q8k_with_rounding<const PINNED: bool>(input: &[f32], output: &mut Vec<Q8KBlock>) -> Result<()> {
    q8k_with_input::<PINNED, false>(input, output)
}

fn q8k_with_input<const PINNED: bool, const FINITE_INPUT: bool>(
    input: &[f32],
    output: &mut Vec<Q8KBlock>,
) -> Result<()> {
    if !input.len().is_multiple_of(256) {
        return Err(invalid(
            "Q8_K activations require a multiple of 256 columns",
        ));
    }
    collect_into(
        input.as_chunks::<256>().0.iter().map(|chunk| {
            #[cfg(all(
                feature = "experimental-neon",
                target_arch = "aarch64",
                target_os = "windows",
                target_env = "msvc",
                target_feature = "neon"
            ))]
            if let Some(result) = neon::q8k_block::<PINNED>(chunk) {
                return result;
            }
            let mut maximum = 0.0_f32;
            for &value in chunk {
                if !FINITE_INPUT {
                    finite(value)?;
                }
                if value.abs() > maximum.abs() {
                    maximum = value;
                }
            }
            let mut block = Q8KBlock {
                scale: 0.0,
                values: [0; 256],
                sums: [0; 16],
            };
            if maximum == 0.0 {
                return Ok(block);
            }
            let inverse_scale = -127.0 / maximum;
            if !inverse_scale.is_finite() {
                return Err(invalid("Q8_K activation scale overflow"));
            }
            block.scale = 1.0 / inverse_scale;
            for (target, &value) in block.values.iter_mut().zip(chunk) {
                *target = if PINNED {
                    pinned_q8k_integer(value, inverse_scale)?
                } else {
                    // Preserve the public scalar source contract, including
                    // binary32 product rounding before ties-to-even rounding.
                    quantized((value * inverse_scale).round_ties_even().min(127.0))?
                };
            }
            for (sum, values) in block.sums.iter_mut().zip(block.values.as_chunks::<16>().0) {
                *sum = values.iter().map(|&value| i16::from(value)).sum();
            }
            Ok(block)
        }),
        output,
    )
}

/// One already prepared 32-element activation block.
///
/// The scale retains its exact original preparation rounding. External projection
/// executors consume these codes directly rather than quantizing a second time.
pub struct Q8Block {
    /// Original finite activation scale, including its zero sign.
    pub scale: f32,
    /// Original scaled code sum; unused by PQ2 and PTQ1 integer projections.
    pub sum: f32,
    /// Original signed quantization codes in source lane order.
    pub values: [i8; 32],
}

fn q8_into(input: &[f32], output: &mut Vec<Q8Block>) -> Result<()> {
    q8_with_rounding::<false>(input, output)
}

fn q8_with_rounding<const PINNED: bool>(input: &[f32], output: &mut Vec<Q8Block>) -> Result<()> {
    q8_with_contract::<PINNED, false>(input, output)
}

fn q8_with_contract<const PINNED: bool, const NATIVE_SCALE: bool>(
    input: &[f32],
    output: &mut Vec<Q8Block>,
) -> Result<()> {
    q8_with_input::<PINNED, NATIVE_SCALE, false>(input, output)
}

fn q8_with_input<const PINNED: bool, const NATIVE_SCALE: bool, const FINITE_INPUT: bool>(
    input: &[f32],
    output: &mut Vec<Q8Block>,
) -> Result<()> {
    if !input.len().is_multiple_of(32) {
        return Err(invalid("Q8_0 activations require a multiple of 32 columns"));
    }
    collect_into(
        input.as_chunks::<32>().0.iter().map(|chunk| {
            #[cfg(all(
                feature = "experimental-neon",
                target_arch = "aarch64",
                target_os = "windows",
                target_env = "msvc",
                target_feature = "neon"
            ))]
            if let Some(result) = neon::q8_block::<PINNED, NATIVE_SCALE>(chunk) {
                return result;
            }
            let mut maximum = 0.0_f32;
            for &value in chunk {
                let value = if FINITE_INPUT { value } else { finite(value)? };
                maximum = maximum.max(value.abs());
            }
            // The pinned ARM64 Q8_0 binary multiplies by this rounded
            // reciprocal for the stored scale, but divides 127 by the
            // unscaled maximum for integer preparation. Recovering the
            // inverse from d changes halfway cases by one quantization code.
            let d = if NATIVE_SCALE {
                maximum * f32::from_bits(0x3c01_0204)
            } else {
                maximum / 127.0
            };
            let inverse_scale = if d == 0.0 {
                0.0
            } else if NATIVE_SCALE {
                127.0 / maximum
            } else {
                1.0 / d
            };
            let mut block = Q8Block {
                scale: round_f16(d),
                sum: 0.0,
                values: [0; 32],
            };
            finite(block.scale)?;
            for (target, &value) in block.values.iter_mut().zip(chunk) {
                let product = value * inverse_scale;
                // The pinned ARM64 Q8_0/Q8_1 quantizers use vcvtnq_s32_f32,
                // which rounds the binary32 product to nearest, ties to even.
                // The public source quantizer keeps roundf's ties away from zero.
                *target = quantized(if PINNED {
                    product.round_ties_even()
                } else {
                    product.round()
                })?;
            }
            let sum = block.values.iter().map(|&value| i32::from(value)).sum();
            block.sum = round_f16(integer_float(sum) * d);
            Ok(block)
        }),
        output,
    )
}

fn quantize_ternary(input: &[f32]) -> Result<[u8; 34]> {
    let maximum = input.iter().try_fold(0.0_f32, |maximum, &value| {
        Ok::<_, crate::Error>(maximum.max(finite(value)?.abs()))
    })?;
    let inverse = if maximum > 0.0 {
        finite(1.0 / maximum)?
    } else {
        0.0
    };
    let scale = half_bits(maximum);
    finite(half_to_float(scale))?;
    let mut block = [0; 34];
    block[..2].copy_from_slice(&scale.to_le_bytes());
    for (index, &value) in input.iter().enumerate() {
        let code = u8::try_from(i16::from(quantized((value * inverse).round())?) + 1)?;
        block[2 + index / 4] |= code.min(3) << (2 * (index % 4));
    }
    Ok(block)
}

/// Encodes one or more complete native blocks using deterministic reference quantizers.
///
/// Supported kinds include F32, F16, BF16, the legacy Q4/Q5/Q8 formats,
/// `Q8_K`, `Q1_0`, `Q2_0`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, PQ2 and PTQ1.
/// Binary16 and bfloat16 use ties-to-even; ternary and `Q8_0` integer rounding
/// uses ties away from zero. PQ2/PTQ1 share identical scales and ternary values.
/// Zero scales retain each native format's original signed-zero representation.
///
/// # Errors
/// Rejects unsupported kinds, empty or incomplete blocks, nonfinite inputs,
/// unrepresentable packed scales, inverse-scale overflow and allocation errors.
#[expect(
    clippy::suboptimal_flops,
    reason = "Preserve native reference quantizer multiply-then-add rounding."
)]
pub fn quantize_row(kind: u32, input: &[f32]) -> Result<Vec<u8>> {
    match kind {
        10..=14 => return kquants::quantize(kind, input),
        18 | 21 => return iq3::quantize(kind, input, None),
        22 => return iq2::quantize(input, None),
        20 | 23 => return iquants::quantize(kind, input, None),
        34 | 35 => return tquants::quantize(kind, input),
        39 | 40 => return fp4::quantize(kind, input),
        41 | 42 => return signquants::quantize(kind, input),
        _ => {}
    }
    let (group, bytes) = layout(kind)?;
    if input.is_empty()
        || !input.len().is_multiple_of(group)
        || input.iter().any(|value| !value.is_finite())
    {
        return Err(invalid(
            "quantizer requires complete nonempty finite blocks",
        ));
    }
    let size = (input.len() / group)
        .checked_mul(bytes)
        .ok_or_else(|| invalid("quantizer byte extent overflow"))?;
    let mut output = Vec::new();
    output.try_reserve_exact(size)?;
    match kind {
        F32 => output.extend(input.iter().flat_map(|value| value.to_le_bytes())),
        F16 | BF16 => {
            for &value in input {
                let bits = if kind == F16 {
                    let bits = half_bits(value);
                    finite(half_to_float(bits))?;
                    bits
                } else {
                    let rounded = round_bf16(value);
                    finite(rounded)?;
                    u16::try_from(rounded.to_bits() >> 16)?
                };
                output.extend(bits.to_le_bytes());
            }
        }
        PQ2 | PTQ1 => {
            for values in input.as_chunks::<128>().0 {
                let mut block = quantize_ternary(values)?;
                if kind == PQ2 {
                    output.extend(block);
                } else {
                    // Canonical conversion validates a nonzero scale; runtime
                    // quantization also defines zero-scale blocks. Pack trits
                    // under a neutral scale, then retain the original scale.
                    let scale = [block[0], block[1]];
                    block[..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
                    let mut packed = bonsai_ternary::pack_ptq(&block)?;
                    packed[26..].copy_from_slice(&scale);
                    output.extend(packed);
                }
            }
        }
        Q8_0 => {
            let mut blocks = Vec::new();
            q8_into(input, &mut blocks)?;
            for block in blocks {
                output.extend(half_bits(block.scale).to_le_bytes());
                output.extend(block.values.iter().flat_map(|value| value.to_le_bytes()));
            }
        }
        Q8_K => {
            let mut blocks = Vec::new();
            q8k_into(input, &mut blocks)?;
            for block in blocks {
                output.extend(block.scale.to_le_bytes());
                output.extend(block.values.iter().flat_map(|value| value.to_le_bytes()));
                output.extend(block.sums.iter().flat_map(|sum| sum.to_le_bytes()));
            }
        }
        Q4_0 => {
            for values in input.as_chunks::<32>().0 {
                let mut maximum = 0.0_f32;
                for &value in values {
                    if value.abs() > maximum.abs() {
                        maximum = value;
                    }
                }
                let d = maximum / -8.0;
                let inverse = if d == 0.0 { 0.0 } else { finite(1.0 / d)? };
                let scale = half_bits(d);
                finite(half_to_float(scale))?;
                output.extend(scale.to_le_bytes());
                for index in 0..16 {
                    let low = u8::try_from(quantized(
                        (values[index] * inverse + 8.5).trunc().min(15.0),
                    )?)?;
                    let high = u8::try_from(quantized(
                        (values[index + 16] * inverse + 8.5).trunc().min(15.0),
                    )?)?;
                    output.push(low | (high << 4));
                }
            }
        }
        Q4_1 | Q5_0 | Q5_1 | Q8_1 => legacy::encode(kind, input, &mut output)?,
        _ => return Err(invalid("unsupported reference row quantizer")),
    }
    Ok(output)
}

#[expect(
    clippy::suboptimal_flops,
    clippy::suspicious_operation_groupings,
    reason = "Preserve weighted native quantizer search arithmetic association."
)]
fn weighted_symmetric_block(
    input: &[f32; 32],
    weights: &[f32; 32],
    limit: i8,
) -> Result<(u16, [u8; 32])> {
    let mut maximum = 0.0_f32;
    for &value in input {
        if value.abs() > maximum.abs() {
            maximum = value;
        }
    }
    if maximum.abs() < 1e-15 {
        return Ok((0, [0; 32]));
    }
    let mut codes = [0_u8; 32];
    let bound = f32::from(limit);
    let mut inverse = finite(-bound / maximum)?;
    let sums = |inverse: f32| -> Result<(f32, f32)> {
        let mut weighted_values = 0.0;
        let mut weighted_codes = 0.0;
        for (&value, &weight) in input.iter().zip(weights) {
            let code = f32::from(quantized(
                (inverse * value)
                    .round_ties_even()
                    .clamp(-bound, bound - 1.0),
            )?);
            weighted_values += weight * value * code;
            weighted_codes += weight * code * code;
        }
        Ok((finite(weighted_values)?, finite(weighted_codes)?))
    };
    let assign = |codes: &mut [u8; 32], inverse: f32| -> Result<()> {
        for (code, &value) in codes.iter_mut().zip(input) {
            *code = u8::try_from(
                i16::from(limit)
                    + i16::from(quantized(
                        (inverse * value)
                            .round_ties_even()
                            .clamp(-bound, bound - 1.0),
                    )?),
            )?;
        }
        Ok(())
    };
    assign(&mut codes, inverse)?;
    let (values, codes_squared) = sums(inverse)?;
    let mut scale = if codes_squared == 0.0 {
        0.0
    } else {
        values / codes_squared
    };
    let mut best = scale * values;
    for step in -9_i16..=9 {
        if step == 0 {
            continue;
        }
        inverse = finite(-(bound + 0.1 * f32::from(step)) / maximum)?;
        let (values, codes_squared) = sums(inverse)?;
        if codes_squared > 0.0 && values * values > best * codes_squared {
            assign(&mut codes, inverse)?;
            scale = values / codes_squared;
            best = scale * values;
        }
    }
    let scale = half_bits(finite(scale)?);
    finite(half_to_float(scale))?;
    Ok((scale, codes))
}

/// Encodes one row with an explicit per-element importance vector.
///
/// `Q4_0` uses the native weighted scale search, including row-wide variance.
/// Scalar formats, `Q8_0`, PQ2 and PTQ1 retain their native behavior in which
/// importance does not alter the output. The same row importance vector may
/// be reused by the caller for subsequent rows.
/// `IQ2_S`, `IQ3_XXS` and `IQ3_S` retain their codebook-specific native fits.
///
/// # Errors
/// Rejects unequal or empty extents, negative/nonfinite importance, malformed
/// blocks, nonfinite inputs, numerical overflow and unsupported kinds.
#[expect(
    clippy::suboptimal_flops,
    reason = "Preserve source row-wide sum of squares and per-element weighting association."
)]
pub fn quantize_row_weighted(kind: u32, input: &[f32], importance: &[f32]) -> Result<Vec<u8>> {
    if matches!(kind, 18 | 21) {
        return iq3::quantize(kind, input, Some(importance));
    }
    if kind == 22 {
        return iq2::quantize(input, Some(importance));
    }
    if matches!(kind, 20 | 23) {
        return iquants::quantize(kind, input, Some(importance));
    }
    if matches!(kind, 10..=14) {
        return kquants::quantize_weighted(kind, input, importance);
    }
    if input.is_empty()
        || input.len() != importance.len()
        || importance
            .iter()
            .any(|value| !value.is_finite() || *value < 0.0)
    {
        return Err(invalid(
            "quantization importance must be finite, nonnegative and match the row",
        ));
    }
    if !matches!(kind, Q4_0 | Q4_1 | Q5_0 | Q5_1) {
        return quantize_row(kind, input);
    }
    if !input.len().is_multiple_of(32) || input.iter().any(|value| !value.is_finite()) {
        return Err(invalid(
            "weighted legacy quantization requires complete finite blocks",
        ));
    }
    if kind != Q4_0 {
        return legacy::weighted(kind, input, importance);
    }
    let mut sum_squared = 0.0;
    for &value in input {
        sum_squared += value * value;
    }
    let count = u32::try_from(input.len())?;
    let sigma = finite(sum_squared / bounded_count_float(count))?;
    let mut output = Vec::new();
    output.try_reserve_exact(input.len() / 32 * 18)?;
    for (values, importance) in input
        .as_chunks::<32>()
        .0
        .iter()
        .zip(importance.as_chunks::<32>().0)
    {
        let mut weights = [0.0; 32];
        for (index, weight) in weights.iter_mut().enumerate() {
            *weight = finite(importance[index] * (sigma + values[index] * values[index]).sqrt())?;
        }
        let (scale, codes) = weighted_symmetric_block(values, &weights, 8)?;
        output.extend(scale.to_le_bytes());
        output.extend((0..16).map(|index| codes[index] | (codes[index + 16] << 4)));
    }
    Ok(output)
}

#[expect(
    clippy::as_conversions,
    clippy::cast_precision_loss,
    reason = "Native row variance divides by a float-converted bounded element count."
)]
const fn bounded_count_float(count: u32) -> f32 {
    count as f32
}

#[expect(
    clippy::as_conversions,
    clippy::cast_precision_loss,
    reason = "Bounded dot sums and power-of-two transform lengths are exactly representable."
)]
const fn integer_float(value: i32) -> f32 {
    // Packed dot sums and power-of-two Hadamard lengths are exactly
    // representable in f32 for the supported dimensions.
    value as f32
}

fn dot_integer(weights: &[i16], activations: &[i8]) -> f32 {
    integer_float(
        weights
            .iter()
            .zip(activations)
            .map(|(&weight, &activation)| i32::from(weight) * i32::from(activation))
            .sum(),
    )
}

#[expect(
    clippy::suboptimal_flops,
    reason = "Preserve scalar reference multiply-then-add rounding."
)]
fn dot_pq2<const FUSED: bool>(bytes: &[u8], input: &[Q8KBlock]) -> Result<f32> {
    let mut output = 0.0;
    for (index, block) in bytes.as_chunks::<34>().0.iter().enumerate() {
        let activation = &input[index / 2];
        let start = (index % 2) * 128;
        let d = scale(block)? * activation.scale;
        let sum = dot_integer(&pq2_values(block), &activation.values[start..start + 128]);
        output = if FUSED {
            d.mul_add(sum, output)
        } else {
            output + d * sum
        };
    }
    finite(output)
}

#[cfg(all(
    test,
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
#[expect(
    clippy::suboptimal_flops,
    reason = "Preserve scalar reference multiply-then-add rounding."
)]
fn dot_pq2_neon<const FUSED: bool>(bytes: &[u8], input: &[Q8KBlock]) -> Result<f32> {
    let mut output = 0.0;
    for (index, block) in bytes.as_chunks::<34>().0.iter().enumerate() {
        let activation = &input[index / 2];
        let start = (index % 2) * 128;
        let d = scale(block)? * activation.scale;
        let sum = integer_float(neon::dot(
            block[2..].try_into()?,
            activation.values[start..start + 128].try_into()?,
        ));
        output = if FUSED {
            d.mul_add(sum, output)
        } else {
            output + d * sum
        };
    }
    finite(output)
}

/// Computes a direct `PTQ1` dot product against `Q8_K` activation blocks.
///
/// Avoids a separate `Q8_0` activation quantization pass when 256-element
/// `Q8_K` blocks are already prepared.
///
/// # Errors
/// Rejects malformed or mismatched `PTQ1`/`Q8_K` extents, invalid ternary bytes,
/// or non-finite scales.
#[expect(
    clippy::suboptimal_flops,
    reason = "Preserve scalar reference multiply-then-add rounding."
)]
pub fn dot_ptq1_q8k(bytes: &[u8], input: &[Q8KBlock]) -> Result<f32> {
    if bytes.is_empty() || !bytes.len().is_multiple_of(28) {
        return Err(invalid("PTQ1 packed dot requires complete 28-byte blocks"));
    }
    let ptq1_blocks = bytes.len() / 28;
    if ptq1_blocks.div_ceil(2) != input.len() {
        return Err(invalid("PTQ1 and Q8_K packed dot extents differ"));
    }
    let mut output = 0.0_f32;
    for (index, block) in bytes.as_chunks::<28>().0.iter().enumerate() {
        let activation = &input[index / 2];
        let start = (index % 2) * 128;
        let d = scale(&block[26..])? * finite(activation.scale)?;
        #[cfg(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc",
            target_feature = "neon"
        ))]
        let sum = {
            let act_half = &activation.values[start..start + 128];
            let groups = act_half.as_chunks::<32>().0;
            let group_sums =
                neon::dot_ptq1_groups(block, [&groups[0], &groups[1], &groups[2], &groups[3]])?;
            integer_float(group_sums.into_iter().sum())
        };
        #[cfg(not(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc",
            target_feature = "neon"
        )))]
        let sum = dot_integer(&ptq1_values(block)?, &activation.values[start..start + 128]);
        output += d * sum;
    }
    finite(output)
}

#[expect(
    clippy::suboptimal_flops,
    reason = "Preserve scalar reference multiply-then-add rounding."
)]
fn dot_q8_groups(kind: u32, bytes: &[u8], input: &[Q8Block]) -> Result<f32> {
    let (_, block_bytes) = layout(kind)?;
    let mut output = 0.0;
    for (index, block) in bytes.chunks_exact(block_bytes).enumerate() {
        let (weights, d) = if kind == PQ2 {
            (pq2_values(block), scale(block)?)
        } else {
            (ptq1_values(block)?, scale(&block[26..])?)
        };
        let mut sum = 0.0;
        for (values, activation) in weights
            .as_chunks::<32>()
            .0
            .iter()
            .zip(&input[index * 4..index * 4 + 4])
        {
            sum += activation.scale * dot_integer(values, &activation.values);
        }
        output += d * sum;
    }
    finite(output)
}

fn q8_native_lanes(weights: &[i16], activations: &[i8; 32]) -> [i32; 4] {
    // The pinned DOTPROD binary keeps four adjacent-product groups from each
    // 16-wide half, rather than reducing the complete Q8_0 group to one integer.
    std::array::from_fn(|lane| {
        [lane * 4, lane * 4 + 16]
            .into_iter()
            .flat_map(|start| start..start + 4)
            .map(|index| i32::from(weights[index]) * i32::from(activations[index]))
            .sum()
    })
}

fn q8_group_native_lanes<const NEON: bool>(
    block: &[u8],
    activations: &[Q8Block; 4],
) -> Result<[[i32; 4]; 4]> {
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if NEON {
        let values = activations.each_ref().map(|activation| &activation.values);
        return neon::dot_ptq1_native_lanes(block.try_into()?, values);
    }
    let weights = ptq1_values(block)?;
    Ok(std::array::from_fn(|group| {
        q8_native_lanes(
            &weights[group * 32..group * 32 + 32],
            &activations[group].values,
        )
    }))
}

fn dot_q8_groups_pinned<const NEON: bool>(
    kind: u32,
    bytes: &[u8],
    input: &[Q8Block],
) -> Result<f32> {
    // Only PTQ1 has independent pinned-binary captures for this Q8_0 contract.
    // Preserve the existing PQ2 odd-128 fallback pending separate validation.
    if kind != PTQ1 {
        #[cfg(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc",
            target_feature = "neon"
        ))]
        if NEON {
            return dot_q8_groups_neon(kind, bytes, input);
        }
        return dot_q8_groups(kind, bytes, input);
    }
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if NEON {
        return neon::dot_ptq1_row_pinned(bytes, input);
    }
    let (_, block_bytes) = layout(kind)?;
    let mut lanes = [0.0_f32; 4];
    for (index, block) in bytes.chunks_exact(block_bytes).enumerate() {
        let activations = <&[Q8Block; 4]>::try_from(&input[index * 4..index * 4 + 4])?;
        let groups = q8_group_native_lanes::<NEON>(block, activations)?;
        let weight_scale = scale(&block[26..])?;
        for (integers, activation) in groups.into_iter().zip(activations) {
            let d = weight_scale * activation.scale;
            for (lane, integer) in lanes.iter_mut().zip(integers) {
                *lane = integer_float(integer).mul_add(d, *lane);
            }
        }
    }
    // ARM64 FADDP reduces adjacent lanes in pairs after the entire row.
    finite((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
#[expect(
    clippy::suboptimal_flops,
    reason = "Preserve scalar reference multiply-then-add rounding."
)]
fn dot_q8_groups_neon(kind: u32, bytes: &[u8], input: &[Q8Block]) -> Result<f32> {
    let (_, block_bytes) = layout(kind)?;
    let mut output = 0.0;
    for (index, block) in bytes.chunks_exact(block_bytes).enumerate() {
        let activations = <&[Q8Block; 4]>::try_from(&input[index * 4..index * 4 + 4])?;
        let values = activations.each_ref().map(|activation| &activation.values);
        let (sums, d) = if kind == PQ2 {
            (
                neon::dot_groups(block[2..].try_into()?, values),
                scale(block)?,
            )
        } else {
            (
                neon::dot_ptq1_groups(block.try_into()?, values)?,
                scale(&block[26..])?,
            )
        };
        let mut sum = 0.0;
        for (integer, activation) in sums.into_iter().zip(activations) {
            sum += activation.scale * integer_float(integer);
        }
        output += d * sum;
    }
    finite(output)
}

fn dot_additional(kind: u32, bytes: &[u8], q8: &[Q8Block], q8k: &[Q8KBlock]) -> Result<f32> {
    match kind {
        16 | 17 | 22 => iq2::dot(kind, bytes, q8k),
        18 | 21 => iq3::dot(kind, bytes, q8k),
        19 | 29 => iq1::dot_q8k(kind, bytes, q8k),
        20 => iquants::dot_q8(bytes, q8),
        23 => iquants::dot_q8k(bytes, q8k),
        34 | 35 => tquants::dot(kind, bytes, q8k),
        39 | 40 => fp4::dot(kind, bytes, q8),
        41 | 42 => signquants::dot(kind, bytes, q8),
        _ => Err(invalid("unknown additional packed dot format")),
    }
}

#[expect(
    clippy::suboptimal_flops,
    reason = "Preserve scalar reference multiply-then-add rounding."
)]
fn dot_legacy(kind: u32, bytes: &[u8], input: &[Q8Block]) -> Result<f32> {
    if matches!(kind, Q4_1 | Q5_0 | Q5_1) {
        return legacy::dot(kind, bytes, input);
    }
    let (_, block_bytes) = layout(kind)?;
    let mut output = 0.0;
    for (block, activation) in bytes.chunks_exact(block_bytes).zip(input) {
        #[cfg(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc",
            target_feature = "neon"
        ))]
        let integer = if kind == Q4_0 {
            integer_float(neon::dot_q4_0_block(
                block[2..18].try_into()?,
                &activation.values,
            ))
        } else {
            integer_float(neon::dot_q8_0_block(
                block[2..34].try_into()?,
                &activation.values,
            ))
        };
        #[cfg(not(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc",
            target_feature = "neon"
        )))]
        let integer = {
            let values: [i16; 32] = std::array::from_fn(|index| {
                if kind == Q4_0 {
                    i16::from((block[2 + index % 16] >> (4 * (index / 16))) & 15) - 8
                } else {
                    i16::from(i8::from_ne_bytes([block[2 + index]]))
                }
            });
            dot_integer(&values, &activation.values)
        };
        output += (scale(block)? * activation.scale) * integer;
    }
    finite(output)
}

#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "The scalar reference rounds the accumulated binary64 sum to binary32."
)]
pub(crate) fn float_dot(weights: &[f32], input: &[f32]) -> f32 {
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if let Some(value) = neon::float_dot(weights, input) {
        return value;
    }
    // The non-SIMD ggml reference sums rounded f32 products in f64.
    weights
        .iter()
        .zip(input)
        .map(|(&a, &b)| f64::from(a * b))
        .sum::<f64>() as f32
}

pub(crate) fn float_dot_pair(state: &[f32], first: &[f32], second: &[f32]) -> (f32, f32) {
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if let Some(pair) = neon::float_dot_pair(state, first, second) {
        return pair;
    }
    (float_dot(state, first), float_dot(state, second))
}

pub(crate) fn float_dot_pair_four_rows(
    states: [&[f32]; 4],
    first: &[f32],
    second: &[f32],
) -> [(f32, f32); 4] {
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if let Some(pairs) = neon::float_dot_pair_four_rows(states, first, second) {
        return pairs;
    }
    [
        float_dot_pair(states[0], first, second),
        float_dot_pair(states[1], first, second),
        float_dot_pair(states[2], first, second),
        float_dot_pair(states[3], first, second),
    ]
}

pub(crate) fn float_dot_pair_eight_rows(
    states: [&[f32]; 8],
    first: &[f32],
    second: &[f32],
) -> [(f32, f32); 8] {
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if let Some(pairs) = neon::float_dot_pair_eight_rows(states, first, second) {
        return pairs;
    }
    [
        float_dot_pair(states[0], first, second),
        float_dot_pair(states[1], first, second),
        float_dot_pair(states[2], first, second),
        float_dot_pair(states[3], first, second),
        float_dot_pair(states[4], first, second),
        float_dot_pair(states[5], first, second),
        float_dot_pair(states[6], first, second),
        float_dot_pair(states[7], first, second),
    ]
}

#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "Preserve binary32 products and binary64 accumulation when reading the binary16 cache."
)]
pub(crate) fn f16_dot(first: &[f32], second: &[u16]) -> f32 {
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if let Some(value) = neon::f16_dot(first, second) {
        return value;
    }
    first
        .iter()
        .zip(second)
        .map(|(&first, &second)| f64::from(first * half_to_float(second)))
        .sum::<f64>() as f32
}

pub(crate) fn float_dot_four(queries: [&[f32]; 4], key: &[f32]) -> [f32; 4] {
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if let Some(values) = neon::float_dot_four(queries, key) {
        return values;
    }
    queries.map(|query| float_dot(query, key))
}

pub(crate) fn f16_dot_four(queries: [&[f32]; 4], key: &[u16]) -> [f32; 4] {
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if let Some(values) = neon::f16_dot_four(queries, key) {
        return values;
    }
    queries.map(|query| f16_dot(query, key))
}

pub(crate) fn f16_dot_two_token_four_queries(
    queries0: [&[f32]; 4],
    queries1: [&[f32]; 4],
    key: &[u16],
) -> ([f32; 4], [f32; 4]) {
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if let Some(values) = neon::f16_dot_two_token_four_queries(queries0, queries1, key) {
        return values;
    }
    (f16_dot_four(queries0, key), f16_dot_four(queries1, key))
}

pub(crate) fn f16_dot_two_keys_four_queries(
    queries: [&[f32]; 4],
    keys: [&[u16]; 2],
) -> [[f32; 4]; 2] {
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if let Some(values) = neon::f16_dot_two_keys_four_queries(queries, keys) {
        return values;
    }
    keys.map(|key| f16_dot_four(queries, key))
}

pub(crate) fn f16_dot_two_keys_two_token_four_queries(
    queries0: [&[f32]; 4],
    queries1: [&[f32]; 4],
    keys: [&[u16]; 2],
) -> (
    pinned_attention::TwoKeyFourQueryScores,
    pinned_attention::TwoKeyFourQueryScores,
) {
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if let Some(values) = neon::f16_dot_two_keys_two_token_four_queries(queries0, queries1, keys) {
        return values;
    }
    let (k0_0, k0_1) = f16_dot_two_token_four_queries(queries0, queries1, keys[0]);
    let (k1_0, k1_1) = f16_dot_two_token_four_queries(queries0, queries1, keys[1]);
    ([k0_0, k1_0], [k0_1, k1_1])
}

pub(crate) fn f16_dot_four_keys_four_queries(
    queries: [&[f32]; 4],
    keys: [&[u16]; 4],
) -> [[f32; 4]; 4] {
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if let Some(values) = neon::f16_dot_four_keys_four_queries(queries, keys) {
        return values;
    }
    keys.map(|key| f16_dot_four(queries, key))
}

pub(crate) fn f16_dot_four_keys_two_token_four_queries(
    queries0: [&[f32]; 4],
    queries1: [&[f32]; 4],
    keys: [&[u16]; 4],
) -> (
    pinned_attention::FourKeyFourQueryScores,
    pinned_attention::FourKeyFourQueryScores,
) {
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if let Some(values) = neon::f16_dot_four_keys_two_token_four_queries(queries0, queries1, keys) {
        return values;
    }
    let (k0_0, k0_1) = f16_dot_two_token_four_queries(queries0, queries1, keys[0]);
    let (k1_0, k1_1) = f16_dot_two_token_four_queries(queries0, queries1, keys[1]);
    let (k2_0, k2_1) = f16_dot_two_token_four_queries(queries0, queries1, keys[2]);
    let (k3_0, k3_1) = f16_dot_two_token_four_queries(queries0, queries1, keys[3]);
    ([k0_0, k1_0, k2_0, k3_0], [k0_1, k1_1, k2_1, k3_1])
}

#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "Retain the scalar floating dot's rounded F32 products, binary64 sum and final F32 rounding."
)]
fn bf16_dot(bytes: &[u8], input: &[f32]) -> Result<f32> {
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if let Some(result) = neon::bf16_dot(bytes, input) {
        return result;
    }
    // The caller checks the complete tensor geometry before borrowing this
    // row. Consume each BF16 scalar once instead of materializing a F32 row.
    // Result's sum delegates to the same f64 Sum used by float_dot, including
    // its reduction order and signed-zero identity. Every weight is still
    // checked, including weights multiplied by zero activations.
    let sum = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .zip(input)
        .map(|(bytes, &activation)| {
            finite(f32::from_bits(u32::from(u16::from_le_bytes(*bytes)) << 16))
                .map(|weight| f64::from(weight * activation))
        })
        .sum::<Result<f64>>()?;
    finite(sum as f32)
}

#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "Retain float_dot's left-to-right binary64 sum of rounded F32 products and final F32 rounding."
)]
pub(crate) fn f16_f64_dot_scalar(bytes: &[u8], input: &[f32]) -> Result<f32> {
    // Match `float_dot`: both NEON `float_dot` and `std::iter::Sum<f64>` seed `-0.0_f64`.
    let mut sum = -0.0_f64;
    for (chunk, &activation) in bytes.as_chunks::<2>().0.iter().zip(input) {
        let weight = finite(half_to_float(u16::from_le_bytes(*chunk)))?;
        sum += f64::from(weight * activation);
    }
    finite(sum as f32)
}

pub(crate) fn f16_pinned_dot_scalar(bytes: &[u8], input: &[f32]) -> Result<f32> {
    let mut sums = [[0.0_f32; 4]; 4];
    for (w_blk, a_blk) in bytes
        .as_chunks::<32>()
        .0
        .iter()
        .zip(input.as_chunks::<16>().0)
    {
        for (reg, (w_quad, a_quad)) in w_blk
            .as_chunks::<8>()
            .0
            .iter()
            .zip(a_blk.as_chunks::<4>().0)
            .enumerate()
        {
            for (lane, (w_bytes, &act)) in w_quad.as_chunks::<2>().0.iter().zip(a_quad).enumerate()
            {
                let w = finite(half_to_float(u16::from_le_bytes(*w_bytes)))?;
                sums[reg][lane] = w.mul_add(act, sums[reg][lane]);
            }
        }
    }
    let mut lanes = [0.0_f32; 4];
    for (lane, dst) in lanes.iter_mut().enumerate() {
        *dst = (sums[0][lane] + sums[2][lane]) + (sums[1][lane] + sums[3][lane]);
    }
    finite((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
}

/// Computes a scalar dot directly from native packed weight and activation bytes.
///
/// Activations use `Q8_K` for PQ2, `Q8_0` for PTQ1/`Q1_0`/`Q2_0`/`Q4_0`/`Q8_0`,
/// and the weight's own scalar format for F32/F16/BF16. Supplied integer activations
/// and scales are consumed exactly; no float activation quantization occurs.
///
/// # Errors
/// Rejects unsupported kinds, empty or incomplete blocks, mismatched byte
/// extents, nonfinite stored values/scales, nonfinite accumulated results and
/// temporary activation allocation failures.
pub fn packed_dot(kind: u32, count: usize, weights: &[u8], activations: &[u8]) -> Result<f32> {
    if matches!(kind, Q8_K | Q8_1) {
        return Err(invalid(
            "native auxiliary Q8 format has no packed weight dot entry point",
        ));
    }
    let (group, block_bytes) = layout(kind)?;
    if count == 0
        || !count.is_multiple_of(group)
        || count
            .checked_div(group)
            .and_then(|blocks| blocks.checked_mul(block_bytes))
            != Some(weights.len())
    {
        return Err(invalid("packed dot weight extent mismatch"));
    }
    let (activation_group, activation_bytes) = match kind {
        PQ2 | 10..=14 | 16..=19 | 21..=23 | 29 | 34 | 35 => (256, 292),
        PTQ1 | Q4_0 | Q5_0 | Q8_0 | 20 | 39..=42 => (32, 34),
        Q4_1 | Q5_1 => (32, 36),
        _ => (group, block_bytes),
    };
    if !count.is_multiple_of(activation_group)
        || (count / activation_group).checked_mul(activation_bytes) != Some(activations.len())
    {
        return Err(invalid("packed dot activation extent mismatch"));
    }
    match kind {
        PQ2 | 10..=14 | 16..=19 | 21..=23 | 29 | 34 | 35 => {
            let mut input = Vec::new();
            collect_into(
                activations.as_chunks::<292>().0.iter().map(|block| {
                    Ok(Q8KBlock {
                        scale: finite(f32::from_le_bytes(block[..4].try_into()?))?,
                        values: std::array::from_fn(|index| i8::from_ne_bytes([block[4 + index]])),
                        sums: std::array::from_fn(|index| {
                            i16::from_le_bytes([block[260 + 2 * index], block[261 + 2 * index]])
                        }),
                    })
                }),
                &mut input,
            )?;
            if kind == PQ2 {
                dot_pq2::<false>(weights, &input)
            } else if matches!(kind, 16..=19 | 21..=23 | 29 | 34 | 35) {
                dot_additional(kind, weights, &[], &input)
            } else {
                kquants::dot(kind, weights, &input)
            }
        }
        PTQ1 | Q4_0 | Q4_1 | Q5_0 | Q5_1 | Q8_0 | 20 | 39..=42 => {
            let affine = matches!(kind, Q4_1 | Q5_1);
            let offset = if affine { 4 } else { 2 };
            let mut input = Vec::new();
            collect_into(
                activations.chunks_exact(activation_bytes).map(|block| {
                    Ok(Q8Block {
                        scale: scale(block)?,
                        sum: if affine { scale(&block[2..])? } else { 0.0 },
                        values: std::array::from_fn(|index| {
                            i8::from_ne_bytes([block[offset + index]])
                        }),
                    })
                }),
                &mut input,
            )?;
            if matches!(kind, 20 | 39..=42) {
                dot_additional(kind, weights, &input, &[])
            } else if kind == PTQ1 {
                dot_q8_groups(kind, weights, &input)
            } else {
                dot_legacy(kind, weights, &input)
            }
        }
        _ => {
            let decode = |data: &[u8]| -> Result<Vec<f32>> {
                let mut values = Vec::new();
                decode_row_into(kind, count, data, &mut values)?;
                Ok(values)
            };
            finite(float_dot(&decode(weights)?, &decode(activations)?))
        }
    }
}

/// Reusable activation and decoded-row storage for [`matvec_into`].
///
/// Construct with [`Default::default`]. Storage grows fallibly to accommodate
/// each call and retains its capacity across tensors, activation formats and
/// errors. Scratch contains no tensor-sized decoded matrix or model state.
/// Eligible PQ2 NEON dispatch additionally retains one input-width byte layout,
/// scale and integer correction per 128 columns, shared by rows and prepared
/// siblings. Only the baseline fallback retains additional widened planes.
pub struct MatvecScratch {
    q8k: Vec<Q8KBlock>,
    #[cfg(any(
        test,
        all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc",
            target_feature = "neon"
        )
    ))]
    pq2_consumption: packed_pq2::Activations,
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    ptq1_consumption: Vec<bonsai_neon_dot::Ptq1Activation>,
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    ptq1_compact_consumption: Vec<bonsai_neon_dot::Ptq1CompactActivation>,
    q8: Vec<Q8Block>,
    activations: Vec<f32>,
    row: Vec<f32>,
    diagnostics: MatvecDiagnostics,
    statistics: MatvecStatistics,
    pinned_accumulation: bool,
    row_parallelism: RowParallelism,
    prefill_row_parallelism: Option<RowParallelism>,
    row_errors: Vec<Option<crate::Error>>,
    #[cfg(test)]
    preparations: usize,
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum ActivationContract {
    Q8K,
    Q8,
    PinnedPtq1Q8,
    F32,
    F16,
    BF16,
}

impl ActivationContract {
    const fn for_tensor(tensor: &Tensor, columns: usize, pinned: bool) -> Self {
        match tensor.kind {
            PTQ1 if pinned => Self::PinnedPtq1Q8,
            10..=14 | 16..=19 | 21..=23 | 29 | 34 | 35 => Self::Q8K,
            PQ2 if columns.is_multiple_of(256) => Self::Q8K,
            PQ2 | PTQ1 | Q4_0 | Q4_1 | Q5_0 | Q5_1 | Q8_0 | 20 | 39..=42 => Self::Q8,
            F16 => Self::F16,
            BF16 => Self::BF16,
            _ => Self::F32,
        }
    }
}

/// One scoped activation preparation shared by compatible matrix operations.
///
/// Created by [`MatvecScratch::prepare`]. The guard borrows both its exact input
/// and scratch until dropped, preventing input mutation or scratch reuse between
/// sibling projections. No pointer/content cache survives the scope. Tensor
/// weights must already use the same input basis, signs and permutation.
pub struct PreparedMatvec<'a> {
    input: &'a [f32],
    contract: ActivationContract,
    quantized: bool,
    scratch: &'a mut MatvecScratch,
}

/// Packed matrix kernel selection, independent of model and activation precision.
///
/// Automatic selection uses the compiled baseline NEON implementation on native
/// Windows ARM64 MSVC for complete PQ2 and PTQ1 blocks. Other targets and formats
/// use scalar. Select [`Self::Scalar`] to retain the reference implementation.
/// No optional CPU extension is enabled or inferred by this selection.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum MatvecBackend {
    /// Selects the best available packed kernel for the build, target and format.
    #[default]
    Auto,
    /// Scalar reference implementation and unconditional fallback.
    Scalar,
    /// Explicit baseline NEON request, requiring the `experimental-neon` feature.
    ///
    /// Exact synthetic parity does not qualify whole-model performance or parity.
    ExperimentalNeon,
}

/// Why the selected matrix operation uses scalar arithmetic.
///
/// Reasons have a fixed precedence: an explicit scalar request, a tensor kind
/// without a NEON kernel, a disabled feature, then an unsupported build target.
/// This reports dispatch policy and compile-time eligibility, not CPU probing,
/// whole-model qualification or measured performance.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MatvecFallbackReason {
    /// The caller explicitly requested the scalar backend.
    ScalarRequested,
    /// This supported tensor kind has no NEON matrix kernel.
    TensorKindUnsupported,
    /// The build omitted the `experimental-neon` feature.
    FeatureDisabled,
    /// The build is not Windows ARM64 MSVC with baseline NEON enabled.
    TargetUnsupported,
}

/// Dispatch and completion information for the most recent matrix attempt.
///
/// A new preparation or prepared matrix attempt resets this record, including
/// on validation failure. Earlier successful operations are not retained.
/// Neither a selected backend nor build eligibility establishes model parity
/// or performance.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MatvecDiagnostics {
    /// Configured policy, preserved across preparations and failures.
    pub requested_backend: MatvecBackend,
    /// Actual row backend selected; scalar until dispatch occurs.
    pub selected_backend: MatvecBackend,
    /// Whether this build includes the supported baseline NEON implementation.
    pub neon_build_eligible: bool,
    /// Scalar selection reason, absent before dispatch and for NEON selection.
    pub fallback_reason: Option<MatvecFallbackReason>,
    /// A row backend was selected after dimension, activation and output allocation checks.
    ///
    /// Row validation or arithmetic may still fail after selection.
    pub dispatched: bool,
    /// The most recent matrix attempt returned success with complete output.
    ///
    /// Always false before dispatch and after any failed attempt.
    pub succeeded: bool,
}

impl MatvecDiagnostics {
    const fn new(requested_backend: MatvecBackend) -> Self {
        Self {
            requested_backend,
            selected_backend: MatvecBackend::Scalar,
            neon_build_eligible: cfg!(all(
                feature = "experimental-neon",
                target_arch = "aarch64",
                target_os = "windows",
                target_env = "msvc",
                target_feature = "neon"
            )),
            fallback_reason: None,
            dispatched: false,
            succeeded: false,
        }
    }

    const fn select(mut self, supports_neon: bool) -> Self {
        self.fallback_reason = if matches!(self.requested_backend, MatvecBackend::Scalar) {
            Some(MatvecFallbackReason::ScalarRequested)
        } else if !supports_neon {
            Some(MatvecFallbackReason::TensorKindUnsupported)
        } else if !cfg!(feature = "experimental-neon") {
            Some(MatvecFallbackReason::FeatureDisabled)
        } else if !self.neon_build_eligible {
            Some(MatvecFallbackReason::TargetUnsupported)
        } else {
            None
        };
        self.selected_backend = if self.fallback_reason.is_none() {
            MatvecBackend::ExperimentalNeon
        } else {
            MatvecBackend::Scalar
        };
        self.dispatched = true;
        self
    }
}

/// Aggregate matrix work observed by one scratch owner over its lifetime.
///
/// Counts include provisional and failed work and survive reset or checkpoint
/// restoration of an owning graph. They describe dispatch, not committed tokens
/// or performance. Counters saturate at [`u64::MAX`] and retain no input data.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct MatvecStatistics {
    /// Packed matrix attempts using the explicit persistent row-worker pool.
    /// Grouped matrices count individually, including single-row siblings.
    pub parallel_row_operations: u64,
    /// Single worker-pool submissions combining two through four PQ2 or BF16 matrices.
    ///
    /// Each participating matrix still counts in `parallel_row_operations`.
    /// This counter describes submitted source work, not a timing measurement.
    pub grouped_row_dispatches: u64,
    /// Activation preparations attempted, including unused prepared guards.
    pub preparations: u64,
    /// Preparations rejected before a matrix could be attempted.
    pub preparation_failures: u64,
    /// Matrix attempts using successfully prepared activations.
    pub matrix_attempts: u64,
    /// Matrix attempts returning complete successful output.
    pub matrix_successes: u64,
    /// Matrix attempts rejected before selecting a row backend.
    pub rejected_before_dispatch: u64,
    /// Matrix attempts dispatched to scalar, including later row failures.
    pub scalar_operations: u64,
    /// Matrix attempts dispatched to NEON, including later row failures.
    pub neon_operations: u64,
    /// Scalar dispatches explicitly requested by the caller.
    pub scalar_requested: u64,
    /// Scalar dispatches for tensor kinds without a NEON kernel.
    pub tensor_kind_unsupported: u64,
    /// Scalar dispatches because the NEON feature was disabled.
    pub feature_disabled: u64,
    /// Scalar dispatches because the build target was ineligible.
    pub target_unsupported: u64,
}

impl MatvecStatistics {
    const fn record(&mut self, diagnostics: MatvecDiagnostics) {
        self.matrix_attempts = self.matrix_attempts.saturating_add(1);
        if diagnostics.succeeded {
            self.matrix_successes = self.matrix_successes.saturating_add(1);
        }
        if !diagnostics.dispatched {
            self.rejected_before_dispatch = self.rejected_before_dispatch.saturating_add(1);
            return;
        }
        if matches!(
            diagnostics.selected_backend,
            MatvecBackend::ExperimentalNeon
        ) {
            self.neon_operations = self.neon_operations.saturating_add(1);
        } else {
            self.scalar_operations = self.scalar_operations.saturating_add(1);
        }
        match diagnostics.fallback_reason {
            Some(MatvecFallbackReason::ScalarRequested) => {
                self.scalar_requested = self.scalar_requested.saturating_add(1);
            }
            Some(MatvecFallbackReason::TensorKindUnsupported) => {
                self.tensor_kind_unsupported = self.tensor_kind_unsupported.saturating_add(1);
            }
            Some(MatvecFallbackReason::FeatureDisabled) => {
                self.feature_disabled = self.feature_disabled.saturating_add(1);
            }
            Some(MatvecFallbackReason::TargetUnsupported) => {
                self.target_unsupported = self.target_unsupported.saturating_add(1);
            }
            None => {}
        }
    }
}

impl Default for MatvecScratch {
    fn default() -> Self {
        Self {
            q8k: Vec::new(),
            #[cfg(any(
                test,
                all(
                    feature = "experimental-neon",
                    target_arch = "aarch64",
                    target_os = "windows",
                    target_env = "msvc",
                    target_feature = "neon"
                )
            ))]
            pq2_consumption: packed_pq2::Activations::default(),
            #[cfg(all(
                feature = "experimental-neon",
                target_arch = "aarch64",
                target_os = "windows",
                target_env = "msvc",
                target_feature = "neon"
            ))]
            ptq1_consumption: Vec::new(),
            #[cfg(all(
                feature = "experimental-neon",
                target_arch = "aarch64",
                target_os = "windows",
                target_env = "msvc",
                target_feature = "neon"
            ))]
            ptq1_compact_consumption: Vec::new(),
            q8: Vec::new(),
            activations: Vec::new(),
            row: Vec::new(),
            diagnostics: MatvecDiagnostics::new(MatvecBackend::Auto),
            statistics: MatvecStatistics::default(),
            pinned_accumulation: false,
            row_parallelism: RowParallelism::default(),
            prefill_row_parallelism: None,
            row_errors: Vec::new(),
            #[cfg(test)]
            preparations: 0,
        }
    }
}

impl MatvecScratch {
    /// Changes only decode row scheduling, preserving prepared arithmetic and storage.
    /// Existing callers remain serial until explicitly configured.
    pub fn set_row_parallelism(&mut self, parallelism: RowParallelism) {
        self.row_errors.clear();
        self.row_parallelism = parallelism;
    }

    /// Configures dedicated row scheduling used during batched prefill, falling
    /// back to `set_row_parallelism` when unset.
    pub fn set_prefill_row_parallelism(&mut self, parallelism: RowParallelism) {
        self.row_errors.clear();
        self.prefill_row_parallelism = Some(parallelism);
    }

    /// Explicit persistent decode row-worker budget; small/floating operations stay serial.
    #[must_use]
    pub const fn row_workers(&self) -> usize {
        self.row_parallelism.workers()
    }

    /// Persistent row-worker budget applied during batched prefill (defaults to decode workers).
    #[must_use]
    pub const fn prefill_row_workers(&self) -> usize {
        self.prefill_row_parallelism().workers()
    }

    /// Share the existing private pool with another scoped projection consumer.
    pub(crate) fn clone_row_parallelism(&self) -> RowParallelism {
        self.row_parallelism.clone()
    }

    /// Share the prefill private pool with another scoped prefill projection consumer.
    pub(crate) fn clone_prefill_row_parallelism(&self) -> RowParallelism {
        self.prefill_row_parallelism().clone()
    }

    pub(crate) const fn row_parallelism(&self) -> &RowParallelism {
        &self.row_parallelism
    }

    pub(crate) const fn prefill_row_parallelism(&self) -> &RowParallelism {
        match &self.prefill_row_parallelism {
            Some(parallelism) => parallelism,
            None => &self.row_parallelism,
        }
    }

    /// Prepares one exact activation vector for compatible sibling projections.
    ///
    /// Quantization or floating activation rounding occurs once. Compatibility
    /// requires equal input width and activation precision/quantizer; in
    /// particular, `Q8_K` and `Q8_0` preparations cannot be interchanged. The
    /// caller must establish identical transform basis, signs and permutation.
    /// Scratch retains reusable format buffers and one decoded row, without
    /// a decoded matrix or per-sibling activation copies.
    ///
    /// # Errors
    /// Rejects malformed tensor dimensions, unsupported kinds, mismatched or
    /// nonfinite input, activation precision overflow, quantization errors, and
    /// failed scratch allocation.
    pub fn prepare<'a>(
        &'a mut self,
        tensor: &Tensor,
        input: &'a [f32],
    ) -> Result<PreparedMatvec<'a>> {
        self.prepare_with_quantization_dims(tensor, input, true, false, true)
    }

    /// Prepares one exact activation vector without copying `F32` inputs into `activations`.
    pub(crate) fn prepare_borrowed<'a>(
        &'a mut self,
        tensor: &Tensor,
        input: &'a [f32],
    ) -> Result<PreparedMatvec<'a>> {
        self.prepare_with_quantization_dims(tensor, input, true, false, false)
    }

    /// Prepares one exact `F32` activation vector for an external `F32`
    /// projection executor without CPU `Q8_K` or `Q8_0` quantization.
    ///
    /// # Errors
    /// Rejects malformed tensor dimensions, unsupported kinds, or mismatched
    /// or nonfinite input.
    pub(crate) fn prepare_f32_executor<'a>(
        &'a mut self,
        tensor: &Tensor,
        input: &'a [f32],
    ) -> Result<PreparedMatvec<'a>> {
        self.prepare_with_quantization_dims(tensor, input, false, false, false)
    }

    pub(crate) fn prepare_with_executor<'a>(
        &'a mut self,
        tensor: &Tensor,
        input: &'a [f32],
        executor: &(impl Pq2ProjectionExecutor + ?Sized),
    ) -> Result<PreparedMatvec<'a>> {
        let allow_released = tensor.data.is_empty() && executor.has_released_host_weight(tensor);
        self.prepare_with_quantization_dims(tensor, input, true, allow_released, false)
    }

    pub(crate) fn prepare_f32_executor_with<'a>(
        &'a mut self,
        tensor: &Tensor,
        input: &'a [f32],
        executor: &(impl Pq2ProjectionExecutor + ?Sized),
    ) -> Result<PreparedMatvec<'a>> {
        let allow_released = tensor.data.is_empty() && executor.has_released_host_weight(tensor);
        self.prepare_with_quantization_dims(tensor, input, false, allow_released, false)
    }

    pub(crate) fn shares_contract_with(
        &self,
        first: &Tensor,
        second: &Tensor,
        executor: &(impl Pq2ProjectionExecutor + ?Sized),
    ) -> Result<bool> {
        let (first_columns, _, _) = projection::executor_tensor_dimensions(first, executor)?;
        let (second_columns, _, _) = projection::executor_tensor_dimensions(second, executor)?;
        Ok(first_columns == second_columns
            && ActivationContract::for_tensor(first, first_columns, self.pinned_accumulation)
                == ActivationContract::for_tensor(second, second_columns, self.pinned_accumulation))
    }

    fn prepare_with_quantization_dims<'a>(
        &'a mut self,
        tensor: &Tensor,
        input: &'a [f32],
        quantized: bool,
        allow_released: bool,
        retain_f32_activations: bool,
    ) -> Result<PreparedMatvec<'a>> {
        self.reset_diagnostics();
        self.statistics.preparations = self.statistics.preparations.saturating_add(1);
        let contract = match self.prepare_input_with_quantization(
            tensor,
            input,
            quantized,
            allow_released,
            retain_f32_activations,
        ) {
            Ok(contract) => contract,
            Err(error) => {
                self.statistics.preparation_failures =
                    self.statistics.preparation_failures.saturating_add(1);
                return Err(error);
            }
        };
        Ok(PreparedMatvec {
            input,
            contract,
            quantized,
            scratch: self,
        })
    }

    fn prepare_input(&mut self, tensor: &Tensor, input: &[f32]) -> Result<ActivationContract> {
        self.prepare_input_with_quantization(tensor, input, true, false, true)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Keep activation contract dispatch and NEON rounding fallbacks together."
    )]
    fn prepare_input_with_quantization(
        &mut self,
        tensor: &Tensor,
        input: &[f32],
        quantized: bool,
        allow_released: bool,
        retain_f32_activations: bool,
    ) -> Result<ActivationContract> {
        // A new scoped preparation invalidates every rearranged activation,
        // including a preparation which fails before dispatch. Capacity alone
        // is retained; neither pointers nor prior input contents identify reuse.
        #[cfg(any(
            test,
            all(
                feature = "experimental-neon",
                target_arch = "aarch64",
                target_os = "windows",
                target_env = "msvc",
                target_feature = "neon"
            )
        ))]
        self.pq2_consumption.clear();
        #[cfg(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc",
            target_feature = "neon"
        ))]
        {
            self.ptq1_consumption.clear();
            self.ptq1_compact_consumption.clear();
        }
        let (columns, _, _) = if allow_released {
            dimensions_geometry(tensor)?
        } else {
            dimensions(tensor)?
        };
        if input.len() != columns {
            return Err(invalid(
                "matvec requires a matching finite activation vector",
            ));
        }
        let finite_input = FiniteActivations::new(input)?;
        let contract = ActivationContract::for_tensor(tensor, columns, self.pinned_accumulation);
        if quantized {
            match contract {
                ActivationContract::PinnedPtq1Q8 => {
                    finite_input.q8::<true, true>(&mut self.q8)?;
                }
                ActivationContract::Q8K if self.pinned_accumulation => {
                    finite_input.q8k::<true>(&mut self.q8k)?;
                }
                ActivationContract::Q8K => finite_input.q8k::<false>(&mut self.q8k)?,
                ActivationContract::Q8 if self.pinned_accumulation => {
                    finite_input.q8::<true, false>(&mut self.q8)?;
                }
                ActivationContract::Q8 => finite_input.q8::<false, false>(&mut self.q8)?,
                ActivationContract::F32 => {
                    if retain_f32_activations {
                        if self.activations.len() == input.len() {
                            self.activations.copy_from_slice(input);
                        } else {
                            fill_into(&mut self.activations, |activations| {
                                activations.try_reserve_exact(input.len())?;
                                activations.extend_from_slice(input);
                                Ok(())
                            })?;
                        }
                    }
                }
                ActivationContract::F16 => {
                    #[cfg(all(
                        feature = "experimental-neon",
                        target_arch = "aarch64",
                        target_os = "windows",
                        target_env = "msvc",
                        target_feature = "neon"
                    ))]
                    if let Some(result) = neon::round_f16_into(input, &mut self.activations) {
                        if result.is_err() {
                            self.activations.clear();
                        }
                        result?;
                    } else {
                        collect_into(
                            input.iter().map(|&value| finite(round_f16(value))),
                            &mut self.activations,
                        )?;
                    }
                    #[cfg(not(all(
                        feature = "experimental-neon",
                        target_arch = "aarch64",
                        target_os = "windows",
                        target_env = "msvc",
                        target_feature = "neon"
                    )))]
                    collect_into(
                        input.iter().map(|&value| finite(round_f16(value))),
                        &mut self.activations,
                    )?;
                }
                ActivationContract::BF16 => {
                    #[cfg(all(
                        feature = "experimental-neon",
                        target_arch = "aarch64",
                        target_os = "windows",
                        target_env = "msvc",
                        target_feature = "neon"
                    ))]
                    if let Some(result) = neon::round_bf16_into(input, &mut self.activations) {
                        if result.is_err() {
                            self.activations.clear();
                        }
                        result?;
                    } else {
                        collect_into(
                            input.iter().map(|&value| finite(round_bf16(value))),
                            &mut self.activations,
                        )?;
                    }
                    #[cfg(not(all(
                        feature = "experimental-neon",
                        target_arch = "aarch64",
                        target_os = "windows",
                        target_env = "msvc",
                        target_feature = "neon"
                    )))]
                    collect_into(
                        input.iter().map(|&value| finite(round_bf16(value))),
                        &mut self.activations,
                    )?;
                }
            }
        } else {
            self.q8k.clear();
            self.q8.clear();
            self.activations.clear();
        }
        #[cfg(test)]
        {
            self.preparations += 1;
        }
        Ok(contract)
    }

    #[cfg(test)]
    pub(crate) const fn preparation_count(&self) -> usize {
        self.preparations
    }

    /// Creates reusable storage with an explicit kernel request.
    ///
    /// Unsupported requests fall back to scalar at each matrix operation. The
    /// default constructor requests automatic selection. Disabling default
    /// features omits NEON unless `experimental-neon` is explicitly enabled.
    #[must_use]
    pub fn with_backend(backend: MatvecBackend) -> Self {
        Self {
            diagnostics: MatvecDiagnostics::new(backend),
            ..Self::default()
        }
    }

    /// Selects the pinned Windows ARM64 binary's graph arithmetic contract.
    pub(crate) fn with_pinned_backend(backend: MatvecBackend) -> Self {
        Self {
            pinned_accumulation: true,
            ..Self::with_backend(backend)
        }
    }

    /// Configured dispatch policy, preserved across preparation and failures.
    ///
    /// Individual operations may select scalar fallback. Use
    /// [`Self::selected_backend`] for the last operation's actual selection.
    #[must_use]
    pub const fn requested_backend(&self) -> MatvecBackend {
        self.diagnostics.requested_backend
    }

    /// Returns the backend selected for the most recent matrix operation.
    ///
    /// Initially scalar. Selection resets for every preparation and matrix
    /// attempt, including failures. See [`Self::diagnostics`] to distinguish a
    /// dispatched operation from failure before dispatch or successful completion.
    #[must_use]
    pub const fn selected_backend(&self) -> MatvecBackend {
        self.diagnostics.selected_backend
    }

    /// Returns selection, fallback, build eligibility and completion information.
    ///
    /// This describes only the latest preparation or matrix attempt. A failed
    /// attempt replaces earlier success; it is not a whole-model backend report.
    #[must_use]
    pub const fn diagnostics(&self) -> MatvecDiagnostics {
        self.diagnostics
    }

    /// Aggregate preparation, dispatch and failure counts for this scratch owner.
    ///
    /// Prepared siblings each count as a matrix attempt while sharing one
    /// preparation. Preparation failures are counted separately. Later failures
    /// never erase earlier dispatches; all counters include provisional work.
    #[must_use]
    pub const fn statistics(&self) -> MatvecStatistics {
        self.statistics
    }

    const fn reset_diagnostics(&mut self) {
        self.diagnostics = MatvecDiagnostics::new(self.requested_backend());
    }

    pub(super) const fn record_selected_dispatch(&mut self) -> MatvecBackend {
        self.diagnostics = self.diagnostics.select(true);
        self.selected_backend()
    }

    #[cfg(test)]
    fn dot_pq2_selected(&mut self, bytes: &[u8], input: &[Q8KBlock]) -> Result<f32> {
        let backend = self.record_selected_dispatch();
        #[cfg(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc",
            target_feature = "neon"
        ))]
        if matches!(backend, MatvecBackend::ExperimentalNeon) {
            return if self.pinned_accumulation {
                dot_pq2_neon::<true>(bytes, input)
            } else {
                dot_pq2_neon::<false>(bytes, input)
            };
        }
        let _ = backend;
        if self.pinned_accumulation {
            dot_pq2::<true>(bytes, input)
        } else {
            dot_pq2::<false>(bytes, input)
        }
    }

    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    fn fill_pq2_consumption<const PINNED: bool>(
        &mut self,
        data: &[u8],
        row_bytes: usize,
        output: &mut Vec<f32>,
    ) -> Result<()> {
        // Share one byte-per-column consumption layout across all rows and
        // compatible sibling projections in this scope. Original Q8_K blocks
        // stay untouched for other consumers.
        if self.pq2_consumption.is_empty() {
            self.prepare_pq2_consumption()?;
        }
        let activations = packed_pq2::Consumer::new(&self.pq2_consumption)?;
        self.row_parallelism.fill_sixteen_rows(
            data,
            row_bytes,
            output,
            &mut self.row_errors,
            |rows| activations.dot_sixteen_rows::<PINNED>(rows),
            |rows| activations.dot_eight_rows::<PINNED>(rows),
            |rows| activations.dot_four_rows::<PINNED>(rows),
            |bytes| activations.dot_row::<PINNED>(bytes),
        )
    }

    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    pub(super) fn prepare_pq2_only_input(
        &mut self,
        tensor: &Tensor,
        input: &[f32],
    ) -> Result<(usize, usize, usize)> {
        self.pq2_consumption.clear();
        self.ptq1_consumption.clear();
        self.ptq1_compact_consumption.clear();
        self.q8k.clear();
        self.q8.clear();
        self.activations.clear();
        let (columns, rows, row_bytes) = dimensions(tensor)?;
        if tensor.kind != PQ2 || !columns.is_multiple_of(256) || input.len() != columns {
            return Err(invalid(
                "matvec requires a matching finite activation vector",
            ));
        }
        self.prepare_pq2_from_f32(input)?;
        #[cfg(test)]
        {
            self.preparations += 1;
        }
        Ok((columns, rows, row_bytes))
    }

    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    fn matvec_pq2_only_into(
        &mut self,
        tensor: &Tensor,
        input: &[f32],
        output: &mut Vec<f32>,
    ) -> Result<()> {
        self.reset_diagnostics();
        self.statistics.preparations = self.statistics.preparations.saturating_add(1);
        let (_, rows, row_bytes) = match self.prepare_pq2_only_input(tensor, input) {
            Ok(dims) => dims,
            Err(error) => {
                self.statistics.preparation_failures =
                    self.statistics.preparation_failures.saturating_add(1);
                output.clear();
                return Err(error);
            }
        };
        self.reset_diagnostics();
        let backend = self.record_selected_dispatch();
        debug_assert!(matches!(backend, MatvecBackend::ExperimentalNeon));
        let _ = backend;
        if self.row_parallelism.uses_pool(rows) {
            self.statistics.parallel_row_operations =
                self.statistics.parallel_row_operations.saturating_add(1);
        }
        let result = if self.pinned_accumulation {
            self.fill_pq2_consumption::<true>(&tensor.data, row_bytes, output)
        } else {
            self.fill_pq2_consumption::<false>(&tensor.data, row_bytes, output)
        };
        if result.is_err() {
            output.clear();
        }
        self.diagnostics.succeeded = result.is_ok();
        self.statistics.record(self.diagnostics);
        result
    }

    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    fn quantize_ptq1_group<const PINNED: bool, const NATIVE_SCALE: bool>(
        chunk: &[f32; 32],
    ) -> Result<(f32, [i8; 32])> {
        let Some(maximum) = bonsai_neon_dot::q8_max_abs(chunk) else {
            return Err(invalid("nonfinite tensor or activation value"));
        };
        let d = if NATIVE_SCALE {
            maximum * f32::from_bits(0x3c01_0204)
        } else {
            maximum / 127.0
        };
        let inverse_scale = if d == 0.0 {
            0.0
        } else if NATIVE_SCALE {
            127.0 / maximum
        } else {
            1.0 / d
        };
        let scale = round_f16(d);
        if !scale.is_finite() {
            return Err(invalid("nonfinite tensor or activation value"));
        }
        if inverse_scale == 0.0 {
            return Ok((scale, [0; 32]));
        }
        if let Some((values, _)) =
            bonsai_neon_dot::quantize_q8_codes::<PINNED>(chunk, inverse_scale)
        {
            return Ok((scale, values));
        }
        let mut values = [0_i8; 32];
        for (target, &value) in values.iter_mut().zip(chunk) {
            let product = value * inverse_scale;
            *target = quantized(if PINNED {
                product.round_ties_even()
            } else {
                product.round()
            })?;
        }
        Ok((scale, values))
    }

    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    fn fill_ptq1_compact_from_f32<const PINNED: bool, const NATIVE_SCALE: bool>(
        &mut self,
        input: &[f32],
        block_count: usize,
    ) -> Result<()> {
        self.ptq1_compact_consumption.clear();
        self.ptq1_compact_consumption
            .try_reserve_exact(block_count)?;
        for block in input.as_chunks::<128>().0 {
            let groups = block.as_chunks::<32>().0;
            let (s0, g0) = Self::quantize_ptq1_group::<PINNED, NATIVE_SCALE>(&groups[0])?;
            let (s1, g1) = Self::quantize_ptq1_group::<PINNED, NATIVE_SCALE>(&groups[1])?;
            let (s2, g2) = Self::quantize_ptq1_group::<PINNED, NATIVE_SCALE>(&groups[2])?;
            let (s3, g3) = Self::quantize_ptq1_group::<PINNED, NATIVE_SCALE>(&groups[3])?;
            self.ptq1_compact_consumption.push(
                bonsai_neon_dot::Ptq1CompactActivation::from_groups(
                    [s0, s1, s2, s3],
                    [&g0, &g1, &g2, &g3],
                ),
            );
        }
        Ok(())
    }

    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    fn fill_ptq1_sve_from_f32<const PINNED: bool, const NATIVE_SCALE: bool>(
        &mut self,
        input: &[f32],
        block_count: usize,
    ) -> Result<()> {
        self.ptq1_consumption.clear();
        self.ptq1_consumption.try_reserve_exact(block_count)?;
        for block in input.as_chunks::<128>().0 {
            let groups = block.as_chunks::<32>().0;
            let (s0, g0) = Self::quantize_ptq1_group::<PINNED, NATIVE_SCALE>(&groups[0])?;
            let (s1, g1) = Self::quantize_ptq1_group::<PINNED, NATIVE_SCALE>(&groups[1])?;
            let (s2, g2) = Self::quantize_ptq1_group::<PINNED, NATIVE_SCALE>(&groups[2])?;
            let (s3, g3) = Self::quantize_ptq1_group::<PINNED, NATIVE_SCALE>(&groups[3])?;
            self.ptq1_consumption
                .push(bonsai_neon_dot::Ptq1Activation::from_groups(
                    [s0, s1, s2, s3],
                    [&g0, &g1, &g2, &g3],
                ));
        }
        Ok(())
    }

    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    pub(super) fn prepare_ptq1_from_f32(&mut self, input: &[f32]) -> Result<()> {
        if !input.len().is_multiple_of(128) {
            return Err(invalid(
                "PTQ1 activations require a multiple of 128 columns",
            ));
        }
        let block_count = input.len() / 128;
        let use_sve = bonsai_neon_dot::Ptq1Dotprod::detect()
            .is_some_and(bonsai_neon_dot::Ptq1Dotprod::has_sve);
        let result = if self.pinned_accumulation {
            if use_sve {
                self.fill_ptq1_sve_from_f32::<true, true>(input, block_count)
            } else {
                self.fill_ptq1_compact_from_f32::<true, true>(input, block_count)
            }
        } else if use_sve {
            self.fill_ptq1_sve_from_f32::<false, false>(input, block_count)
        } else {
            self.fill_ptq1_compact_from_f32::<false, false>(input, block_count)
        };
        if result.is_err() {
            self.ptq1_consumption.clear();
            self.ptq1_compact_consumption.clear();
        }
        result
    }

    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    fn prepare_ptq1_only_input(
        &mut self,
        tensor: &Tensor,
        input: &[f32],
    ) -> Result<(usize, usize, usize)> {
        self.pq2_consumption.clear();
        self.ptq1_consumption.clear();
        self.ptq1_compact_consumption.clear();
        self.q8k.clear();
        self.q8.clear();
        self.activations.clear();
        let (columns, rows, row_bytes) = dimensions(tensor)?;
        if tensor.kind != PTQ1 || !columns.is_multiple_of(128) || input.len() != columns {
            return Err(invalid(
                "matvec requires a matching finite activation vector",
            ));
        }
        let _ = FiniteActivations::new(input)?;
        self.prepare_ptq1_from_f32(input)?;
        #[cfg(test)]
        {
            self.preparations += 1;
        }
        Ok((columns, rows, row_bytes))
    }

    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    fn matvec_ptq1_only_into(
        &mut self,
        tensor: &Tensor,
        input: &[f32],
        output: &mut Vec<f32>,
    ) -> Result<()> {
        self.reset_diagnostics();
        self.statistics.preparations = self.statistics.preparations.saturating_add(1);
        let (_, rows, row_bytes) = match self.prepare_ptq1_only_input(tensor, input) {
            Ok(dims) => dims,
            Err(error) => {
                self.statistics.preparation_failures =
                    self.statistics.preparation_failures.saturating_add(1);
                output.clear();
                return Err(error);
            }
        };
        self.reset_diagnostics();
        let backend = self.record_selected_dispatch();
        debug_assert!(matches!(backend, MatvecBackend::ExperimentalNeon));
        let _ = backend;
        if self.row_parallelism.uses_pool(rows) {
            self.statistics.parallel_row_operations =
                self.statistics.parallel_row_operations.saturating_add(1);
        }
        let result = if self.pinned_accumulation {
            self.fill_ptq1_experimental_neon::<true>(&tensor.data, row_bytes, output)
        } else {
            self.fill_ptq1_experimental_neon::<false>(&tensor.data, row_bytes, output)
        };
        if result.is_err() {
            output.clear();
        }
        self.diagnostics.succeeded = result.is_ok();
        self.statistics.record(self.diagnostics);
        result
    }

    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    pub(super) fn prepare_ptq1_consumption(&mut self) -> Result<()> {
        if !self.ptq1_consumption.is_empty()
            || !self.ptq1_compact_consumption.is_empty()
            || self.q8.is_empty()
            || !self.q8.len().is_multiple_of(4)
        {
            return Ok(());
        }
        let block_count = self.q8.len() / 4;
        let use_sve = bonsai_neon_dot::Ptq1Dotprod::detect()
            .is_some_and(bonsai_neon_dot::Ptq1Dotprod::has_sve);
        if use_sve {
            self.ptq1_consumption.try_reserve_exact(block_count)?;
            for group4 in self.q8.as_chunks::<4>().0 {
                let scales = [
                    group4[0].scale,
                    group4[1].scale,
                    group4[2].scale,
                    group4[3].scale,
                ];
                let groups = [
                    &group4[0].values,
                    &group4[1].values,
                    &group4[2].values,
                    &group4[3].values,
                ];
                self.ptq1_consumption
                    .push(bonsai_neon_dot::Ptq1Activation::from_groups(scales, groups));
            }
        } else {
            self.ptq1_compact_consumption
                .try_reserve_exact(block_count)?;
            for group4 in self.q8.as_chunks::<4>().0 {
                let scales = [
                    group4[0].scale,
                    group4[1].scale,
                    group4[2].scale,
                    group4[3].scale,
                ];
                let groups = [
                    &group4[0].values,
                    &group4[1].values,
                    &group4[2].values,
                    &group4[3].values,
                ];
                self.ptq1_compact_consumption.push(
                    bonsai_neon_dot::Ptq1CompactActivation::from_groups(scales, groups),
                );
            }
        }
        Ok(())
    }

    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    pub(super) fn ptq1_compact_prepared(
        compact: &[bonsai_neon_dot::Ptq1CompactActivation],
        row_bytes: usize,
    ) -> Option<bonsai_neon_dot::Ptq1CompactPrepared<'_>> {
        let block_count = row_bytes / 28;
        (block_count != 0 && row_bytes.is_multiple_of(28) && compact.len() >= block_count)
            .then(|| {
                bonsai_neon_dot::Ptq1Dotprod::detect()
                    .and_then(|d| d.prepare_compact(&compact[..block_count]))
            })
            .flatten()
    }

    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    fn fill_ptq1_experimental_neon<const PINNED: bool>(
        &mut self,
        data: &[u8],
        row_bytes: usize,
        output: &mut Vec<f32>,
    ) -> Result<()> {
        self.prepare_ptq1_consumption()?;
        if let Some(prepared) =
            Self::ptq1_compact_prepared(&self.ptq1_compact_consumption, row_bytes)
        {
            return self.row_parallelism.fill_sixteen_rows(
                data,
                row_bytes,
                output,
                &mut self.row_errors,
                |rows| {
                    prepared
                        .dot_scaled_rows::<16, PINNED>(rows)
                        .ok_or_else(|| invalid("nonfinite tensor or activation value"))
                },
                |rows| {
                    prepared
                        .dot_scaled_rows::<8, PINNED>(rows)
                        .ok_or_else(|| invalid("nonfinite tensor or activation value"))
                },
                |rows| {
                    prepared
                        .dot_scaled_rows::<4, PINNED>(rows)
                        .ok_or_else(|| invalid("nonfinite tensor or activation value"))
                },
                |bytes| {
                    prepared
                        .dot_scaled_rows::<1, PINNED>([bytes])
                        .map(|[v]| v)
                        .ok_or_else(|| invalid("nonfinite tensor or activation value"))
                },
            );
        }
        let consumer =
            neon::Ptq1Consumer::<PINNED>::new(&self.q8, &self.ptq1_consumption, row_bytes);
        self.row_parallelism.fill_sixteen_rows(
            data,
            row_bytes,
            output,
            &mut self.row_errors,
            |rows| consumer.dot_sixteen_rows(rows),
            |rows| consumer.dot_eight_rows(rows),
            |rows| consumer.dot_four_rows(rows),
            |bytes| consumer.dot_row(bytes),
        )
    }

    #[cfg(test)]
    fn dot_q8_groups_selected(
        &mut self,
        kind: u32,
        bytes: &[u8],
        input: &[Q8Block],
    ) -> Result<f32> {
        let backend = self.record_selected_dispatch();
        #[cfg(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc",
            target_feature = "neon"
        ))]
        if matches!(backend, MatvecBackend::ExperimentalNeon) {
            return if self.pinned_accumulation {
                dot_q8_groups_pinned::<true>(kind, bytes, input)
            } else {
                dot_q8_groups_neon(kind, bytes, input)
            };
        }
        let _ = backend;
        if self.pinned_accumulation {
            dot_q8_groups_pinned::<false>(kind, bytes, input)
        } else {
            dot_q8_groups(kind, bytes, input)
        }
    }

    fn fill_q8_groups_rows(
        &mut self,
        kind: u32,
        data: &[u8],
        row_bytes: usize,
        output: &mut Vec<f32>,
    ) -> Result<()> {
        #[cfg(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc",
            target_feature = "neon"
        ))]
        if matches!(self.selected_backend(), MatvecBackend::ExperimentalNeon) {
            return if self.pinned_accumulation {
                fill_q8_groups_with(
                    self,
                    kind,
                    data,
                    row_bytes,
                    output,
                    dot_q8_groups_pinned::<true>,
                )
            } else {
                fill_q8_groups_with(self, kind, data, row_bytes, output, dot_q8_groups_neon)
            };
        }
        if self.pinned_accumulation {
            fill_q8_groups_with(
                self,
                kind,
                data,
                row_bytes,
                output,
                dot_q8_groups_pinned::<false>,
            )
        } else {
            fill_q8_groups_with(self, kind, data, row_bytes, output, dot_q8_groups)
        }
    }
}

fn fill_q8_groups_with(
    scratch: &mut MatvecScratch,
    kind: u32,
    data: &[u8],
    row_bytes: usize,
    output: &mut Vec<f32>,
    dot: impl Fn(u32, &[u8], &[Q8Block]) -> Result<f32> + Sync,
) -> Result<()> {
    let q8 = &scratch.q8;
    scratch
        .row_parallelism
        .fill(data, row_bytes, output, &mut scratch.row_errors, |bytes| {
            dot(kind, bytes, q8)
        })
}

/// Multiplies packed rows by one activation vector in the stored tensor basis.
///
/// Floating tensors use their native activation precision. PQ2 uses `Q8_K`
/// for rows divisible by 256, otherwise the pinned `Q8_0` fallback. PTQ1 and
/// the supported legacy Q kinds use `Q8_0`. Activations are quantized once per
/// call and reused for every row. No matrix-sized decoded copy exists.
///
/// # Errors
/// Rejects malformed tensors, unsupported kinds, nonfinite values, invalid PTQ1
/// encodings, input dimension mismatches, and incomplete activation groups.
pub fn matvec(tensor: &Tensor, input: &[f32]) -> Result<Vec<f32>> {
    let mut output = Vec::new();
    matvec_into(tensor, input, &mut output, &mut MatvecScratch::default())?;
    Ok(output)
}

/// Multiplies packed rows into reusable output and activation storage.
///
/// Numerical operations follow [`matvec`]. Existing output elements are
/// discarded, and the output is empty on error. Output and scratch capacities
/// are retained for subsequent calls; any required growth is fallible.
///
/// # Errors
/// Rejects the same invalid tensors and activations as [`matvec`], and returns
/// an error if output or scratch storage cannot be allocated.
pub fn matvec_into(
    tensor: &Tensor,
    input: &[f32],
    output: &mut Vec<f32>,
    scratch: &mut MatvecScratch,
) -> Result<()> {
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if !matches!(scratch.requested_backend(), MatvecBackend::Scalar) {
        if tensor.kind == PQ2
            && tensor
                .dimensions
                .first()
                .is_some_and(|&c| c.is_multiple_of(256))
        {
            return scratch.matvec_pq2_only_into(tensor, input, output);
        }
        if tensor.kind == PTQ1
            && tensor
                .dimensions
                .first()
                .is_some_and(|&c| c.is_multiple_of(128))
            && bonsai_neon_dot::Ptq1Dotprod::detect().is_some()
        {
            return scratch.matvec_ptq1_only_into(tensor, input, output);
        }
    }
    let result = scratch
        .prepare_borrowed(tensor, input)
        .and_then(|mut prepared| prepared.matvec_into(tensor, output));
    if result.is_err() {
        output.clear();
    }
    result
}

impl PreparedMatvec<'_> {
    /// Checks whether a tensor uses this preparation's width and activation contract.
    ///
    /// This cannot establish the caller's transform basis, signs or permutation.
    ///
    /// # Errors
    /// Rejects unsupported tensor kinds and malformed dimensions or byte extents.
    pub fn is_compatible(&self, tensor: &Tensor) -> Result<bool> {
        let (columns, _, _) = dimensions(tensor)?;
        Ok(columns == self.input.len()
            && ActivationContract::for_tensor(tensor, columns, self.scratch.pinned_accumulation)
                == self.contract)
    }

    /// Multiplies compatible packed rows using the already prepared activation.
    ///
    /// Arithmetic and backend dispatch match [`matvec_into`]. Existing output
    /// elements are discarded and output is empty on error. All growth is
    /// fallible; this operation does not transform or quantize activations again.
    ///
    /// # Errors
    /// Rejects incompatible activation contracts, malformed tensors, nonfinite
    /// results, invalid PTQ1 encodings and failed output or row allocation.
    pub fn matvec_into(&mut self, tensor: &Tensor, output: &mut Vec<f32>) -> Result<()> {
        self.scratch.reset_diagnostics();
        let result = self.multiply(tensor, output);
        if result.is_err() {
            output.clear();
        }
        self.scratch.diagnostics.succeeded = result.is_ok();
        self.scratch.statistics.record(self.scratch.diagnostics);
        result
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Keep checked format dispatch and its ordered arithmetic branches together."
    )]
    fn multiply(&mut self, tensor: &Tensor, output: &mut Vec<f32>) -> Result<()> {
        let (columns, rows, row_bytes) = dimensions(tensor)?;
        if !self.quantized
            || columns != self.input.len()
            || ActivationContract::for_tensor(tensor, columns, self.scratch.pinned_accumulation)
                != self.contract
        {
            return Err(invalid("incompatible prepared matvec activation contract"));
        }
        let scratch = &mut *self.scratch;
        match tensor.kind {
            F32 if columns == 1 => {
                scratch.diagnostics = scratch.diagnostics.select(false);
                output.clear();
                output.try_reserve_exact(rows)?;
                // Rank-one adapter B factors have one scalar per output row.
                // Geometry is already checked above: stream those scalars
                // instead of validating and preparing a row Vec for each one.
                // Keep the exact generic dot, including its binary64 reduction
                // and signed-zero behavior. The pinned FMA path requires 16
                // columns, so it never applies to these one-column matrices.
                for bytes in tensor.data.as_chunks::<4>().0 {
                    let weight = finite(f32::from_le_bytes(*bytes))?;
                    output.push(finite(float_dot(&[weight], self.input))?);
                }
            }
            F32 => {
                return self.multiply_f32(tensor, output);
            }
            F16 => {
                scratch.diagnostics = scratch.diagnostics.select(false);
                let activations = &scratch.activations;
                let pinned = scratch.pinned_accumulation && columns.is_multiple_of(16);
                #[cfg(all(
                    feature = "experimental-neon",
                    target_arch = "aarch64",
                    target_os = "windows",
                    target_env = "msvc",
                    target_feature = "neon"
                ))]
                if !matches!(scratch.requested_backend(), MatvecBackend::Scalar) {
                    return scratch.row_parallelism.fill_four_rows(
                        &tensor.data,
                        row_bytes,
                        output,
                        &mut scratch.row_errors,
                        |rows| {
                            if pinned {
                                bonsai_neon_dot::dot_f16_rows_pinned::<8>(rows, activations)
                            } else {
                                bonsai_neon_dot::dot_f16_rows::<8>(rows, activations)
                            }
                            .ok_or_else(|| invalid("nonfinite tensor or activation value"))
                        },
                        |rows| {
                            if pinned {
                                bonsai_neon_dot::dot_f16_rows_pinned::<4>(rows, activations)
                            } else {
                                bonsai_neon_dot::dot_f16_rows::<4>(rows, activations)
                            }
                            .ok_or_else(|| invalid("nonfinite tensor or activation value"))
                        },
                        |bytes| {
                            if pinned {
                                bonsai_neon_dot::dot_f16_row_pinned(bytes, activations)
                            } else {
                                bonsai_neon_dot::dot_f16_row(bytes, activations)
                            }
                            .ok_or_else(|| invalid("nonfinite tensor or activation value"))
                        },
                    );
                }
                scratch.row_parallelism.fill(
                    &tensor.data,
                    row_bytes,
                    output,
                    &mut scratch.row_errors,
                    |bytes| {
                        if pinned {
                            f16_pinned_dot_scalar(bytes, activations)
                        } else {
                            f16_f64_dot_scalar(bytes, activations)
                        }
                    },
                )?;
            }
            BF16 => {
                scratch.diagnostics = scratch.diagnostics.select(false);
                // Swift's recurrent alpha/beta projections retain their
                // binary64 scalar contract even for pinned accumulation.
                #[cfg(all(
                    feature = "experimental-neon",
                    target_arch = "aarch64",
                    target_os = "windows",
                    target_env = "msvc",
                    target_feature = "neon"
                ))]
                {
                    let activations = &scratch.activations;
                    return scratch.row_parallelism.fill_four_rows(
                        &tensor.data,
                        row_bytes,
                        output,
                        &mut scratch.row_errors,
                        |rows| {
                            neon::bf16_dot_eight_rows(rows, activations)
                                .ok_or_else(|| invalid("missing NEON BF16 kernel"))?
                        },
                        |rows| {
                            neon::bf16_dot_four_rows(rows, activations)
                                .ok_or_else(|| invalid("missing NEON BF16 kernel"))?
                        },
                        |bytes| bf16_dot(bytes, activations),
                    );
                }
                #[cfg(not(all(
                    feature = "experimental-neon",
                    target_arch = "aarch64",
                    target_os = "windows",
                    target_env = "msvc",
                    target_feature = "neon"
                )))]
                {
                    let activations = &scratch.activations;
                    scratch.row_parallelism.fill(
                        &tensor.data,
                        row_bytes,
                        output,
                        &mut scratch.row_errors,
                        |bytes| bf16_dot(bytes, activations),
                    )?;
                }
            }
            16..=23 | 29 | 34 | 35 | 39..=42 => {
                #[cfg(all(
                    feature = "experimental-neon",
                    target_arch = "aarch64",
                    target_os = "windows",
                    target_env = "msvc",
                    target_feature = "neon"
                ))]
                if !matches!(scratch.requested_backend(), MatvecBackend::Scalar)
                    && let Some(sign_kind) =
                        neon::SignQuantDispatchKind::from_tensor_kind(tensor.kind, columns)
                    && let Some(result) = neon::fill_sign_quant_rows_prepared(
                        &scratch.row_parallelism,
                        sign_kind,
                        &tensor.data,
                        row_bytes,
                        output,
                        &mut scratch.row_errors,
                        &scratch.q8,
                    )
                {
                    scratch.diagnostics = scratch.diagnostics.select(false);
                    return result;
                }
                scratch.diagnostics = scratch.diagnostics.select(false);
                let q8 = &scratch.q8;
                let q8k = &scratch.q8k;
                scratch.row_parallelism.fill(
                    &tensor.data,
                    row_bytes,
                    output,
                    &mut scratch.row_errors,
                    |bytes| dot_additional(tensor.kind, bytes, q8, q8k),
                )?;
            }
            10..=14 => {
                scratch.diagnostics = scratch.diagnostics.select(false);
                let q8k = &scratch.q8k;
                scratch.row_parallelism.fill(
                    &tensor.data,
                    row_bytes,
                    output,
                    &mut scratch.row_errors,
                    |bytes| kquants::dot(tensor.kind, bytes, q8k),
                )?;
            }
            PQ2 if columns.is_multiple_of(256) => {
                let backend = scratch.record_selected_dispatch();
                if scratch.row_parallelism.uses_pool(rows) {
                    scratch.statistics.parallel_row_operations =
                        scratch.statistics.parallel_row_operations.saturating_add(1);
                }
                #[cfg(all(
                    feature = "experimental-neon",
                    target_arch = "aarch64",
                    target_os = "windows",
                    target_env = "msvc",
                    target_feature = "neon"
                ))]
                if matches!(backend, MatvecBackend::ExperimentalNeon) {
                    return if scratch.pinned_accumulation {
                        scratch.fill_pq2_consumption::<true>(&tensor.data, row_bytes, output)
                    } else {
                        scratch.fill_pq2_consumption::<false>(&tensor.data, row_bytes, output)
                    };
                }
                let _ = backend;
                let q8k = &scratch.q8k;
                if scratch.pinned_accumulation {
                    scratch.row_parallelism.fill(
                        &tensor.data,
                        row_bytes,
                        output,
                        &mut scratch.row_errors,
                        |bytes| dot_pq2::<true>(bytes, q8k),
                    )?;
                } else {
                    scratch.row_parallelism.fill(
                        &tensor.data,
                        row_bytes,
                        output,
                        &mut scratch.row_errors,
                        |bytes| dot_pq2::<false>(bytes, q8k),
                    )?;
                }
            }
            PQ2 | PTQ1 => {
                let backend = scratch.record_selected_dispatch();
                if scratch.row_parallelism.uses_pool(rows) {
                    scratch.statistics.parallel_row_operations =
                        scratch.statistics.parallel_row_operations.saturating_add(1);
                }
                #[cfg(all(
                    feature = "experimental-neon",
                    target_arch = "aarch64",
                    target_os = "windows",
                    target_env = "msvc",
                    target_feature = "neon"
                ))]
                if tensor.kind == PTQ1 && matches!(backend, MatvecBackend::ExperimentalNeon) {
                    return if scratch.pinned_accumulation {
                        scratch.fill_ptq1_experimental_neon::<true>(&tensor.data, row_bytes, output)
                    } else {
                        scratch.fill_ptq1_experimental_neon::<false>(
                            &tensor.data,
                            row_bytes,
                            output,
                        )
                    };
                }
                let _ = backend;
                #[cfg(all(
                    feature = "experimental-neon",
                    target_arch = "aarch64",
                    target_os = "windows",
                    target_env = "msvc",
                    target_feature = "neon"
                ))]
                if tensor.kind == PQ2
                    && !matches!(scratch.requested_backend(), MatvecBackend::Scalar)
                    && let Some(sign_kind) =
                        neon::SignQuantDispatchKind::from_tensor_kind(tensor.kind, columns)
                    && let Some(result) = neon::fill_sign_quant_rows_prepared(
                        &scratch.row_parallelism,
                        sign_kind,
                        &tensor.data,
                        row_bytes,
                        output,
                        &mut scratch.row_errors,
                        &scratch.q8,
                    )
                {
                    return result;
                }
                scratch.fill_q8_groups_rows(tensor.kind, &tensor.data, row_bytes, output)?;
            }
            Q4_0 | Q4_1 | Q5_0 | Q5_1 | Q8_0 => {
                scratch.diagnostics = scratch.diagnostics.select(false);
                let q8 = &scratch.q8;
                #[cfg(all(
                    feature = "experimental-neon",
                    target_arch = "aarch64",
                    target_os = "windows",
                    target_env = "msvc",
                    target_feature = "neon"
                ))]
                if !matches!(scratch.requested_backend(), MatvecBackend::Scalar) {
                    if tensor.kind == Q8_0 {
                        return neon::fill_q8_0_rows_prepared(
                            &scratch.row_parallelism,
                            &tensor.data,
                            row_bytes,
                            output,
                            &mut scratch.row_errors,
                            q8,
                        );
                    }
                    if tensor.kind == Q4_0 {
                        return scratch.row_parallelism.fill_four_rows(
                            &tensor.data,
                            row_bytes,
                            output,
                            &mut scratch.row_errors,
                            |rows| neon::dot_q4_0_eight_rows(rows, q8),
                            |rows| neon::dot_q4_0_four_rows(rows, q8),
                            |bytes| dot_legacy(Q4_0, bytes, q8),
                        );
                    }
                }
                scratch.row_parallelism.fill(
                    &tensor.data,
                    row_bytes,
                    output,
                    &mut scratch.row_errors,
                    |bytes| dot_legacy(tensor.kind, bytes, q8),
                )?;
            }
            _ => {
                let activations = if self.contract == ActivationContract::F32 {
                    self.input
                } else {
                    &scratch.activations
                };
                scratch.diagnostics = scratch.diagnostics.select(false);
                output.clear();
                output.try_reserve_exact(rows)?;
                for (index, _) in tensor.data.chunks_exact(row_bytes).enumerate() {
                    row_into(tensor, index, &mut scratch.row)?;
                    // Native F32/F16 projections use four FMA registers on
                    // complete 16-element blocks. Restrict this qualified
                    // contract to aligned rows: compiled scalar tails have
                    // different rounding and retain their prior behavior.
                    // BF16's pinned ARM64 dot still uses the binary64 sum.
                    output.push(
                        if scratch.pinned_accumulation
                            && matches!(tensor.kind, F32 | F16)
                            && columns.is_multiple_of(16)
                        {
                            pinned_gdn::dot(&scratch.row, activations)?
                        } else {
                            finite(float_dot(&scratch.row, activations))?
                        },
                    );
                }
            }
        }
        Ok(())
    }

    fn run_siblings_group(
        &mut self,
        tensors: &[&Tensor],
        outputs: &mut [&mut Vec<f32>],
        run: impl FnOnce(&mut Self, &[&Tensor], &mut [&mut Vec<f32>]) -> Result<()>,
    ) -> Result<()> {
        self.scratch.reset_diagnostics();
        let result = run(self, tensors, outputs);
        if result.is_err() {
            for output in outputs {
                output.clear();
            }
        }
        self.scratch.diagnostics.succeeded = result.is_ok();
        for _ in tensors {
            self.scratch.statistics.record(self.scratch.diagnostics);
        }
        result
    }

    fn prepare_sibling_outputs<'a>(
        &mut self,
        tensors: &[&'a Tensor],
        outputs: &mut [&mut Vec<f32>],
        expected_contract: ActivationContract,
        allow_kind: impl Fn(u32) -> bool,
    ) -> Result<(u32, usize, [&'a [u8]; 4])> {
        if !(2..=4).contains(&tensors.len())
            || outputs.len() != tensors.len()
            || !self.quantized
            || self.contract != expected_contract
        {
            return Err(invalid("incompatible prepared sibling group"));
        }
        let kind = tensors[0].kind;
        if !allow_kind(kind) {
            return Err(invalid("incompatible prepared sibling tensor kind"));
        }
        let mut row_bytes = 0_usize;
        for (tensor, output) in tensors.iter().zip(outputs.iter_mut()) {
            let (columns, rows, bytes) = dimensions(tensor)?;
            if tensor.kind != kind || columns != self.input.len() {
                return Err(invalid("incompatible prepared sibling tensor"));
            }
            row_bytes = bytes;
            if output.len() != rows {
                output.clear();
                output.try_reserve_exact(rows)?;
                output.resize(rows, 0.0);
            }
        }
        self.scratch.diagnostics = self.scratch.diagnostics.select(false);
        if self.scratch.row_parallelism.workers() > 1 {
            self.scratch.statistics.grouped_row_dispatches = self
                .scratch
                .statistics
                .grouped_row_dispatches
                .saturating_add(1);
            for _ in tensors {
                self.scratch.statistics.parallel_row_operations = self
                    .scratch
                    .statistics
                    .parallel_row_operations
                    .saturating_add(1);
            }
        }
        let mut data = [&[][..]; 4];
        for (slot, tensor) in data.iter_mut().zip(tensors) {
            *slot = &tensor.data;
        }
        Ok((kind, row_bytes, data))
    }

    /// Executes 2..=4 compatible `F16` siblings sharing one activation buffer and pool join.
    pub(crate) fn matvec_f16_siblings_into(
        &mut self,
        tensors: &[&Tensor],
        outputs: &mut [&mut Vec<f32>],
    ) -> Result<()> {
        self.run_siblings_group(tensors, outputs, |prepared, tensors, outputs| {
            let (_, row_bytes, data) = prepared.prepare_sibling_outputs(
                tensors,
                outputs,
                ActivationContract::F16,
                |kind| kind == F16,
            )?;
            let columns = prepared.input.len();
            let scratch = &*prepared.scratch;
            let activations = &scratch.activations;
            let pinned = scratch.pinned_accumulation && columns.is_multiple_of(16);
            #[cfg(all(
                feature = "experimental-neon",
                target_arch = "aarch64",
                target_os = "windows",
                target_env = "msvc",
                target_feature = "neon"
            ))]
            if !matches!(scratch.requested_backend(), MatvecBackend::Scalar) {
                return scratch.row_parallelism.fill_siblings(
                    &data[..tensors.len()],
                    row_bytes,
                    outputs,
                    |bytes, output| {
                        parallel_rows::fill_batched_chunk(
                            bytes,
                            row_bytes,
                            output,
                            &|rows| {
                                if pinned {
                                    bonsai_neon_dot::dot_f16_rows_pinned::<8>(rows, activations)
                                } else {
                                    bonsai_neon_dot::dot_f16_rows::<8>(rows, activations)
                                }
                                .ok_or_else(|| invalid("nonfinite tensor or activation value"))
                            },
                            &|rows| {
                                if pinned {
                                    bonsai_neon_dot::dot_f16_rows_pinned::<4>(rows, activations)
                                } else {
                                    bonsai_neon_dot::dot_f16_rows::<4>(rows, activations)
                                }
                                .ok_or_else(|| invalid("nonfinite tensor or activation value"))
                            },
                            &|bytes| {
                                if pinned {
                                    bonsai_neon_dot::dot_f16_row_pinned(bytes, activations)
                                } else {
                                    bonsai_neon_dot::dot_f16_row(bytes, activations)
                                }
                                .ok_or_else(|| invalid("nonfinite tensor or activation value"))
                            },
                        )
                    },
                );
            }
            scratch.row_parallelism.fill_siblings(
                &data[..tensors.len()],
                row_bytes,
                outputs,
                |bytes, output| {
                    for (row, value) in bytes.chunks_exact(row_bytes).zip(output) {
                        *value = if pinned {
                            f16_pinned_dot_scalar(row, activations)?
                        } else {
                            f16_f64_dot_scalar(row, activations)?
                        };
                    }
                    Ok(())
                },
            )
        })
    }

    /// Executes 2..=4 compatible `Q4_0` siblings sharing one `Q8_0` preparation and pool join.
    pub(crate) fn matvec_q4_0_siblings_into(
        &mut self,
        tensors: &[&Tensor],
        outputs: &mut [&mut Vec<f32>],
    ) -> Result<()> {
        self.run_siblings_group(tensors, outputs, |prepared, tensors, outputs| {
            let (_, row_bytes, data) = prepared.prepare_sibling_outputs(
                tensors,
                outputs,
                ActivationContract::Q8,
                |kind| kind == Q4_0,
            )?;
            let scratch = &*prepared.scratch;
            let q8 = &scratch.q8;
            #[cfg(all(
                feature = "experimental-neon",
                target_arch = "aarch64",
                target_os = "windows",
                target_env = "msvc",
                target_feature = "neon"
            ))]
            if !matches!(scratch.requested_backend(), MatvecBackend::Scalar) {
                return scratch.row_parallelism.fill_siblings(
                    &data[..tensors.len()],
                    row_bytes,
                    outputs,
                    |bytes, output| {
                        parallel_rows::fill_batched_chunk(
                            bytes,
                            row_bytes,
                            output,
                            &|rows| neon::dot_q4_0_eight_rows(rows, q8),
                            &|rows| neon::dot_q4_0_four_rows(rows, q8),
                            &|bytes| dot_legacy(Q4_0, bytes, q8),
                        )
                    },
                );
            }
            scratch.row_parallelism.fill_siblings(
                &data[..tensors.len()],
                row_bytes,
                outputs,
                |bytes, output| {
                    for (row, value) in bytes.chunks_exact(row_bytes).zip(output) {
                        *value = dot_legacy(Q4_0, row, q8)?;
                    }
                    Ok(())
                },
            )
        })
    }

    /// Executes 2..=4 compatible `Q8_0` siblings sharing one `Q8_0` preparation and pool join.
    pub(crate) fn matvec_q8_0_siblings_into(
        &mut self,
        tensors: &[&Tensor],
        outputs: &mut [&mut Vec<f32>],
    ) -> Result<()> {
        self.run_siblings_group(tensors, outputs, |prepared, tensors, outputs| {
            let (_, row_bytes, data) = prepared.prepare_sibling_outputs(
                tensors,
                outputs,
                ActivationContract::Q8,
                |kind| kind == Q8_0,
            )?;
            let scratch = &*prepared.scratch;
            let q8 = &scratch.q8;
            #[cfg(all(
                feature = "experimental-neon",
                target_arch = "aarch64",
                target_os = "windows",
                target_env = "msvc",
                target_feature = "neon"
            ))]
            if !matches!(scratch.requested_backend(), MatvecBackend::Scalar) {
                let block_count = row_bytes / 34;
                if block_count == 0 || !row_bytes.is_multiple_of(34) || q8.len() != block_count {
                    return Err(invalid("mismatched q8_0 row byte length"));
                }
                let q8_prepared = bonsai_neon_dot::Q8Dotprod::detect()
                    .map(|detected| {
                        detected
                            .prepare_scaled_view(q8)
                            .ok_or_else(|| invalid("nonfinite tensor or activation value"))
                    })
                    .transpose()?;
                return scratch.row_parallelism.fill_siblings(
                    &data[..tensors.len()],
                    row_bytes,
                    outputs,
                    |bytes, output| {
                        parallel_rows::fill_sixteen_batched_chunk(
                            output,
                            bytes,
                            row_bytes,
                            &|rows| {
                                q8_prepared.map_or_else(
                                    || neon::dot_q8_0_sixteen_rows(rows, q8),
                                    |q8_prepared| {
                                        q8_prepared.dot_scaled_rows::<16>(rows).ok_or_else(|| {
                                            invalid("nonfinite tensor or activation value")
                                        })
                                    },
                                )
                            },
                            &|rows| {
                                q8_prepared.map_or_else(
                                    || neon::dot_q8_0_eight_rows(rows, q8),
                                    |q8_prepared| {
                                        q8_prepared.dot_scaled_rows::<8>(rows).ok_or_else(|| {
                                            invalid("nonfinite tensor or activation value")
                                        })
                                    },
                                )
                            },
                            &|rows| {
                                q8_prepared.map_or_else(
                                    || neon::dot_q8_0_four_rows(rows, q8),
                                    |q8_prepared| {
                                        q8_prepared.dot_scaled_rows::<4>(rows).ok_or_else(|| {
                                            invalid("nonfinite tensor or activation value")
                                        })
                                    },
                                )
                            },
                            &|bytes| {
                                q8_prepared.map_or_else(
                                    || neon::dot_q8_0_row(bytes, q8),
                                    |q8_prepared| {
                                        q8_prepared
                                            .dot_scaled_rows::<1>([bytes])
                                            .map(|[v]| v)
                                            .ok_or_else(|| {
                                                invalid("nonfinite tensor or activation value")
                                            })
                                    },
                                )
                            },
                        )
                    },
                );
            }
            scratch.row_parallelism.fill_siblings(
                &data[..tensors.len()],
                row_bytes,
                outputs,
                |bytes, output| {
                    for (row, value) in bytes.chunks_exact(row_bytes).zip(output) {
                        *value = dot_legacy(Q8_0, row, q8)?;
                    }
                    Ok(())
                },
            )
        })
    }

    /// Executes 2..=4 compatible K-quant (`10..=14`) siblings sharing one `Q8_K` preparation and pool join.
    pub(crate) fn matvec_kquant_siblings_into(
        &mut self,
        tensors: &[&Tensor],
        outputs: &mut [&mut Vec<f32>],
    ) -> Result<()> {
        self.run_siblings_group(tensors, outputs, |prepared, tensors, outputs| {
            let (kind, row_bytes, data) = prepared.prepare_sibling_outputs(
                tensors,
                outputs,
                ActivationContract::Q8K,
                |kind| matches!(kind, 10..=14),
            )?;
            let scratch = &*prepared.scratch;
            let q8k = &scratch.q8k;
            scratch.row_parallelism.fill_siblings(
                &data[..tensors.len()],
                row_bytes,
                outputs,
                |bytes, output| {
                    for (row, value) in bytes.chunks_exact(row_bytes).zip(output) {
                        *value = kquants::dot(kind, row, q8k)?;
                    }
                    Ok(())
                },
            )
        })
    }
}

#[inline]
pub(crate) fn half_bits(value: f32) -> u16 {
    bonsai_ternary::float_to_half(value)
}

/// Rounds to IEEE binary16, returning its exactly expanded binary32 value.
/// Signed zero, infinities, subnormals, and ties-to-even are preserved.
#[must_use]
pub fn round_f16(value: f32) -> f32 {
    half_to_float(half_bits(value))
}

pub(crate) fn round_f16_slice(values: &mut [f32]) -> bool {
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if let Some(all_finite) = neon::round_f16_slice(values) {
        return all_finite;
    }
    let mut all_finite = true;
    for value in values {
        let rounded = round_f16(*value);
        all_finite &= rounded.is_finite();
        *value = rounded;
    }
    all_finite
}

pub(crate) fn append_half_bits(values: &[f32], output: &mut Vec<u16>) {
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if neon::append_half_bits(values, output) {
        return;
    }
    output.extend(values.iter().copied().map(half_bits));
}

/// Returns `true` when every binary32 element in `values` is finite.
#[must_use]
pub fn is_finite_slice(values: &[f32]) -> bool {
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if let Some(finite) = neon::is_finite_slice(values) {
        return finite;
    }
    values.iter().all(|value| value.is_finite())
}

pub(crate) fn add_slice_in_place(target: &mut [f32], other: &[f32]) {
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if neon::add_slice_in_place(target, other) {
        return;
    }
    for (target, &other) in target.iter_mut().zip(other) {
        *target += other;
    }
}

pub(crate) fn add_slice_in_place_all_finite(target: &mut [f32], other: &[f32]) -> bool {
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if let Some(all_finite) = neon::add_slice_in_place_all_finite(target, other) {
        return all_finite;
    }
    let mut all_finite = true;
    for (target, &other) in target.iter_mut().zip(other) {
        let sum = *target + other;
        *target = sum;
        all_finite &= sum.is_finite();
    }
    if target.len() > other.len() {
        for &target in &target[other.len()..] {
            all_finite &= target.is_finite();
        }
    }
    all_finite
}

pub(crate) fn mul_slice_in_place(target: &mut [f32], other: &[f32]) {
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if neon::mul_slice_in_place(target, other) {
        return;
    }
    for (target, &other) in target.iter_mut().zip(other) {
        *target *= other;
    }
}

pub(crate) fn mul_sigmoid_in_place(values: &mut [f32], gate: &[f32]) {
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if neon::mul_sigmoid_in_place(values, gate) {
        return;
    }
    for (v, &g) in values.iter_mut().zip(gate) {
        *v *= 1.0 / (1.0 + (-g).exp());
    }
}

// Scalar attention accumulates f32 products in f64 and rounds only the final sum.
// Keep this conversion shared by the single-head and batched fallback paths.
#[cfg(not(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
)))]
#[expect(
    clippy::cast_possible_truncation,
    clippy::as_conversions,
    reason = "Match the source attention contract's final binary64-to-binary32 rounding."
)]
const fn source_value_float(value: f64) -> f32 {
    value as f32
}

pub(crate) fn source_value_tile<'a>(
    past: impl Iterator<Item = &'a [u16]>,
    current: &[f32],
    offset: usize,
    probabilities: &[f32],
    output: &mut [f32],
) {
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    {
        let _ = neon::source_value_tile(past, current, offset, probabilities, output);
    }
    #[cfg(not(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    )))]
    {
        let last = probabilities.len().saturating_sub(1);
        let zero = std::iter::empty::<f64>().sum::<f64>();
        let mut sums = [zero; pinned_attention::VALUE_TILE];
        for (past_row, &probability) in past.zip(&probabilities[..last]) {
            for (sum, &value) in sums
                .iter_mut()
                .zip(&past_row[offset..offset + output.len()])
            {
                *sum += f64::from(probability * half_to_float(value));
            }
        }
        let probability = probabilities[last];
        for ((out, sum), &value) in output.iter_mut().zip(sums).zip(current) {
            *out = source_value_float(sum + f64::from(probability * value));
        }
    }
}

pub(crate) fn source_value_tile_four<'a>(
    past: impl Iterator<Item = &'a [u16]>,
    current: &[f32],
    offset: usize,
    probabilities: [&[f32]; 4],
    outputs: [&mut [f32]; 4],
) {
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    {
        let _ = neon::source_value_tile_four(past, current, offset, probabilities, outputs);
    }
    #[cfg(not(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    )))]
    {
        let last = probabilities[0].len().saturating_sub(1);
        let zero = std::iter::empty::<f64>().sum::<f64>();
        let out_len = outputs[0].len();
        let mut sums = [[zero; pinned_attention::VALUE_TILE_FOUR]; 4];
        for (pos, past_row) in past.enumerate() {
            let row = &past_row[offset..offset + out_len];
            for (channel, &value) in row.iter().enumerate() {
                let decoded = half_to_float(value);
                for h in 0..4 {
                    sums[h][channel] += f64::from(probabilities[h][pos] * decoded);
                }
            }
        }
        for (output, (prob_row, sum_row)) in outputs
            .into_iter()
            .zip(probabilities.into_iter().zip(&sums))
        {
            let probability = prob_row[last];
            for ((out, &sum), &value) in output.iter_mut().zip(&sum_row[..out_len]).zip(current) {
                *out = source_value_float(sum + f64::from(probability * value));
            }
        }
    }
}

pub(crate) fn source_value_tile_four_two_tokens<'a>(
    past: impl Iterator<Item = &'a [u16]>,
    currents: [&[f32]; 2],
    offset: usize,
    probabilities0: [&[f32]; 4],
    probabilities1: [&[f32]; 4],
    outputs0: [&mut [f32]; 4],
    outputs1: [&mut [f32]; 4],
) {
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    {
        let _ = neon::source_value_tile_four_two_tokens(
            past,
            currents,
            offset,
            probabilities0,
            probabilities1,
            outputs0,
            outputs1,
        );
    }
    #[cfg(not(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    )))]
    {
        let last0 = probabilities0[0].len().saturating_sub(1);
        let last1 = probabilities1[0].len().saturating_sub(1);
        let zero = std::iter::empty::<f64>().sum::<f64>();
        let out_len = outputs0[0].len();
        let mut sums0 = [[zero; pinned_attention::VALUE_TILE_FOUR_TWO_TOKENS]; 4];
        let mut sums1 = [[zero; pinned_attention::VALUE_TILE_FOUR_TWO_TOKENS]; 4];
        for (pos, past_row) in past.enumerate() {
            let row = &past_row[offset..offset + out_len];
            if pos < last0 {
                for (channel, &value) in row.iter().enumerate() {
                    let decoded = half_to_float(value);
                    for h in 0..4 {
                        sums0[h][channel] += f64::from(probabilities0[h][pos] * decoded);
                        sums1[h][channel] += f64::from(probabilities1[h][pos] * decoded);
                    }
                }
            } else {
                for (channel, &value) in row.iter().enumerate() {
                    let decoded = half_to_float(value);
                    for h in 0..4 {
                        sums1[h][channel] += f64::from(probabilities1[h][pos] * decoded);
                    }
                }
            }
        }
        for (output, (prob_row, sum_row)) in outputs0
            .into_iter()
            .zip(probabilities0.into_iter().zip(&sums0))
        {
            let probability = prob_row[last0];
            for ((out, &sum), &value) in output.iter_mut().zip(&sum_row[..out_len]).zip(currents[0])
            {
                *out = source_value_float(sum + f64::from(probability * value));
            }
        }
        for (output, (prob_row, sum_row)) in outputs1
            .into_iter()
            .zip(probabilities1.into_iter().zip(&sums1))
        {
            let probability = prob_row[last1];
            for ((out, &sum), &value) in output.iter_mut().zip(&sum_row[..out_len]).zip(currents[1])
            {
                *out = source_value_float(sum + f64::from(probability * value));
            }
        }
    }
}

pub(crate) fn mul_slice_into(input: &[f32], signs: &[f32], output: &mut [f32]) {
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if neon::mul_slice_into(input, signs, output) {
        return;
    }
    for ((out, &value), &sign) in output.iter_mut().zip(input).zip(signs) {
        *out = value * sign;
    }
}

pub(crate) fn scale_slice_into(input: &[f32], scale: f32, output: &mut [f32]) {
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if neon::scale_slice_into(input, scale, output) {
        return;
    }
    for (out, &value) in output.iter_mut().zip(input) {
        *out = scale * value;
    }
}

#[expect(
    clippy::suboptimal_flops,
    reason = "Preserve separate binary32 multiply and add roundings."
)]
pub(crate) fn add_scaled_slice_in_place(target: &mut [f32], input: &[f32], scale: f32) {
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if neon::add_scaled_slice_in_place(target, input, scale) {
        return;
    }
    for (target, &value) in target.iter_mut().zip(input) {
        *target += scale * value;
    }
}

pub(crate) fn gdn_wy_update_four_rows(
    states: [&[f32]; 4],
    last_cumulative: f32,
    inputs: &[pinned_gdn::ChunkTokenInput<'_>],
    scaled_deltas: &[[f32; 32]; 4],
    matrix_rows: [&mut [f32]; 4],
) {
    let [m0, m1, m2, m3] = matrix_rows;
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if neon::gdn_wy_update_four_rows(
        states,
        last_cumulative,
        inputs,
        scaled_deltas,
        [m0, m1, m2, m3],
    ) {
        return;
    }
    let rows = [m0, m1, m2, m3];
    for (r, matrix_row) in rows.into_iter().enumerate() {
        scale_slice_into(states[r], last_cumulative, matrix_row);
        for (prior, input) in inputs.iter().enumerate() {
            add_scaled_slice_in_place(matrix_row, input.key, scaled_deltas[r][prior]);
        }
    }
}

pub(crate) fn gdn_wy_update_eight_rows(
    states: [&[f32]; 8],
    last_cumulative: f32,
    inputs: &[pinned_gdn::ChunkTokenInput<'_>],
    scaled_deltas: &[[f32; 32]; 8],
    matrix_rows: [&mut [f32]; 8],
) {
    let [m0, m1, m2, m3, m4, m5, m6, m7] = matrix_rows;
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if neon::gdn_wy_update_eight_rows(
        states,
        last_cumulative,
        inputs,
        scaled_deltas,
        [m0, m1, m2, m3, m4, m5, m6, m7],
    ) {
        return;
    }
    let rows = [m0, m1, m2, m3, m4, m5, m6, m7];
    for (r, matrix_row) in rows.into_iter().enumerate() {
        scale_slice_into(states[r], last_cumulative, matrix_row);
        for (prior, input) in inputs.iter().enumerate() {
            add_scaled_slice_in_place(matrix_row, input.key, scaled_deltas[r][prior]);
        }
    }
}

/// Normalization mode for GDN query/key `L2` normalization.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum GdnQkNormMode {
    /// Clamped inverse norm `x / max(sqrt(sum(x^2)), eps)` matching pinned Swift/Prism.
    #[default]
    ClampedL2,
    /// Inverse square root with additive epsilon `x / sqrt(sum(x^2) + eps)`.
    AdditiveRsqrt,
}

/// Normalizes a nonempty slice in place under an explicit GDN `L2` mode.
///
/// # Errors
/// Rejects empty slices, negative or nonfinite `epsilon`, nonfinite inputs, and
/// nonfinite or nonpositive scales before mutating `values`.
#[expect(
    clippy::cast_possible_truncation,
    clippy::as_conversions,
    reason = "The pinned scalar L2 normalization contract rounds sum of squares to binary32."
)]
pub fn l2_normalize_in_place_mode(
    values: &mut [f32],
    epsilon: f32,
    mode: GdnQkNormMode,
) -> Result<()> {
    if values.is_empty() || !epsilon.is_finite() || epsilon < 0.0 {
        return Err(invalid(
            "L2 normalization requires nonempty vector and nonnegative finite epsilon",
        ));
    }
    let mut squares = 0.0_f64;
    for &value in &*values {
        finite(value)?;
        squares += f64::from(value * value);
    }
    let sum_f32 = squares as f32;
    let scale = match mode {
        GdnQkNormMode::ClampedL2 => 1.0 / sum_f32.sqrt().max(epsilon),
        GdnQkNormMode::AdditiveRsqrt => 1.0 / (sum_f32 + epsilon).sqrt(),
    };
    if !scale.is_finite() || scale <= 0.0 {
        return Err(invalid("L2 normalization produced an invalid scale"));
    }
    match mode {
        GdnQkNormMode::ClampedL2 => l2_norm_in_place(values, epsilon),
        GdnQkNormMode::AdditiveRsqrt => {
            for value in values {
                *value *= scale;
            }
        }
    }
    Ok(())
}

/// Normalizes a nonempty slice in place using [`GdnQkNormMode::ClampedL2`].
///
/// # Errors
/// Rejects empty slices, negative or nonfinite `epsilon`, nonfinite inputs, and
/// nonfinite or nonpositive scales before mutating `values`.
pub fn l2_normalize_in_place(values: &mut [f32], epsilon: f32) -> Result<()> {
    l2_normalize_in_place_mode(values, epsilon, GdnQkNormMode::ClampedL2)
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::as_conversions,
    reason = "The pinned scalar numerical contract explicitly rounds this value to binary32."
)]
pub(crate) fn l2_norm_in_place(input: &mut [f32], epsilon: f32) {
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if neon::l2_norm_in_place(input, epsilon) {
        return;
    }
    let squares = input
        .iter()
        .map(|&value| f64::from(value * value))
        .sum::<f64>();
    let scale = 1.0 / (squares as f32).sqrt().max(epsilon);
    for value in input {
        *value *= scale;
    }
}

const fn round_bf16(value: f32) -> f32 {
    let bits = value.to_bits();
    if value.is_nan() {
        f32::from_bits((bits & 0xffff_0000) | 0x0040_0000)
    } else {
        f32::from_bits(bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) & 0xffff_0000)
    }
}

/// Applies the `SiLU` activation to one value.
#[must_use]
pub fn silu(value: f32) -> f32 {
    value / (1.0 + (-value).exp())
}

/// Normalizes a nonempty vector using the ggml scalar RMS accumulation order.
///
/// # Errors
/// Rejects unequal or empty vectors, nonfinite inputs, negative epsilon, and
/// a normalization whose scale is not finite and positive.
pub fn rms_norm(input: &[f32], weight: &[f32], epsilon: f32) -> Result<Vec<f32>> {
    let mut output = Vec::new();
    rms_norm_into(input, weight, epsilon, &mut output)?;
    Ok(output)
}

/// Normalizes a vector into reusable caller-owned storage.
///
/// Numerical operations follow [`rms_norm`]. Existing elements are discarded,
/// capacity is retained, and the output is empty on every error.
///
/// # Errors
/// Rejects the same invalid vectors and epsilon as [`rms_norm`], and returns
/// an error if the output cannot be allocated.
pub fn rms_norm_into(
    input: &[f32],
    weight: &[f32],
    epsilon: f32,
    output: &mut Vec<f32>,
) -> Result<()> {
    let result = (|| {
        let scale = rms_norm_scale(input, weight, epsilon)?;
        #[cfg(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc",
            target_feature = "neon"
        ))]
        if let Some(result) = neon::rms_norm_scale_into::<false>(input, weight, scale, output) {
            return result;
        }
        collect_into(
            input
                .iter()
                .zip(weight)
                .map(|(&value, &w)| finite(value * scale * w)),
            output,
        )
    })();
    if result.is_err() {
        output.clear();
    }
    result
}

/// Applies the weighted RMS contract of the pinned Windows ARM64 Prism binary.
///
/// The compiled fused RMS/MUL loop rounds `input * weight` before multiplying
/// by the scale, although the upstream scalar source spells the other order.
/// Keep this separate from the public source-order scalar reference.
pub(crate) fn rms_norm_pinned_into(
    input: &[f32],
    weight: &[f32],
    epsilon: f32,
    output: &mut Vec<f32>,
) -> Result<()> {
    let result = (|| {
        let scale = rms_norm_scale(input, weight, epsilon)?;
        #[cfg(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc",
            target_feature = "neon"
        ))]
        if let Some(result) = neon::rms_norm_scale_into::<true>(input, weight, scale, output) {
            return result;
        }
        collect_into(
            input
                .iter()
                .zip(weight)
                .map(|(&value, &w)| finite((value * w) * scale)),
            output,
        )
    })();
    if result.is_err() {
        output.clear();
    }
    result
}

pub(crate) fn add_rms_norm_into(
    values: &mut [f32],
    delta: &[f32],
    weight: &[f32],
    epsilon: f32,
    output: &mut Vec<f32>,
) -> Result<()> {
    let result = (|| {
        let scale = add_rms_norm_scale(values, delta, weight, epsilon)?;
        #[cfg(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc",
            target_feature = "neon"
        ))]
        if let Some(result) = neon::rms_norm_scale_into::<false>(values, weight, scale, output) {
            return result;
        }
        collect_into(
            values
                .iter()
                .zip(weight)
                .map(|(&value, &w)| finite(value * scale * w)),
            output,
        )
    })();
    if result.is_err() {
        output.clear();
    }
    result
}

pub(crate) fn add_rms_norm_pinned_into(
    values: &mut [f32],
    delta: &[f32],
    weight: &[f32],
    epsilon: f32,
    output: &mut Vec<f32>,
) -> Result<()> {
    let result = (|| {
        let scale = add_rms_norm_scale(values, delta, weight, epsilon)?;
        #[cfg(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc",
            target_feature = "neon"
        ))]
        if let Some(result) = neon::rms_norm_scale_into::<true>(values, weight, scale, output) {
            return result;
        }
        collect_into(
            values
                .iter()
                .zip(weight)
                .map(|(&value, &w)| finite((value * w) * scale)),
            output,
        )
    })();
    if result.is_err() {
        output.clear();
    }
    result
}

#[cfg(all(
    test,
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
pub(crate) fn rms_norm_in_place(values: &mut [f32], weight: &[f32], epsilon: f32) -> Result<()> {
    let scale = rms_norm_scale(values, weight, epsilon)?;
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if let Some(result) = neon::rms_norm_scale_in_place::<false>(values, weight, scale) {
        return result;
    }
    for (value, &w) in values.iter_mut().zip(weight) {
        *value = finite(*value * scale * w)?;
    }
    Ok(())
}

#[cfg(all(
    test,
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
pub(crate) fn rms_norm_pinned_in_place(
    values: &mut [f32],
    weight: &[f32],
    epsilon: f32,
) -> Result<()> {
    let scale = rms_norm_scale(values, weight, epsilon)?;
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if let Some(result) = neon::rms_norm_scale_in_place::<true>(values, weight, scale) {
        return result;
    }
    for (value, &w) in values.iter_mut().zip(weight) {
        *value = finite((*value * w) * scale)?;
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn rms_norm_swiglu_in_place<const PINNED: bool>(
    values: &mut [f32],
    weight: &[f32],
    epsilon: f32,
    gate: &[f32],
) -> Result<()> {
    rms_norm_swiglu_in_place_inner::<PINNED, false>(values, weight, epsilon, gate)
}

fn rms_norm_swiglu_in_place_inner<const PINNED: bool, const WEIGHTS_VALIDATED: bool>(
    values: &mut [f32],
    weight: &[f32],
    epsilon: f32,
    gate: &[f32],
) -> Result<()> {
    let scale = rms_norm_scale_inner::<WEIGHTS_VALIDATED>(values, weight, epsilon)?;
    if gate.len() != values.len() {
        return Err(invalid("SwiGLU requires equal gate and up vector lengths"));
    }
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if let Some(result) =
        neon::rms_norm_scale_swiglu_in_place::<PINNED>(values, weight, scale, gate)
    {
        return result;
    }
    if PINNED {
        for (value, &w) in values.iter_mut().zip(weight) {
            *value = finite((*value * w) * scale)?;
        }
        pinned_activations::swiglu_in_place(gate, values)
    } else {
        for (value, &w) in values.iter_mut().zip(weight) {
            *value = finite(*value * scale * w)?;
        }
        for (value, &g) in values.iter_mut().zip(gate) {
            *value *= silu(g);
        }
        Ok(())
    }
}

#[cfg(test)]
pub(crate) fn rms_norm_swiglu_into<const PINNED: bool>(
    input: &[f32],
    weight: &[f32],
    epsilon: f32,
    gate: &[f32],
    output: &mut [f32],
) -> Result<()> {
    rms_norm_swiglu_into_inner::<PINNED, false>(input, weight, epsilon, gate, output)
}

fn rms_norm_swiglu_into_inner<const PINNED: bool, const WEIGHTS_VALIDATED: bool>(
    input: &[f32],
    weight: &[f32],
    epsilon: f32,
    gate: &[f32],
    output: &mut [f32],
) -> Result<()> {
    let scale = rms_norm_scale_inner::<WEIGHTS_VALIDATED>(input, weight, epsilon)?;
    if gate.len() != input.len() || output.len() != input.len() {
        return Err(invalid("SwiGLU requires equal gate and up vector lengths"));
    }
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if let Some(result) =
        neon::rms_norm_scale_swiglu_into::<PINNED>(input, weight, scale, gate, output)
    {
        return result;
    }
    if PINNED {
        for ((out, &val), &w) in output.iter_mut().zip(input).zip(weight) {
            *out = finite((val * w) * scale)?;
        }
        pinned_activations::swiglu_in_place(gate, output)
    } else {
        for (((out, &val), &w), &g) in output.iter_mut().zip(input).zip(weight).zip(gate) {
            let norm = finite(val * scale * w)?;
            *out = norm * silu(g);
        }
        Ok(())
    }
}

#[expect(
    clippy::suboptimal_flops,
    reason = "Keep explicit head/rotary geometry and separate multiply/add roundings for Source fallback."
)]
pub(crate) fn rms_norm_rope_round_f16_into<const PINNED: bool>(
    input: &[f32],
    weight: &[f32],
    epsilon: f32,
    head: usize,
    rotary: usize,
    frequencies: &[(f32, f32)],
    output: &mut [f32],
) -> Result<bool> {
    if output.len() != input.len() {
        return Err(invalid(
            "RMS normalization requires equal nonempty vectors and nonnegative epsilon",
        ));
    }
    let scale = rms_norm_scale(input, weight, epsilon)?;
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if head == 256
        && rotary == 64
        && let (Ok(in_arr), Ok(w_arr), Ok(freq_arr), Ok(out_arr)) = (
            <&[f32; 256]>::try_from(input),
            <&[f32; 256]>::try_from(weight),
            <&[(f32, f32); 32]>::try_from(frequencies),
            <&mut [f32; 256]>::try_from(&mut *output),
        )
    {
        if PINNED
            && freq_arr
                .iter()
                .any(|&(cosine, sine)| !cosine.is_finite() || !sine.is_finite())
        {
            return Err(invalid("invalid pinned Swift RoPE geometry or frequencies"));
        }
        if let Some(result) = neon::rms_norm_rope_round_f16_256_into::<PINNED>(
            in_arr, w_arr, scale, freq_arr, out_arr,
        ) {
            return result;
        }
    }
    for ((out, &val), &w) in output.iter_mut().zip(input).zip(weight) {
        *out = finite(if PINNED {
            (val * w) * scale
        } else {
            (val * scale) * w
        })?;
    }
    if PINNED {
        pinned_attention::rope_in_place(output, head, rotary, frequencies)?;
    } else {
        for head_slice in output.chunks_exact_mut(head) {
            for (index, &(cosine, sine)) in frequencies.iter().enumerate() {
                let first = head_slice[index];
                let second = head_slice[index + rotary / 2];
                head_slice[index] = first * cosine - second * sine;
                head_slice[index + rotary / 2] = first * sine + second * cosine;
            }
        }
        if !is_finite_slice(output) {
            return Err(invalid("nonfinite values in RoPE output"));
        }
    }
    Ok(round_f16_slice(output))
}

#[expect(
    clippy::suboptimal_flops,
    reason = "Keep separate multiply/add roundings for Source fallback."
)]
pub(crate) fn rms_norm_rope_round_f16_in_place<const PINNED: bool>(
    values: &mut [f32],
    weight: &[f32],
    epsilon: f32,
    head: usize,
    rotary: usize,
    frequencies: &[(f32, f32)],
) -> Result<bool> {
    let scale = rms_norm_scale(values, weight, epsilon)?;
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if head == 256
        && rotary == 64
        && let (Ok(val_arr), Ok(w_arr), Ok(freq_arr)) = (
            <&mut [f32; 256]>::try_from(&mut *values),
            <&[f32; 256]>::try_from(weight),
            <&[(f32, f32); 32]>::try_from(frequencies),
        )
    {
        if PINNED
            && freq_arr
                .iter()
                .any(|&(cosine, sine)| !cosine.is_finite() || !sine.is_finite())
        {
            return Err(invalid("invalid pinned Swift RoPE geometry or frequencies"));
        }
        if let Some(result) =
            neon::rms_norm_rope_round_f16_256_in_place::<PINNED>(val_arr, w_arr, scale, freq_arr)
        {
            return result;
        }
    }
    for (val, &w) in values.iter_mut().zip(weight) {
        *val = finite(if PINNED {
            (*val * w) * scale
        } else {
            (*val * scale) * w
        })?;
    }
    if PINNED {
        pinned_attention::rope_in_place(values, head, rotary, frequencies)?;
    } else {
        for head_slice in values.chunks_exact_mut(head) {
            for (index, &(cosine, sine)) in frequencies.iter().enumerate() {
                let first = head_slice[index];
                let second = head_slice[index + rotary / 2];
                head_slice[index] = first * cosine - second * sine;
                head_slice[index + rotary / 2] = first * sine + second * cosine;
            }
        }
        if !is_finite_slice(values) {
            return Err(invalid("nonfinite values in RoPE output"));
        }
    }
    Ok(round_f16_slice(values))
}

#[expect(
    clippy::too_many_arguments,
    reason = "Batch multi-head RMSNorm+RoPE+F16 rounding preserves per-head error/finite semantics."
)]
pub(crate) fn rms_norm_rope_round_f16_heads_into<const PINNED: bool>(
    inputs: &[f32],
    weight: &[f32],
    epsilon: f32,
    head: usize,
    in_stride: usize,
    rotary: usize,
    frequencies: &[(f32, f32)],
    outputs: &mut [f32],
) -> Result<bool> {
    if head == 0 || in_stride < head || !outputs.len().is_multiple_of(head) {
        return Err(invalid("invalid multi-head RoPE output geometry"));
    }
    let head_count = outputs.len() / head;
    if inputs.len() != head_count.saturating_mul(in_stride) {
        return Err(invalid("invalid multi-head RoPE input extent"));
    }
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if head == 256
        && rotary == 64
        && let (Ok(w_arr), Ok(freq_arr)) = (
            <&[f32; 256]>::try_from(weight),
            <&[(f32, f32); 32]>::try_from(frequencies),
        )
        && let Some(result) = neon::rms_norm_rope_round_f16_256_heads_into::<PINNED>(
            inputs, w_arr, epsilon, in_stride, freq_arr, outputs,
        )
    {
        return result;
    }
    let mut all_finite = true;
    for (in_slice, out_head) in inputs
        .chunks_exact(in_stride)
        .zip(outputs.chunks_exact_mut(head))
    {
        all_finite &= rms_norm_rope_round_f16_into::<PINNED>(
            &in_slice[..head],
            weight,
            epsilon,
            head,
            rotary,
            frequencies,
            out_head,
        )?;
    }
    Ok(all_finite)
}

pub(crate) fn rms_norm_rope_round_f16_heads_in_place<const PINNED: bool>(
    values: &mut [f32],
    weight: &[f32],
    epsilon: f32,
    head: usize,
    rotary: usize,
    frequencies: &[(f32, f32)],
) -> Result<bool> {
    if head == 0 || !values.len().is_multiple_of(head) {
        return Err(invalid("invalid multi-head in-place RoPE geometry"));
    }
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if head == 256
        && rotary == 64
        && let (Ok(w_arr), Ok(freq_arr)) = (
            <&[f32; 256]>::try_from(weight),
            <&[(f32, f32); 32]>::try_from(frequencies),
        )
        && let Some(result) = neon::rms_norm_rope_round_f16_256_heads_in_place::<PINNED>(
            values, w_arr, epsilon, freq_arr,
        )
    {
        return result;
    }
    let mut all_finite = true;
    for head_slice in values.chunks_exact_mut(head) {
        all_finite &= rms_norm_rope_round_f16_in_place::<PINNED>(
            head_slice,
            weight,
            epsilon,
            head,
            rotary,
            frequencies,
        )?;
    }
    Ok(all_finite)
}

fn rms_norm_scale(input: &[f32], weight: &[f32], epsilon: f32) -> Result<f32> {
    rms_norm_scale_inner::<false>(input, weight, epsilon)
}

#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "The scalar normalization contract rounds the binary64 mean to binary32."
)]
fn rms_norm_scale_inner<const WEIGHTS_VALIDATED: bool>(
    input: &[f32],
    weight: &[f32],
    epsilon: f32,
) -> Result<f32> {
    if input.is_empty() || input.len() != weight.len() || !epsilon.is_finite() || epsilon < 0.0 {
        return Err(invalid(
            "RMS normalization requires equal nonempty vectors and nonnegative epsilon",
        ));
    }
    let count = u32::try_from(input.len())?;
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    let sum = if let Some(sum) = neon::rms_norm_squares::<WEIGHTS_VALIDATED>(input, weight) {
        sum?
    } else {
        let mut sum = 0.0_f64;
        for (&value, &w) in input.iter().zip(weight) {
            finite(value)?;
            if !WEIGHTS_VALIDATED {
                finite(w)?;
            }
            sum += f64::from(value * value);
        }
        sum
    };
    #[cfg(not(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    )))]
    let sum = {
        let mut sum = 0.0_f64;
        for (&value, &w) in input.iter().zip(weight) {
            finite(value)?;
            if !WEIGHTS_VALIDATED {
                finite(w)?;
            }
            sum += f64::from(value * value);
        }
        sum
    };
    let mean = (sum / f64::from(count)) as f32;
    let scale = 1.0 / (mean + epsilon).sqrt();
    if !scale.is_finite() || scale <= 0.0 {
        return Err(invalid("RMS normalization produced an invalid scale"));
    }
    Ok(scale)
}

fn validate_add_rms_norm_inputs(
    values: &[f32],
    delta: &[f32],
    weight: &[f32],
    epsilon: f32,
) -> Result<u32> {
    if values.is_empty()
        || values.len() != delta.len()
        || values.len() != weight.len()
        || !epsilon.is_finite()
        || epsilon < 0.0
    {
        return Err(invalid(
            "RMS normalization requires equal nonempty vectors and nonnegative epsilon",
        ));
    }
    u32::try_from(values.len()).map_err(|_| invalid("RMS normalization vector length overflow"))
}

#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "The scalar normalization contract rounds the binary64 mean to binary32."
)]
fn add_rms_norm_scale(
    values: &mut [f32],
    delta: &[f32],
    weight: &[f32],
    epsilon: f32,
) -> Result<f32> {
    let count = validate_add_rms_norm_inputs(values, delta, weight, epsilon)?;
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if let Some(sum) = neon::add_rms_norm_squares(values, delta, weight) {
        let sum = sum?;
        let mean = (sum / f64::from(count)) as f32;
        let scale = 1.0 / (mean + epsilon).sqrt();
        if !scale.is_finite() || scale <= 0.0 {
            return Err(invalid("RMS normalization produced an invalid scale"));
        }
        return Ok(scale);
    }
    let mut sum = 0.0_f64;
    let mut all_finite = true;
    for ((&value, &d), &w) in values.iter().zip(delta).zip(weight) {
        let v = value + d;
        all_finite &= v.is_finite() && w.is_finite();
        sum += f64::from(v * v);
    }
    if !all_finite {
        return Err(invalid("nonfinite tensor or activation value"));
    }
    let mean = (sum / f64::from(count)) as f32;
    let scale = 1.0 / (mean + epsilon).sqrt();
    if !scale.is_finite() || scale <= 0.0 {
        return Err(invalid("RMS normalization produced an invalid scale"));
    }
    for (value, &d) in values.iter_mut().zip(delta) {
        *value += d;
    }
    Ok(scale)
}

/// Applies a normalized Sylvester Hadamard transform to one contiguous block.
///
/// # Errors
/// Rejects zero or non-power-of-two block lengths and nonfinite input/output.
pub fn hadamard(values: &mut [f32]) -> Result<()> {
    if !values.len().is_power_of_two() {
        return Err(invalid("Hadamard requires a finite power-of-two block"));
    }
    let count = u32::try_from(values.len())?;
    let normalization = 1.0 / integer_float(i32::try_from(count)?).sqrt();
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if let Some(result) = neon::hadamard(values, normalization) {
        return result;
    }
    if values.iter().any(|value| !value.is_finite()) {
        return Err(invalid("Hadamard requires a finite power-of-two block"));
    }
    let mut half = 1;
    while half < values.len() {
        for block in values.chunks_exact_mut(half * 2) {
            let (left_half, right_half) = block.split_at_mut(half);
            for (left, right) in left_half.iter_mut().zip(right_half) {
                let l = *left;
                let r = *right;
                *left = l + r;
                *right = l - r;
            }
        }
        half *= 2;
    }
    for value in values {
        *value = finite(*value * normalization)?;
    }
    Ok(())
}

pub(crate) fn hadamard_into(
    input: &[f32],
    signs: Option<&[f32]>,
    output: &mut [f32],
) -> Result<()> {
    if !output.len().is_power_of_two() || input.len() != output.len() {
        return Err(invalid("Hadamard requires a finite power-of-two block"));
    }
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    {
        let count = u32::try_from(output.len())?;
        let normalization = 1.0 / integer_float(i32::try_from(count)?).sqrt();
        if let Some(result) = neon::hadamard_into(input, signs, output, normalization) {
            return result;
        }
    }
    if let Some(signs) = signs {
        mul_slice_into(input, signs, output);
    } else {
        output.copy_from_slice(input);
    }
    hadamard(output)
}

#[expect(
    clippy::too_many_arguments,
    reason = "Grouped-value Hadamard block fuses head permutation, optional sign multiply, and stage-64 butterfly."
)]
pub(crate) fn hadamard_grouped_strided_block_into(
    input: &[f32],
    head_stride: usize,
    signs: Option<&[f32]>,
    block_idx: usize,
    heads_per_block: usize,
    repetitions: usize,
    ssm_keys: usize,
    ssm_head: usize,
    output: &mut [f32],
) -> Result<()> {
    if !output.len().is_power_of_two()
        || ssm_head == 0
        || head_stride < ssm_head
        || output.len() != heads_per_block.saturating_mul(ssm_head)
    {
        return Err(invalid("Hadamard requires a finite power-of-two block"));
    }
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    {
        let count = u32::try_from(output.len())?;
        let normalization = 1.0 / integer_float(i32::try_from(count)?).sqrt();
        if let Some(result) = neon::hadamard_grouped_strided_block_into(
            input,
            head_stride,
            signs,
            block_idx,
            heads_per_block,
            repetitions,
            ssm_keys,
            ssm_head,
            output,
            normalization,
        ) {
            return result;
        }
    }
    for (h, out_head) in output.chunks_exact_mut(ssm_head).enumerate() {
        let target_head = block_idx * heads_per_block + h;
        let key = target_head / repetitions;
        let repeat = target_head % repetitions;
        let source = (repeat * ssm_keys + key) * head_stride;
        let target = target_head * ssm_head;
        let in_head = &input[source..source + ssm_head];
        if let Some(signs) = signs {
            mul_slice_into(in_head, &signs[target..target + ssm_head], out_head);
        } else {
            out_head.copy_from_slice(in_head);
        }
    }
    hadamard(output)
}

/// Performs the same grouped first-stage fusion on completed GDN head borrows
/// directly rather than first gathering a duplicate 1024-float input block.
pub(crate) fn hadamard_borrowed_gdn_heads_into(
    heads: [&[f32]; 8],
    signs: Option<&[f32]>,
    output: &mut [f32],
) -> Result<()> {
    if output.len() != 1024
        || heads.iter().any(|head| head.len() != 128)
        || signs.is_some_and(|signs| signs.len() != output.len())
    {
        return Err(invalid("invalid borrowed GDN Hadamard block geometry"));
    }
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if let Some(result) = neon::hadamard_borrowed_gdn_heads_into(heads, signs, output) {
        return result;
    }
    for (index, (head, dest)) in heads
        .into_iter()
        .zip(output.as_chunks_mut::<128>().0)
        .enumerate()
    {
        if let Some(signs) = signs {
            mul_slice_into(head, &signs[index * 128..(index + 1) * 128], dest);
        } else {
            dest.copy_from_slice(head);
        }
    }
    hadamard(output)
}

#[cfg(all(
    test,
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
#[expect(
    clippy::too_many_arguments,
    reason = "Grouped-value Hadamard block fuses head permutation, optional sign multiply, and stage-64 butterfly."
)]
pub(crate) fn hadamard_grouped_block_into(
    input: &[f32],
    signs: Option<&[f32]>,
    block_idx: usize,
    heads_per_block: usize,
    repetitions: usize,
    ssm_keys: usize,
    ssm_head: usize,
    output: &mut [f32],
) -> Result<()> {
    hadamard_grouped_strided_block_into(
        input,
        ssm_head,
        signs,
        block_idx,
        heads_per_block,
        repetitions,
        ssm_keys,
        ssm_head,
        output,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "Block slice helper passes explicit RMSNorm scale, optional Hadamard signs and output slices."
)]
fn rms_norm_hadamard_blocks_into<const PINNED: bool>(
    base_block: usize,
    input: &[f32],
    weight: &[f32],
    scale: f32,
    signs: Option<&[f32]>,
    block: usize,
    norm_chunk: &mut [f32],
    rot_chunk: &mut [f32],
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    normalization: f32,
) -> Result<()> {
    for (local_idx, (norm_block, rot_block)) in norm_chunk
        .chunks_exact_mut(block)
        .zip(rot_chunk.chunks_exact_mut(block))
        .enumerate()
    {
        let offset = (base_block + local_idx) * block;
        let in_block = &input[offset..offset + block];
        let w_block = &weight[offset..offset + block];
        let sign_block = signs.map(|s| &s[offset..offset + block]);
        #[cfg(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc",
            target_feature = "neon"
        ))]
        if let Some(res) = neon::rms_norm_hadamard_block_into::<PINNED>(
            in_block,
            w_block,
            scale,
            sign_block,
            norm_block,
            rot_block,
            normalization,
        ) {
            res?;
            continue;
        }
        for ((n_dst, &val), &w) in norm_block.iter_mut().zip(in_block).zip(w_block) {
            *n_dst = finite(if PINNED {
                (val * w) * scale
            } else {
                (val * scale) * w
            })?;
        }
        hadamard_into(norm_block, sign_block, rot_block)?;
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "Fused RMSNorm and Hadamard rotation keeps explicit block geometry, parallelism and dual output buffers."
)]
fn rms_norm_scale_hadamard_into<const PINNED: bool>(
    input: &[f32],
    weight: &[f32],
    scale: f32,
    block: usize,
    signs: Option<&[f32]>,
    parallelism: &RowParallelism,
    norm_out: &mut Vec<f32>,
    rotated_out: &mut Vec<f32>,
) -> Result<()> {
    if norm_out.len() != input.len() {
        norm_out.clear();
        norm_out.try_reserve_exact(input.len())?;
        norm_out.resize(input.len(), 0.0);
    }
    if rotated_out.len() != input.len() {
        rotated_out.clear();
        rotated_out.try_reserve_exact(input.len())?;
        rotated_out.resize(input.len(), 0.0);
    }
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    let normalization = {
        let count = u32::try_from(block)?;
        1.0 / integer_float(i32::try_from(count)?).sqrt()
    };
    if parallelism.workers() > 1 && block >= 256 && input.len() >= block.saturating_mul(4) {
        return parallelism.update_paired_chunks(
            norm_out,
            block,
            rotated_out,
            block,
            |base_block, norm_chunk, rot_chunk| {
                rms_norm_hadamard_blocks_into::<PINNED>(
                    base_block,
                    input,
                    weight,
                    scale,
                    signs,
                    block,
                    norm_chunk,
                    rot_chunk,
                    #[cfg(all(
                        feature = "experimental-neon",
                        target_arch = "aarch64",
                        target_os = "windows",
                        target_env = "msvc",
                        target_feature = "neon"
                    ))]
                    normalization,
                )
            },
        );
    }
    rms_norm_hadamard_blocks_into::<PINNED>(
        0,
        input,
        weight,
        scale,
        signs,
        block,
        norm_out,
        rotated_out,
        #[cfg(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc",
            target_feature = "neon"
        ))]
        normalization,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "Fused RMSNorm and Hadamard rotation keeps explicit block geometry, parallelism and dual output buffers."
)]
pub(crate) fn rms_norm_hadamard_into<const PINNED: bool>(
    input: &[f32],
    weight: &[f32],
    epsilon: f32,
    block: usize,
    signs: Option<&[f32]>,
    parallelism: &RowParallelism,
    norm_out: &mut Vec<f32>,
    rotated_out: &mut Vec<f32>,
) -> Result<()> {
    let result = (|| {
        if !block.is_power_of_two()
            || !input.len().is_multiple_of(block)
            || signs.is_some_and(|s| s.len() < input.len())
        {
            return Err(invalid("Hadamard requires a finite power-of-two block"));
        }
        let scale = rms_norm_scale(input, weight, epsilon)?;
        rms_norm_scale_hadamard_into::<PINNED>(
            input,
            weight,
            scale,
            block,
            signs,
            parallelism,
            norm_out,
            rotated_out,
        )
    })();
    if result.is_err() {
        norm_out.clear();
        rotated_out.clear();
    }
    result
}

#[expect(
    clippy::too_many_arguments,
    reason = "Fused residual-add, RMSNorm and Hadamard rotation keeps explicit block geometry, parallelism and dual output buffers."
)]
pub(crate) fn add_rms_norm_hadamard_into<const PINNED: bool>(
    values: &mut [f32],
    delta: &[f32],
    weight: &[f32],
    epsilon: f32,
    block: usize,
    signs: Option<&[f32]>,
    parallelism: &RowParallelism,
    norm_out: &mut Vec<f32>,
    rotated_out: &mut Vec<f32>,
) -> Result<()> {
    let result = (|| {
        validate_add_rms_norm_inputs(values, delta, weight, epsilon)?;
        if !block.is_power_of_two()
            || !values.len().is_multiple_of(block)
            || signs.is_some_and(|s| s.len() < values.len())
        {
            add_slice_in_place(values, delta);
            return Err(invalid("Hadamard requires a finite power-of-two block"));
        }
        let scale = add_rms_norm_scale(values, delta, weight, epsilon)?;
        rms_norm_scale_hadamard_into::<PINNED>(
            values,
            weight,
            scale,
            block,
            signs,
            parallelism,
            norm_out,
            rotated_out,
        )
    })();
    if result.is_err() {
        norm_out.clear();
        rotated_out.clear();
    }
    result
}

pub(crate) fn swiglu_hadamard_block_read_into<const PINNED: bool>(
    gate: &[f32],
    up: &[f32],
    signs: Option<&[f32]>,
    output: &mut [f32],
) -> Result<()> {
    if !output.len().is_power_of_two()
        || gate.len() != output.len()
        || up.len() != output.len()
        || signs.is_some_and(|s| s.len() < output.len())
    {
        return Err(invalid("Hadamard requires a finite power-of-two block"));
    }
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if PINNED {
        let count = u32::try_from(output.len())?;
        let normalization = 1.0 / integer_float(i32::try_from(count)?).sqrt();
        if let Some(result) =
            neon::swiglu_hadamard_block_read_into(gate, up, signs, output, normalization)
        {
            return result;
        }
    }
    if PINNED {
        pinned_activations::swiglu_into(gate, up, output)?;
        if let Some(signs) = signs {
            mul_slice_in_place(output, &signs[..output.len()]);
        }
    } else if let Some(signs) = signs {
        for (((out, &u), &g), &sign) in output.iter_mut().zip(up).zip(gate).zip(signs) {
            *out = (u * silu(g)) * sign;
        }
    } else {
        for ((out, &u), &g) in output.iter_mut().zip(up).zip(gate) {
            *out = u * silu(g);
        }
    }
    hadamard(output)
}

/// Replaces finite logits by their normalized, stable exponential weights.
///
/// Negative infinity is accepted as an attention mask. All-masked rows fail.
///
/// # Errors
/// Rejects empty vectors, NaNs, positive infinity, and all-masked rows.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "The scalar softmax contract rounds the binary64 inverse sum to binary32."
)]
pub fn softmax(values: &mut [f32]) -> Result<()> {
    let maximum = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !maximum.is_finite()
        || values
            .iter()
            .any(|value| value.is_nan() || *value == f32::INFINITY)
    {
        return Err(invalid(
            "softmax requires at least one finite logit and no NaN or positive infinity",
        ));
    }
    let mut total = 0.0_f64;
    for value in &mut *values {
        *value = (*value - maximum).exp();
        total += f64::from(*value);
    }
    let inverse_sum = (1.0 / total) as f32;
    for value in values {
        *value *= inverse_sum;
    }
    Ok(())
}

#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "The scalar softmax contract rounds the binary64 inverse sum to binary32 before binary16 rounding."
)]
pub(crate) fn softmax_round_f16(values: &mut [f32]) -> Result<()> {
    let maximum = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !maximum.is_finite()
        || values
            .iter()
            .any(|value| value.is_nan() || *value == f32::INFINITY)
    {
        return Err(invalid(
            "softmax requires at least one finite logit and no NaN or positive infinity",
        ));
    }
    let mut total = 0.0_f64;
    for value in &mut *values {
        *value = (*value - maximum).exp();
        total += f64::from(*value);
    }
    let inverse_sum = (1.0 / total) as f32;
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if neon::softmax_scale_round_f16_in_place(values, inverse_sum) {
        return Ok(());
    }
    for value in values {
        *value = round_f16(*value * inverse_sum);
    }
    Ok(())
}

trait MultiLoraScalarWeight: Copy + Sync {
    fn widen_f32(self) -> f32;

    fn neon_multi_a(
        _a_weights: &[Self],
        _in_features: usize,
        _input: &[f32],
        _ranks: &mut [f32],
    ) -> Option<bool> {
        None
    }

    fn neon_multi_a_tokens(
        _a_weights: &[Self],
        _in_features: usize,
        _rank: usize,
        _inputs: &[&[f32]],
        _ranks_out: &mut [f32],
    ) -> Option<bool> {
        None
    }

    fn neon_multi_a_tokens_rank_major(
        _a_weights: &[Self],
        _in_features: usize,
        _rank: usize,
        _inputs: &[&[f32]],
        _ranks_out_rank_major: &mut [f32],
    ) -> Option<bool> {
        None
    }

    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    fn neon_multi_b(
        _b_weights: &[Self],
        _ranks: &[f32],
        _scale: f32,
        _base_output: &[f32],
        _correction: &mut [f32],
    ) -> Option<bool> {
        None
    }

    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    fn neon_multi_b_tokens(
        _b_weights: &[Self],
        _ranks: &[f32],
        _rank: usize,
        _scale: f32,
        _base_outputs: &[&[f32]],
        _start_row: usize,
        _correction: &mut [f32],
    ) -> Option<bool> {
        None
    }

    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    fn neon_multi_b_tokens_in_place(
        _b_weights: &[Self],
        _ranks: &[f32],
        _rank: usize,
        _scale: f32,
        _outputs: &mut [Vec<f32>],
    ) -> Option<bool> {
        None
    }
}

impl MultiLoraScalarWeight for u16 {
    #[inline]
    fn widen_f32(self) -> f32 {
        half_to_float(self)
    }

    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    fn neon_multi_a(
        a_weights: &[Self],
        in_features: usize,
        input: &[f32],
        ranks: &mut [f32],
    ) -> Option<bool> {
        neon::lora_multi_a_f16(a_weights, in_features, input, ranks)
    }

    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    fn neon_multi_a_tokens(
        a_weights: &[Self],
        in_features: usize,
        rank: usize,
        inputs: &[&[f32]],
        ranks_out: &mut [f32],
    ) -> Option<bool> {
        neon::lora_multi_a_tokens_f16(a_weights, in_features, rank, inputs, ranks_out)
    }

    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    fn neon_multi_a_tokens_rank_major(
        a_weights: &[Self],
        in_features: usize,
        rank: usize,
        inputs: &[&[f32]],
        ranks_out_rank_major: &mut [f32],
    ) -> Option<bool> {
        neon::lora_multi_a_tokens_rank_major_f16(
            a_weights,
            in_features,
            rank,
            inputs,
            ranks_out_rank_major,
        )
    }

    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    fn neon_multi_b(
        b_weights: &[Self],
        ranks: &[f32],
        scale: f32,
        base_output: &[f32],
        correction: &mut [f32],
    ) -> Option<bool> {
        if base_output.len() < 4 {
            return neon::lora_multi_b_scale_and_finish_f16(
                b_weights,
                ranks,
                scale,
                base_output,
                correction,
            );
        }
        lora_fast::lora_multi_b_f16(b_weights, ranks, scale, base_output, correction)
    }

    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    fn neon_multi_b_tokens(
        b_weights: &[Self],
        ranks: &[f32],
        rank: usize,
        scale: f32,
        base_outputs: &[&[f32]],
        start_row: usize,
        correction: &mut [f32],
    ) -> Option<bool> {
        neon::lora_multi_b_scale_and_finish_tokens_f16(
            b_weights,
            ranks,
            rank,
            scale,
            base_outputs,
            start_row,
            correction,
        )
    }

    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    fn neon_multi_b_tokens_in_place(
        b_weights: &[Self],
        ranks: &[f32],
        rank: usize,
        scale: f32,
        outputs: &mut [Vec<f32>],
    ) -> Option<bool> {
        lora_fast::lora_multi_b_tokens_in_place_f16(b_weights, ranks, rank, scale, outputs)
    }
}

impl MultiLoraScalarWeight for f32 {
    #[inline]
    fn widen_f32(self) -> f32 {
        self
    }

    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    fn neon_multi_a(
        a_weights: &[Self],
        in_features: usize,
        input: &[f32],
        ranks: &mut [f32],
    ) -> Option<bool> {
        neon::lora_multi_a_f32(a_weights, in_features, input, ranks)
    }

    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    fn neon_multi_a_tokens(
        a_weights: &[Self],
        in_features: usize,
        rank: usize,
        inputs: &[&[f32]],
        ranks_out: &mut [f32],
    ) -> Option<bool> {
        neon::lora_multi_a_tokens_f32(a_weights, in_features, rank, inputs, ranks_out)
    }

    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    fn neon_multi_a_tokens_rank_major(
        a_weights: &[Self],
        in_features: usize,
        rank: usize,
        inputs: &[&[f32]],
        ranks_out_rank_major: &mut [f32],
    ) -> Option<bool> {
        neon::lora_multi_a_tokens_rank_major_f32(
            a_weights,
            in_features,
            rank,
            inputs,
            ranks_out_rank_major,
        )
    }

    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    fn neon_multi_b(
        b_weights: &[Self],
        ranks: &[f32],
        scale: f32,
        base_output: &[f32],
        correction: &mut [f32],
    ) -> Option<bool> {
        if base_output.len() < 4 {
            return neon::lora_multi_b_scale_and_finish_f32(
                b_weights,
                ranks,
                scale,
                base_output,
                correction,
            );
        }
        lora_fast::lora_multi_b_f32(b_weights, ranks, scale, base_output, correction)
    }

    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    fn neon_multi_b_tokens(
        b_weights: &[Self],
        ranks: &[f32],
        rank: usize,
        scale: f32,
        base_outputs: &[&[f32]],
        start_row: usize,
        correction: &mut [f32],
    ) -> Option<bool> {
        neon::lora_multi_b_scale_and_finish_tokens_f32(
            b_weights,
            ranks,
            rank,
            scale,
            base_outputs,
            start_row,
            correction,
        )
    }

    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    fn neon_multi_b_tokens_in_place(
        b_weights: &[Self],
        ranks: &[f32],
        rank: usize,
        scale: f32,
        outputs: &mut [Vec<f32>],
    ) -> Option<bool> {
        lora_fast::lora_multi_b_tokens_in_place_f32(b_weights, ranks, rank, scale, outputs)
    }
}

#[inline]
fn dot_multi_scalar<W: MultiLoraScalarWeight>(weights: &[W], input: &[f32]) -> f32 {
    let mut acc0 = [0.0_f32; 4];
    let mut acc1 = [0.0_f32; 4];
    let (w_chunks8, w_rem8) = weights.as_chunks::<8>();
    let (x_chunks8, x_rem8) = input.as_chunks::<8>();
    for (w8, x8) in w_chunks8.iter().zip(x_chunks8) {
        acc0[0] = w8[0].widen_f32().mul_add(x8[0], acc0[0]);
        acc0[1] = w8[1].widen_f32().mul_add(x8[1], acc0[1]);
        acc0[2] = w8[2].widen_f32().mul_add(x8[2], acc0[2]);
        acc0[3] = w8[3].widen_f32().mul_add(x8[3], acc0[3]);
        acc1[0] = w8[4].widen_f32().mul_add(x8[4], acc1[0]);
        acc1[1] = w8[5].widen_f32().mul_add(x8[5], acc1[1]);
        acc1[2] = w8[6].widen_f32().mul_add(x8[6], acc1[2]);
        acc1[3] = w8[7].widen_f32().mul_add(x8[7], acc1[3]);
    }
    let (w_chunks4, w_tail) = w_rem8.as_chunks::<4>();
    let (x_chunks4, x_tail) = x_rem8.as_chunks::<4>();
    if let (Some(w4), Some(x4)) = (w_chunks4.first(), x_chunks4.first()) {
        acc0[0] = w4[0].widen_f32().mul_add(x4[0], acc0[0]);
        acc0[1] = w4[1].widen_f32().mul_add(x4[1], acc0[1]);
        acc0[2] = w4[2].widen_f32().mul_add(x4[2], acc0[2]);
        acc0[3] = w4[3].widen_f32().mul_add(x4[3], acc0[3]);
    }
    let combined = [
        acc0[0] + acc1[0],
        acc0[1] + acc1[1],
        acc0[2] + acc1[2],
        acc0[3] + acc1[3],
    ];
    let mut sum = (combined[0] + combined[1]) + (combined[2] + combined[3]);
    for (&w, &x) in w_tail.iter().zip(x_tail) {
        sum = w.widen_f32().mul_add(x, sum);
    }
    sum
}

fn reserve_f32_scratch(scratch: &mut Vec<f32>, needed: usize) -> Result<()> {
    scratch.clear();
    if scratch.capacity() < needed {
        scratch.try_reserve(needed - scratch.capacity())?;
    }
    scratch.resize(needed, 0.0);
    Ok(())
}

fn check_lora_multi_a_dims(
    weights_len: usize,
    in_features: usize,
    input_len: usize,
) -> Result<usize> {
    if in_features == 0 || input_len != in_features {
        return Err(invalid("multi-rank LoRA A input dimension mismatch"));
    }
    if weights_len == 0 || !weights_len.is_multiple_of(in_features) {
        return Err(invalid("multi-rank LoRA A weight dimension mismatch"));
    }
    Ok(weights_len / in_features)
}

fn check_lora_multi_b_dims(
    weights_len: usize,
    rank: usize,
    out_features: usize,
    scale: f32,
) -> Result<()> {
    if !scale.is_finite() {
        return Err(invalid("multi-rank LoRA scale must be finite"));
    }
    if rank == 0
        || out_features == 0
        || weights_len
            != out_features
                .checked_mul(rank)
                .ok_or_else(|| invalid("multi-rank LoRA B size overflow"))?
    {
        return Err(invalid("multi-rank LoRA B weight dimension mismatch"));
    }
    Ok(())
}

const MULTI_A_PARALLEL_ELEM_THRESHOLD: usize = 65_536;
const MULTI_B_PARALLEL_ROW_THRESHOLD: usize = 1024;

fn lora_multi_a_impl<W: MultiLoraScalarWeight, const USE_NEON: bool>(
    a_weights: &[W],
    in_features: usize,
    input: &[f32],
    ranks_out: &mut Vec<f32>,
    parallelism: &RowParallelism,
) -> Result<()> {
    let rank = check_lora_multi_a_dims(a_weights.len(), in_features, input.len())?;
    reserve_f32_scratch(ranks_out, rank)?;
    let run_chunk = |start_row: usize, rank_chunk: &mut [f32]| -> Result<()> {
        let weight_start = start_row * in_features;
        let weight_end = weight_start + rank_chunk.len() * in_features;
        let a_chunk = &a_weights[weight_start..weight_end];
        if USE_NEON && let Some(finite) = W::neon_multi_a(a_chunk, in_features, input, rank_chunk) {
            return if finite {
                Ok(())
            } else {
                Err(invalid("non-finite multi-rank LoRA A activation"))
            };
        }
        for (a_row, dst) in a_chunk.chunks_exact(in_features).zip(rank_chunk.iter_mut()) {
            let dot = dot_multi_scalar(a_row, input);
            if !dot.is_finite() {
                return Err(invalid("non-finite multi-rank LoRA A activation"));
            }
            *dst = dot;
        }
        Ok(())
    };
    let result = if a_weights.len() >= MULTI_A_PARALLEL_ELEM_THRESHOLD && parallelism.workers() > 1
    {
        // A 16-rank adapter on eight workers otherwise occupies only four
        // workers. Native two-row tails reuse the same input loads and exact
        // reduction tree; keep the four-row grouping when the pairs would
        // themselves have to be coalesced into larger worker chunks.
        if rank >= 4
            && rank.is_multiple_of(2)
            && rank / 2 <= parallelism.workers()
            && rank.div_ceil(4) < parallelism.workers()
        {
            parallelism.update_chunks(&mut ranks_out[..rank], 2, |base_unit, chunk| {
                run_chunk(base_unit * 2, chunk)
            })
        } else if rank.is_multiple_of(4) {
            parallelism.update_chunks(&mut ranks_out[..rank], 4, |base_unit, chunk| {
                run_chunk(base_unit * 4, chunk)
            })
        } else if rank >= 8 {
            let aligned = (rank / 4) * 4;
            parallelism
                .update_chunks(&mut ranks_out[..aligned], 4, |base_unit, chunk| {
                    run_chunk(base_unit * 4, chunk)
                })
                .and_then(|()| run_chunk(aligned, &mut ranks_out[aligned..rank]))
        } else {
            run_chunk(0, &mut ranks_out[..rank])
        }
    } else {
        run_chunk(0, &mut ranks_out[..rank])
    };
    if result.is_err() {
        ranks_out.clear();
    }
    result
}

fn lora_multi_a_tokens_rank_parallel<W: MultiLoraScalarWeight, const USE_NEON: bool>(
    a_weights: &[W],
    in_features: usize,
    rank: usize,
    inputs: &[&[f32]],
    ranks_out: &mut [f32],
    parallelism: &RowParallelism,
) -> Result<()> {
    const STACK_RANK_MAJOR_CAP: usize = 2048;
    let n_tokens = inputs.len();
    let needed = n_tokens * rank;
    let run_rank_chunk = |start_row: usize, rank_major_chunk: &mut [f32]| -> Result<()> {
        let chunk_rank = rank_major_chunk.len() / n_tokens;
        let weight_start = start_row * in_features;
        let weight_end = weight_start + chunk_rank * in_features;
        let a_chunk = &a_weights[weight_start..weight_end];
        if USE_NEON
            && let Some(finite) = W::neon_multi_a_tokens_rank_major(
                a_chunk,
                in_features,
                chunk_rank,
                inputs,
                rank_major_chunk,
            )
        {
            return if finite {
                Ok(())
            } else {
                Err(invalid("non-finite multi-rank LoRA A activation"))
            };
        }
        for (r, a_row) in a_chunk.chunks_exact(in_features).enumerate() {
            for (t, &input) in inputs.iter().enumerate() {
                let dot = dot_multi_scalar(a_row, input);
                if !dot.is_finite() {
                    return Err(invalid("non-finite multi-rank LoRA A activation"));
                }
                rank_major_chunk[r * n_tokens + t] = dot;
            }
        }
        Ok(())
    };
    let mut stack_buf = [0.0_f32; STACK_RANK_MAJOR_CAP];
    let mut heap_buf = Vec::new();
    let rank_major = if needed <= STACK_RANK_MAJOR_CAP {
        &mut stack_buf[..needed]
    } else {
        reserve_f32_scratch(&mut heap_buf, needed)?;
        &mut heap_buf[..needed]
    };
    let unit_rows = if rank >= 8 && rank.is_multiple_of(4) {
        4
    } else if rank.is_multiple_of(2) {
        2
    } else {
        1
    };
    parallelism.update_chunks(rank_major, unit_rows * n_tokens, |base_unit, chunk| {
        run_rank_chunk(base_unit * unit_rows, chunk)
    })?;
    for (t, tok_out) in ranks_out[..needed].chunks_exact_mut(rank).enumerate() {
        for (r, dst) in tok_out.iter_mut().enumerate() {
            *dst = rank_major[r * n_tokens + t];
        }
    }
    Ok(())
}

fn lora_multi_a_tokens_impl<W: MultiLoraScalarWeight, const USE_NEON: bool>(
    a_weights: &[W],
    in_features: usize,
    rank: usize,
    inputs: &[&[f32]],
    ranks_out: &mut Vec<f32>,
    parallelism: &RowParallelism,
) -> Result<()> {
    if rank == 0
        || inputs.is_empty()
        || in_features == 0
        || a_weights.len()
            != rank
                .checked_mul(in_features)
                .ok_or_else(|| invalid("multi-rank LoRA A size overflow"))?
        || inputs.iter().any(|input| input.len() != in_features)
    {
        return Err(invalid("multi-rank LoRA A batch dimension mismatch"));
    }
    let n_tokens = inputs.len();
    let needed = n_tokens
        .checked_mul(rank)
        .ok_or_else(|| invalid("multi-rank LoRA rank buffer overflow"))?;
    reserve_f32_scratch(ranks_out, needed)?;
    let run_token_chunk = |start_token: usize, rank_chunk: &mut [f32]| -> Result<()> {
        let count = rank_chunk.len() / rank;
        let token_inputs = &inputs[start_token..start_token + count];
        if USE_NEON
            && let Some(finite) =
                W::neon_multi_a_tokens(a_weights, in_features, rank, token_inputs, rank_chunk)
        {
            return if finite {
                Ok(())
            } else {
                Err(invalid("non-finite multi-rank LoRA A activation"))
            };
        }
        for (r, a_row) in a_weights.chunks_exact(in_features).enumerate() {
            for (t, &input) in token_inputs.iter().enumerate() {
                let dot = dot_multi_scalar(a_row, input);
                if !dot.is_finite() {
                    return Err(invalid("non-finite multi-rank LoRA A activation"));
                }
                rank_chunk[t * rank + r] = dot;
            }
        }
        Ok(())
    };
    let work = a_weights.len().saturating_mul(n_tokens);
    let result = if work >= MULTI_A_PARALLEL_ELEM_THRESHOLD
        && parallelism.workers() > 1
        && (rank >= 8 || (n_tokens < 4 && rank > 1))
    {
        lora_multi_a_tokens_rank_parallel::<W, USE_NEON>(
            a_weights,
            in_features,
            rank,
            inputs,
            &mut ranks_out[..needed],
            parallelism,
        )
    } else if n_tokens >= 4 && work >= MULTI_A_PARALLEL_ELEM_THRESHOLD && parallelism.workers() > 1
    {
        parallelism.update_chunks(&mut ranks_out[..needed], rank, run_token_chunk)
    } else {
        run_token_chunk(0, &mut ranks_out[..needed])
    };
    if result.is_err() {
        ranks_out.clear();
    }
    result
}

fn lora_multi_b_impl<W: MultiLoraScalarWeight, const USE_NEON: bool>(
    b_weights: &[W],
    ranks: &[f32],
    scale: f32,
    output: &mut [f32],
    correction: &mut Vec<f32>,
    parallelism: &RowParallelism,
) -> Result<()> {
    let rank = ranks.len();
    let out_features = output.len();
    check_lora_multi_b_dims(b_weights.len(), rank, out_features, scale)?;
    reserve_f32_scratch(correction, out_features)?;
    let base: &[f32] = &*output;
    let run_chunk = |start_row: usize, corr_chunk: &mut [f32]| -> Result<()> {
        let end_row = start_row + corr_chunk.len();
        let b_chunk = &b_weights[start_row * rank..end_row * rank];
        let base_chunk = &base[start_row..end_row];
        #[cfg(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc",
            target_feature = "neon"
        ))]
        if USE_NEON
            && let Some(finite) = W::neon_multi_b(b_chunk, ranks, scale, base_chunk, corr_chunk)
        {
            return if finite {
                Ok(())
            } else {
                Err(invalid("non-finite multi-rank LoRA output"))
            };
        }
        for ((b_row, &base_val), dst) in b_chunk
            .chunks_exact(rank)
            .zip(base_chunk)
            .zip(corr_chunk.iter_mut())
        {
            let dot = dot_multi_scalar(b_row, ranks);
            let updated = dot.mul_add(scale, base_val);
            if !updated.is_finite() {
                return Err(invalid("non-finite multi-rank LoRA output"));
            }
            *dst = updated;
        }
        Ok(())
    };
    let result = if out_features >= MULTI_B_PARALLEL_ROW_THRESHOLD && parallelism.workers() > 1 {
        let unit_rows = if out_features.is_multiple_of(4) { 4 } else { 1 };
        parallelism.update_chunks(
            &mut correction[..out_features],
            unit_rows,
            |base_unit, chunk| run_chunk(base_unit * unit_rows, chunk),
        )
    } else {
        run_chunk(0, &mut correction[..out_features])
    };
    if result.is_ok() {
        output.copy_from_slice(&correction[..out_features]);
    }
    correction.clear();
    result
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
fn lora_multi_b_tokens_small_rows<W: MultiLoraScalarWeight>(
    b_weights: &[W],
    ranks: &[f32],
    rank: usize,
    scale: f32,
    outputs: &mut [Vec<f32>],
    correction: &mut Vec<f32>,
) -> Result<bool> {
    let n_tokens = outputs.len();
    let out_features = outputs[0].len();
    let needed = out_features
        .checked_mul(n_tokens)
        .ok_or_else(|| invalid("multi-rank LoRA correction buffer overflow"))?;
    reserve_f32_scratch(correction, needed)?;
    let mut stack_slices: [&[f32]; prefill::MAX_TILE_TOKENS] = [&[]; prefill::MAX_TILE_TOKENS];
    let mut heap_slices = Vec::new();
    let base_outputs: &[&[f32]] = if n_tokens <= prefill::MAX_TILE_TOKENS {
        for (slot, out) in stack_slices[..n_tokens].iter_mut().zip(outputs.iter()) {
            *slot = out.as_slice();
        }
        &stack_slices[..n_tokens]
    } else {
        heap_slices.try_reserve(n_tokens)?;
        for out in outputs.iter() {
            heap_slices.push(out.as_slice());
        }
        &heap_slices
    };
    let status = W::neon_multi_b_tokens(
        b_weights,
        ranks,
        rank,
        scale,
        base_outputs,
        0,
        &mut correction[..needed],
    );
    match status {
        Some(true) => {
            for (row, corr_row) in correction[..needed].chunks_exact(n_tokens).enumerate() {
                for (out, &value) in outputs.iter_mut().zip(corr_row) {
                    out[row] = value;
                }
            }
            correction.clear();
            Ok(true)
        }
        Some(false) => {
            correction.clear();
            Err(invalid("non-finite multi-rank LoRA output"))
        }
        None => {
            correction.clear();
            Ok(false)
        }
    }
}

fn lora_multi_b_tokens_impl<W: MultiLoraScalarWeight, const USE_NEON: bool>(
    b_weights: &[W],
    ranks: &[f32],
    rank: usize,
    scale: f32,
    outputs: &mut [Vec<f32>],
    correction: &mut Vec<f32>,
    parallelism: &RowParallelism,
) -> Result<()> {
    let n_tokens = outputs.len();
    if n_tokens == 0 {
        return Err(invalid("multi-rank LoRA B token batch must not be empty"));
    }
    let out_features = outputs[0].len();
    check_lora_multi_b_dims(b_weights.len(), rank, out_features, scale)?;
    if ranks.len()
        != n_tokens
            .checked_mul(rank)
            .ok_or_else(|| invalid("multi-rank LoRA rank slice overflow"))?
        || outputs.iter().any(|out| out.len() != out_features)
    {
        return Err(invalid("multi-rank LoRA B token batch dimension mismatch"));
    }
    if n_tokens == 1 {
        return lora_multi_b_impl::<W, USE_NEON>(
            b_weights,
            ranks,
            scale,
            &mut outputs[0],
            correction,
            parallelism,
        );
    }
    if !is_finite_slice(ranks) {
        return Err(invalid("non-finite multi-rank LoRA rank activation"));
    }
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if USE_NEON
        && out_features < 4
        && lora_multi_b_tokens_small_rows(b_weights, ranks, rank, scale, outputs, correction)?
    {
        return Ok(());
    }

    let run_token_chunk = |start_token: usize, out_chunk: &mut [Vec<f32>]| -> Result<()> {
        let tok_ranks = &ranks[start_token * rank..(start_token + out_chunk.len()) * rank];
        #[cfg(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc",
            target_feature = "neon"
        ))]
        if USE_NEON
            && let Some(finite) =
                W::neon_multi_b_tokens_in_place(b_weights, tok_ranks, rank, scale, out_chunk)
        {
            return if finite {
                Ok(())
            } else {
                Err(invalid("non-finite multi-rank LoRA output"))
            };
        }
        for (t_off, out_vec) in out_chunk.iter_mut().enumerate() {
            let r_slice = &tok_ranks[t_off * rank..(t_off + 1) * rank];
            for (b_row, slot) in b_weights.chunks_exact(rank).zip(out_vec.iter_mut()) {
                let dot = dot_multi_scalar(b_row, r_slice);
                let updated = dot.mul_add(scale, *slot);
                if !updated.is_finite() {
                    return Err(invalid("non-finite multi-rank LoRA output"));
                }
                *slot = updated;
            }
        }
        Ok(())
    };

    if out_features >= MULTI_B_PARALLEL_ROW_THRESHOLD && parallelism.workers() > 1 {
        parallelism.update_chunks(outputs, 1, run_token_chunk)
    } else {
        run_token_chunk(0, outputs)
    }
}

pub(crate) fn lora_multi_a_f16(
    a_weights: &[u16],
    in_features: usize,
    input: &[f32],
    ranks_out: &mut Vec<f32>,
    parallelism: &RowParallelism,
) -> Result<()> {
    lora_multi_a_impl::<_, true>(a_weights, in_features, input, ranks_out, parallelism)
}

pub(crate) fn lora_multi_a_f32(
    a_weights: &[f32],
    in_features: usize,
    input: &[f32],
    ranks_out: &mut Vec<f32>,
    parallelism: &RowParallelism,
) -> Result<()> {
    lora_multi_a_impl::<_, true>(a_weights, in_features, input, ranks_out, parallelism)
}

pub(crate) fn lora_multi_a_tokens_f16(
    a_weights: &[u16],
    in_features: usize,
    rank: usize,
    inputs: &[&[f32]],
    ranks_out: &mut Vec<f32>,
    parallelism: &RowParallelism,
) -> Result<()> {
    lora_multi_a_tokens_impl::<_, true>(
        a_weights,
        in_features,
        rank,
        inputs,
        ranks_out,
        parallelism,
    )
}

pub(crate) fn lora_multi_a_tokens_f32(
    a_weights: &[f32],
    in_features: usize,
    rank: usize,
    inputs: &[&[f32]],
    ranks_out: &mut Vec<f32>,
    parallelism: &RowParallelism,
) -> Result<()> {
    lora_multi_a_tokens_impl::<_, true>(
        a_weights,
        in_features,
        rank,
        inputs,
        ranks_out,
        parallelism,
    )
}

pub(crate) fn lora_multi_b_scale_and_finish_f16(
    b_weights: &[u16],
    ranks: &[f32],
    scale: f32,
    output: &mut [f32],
    correction: &mut Vec<f32>,
    parallelism: &RowParallelism,
) -> Result<()> {
    lora_multi_b_impl::<_, true>(b_weights, ranks, scale, output, correction, parallelism)
}

pub(crate) fn lora_multi_b_scale_and_finish_f32(
    b_weights: &[f32],
    ranks: &[f32],
    scale: f32,
    output: &mut [f32],
    correction: &mut Vec<f32>,
    parallelism: &RowParallelism,
) -> Result<()> {
    lora_multi_b_impl::<_, true>(b_weights, ranks, scale, output, correction, parallelism)
}

pub(crate) fn lora_multi_b_scale_and_finish_tokens_f16(
    b_weights: &[u16],
    ranks: &[f32],
    rank: usize,
    scale: f32,
    outputs: &mut [Vec<f32>],
    correction: &mut Vec<f32>,
    parallelism: &RowParallelism,
) -> Result<()> {
    lora_multi_b_tokens_impl::<_, true>(
        b_weights,
        ranks,
        rank,
        scale,
        outputs,
        correction,
        parallelism,
    )
}

pub(crate) fn lora_multi_b_scale_and_finish_tokens_f32(
    b_weights: &[f32],
    ranks: &[f32],
    rank: usize,
    scale: f32,
    outputs: &mut [Vec<f32>],
    correction: &mut Vec<f32>,
    parallelism: &RowParallelism,
) -> Result<()> {
    lora_multi_b_tokens_impl::<_, true>(
        b_weights,
        ranks,
        rank,
        scale,
        outputs,
        correction,
        parallelism,
    )
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::{
        MatvecScratch, Tensor, matvec_into, q8_into, q8k_into, rms_norm, rms_norm_pinned_into,
    };

    fn serialized_q8k(block: &super::Q8KBlock) -> Vec<u8> {
        block
            .scale
            .to_le_bytes()
            .into_iter()
            .chain(block.values.iter().flat_map(|value| value.to_le_bytes()))
            .chain(block.sums.iter().flat_map(|value| value.to_le_bytes()))
            .collect()
    }

    #[test]
    fn pinned_q8_preparation_matches_independent_native_rounding_capture() -> crate::Result<()> {
        let fixture = include_bytes!("../tests/fixtures/swift-q8-parity.bin");
        let provenance: serde_json::Value =
            serde_json::from_str(include_str!("../tests/fixtures/swift-q8-parity.json"))?;
        let hash = const_hex::encode(bonsai_native_hash::hash_bytes(fixture)?);
        assert_eq!(Some(hash.as_str()), provenance["fixture_sha256"].as_str());
        assert_eq!(fixture.len(), 420);
        assert_eq!(
            provenance["runtime_commit"].as_str(),
            Some("73bfe6cc485554822f80c473a3c0c4f25e80f41b")
        );
        assert_eq!(
            provenance["ggml_cpu_sha256"].as_str(),
            Some("701b354a38b25e5c6dc57a1559f71cd26b2d0f8d69c1576a0e77a59a4273d2ab")
        );
        let cases = provenance["cases"]
            .as_array()
            .ok_or_else(|| super::invalid("native Q8 fixture cases missing"))?;
        assert_eq!(cases.len(), 6);
        for backend in [
            super::MatvecBackend::Scalar,
            super::MatvecBackend::Auto,
            super::MatvecBackend::ExperimentalNeon,
        ] {
            // PTQ1 uses Q8_0; Q4_1 uses Q8_1's additional scaled sum.
            for (kind, columns, bytes) in [(super::PTQ1, 128, 28), (super::Q4_1, 32, 20)] {
                let tensor = Tensor {
                    name: "q8-rounding".to_owned(),
                    dimensions: vec![columns, 1],
                    kind,
                    data: Arc::<[u8]>::from(vec![0_u8; bytes]).into(),
                };
                let mut pinned = MatvecScratch::with_pinned_backend(backend);
                let mut source = MatvecScratch::with_backend(backend);
                for (index, case) in cases.iter().enumerate() {
                    let words = case["input_bits"]
                        .as_array()
                        .ok_or_else(|| super::invalid("native Q8 fixture input missing"))?;
                    let mut input = Vec::new();
                    for word in words {
                        let word = word
                            .as_str()
                            .ok_or_else(|| super::invalid("native Q8 fixture word missing"))?;
                        input.push(f32::from_bits(u32::from_str_radix(word, 16)?));
                    }
                    assert_eq!(input.len(), 32);
                    input = input.repeat(columns / 32);
                    let prepared = pinned.prepare(&tensor, &input)?;
                    for block in &prepared.scratch.q8 {
                        let mut q8 = super::half_bits(block.scale).to_le_bytes().to_vec();
                        q8.extend(block.values.iter().flat_map(|value| value.to_le_bytes()));
                        assert_eq!(q8, fixture[index * 70..index * 70 + 34]);
                        let mut q8_1 = super::half_bits(block.scale).to_le_bytes().to_vec();
                        q8_1.extend(super::half_bits(block.sum).to_le_bytes());
                        q8_1.extend(block.values.iter().flat_map(|value| value.to_le_bytes()));
                        assert_eq!(q8_1, fixture[index * 70 + 34..(index + 1) * 70]);
                    }
                    if index == 1 {
                        // The public source API retains roundf's ties away
                        // from zero even when graph arithmetic follows ARM64.
                        let prepared = source.prepare(&tensor, &input)?;
                        assert_eq!(&prepared.scratch.q8[0].values[2..8], &[1, -1, 2, -2, 3, -3]);
                        let mut direct = Vec::new();
                        q8_into(&input, &mut direct)?;
                        assert_eq!(&direct[0].values[2..8], &[1, -1, 2, -2, 3, -3]);
                    }
                    input[17] = f32::NAN;
                    assert!(pinned.prepare(&tensor, &input).is_err());
                }
            }
        }
        Ok(())
    }

    #[test]
    fn pinned_q8k_preparation_matches_independent_native_half_boundary_capture() -> crate::Result<()>
    {
        let fixture = include_bytes!("../tests/fixtures/swift-q8k-parity.bin");
        let provenance: serde_json::Value =
            serde_json::from_str(include_str!("../tests/fixtures/swift-q8k-parity.json"))?;
        let hash = const_hex::encode(bonsai_native_hash::hash_bytes(fixture)?);
        assert_eq!(Some(hash.as_str()), provenance["fixture_sha256"].as_str());
        assert_eq!(fixture.len(), 584);
        assert_eq!(
            provenance["runtime_commit"].as_str(),
            Some("73bfe6cc485554822f80c473a3c0c4f25e80f41b")
        );
        assert_eq!(
            provenance["ggml_cpu_sha256"].as_str(),
            Some("701b354a38b25e5c6dc57a1559f71cd26b2d0f8d69c1576a0e77a59a4273d2ab")
        );
        let tensor = Tensor {
            name: "q8k-boundary".to_owned(),
            dimensions: vec![256, 1],
            kind: super::PQ2,
            data: Arc::<[u8]>::from([0_u8; 68]).into(),
        };
        for backend in [
            super::MatvecBackend::Scalar,
            super::MatvecBackend::Auto,
            super::MatvecBackend::ExperimentalNeon,
        ] {
            let mut pinned = MatvecScratch::with_pinned_backend(backend);
            let mut source = MatvecScratch::with_backend(backend);
            for (case, (word, native_code, source_code)) in
                [(0xbe01_0f7e, 71, 72), (0x3e01_0f7e, -71, -72)]
                    .into_iter()
                    .enumerate()
            {
                let mut input = [0.0; 256];
                input[0] = f32::from_bits(0x3e65_3d88);
                input[1] = f32::from_bits(word);
                {
                    let prepared = pinned.prepare(&tensor, &input)?;
                    let block = &prepared.scratch.q8k[0];
                    assert_eq!(block.values[1], native_code);
                    assert_eq!(serialized_q8k(block), fixture[case * 292..(case + 1) * 292]);
                }
                {
                    let prepared = source.prepare(&tensor, &input)?;
                    assert_eq!(prepared.scratch.q8k[0].values[1], source_code);
                }
                let mut scalar_blocks = Vec::new();
                q8k_into(&input, &mut scalar_blocks)?;
                assert_eq!(scalar_blocks[0].values[1], source_code);
                // Failed preparation cannot expose a prepared projection or
                // prevent the next valid request from refreshing its storage.
                input[17] = f32::NAN;
                assert!(pinned.prepare(&tensor, &input).is_err());
            }
        }
        Ok(())
    }

    #[test]
    fn pinned_pq2_accumulation_matches_independent_native_binary_capture() -> crate::Result<()> {
        // Pinned 73bfe6cc Windows ARM64 ggml-cpu.dll, SHA256
        // 701b354a38b25e5c6dc57a1559f71cd26b2d0f8d69c1576a0e77a59a4273d2ab.
        // Invoke its type-142 vec_dot with these exact native packed buffers;
        // expected bits are the captured native result, not a Rust FMA oracle.
        let mut weights = [0xaa; 68];
        weights[..2].copy_from_slice(&0x3c01_u16.to_le_bytes());
        weights[34..36].copy_from_slice(&0x3787_u16.to_le_bytes());
        let mut values = [3; 256];
        values[128..].fill(-13);
        let mut sums = [48; 16];
        sums[8..].fill(-208);
        let activations = [super::Q8KBlock {
            scale: f32::from_bits(0x3da0_0001),
            values,
            sums,
        }];
        for backend in [
            super::MatvecBackend::Scalar,
            super::MatvecBackend::Auto,
            super::MatvecBackend::ExperimentalNeon,
        ] {
            let mut pinned = MatvecScratch::with_pinned_backend(backend);
            assert_eq!(
                pinned.dot_pq2_selected(&weights, &activations)?.to_bits(),
                0xc1f9_0b01
            );
            // Public scalar/native-packed APIs retain the non-fused source order.
            let mut reference = MatvecScratch::with_backend(backend);
            assert_eq!(
                reference
                    .dot_pq2_selected(&weights, &activations)?
                    .to_bits(),
                0xc1f9_0b02
            );
        }
        Ok(())
    }

    #[test]
    fn pinned_ptq1_accumulation_matches_independent_native_binary_capture() -> crate::Result<()> {
        let fixture = include_bytes!("../tests/fixtures/swift-ptq1-dot-parity.bin");
        let provenance: serde_json::Value =
            serde_json::from_str(include_str!("../tests/fixtures/swift-ptq1-dot-parity.json"))?;
        let hash = const_hex::encode(bonsai_native_hash::hash_bytes(fixture)?);
        assert_eq!(Some(hash.as_str()), provenance["fixture_sha256"].as_str());
        assert_eq!(fixture.len(), 508);
        assert_eq!(
            provenance["runtime_commit"].as_str(),
            Some("73bfe6cc485554822f80c473a3c0c4f25e80f41b")
        );
        assert_eq!(
            provenance["ggml_cpu_sha256"].as_str(),
            Some("701b354a38b25e5c6dc57a1559f71cd26b2d0f8d69c1576a0e77a59a4273d2ab")
        );
        let mut remaining = fixture.as_slice();
        for case in 0..2 {
            let width = usize::try_from(u32::from_le_bytes(remaining[..4].try_into()?))?;
            let expected = u32::from_le_bytes(remaining[4..8].try_into()?);
            let weight_bytes = width / 128 * 28;
            let (weights, next) = remaining[8..].split_at(weight_bytes);
            let (activations, next) = next.split_at(width / 32 * 34);
            remaining = next;
            let input = activations
                .as_chunks::<34>()
                .0
                .iter()
                .map(|block| {
                    Ok(super::Q8Block {
                        scale: super::scale(block)?,
                        sum: 0.0,
                        values: std::array::from_fn(|index| i8::from_ne_bytes([block[index + 2]])),
                    })
                })
                .collect::<crate::Result<Vec<_>>>()?;
            for backend in [
                super::MatvecBackend::Scalar,
                super::MatvecBackend::Auto,
                super::MatvecBackend::ExperimentalNeon,
            ] {
                let mut pinned = MatvecScratch::with_pinned_backend(backend);
                assert_eq!(
                    pinned
                        .dot_q8_groups_selected(super::PTQ1, weights, &input)?
                        .to_bits(),
                    expected
                );
                // Public source/reference APIs keep their unfused group reduction.
                let mut source = MatvecScratch::with_backend(backend);
                let source_bits = source
                    .dot_q8_groups_selected(super::PTQ1, weights, &input)?
                    .to_bits();
                assert_ne!(source_bits, expected);
                assert_eq!(
                    Some(u64::from(source_bits)),
                    provenance["fixtures"][case]["source_bits"].as_u64()
                );
            }
        }
        assert_eq!(remaining, b"");
        Ok(())
    }

    #[test]
    fn pinned_fused_rms_matches_independent_native_binary_capture() -> crate::Result<()> {
        // Captured from the pinned 73bfe6cc Windows ARM64 ggml RMS/MUL graph,
        // one thread, epsilon=1e-6; all installed DLL hashes were reverified.
        // ggml-cpu.dll SHA256:
        // 701b354a38b25e5c6dc57a1559f71cd26b2d0f8d69c1576a0e77a59a4273d2ab.
        // Inputs: Python random.Random(123), 16 binary32-rounded uniform values
        // in [-10, 10], followed by 16 binary32-rounded weights in [0.5, 1.5].
        // These expected bits are native outputs, not a Rust formula oracle.
        let input = [
            0xc10f_3e60,
            0xc104_19ab,
            0xbfed_760a,
            0xc0fb_1265,
            0x4100_6236,
            0xc113_ca74,
            0x3f39_5abd,
            0xc056_c975,
            0x40e1_55df,
            0xc0d9_d0ea,
            0xc050_5cd9,
            0xc054_bd99,
            0xc0a3_1870,
            0xc11f_7726,
            0xbfa3_224c,
            0xc103_f6b4,
        ]
        .map(f32::from_bits);
        let weight = [
            0x3f8c_7e24,
            0x3f11_e375,
            0x3f50_c1eb,
            0x3f72_c536,
            0x3fb3_e41a,
            0x3f17_bf6b,
            0x3f24_6596,
            0x3fa5_2113,
            0x3f05_6fb9,
            0x3fb4_a095,
            0x3f89_6570,
            0x3f43_ec20,
            0x3fab_3e44,
            0x3fa2_67de,
            0x3f57_ed23,
            0x3fa6_9771,
        ]
        .map(f32::from_bits);
        let native = [
            0xbfbf_e77d,
            0xbf37_c5b7,
            0xbe6c_5a32,
            0xbf91_4ecf,
            0x3fdc_3aa0,
            0xbf55_db96,
            0x3d91_490b,
            0xbf29_1af1,
            0x3f0f_5c43,
            0xbfbb_95d0,
            0xbf08_7efe,
            0xbec6_ba73,
            0xbf85_297f,
            0xbff6_f545,
            0xbe27_f2bd,
            0xbfd1_a270,
        ];
        let mut output = vec![99.0; 32];
        let pointer = output.as_ptr();
        rms_norm_pinned_into(&input, &weight, 1e-6, &mut output)?;
        assert_eq!(
            output
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            native
        );
        assert_eq!(output.as_ptr(), pointer);
        // The generic scalar API retains its documented source-order rounding.
        assert_eq!(rms_norm(&input, &weight, 1e-6)?[0].to_bits(), 0xbfbf_e77e);
        Ok(())
    }

    #[test]
    fn pinned_fused_rms_clears_nonfinite_intermediate_and_recovers_storage() -> crate::Result<()> {
        let mut output = vec![99.0; 32];
        let pointer = output.as_ptr();
        // Weight-first multiplication overflows even though the source-order
        // scalar result is finite. Reject this compiled-contract intermediate.
        assert!(rms_norm_pinned_into(&[2.0], &[f32::MAX], 0.0, &mut output).is_err());
        assert_eq!(output, [0.0; 0]);
        assert_eq!(output.as_ptr(), pointer);
        assert_eq!(
            rms_norm(&[2.0], &[f32::MAX], 0.0)?[0].to_bits(),
            f32::MAX.to_bits()
        );
        assert!(rms_norm_pinned_into(&[], &[], 0.0, &mut output).is_err());
        assert_eq!(output, [0.0; 0]);
        rms_norm_pinned_into(&[2.0], &[3.0], 0.0, &mut output)?;
        assert_eq!(output[0].to_bits(), 3.0_f32.to_bits());
        assert_eq!(output.as_ptr(), pointer);
        Ok(())
    }

    #[test]
    fn prepared_siblings_quantize_once_and_retry_with_fresh_contents() -> crate::Result<()> {
        let mut block = [0x55; 34];
        block[..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
        block[2] = 0xaa;
        let tensor = Tensor {
            name: "prepared".to_owned(),
            dimensions: vec![256, 2],
            kind: super::PQ2,
            data: Arc::<[u8]>::from(block.repeat(4)).into(),
        };
        let mut scratch = MatvecScratch::default();
        let mut output = Vec::new();
        let mut input = [127.0; 256];
        {
            let mut prepared = scratch.prepare(&tensor, &input)?;
            for _ in 0..4 {
                prepared.matvec_into(&tensor, &mut output)?;
                assert_eq!(prepared.scratch.preparation_count(), 1);
            }
        }
        let expected = output.clone();
        input.fill(-127.0);
        scratch
            .prepare(&tensor, &input)?
            .matvec_into(&tensor, &mut output)?;
        assert_eq!(scratch.preparation_count(), 2);
        assert!(
            expected
                .iter()
                .zip(output)
                .all(|(a, b)| (-a).to_bits() == b.to_bits())
        );
        Ok(())
    }

    #[test]
    fn matvec_scratch_retains_quantized_and_floating_storage() -> crate::Result<()> {
        let mut scratch = MatvecScratch::default();
        q8k_into(&[127.0; 512], &mut scratch.q8k)?;
        let wide_pointer = scratch.q8k.as_ptr();
        q8k_into(&[0.0; 256], &mut scratch.q8k)?;
        assert_eq!(scratch.q8k.len(), 1);
        assert_eq!(scratch.q8k.as_ptr(), wide_pointer);
        assert_eq!(scratch.q8k[0].values, [0; 256]);
        q8_into(&[127.0; 128], &mut scratch.q8)?;
        let legacy_pointer = scratch.q8.as_ptr();
        q8_into(&[0.0; 32], &mut scratch.q8)?;
        assert_eq!(scratch.q8.len(), 1);
        assert_eq!(scratch.q8.as_ptr(), legacy_pointer);
        assert_eq!(scratch.q8[0].values, [0; 32]);
        let mut tensor = Tensor {
            name: "scratch".to_owned(),
            dimensions: vec![2, 2],
            kind: super::F16,
            data: Arc::<[u8]>::from(
                [1.0_f32, 2.0, 3.0, 4.0]
                    .into_iter()
                    .flat_map(|v| super::half_bits(v).to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .into(),
        };
        let mut output = Vec::new();
        matvec_into(&tensor, &[1.0; 2], &mut output, &mut scratch)?;
        let activation_pointer = scratch.activations.as_ptr();
        assert_eq!(scratch.row.capacity(), 0);
        tensor.dimensions = vec![1];
        tensor.data = Arc::<[u8]>::from(super::half_bits(2.0).to_le_bytes().as_slice()).into();
        matvec_into(&tensor, &[3.0], &mut output, &mut scratch)?;
        assert_eq!(scratch.activations.len(), 1);
        assert_eq!(scratch.row.capacity(), 0);
        assert_eq!(scratch.activations.as_ptr(), activation_pointer);
        assert_eq!(output, [6.0]);
        // Direct and scalar-column F32 projections do not touch floating scratch.
        tensor.kind = super::F32;
        tensor.data = Arc::<[u8]>::from(2.0_f32.to_le_bytes().as_slice()).into();
        matvec_into(&tensor, &[3.0], &mut output, &mut scratch)?;
        assert_eq!(scratch.activations.len(), 1);
        assert_eq!(scratch.row.capacity(), 0);
        assert_eq!(scratch.activations.as_ptr(), activation_pointer);
        assert_eq!(output, [6.0]);
        Ok(())
    }

    fn scalar_column_tensor(weights: &[f32]) -> Tensor {
        Tensor {
            name: "rank-one-columns".to_owned(),
            dimensions: vec![1, weights.len()],
            kind: super::F32,
            data: Arc::<[u8]>::from(
                weights
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .into(),
        }
    }

    #[test]
    fn scalar_column_projection_matches_decoded_rows_without_row_storage() -> crate::Result<()> {
        let mut weights = vec![
            0.0,
            -0.0,
            f32::from_bits(1),
            -f32::from_bits(1),
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            1.0,
            -1.0,
            4097.0,
        ];
        // Exercise varying signs, exponents and mantissas without overflowing
        // for the finite inputs below. The expected route is the former row
        // decoder plus the same declared scalar accumulation contract.
        let mut bits = 0x1234_5678_u32;
        for _ in 0..1024 {
            bits = bits.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            weights.push(f32::from_bits(bits & 0xbf7f_ffff));
        }
        let tensor = scalar_column_tensor(&weights);
        let mut decoded = Vec::new();
        for pinned in [false, true] {
            let mut scratch = if pinned {
                MatvecScratch::with_pinned_backend(super::MatvecBackend::Scalar)
            } else {
                MatvecScratch::with_backend(super::MatvecBackend::Scalar)
            };
            let mut output = Vec::new();
            for input in [0.0, -0.0, f32::from_bits(1), -1.0, 0.5, 4097.0] {
                matvec_into(&tensor, &[input], &mut output, &mut scratch)?;
                for (index, actual) in output.iter().enumerate() {
                    super::row_into(&tensor, index, &mut decoded)?;
                    let expected = super::float_dot(&decoded, &[input]);
                    assert_eq!(actual.to_bits(), expected.to_bits());
                }
                assert_eq!(scratch.row.capacity(), 0);
                let diagnostics = scratch.diagnostics();
                assert!(diagnostics.dispatched);
                assert!(diagnostics.succeeded);
                assert_eq!(diagnostics.selected_backend, super::MatvecBackend::Scalar);
            }
        }
        Ok(())
    }

    #[test]
    fn scalar_column_projection_rejects_nonfinite_and_recovers_output() -> crate::Result<()> {
        let mut scratch = MatvecScratch::default();
        let mut output = vec![99.0; 3];
        let allocation = output.as_ptr();
        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX] {
            let tensor = scalar_column_tensor(&[1.0, invalid, 2.0]);
            assert!(matvec_into(&tensor, &[2.0], &mut output, &mut scratch).is_err());
            assert_eq!(output, Vec::<f32>::new());
            assert_eq!(output.as_ptr(), allocation);
            assert_eq!(scratch.row.capacity(), 0);
            assert!(scratch.diagnostics().dispatched);
            assert!(!scratch.diagnostics().succeeded);
        }
        let tensor = scalar_column_tensor(&[1.0, -0.0, f32::MAX]);
        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(matvec_into(&tensor, &[invalid], &mut output, &mut scratch).is_err());
            assert_eq!(output, Vec::<f32>::new());
            assert!(!scratch.diagnostics().dispatched);
        }
        matvec_into(&tensor, &[1.0], &mut output, &mut scratch)?;
        assert_eq!(output.len(), 3);
        assert_eq!(output[0].to_bits(), 1.0_f32.to_bits());
        assert_eq!(output[2].to_bits(), f32::MAX.to_bits());
        assert_eq!(output.as_ptr(), allocation);
        assert!(scratch.diagnostics().succeeded);
        Ok(())
    }

    fn bf16_tensor(columns: usize, rows: usize, weights: &[u16]) -> Tensor {
        Tensor {
            name: "streaming-bf16-projection".to_owned(),
            dimensions: vec![columns, rows],
            kind: super::BF16,
            data: Arc::<[u8]>::from(
                weights
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .into(),
        }
    }

    #[test]
    fn bf16_projection_matches_decoded_rows_without_row_storage() -> crate::Result<()> {
        let codes = [
            0x0000, 0x8000, 0x0001, 0x8001, 0x0080, 0x8080, 0x3f80, 0xbf80, 0x4701, 0xc701,
        ];
        let mut decoded = Vec::new();
        for columns in [1, 3, 15, 16, 17, 32, 128, 5120] {
            let weights: Vec<_> = (0..columns * 7)
                .map(|index| codes[(index * 7 + index / columns) % codes.len()])
                .collect();
            let tensor = bf16_tensor(columns, 7, &weights);
            for pinned in [false, true] {
                for backend in [
                    super::MatvecBackend::Scalar,
                    super::MatvecBackend::Auto,
                    super::MatvecBackend::ExperimentalNeon,
                ] {
                    let mut scratch = if pinned {
                        MatvecScratch::with_pinned_backend(backend)
                    } else {
                        MatvecScratch::with_backend(backend)
                    };
                    let mut output = Vec::new();
                    for shift in 0..4 {
                        let input: Vec<_> = (0..columns)
                            .map(|index| {
                                [
                                    0.0,
                                    -0.0,
                                    f32::from_bits(1),
                                    -f32::MIN_POSITIVE,
                                    f32::from_bits(0x3f80_8001),
                                    -4097.0,
                                    0.5,
                                ][(index + shift) % 7]
                            })
                            .collect();
                        let prepared: Vec<_> =
                            input.iter().copied().map(super::round_bf16).collect();
                        matvec_into(&tensor, &input, &mut output, &mut scratch)?;
                        for (index, actual) in output.iter().enumerate() {
                            super::row_into(&tensor, index, &mut decoded)?;
                            let expected = super::float_dot(&decoded, &prepared);
                            assert_eq!(actual.to_bits(), expected.to_bits());
                        }
                        assert_eq!(scratch.row.capacity(), 0);
                        let diagnostics = scratch.diagnostics();
                        assert!(diagnostics.dispatched);
                        assert!(diagnostics.succeeded);
                        assert_eq!(diagnostics.selected_backend, super::MatvecBackend::Scalar);
                    }
                }
            }
        }
        let tensor = bf16_tensor(4, 1, &[0x7f7f, 0xff7f, 0x0001, 0x8000]);
        let input = [0.5, 0.5, f32::MIN_POSITIVE, -0.0];
        let mut scratch = MatvecScratch::default();
        let mut output = Vec::new();
        matvec_into(&tensor, &input, &mut output, &mut scratch)?;
        super::row_into(&tensor, 0, &mut decoded)?;
        assert_eq!(
            output[0].to_bits(),
            super::float_dot(&decoded, &input).to_bits()
        );
        assert_eq!(scratch.row.capacity(), 0);
        Ok(())
    }

    #[test]
    fn bf16_projection_rejects_bad_payload_input_and_geometry_then_recovers() -> crate::Result<()> {
        // Other floating formats may already own this storage. BF16 must not
        // mutate it, grow it or use stale decoded weights after a failed call.
        let mut scratch = MatvecScratch {
            row: vec![f32::NAN, -0.0, 17.0],
            ..MatvecScratch::default()
        };
        let row_pointer = scratch.row.as_ptr();
        let retained_bits: Vec<_> = scratch.row.iter().map(|value| value.to_bits()).collect();
        let mut output = vec![99.0; 3];
        let allocation = output.as_ptr();
        for invalid in [0x7fc1, 0x7f80, 0xff80, 0x7f7f] {
            let tensor = bf16_tensor(1, 3, &[0x3f80, invalid, 0x4000]);
            assert!(matvec_into(&tensor, &[2.0], &mut output, &mut scratch).is_err());
            assert_eq!(output, [0.0_f32; 0]);
            assert!(scratch.diagnostics().dispatched);
            assert!(!scratch.diagnostics().succeeded);
        }
        for invalid in [0x7fc1, 0x7f80, 0xff80] {
            let tensor = bf16_tensor(3, 1, &[0x3f80, 0x4000, invalid]);
            assert!(matvec_into(&tensor, &[1.0, 2.0, 0.0], &mut output, &mut scratch).is_err());
            assert_eq!(output, [0.0_f32; 0]);
        }
        let tensor = bf16_tensor(3, 1, &[0x3f80, 0x8000, 0x4000]);
        assert!(matvec_into(&tensor, &[1.0; 2], &mut output, &mut scratch).is_err());
        assert_eq!(output, [0.0_f32; 0]);
        assert!(!scratch.diagnostics().dispatched);
        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX] {
            assert!(matvec_into(&tensor, &[1.0, 0.0, invalid], &mut output, &mut scratch).is_err());
            assert_eq!(output, [0.0_f32; 0]);
            assert!(!scratch.diagnostics().dispatched);
        }
        let mut odd_payload = bf16_tensor(3, 1, &[0x3f80, 0x4000, 0x4040]);
        odd_payload.data = Arc::<[u8]>::from([0_u8; 5]).into();
        for malformed in [
            bf16_tensor(3, 1, &[0x3f80, 0x4000]),
            bf16_tensor(2, 1, &[0x3f80, 0x4000, 0x4040]),
            bf16_tensor(0, 1, &[]),
            bf16_tensor(3, 0, &[]),
            odd_payload,
        ] {
            assert!(matvec_into(&malformed, &[1.0; 3], &mut output, &mut scratch).is_err());
            assert_eq!(output, [0.0_f32; 0]);
            assert!(!scratch.diagnostics().dispatched);
        }
        matvec_into(&tensor, &[1.0, -0.0, 2.0], &mut output, &mut scratch)?;
        assert_eq!(output, [5.0]);
        assert_eq!(output.as_ptr(), allocation);
        assert_eq!(scratch.row.as_ptr(), row_pointer);
        assert_eq!(
            scratch
                .row
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            retained_bits
        );
        assert!(scratch.diagnostics().succeeded);
        Ok(())
    }

    #[test]
    #[expect(
        clippy::suboptimal_flops,
        reason = "Test reference mirrors scalar non-fused multiply-then-add order."
    )]
    fn dot_ptq1_q8k_matches_dequantized_reference() -> crate::Result<()> {
        let mut weights = [0.0_f32; 256];
        for (i, w) in weights.iter_mut().enumerate() {
            *w = match i % 3 {
                0 => -0.5,
                1 => 0.0,
                _ => 0.5,
            };
        }
        let ptq1_bytes = super::quantize_row(super::PTQ1, &weights)?;
        let mut acts = [0.0_f32; 256];
        for (i, a) in acts.iter_mut().enumerate() {
            let signed = i32::try_from(i % 29).unwrap_or(0) - 14;
            *a = f32::from(i16::try_from(signed).unwrap_or(0)) * 0.125;
        }
        let mut q8k = Vec::new();
        q8k_into(&acts, &mut q8k)?;
        let actual = super::dot_ptq1_q8k(&ptq1_bytes, &q8k)?;
        let d0 = super::scale(&ptq1_bytes[26..28])? * q8k[0].scale;
        let d1 = super::scale(&ptq1_bytes[54..56])? * q8k[0].scale;
        let w0 = super::ptq1_values(&ptq1_bytes[..28])?;
        let w1 = super::ptq1_values(&ptq1_bytes[28..56])?;
        let s0 = super::dot_integer(&w0, &q8k[0].values[..128]);
        let s1 = super::dot_integer(&w1, &q8k[0].values[128..]);
        let expected = d0 * s0 + d1 * s1;
        assert!((actual - expected).abs() <= 1e-5);
        assert!(super::dot_ptq1_q8k(&ptq1_bytes[..27], &q8k).is_err());
        assert!(super::dot_ptq1_q8k(&ptq1_bytes, &[]).is_err());
        Ok(())
    }

    #[test]
    fn l2_normalize_in_place_modes_and_near_zero_divergence() -> crate::Result<()> {
        let mut clamped = [3.0_f32, 4.0];
        let mut legacy = clamped;
        super::l2_normalize_in_place(&mut clamped, 1e-6)?;
        super::l2_norm_in_place(&mut legacy, 1e-6);
        assert_eq!(clamped.map(f32::to_bits), legacy.map(f32::to_bits));

        let mut additive = [3.0_f32, 4.0];
        super::l2_normalize_in_place_mode(
            &mut additive,
            1e-6,
            super::GdnQkNormMode::AdditiveRsqrt,
        )?;
        let expected_add_scale = 1.0_f32 / (25.0_f32 + 1e-6_f32).sqrt();
        assert!(3.0_f32.mul_add(-expected_add_scale, additive[0]).abs() <= 1e-7);
        assert!(4.0_f32.mul_add(-expected_add_scale, additive[1]).abs() <= 1e-7);

        let epsilon = 1e-6_f32;
        let mut near_zero_clamped = [1e-9_f32, 0.0];
        let mut near_zero_additive = near_zero_clamped;
        super::l2_normalize_in_place_mode(
            &mut near_zero_clamped,
            epsilon,
            super::GdnQkNormMode::ClampedL2,
        )?;
        super::l2_normalize_in_place_mode(
            &mut near_zero_additive,
            epsilon,
            super::GdnQkNormMode::AdditiveRsqrt,
        )?;
        assert!((near_zero_clamped[0] - 1e-3).abs() <= 1e-7);
        assert!((near_zero_additive[0] - 1e-6).abs() <= 1e-10);
        let ratio = near_zero_clamped[0] / near_zero_additive[0];
        assert!((ratio - (1.0 / epsilon.sqrt())).abs() <= 1e-2);

        for bad_epsilon in [-1.0_f32, f32::NAN, f32::INFINITY] {
            let mut unchanged = [1.5_f32, -2.5];
            let original = unchanged.map(f32::to_bits);
            assert!(
                super::l2_normalize_in_place_mode(
                    &mut unchanged,
                    bad_epsilon,
                    super::GdnQkNormMode::ClampedL2
                )
                .is_err()
            );
            assert_eq!(unchanged.map(f32::to_bits), original);
        }
        let mut nonfinite = [1.0_f32, f32::NAN];
        let original_nonfinite = nonfinite.map(f32::to_bits);
        assert!(super::l2_normalize_in_place(&mut nonfinite, 1e-6).is_err());
        assert_eq!(nonfinite.map(f32::to_bits), original_nonfinite);
        let mut zeros = [0.0_f32, 0.0];
        assert!(super::l2_normalize_in_place(&mut zeros, 0.0).is_err());
        assert_eq!(zeros.map(f32::to_bits), [0.0_f32, 0.0].map(f32::to_bits));
        assert!(super::l2_normalize_in_place(&mut [], 1e-6).is_err());
        Ok(())
    }

    #[test]
    fn add_rms_norm_and_hadamard_preserve_inputs_on_invalid_geometry_or_epsilon() {
        let parallelism = super::RowParallelism::default();
        let initial = [1.0_f32, -2.0, 3.5, 4.25];
        let initial_bits = initial.map(f32::to_bits);

        let mut values = initial;
        let mut out = vec![99.0_f32; 4];
        assert!(
            super::add_rms_norm_into(&mut values, &[0.5, 0.5], &[1.0; 4], 1e-5, &mut out).is_err()
        );
        assert_eq!(out, Vec::<f32>::new());
        assert_eq!(values.map(f32::to_bits), initial_bits);

        let mut values = initial;
        assert!(
            super::add_rms_norm_pinned_into(&mut values, &[0.5; 4], &[1.0; 2], 1e-5, &mut out)
                .is_err()
        );
        assert_eq!(out, Vec::<f32>::new());
        assert_eq!(values.map(f32::to_bits), initial_bits);

        for bad_epsilon in [-0.1_f32, f32::NAN, f32::INFINITY] {
            let mut values = initial;
            assert!(
                super::add_rms_norm_into(&mut values, &[0.5; 4], &[1.0; 4], bad_epsilon, &mut out)
                    .is_err()
            );
            assert_eq!(out, Vec::<f32>::new());
            assert_eq!(values.map(f32::to_bits), initial_bits);

            let mut values = initial;
            let mut norm_out = vec![1.0_f32; 4];
            let mut rot_out = vec![2.0_f32; 4];
            assert!(
                super::add_rms_norm_hadamard_into::<false>(
                    &mut values,
                    &[0.5; 4],
                    &[1.0; 4],
                    bad_epsilon,
                    3,
                    Some(&[1.0]),
                    &parallelism,
                    &mut norm_out,
                    &mut rot_out,
                )
                .is_err()
            );
            assert_eq!(norm_out, Vec::<f32>::new());
            assert_eq!(rot_out, Vec::<f32>::new());
            assert_eq!(values.map(f32::to_bits), initial_bits);
        }

        // Mismatched lengths with invalid Hadamard block must still leave `values` untouched.
        let mut values = initial;
        let mut norm_out = vec![1.0_f32; 4];
        let mut rot_out = vec![2.0_f32; 4];
        assert!(
            super::add_rms_norm_hadamard_into::<true>(
                &mut values,
                &[0.5; 2],
                &[1.0; 4],
                1e-5,
                3,
                None,
                &parallelism,
                &mut norm_out,
                &mut rot_out,
            )
            .is_err()
        );
        assert_eq!(values.map(f32::to_bits), initial_bits);

        // Valid geometry/epsilon + Hadamard failure retains `values += delta` for unfused fallback.
        assert_eq!(values.map(f32::to_bits), initial_bits);
    }

    #[test]
    fn add_rms_norm_hadamard_retains_sum_only_when_fallback_applies() {
        let parallelism = super::RowParallelism::default();
        let initial = [1.0_f32, -2.0, 3.5, 4.25];
        let delta = [0.25_f32, 0.5, -0.5, 0.75];
        let mut values = initial;
        let mut norm_out = vec![1.0_f32; 4];
        let mut rot_out = vec![2.0_f32; 4];
        assert!(
            super::add_rms_norm_hadamard_into::<true>(
                &mut values,
                &delta,
                &[1.0; 4],
                1e-5,
                3,
                None,
                &parallelism,
                &mut norm_out,
                &mut rot_out,
            )
            .is_err()
        );
        assert_eq!(norm_out, Vec::<f32>::new());
        assert_eq!(rot_out, Vec::<f32>::new());
        let expected_sum: Vec<u32> = initial
            .iter()
            .zip(delta)
            .map(|(&a, d)| (a + d).to_bits())
            .collect();
        assert_eq!(values.map(f32::to_bits).to_vec(), expected_sum);
    }

    #[test]
    fn pq2_256_multi_row_i8_min_and_weight_two_preserve_distinct_rows() -> crate::Result<()> {
        let backends = [
            super::MatvecBackend::Scalar,
            super::MatvecBackend::Auto,
            super::MatvecBackend::ExperimentalNeon,
        ];
        let mut output = Vec::new();
        for rows in 2_usize..=8 {
            let mut pq2_256 = Vec::with_capacity(rows * 68);
            for row in 0..rows {
                let row_u8 = u8::try_from(row)?;
                let row_scale = super::half_bits(0.125_f32.mul_add(f32::from(row_u8), 1.0));
                for block_index in 0..2 {
                    let mut block = [0x55_u8; 34];
                    block[..2].copy_from_slice(&row_scale.to_le_bytes());
                    for (byte_index, slot) in block[2..].iter_mut().enumerate() {
                        *slot = match (byte_index + row + block_index * 3) % 5 {
                            0 => 0xff, // all four weights = +2 (PQ2_0 code 3)
                            1 => 0xaa, // +1
                            2 => 0x00, // -1
                            3 => 0xf3, // mixed +2 and -1
                            _ => 0x55, // 0
                        };
                    }
                    pq2_256.extend_from_slice(&block);
                }
            }
            let pq2_tensor = Tensor {
                name: "pq2_256".to_owned(),
                dimensions: vec![256, rows],
                kind: super::PQ2,
                data: Arc::<[u8]>::from(pq2_256).into(),
            };
            let q8k_block = super::Q8KBlock {
                scale: 0.25,
                values: [i8::MIN; 256],
                sums: [-2048_i16; 16],
            };
            let expected_pq2_256: Vec<f32> = pq2_tensor
                .data
                .as_chunks::<68>()
                .0
                .iter()
                .map(|row_bytes| {
                    let mut total = 0.0_f32;
                    for (block, chunk) in row_bytes
                        .as_chunks::<34>()
                        .0
                        .iter()
                        .zip(q8k_block.values.as_chunks::<128>().0)
                    {
                        let d = super::scale(block)? * q8k_block.scale;
                        let sum = super::dot_integer(&super::pq2_values(block), chunk);
                        total = d.mul_add(sum, total);
                    }
                    Ok(total)
                })
                .collect::<crate::Result<_>>()?;
            for idx in 0..rows {
                for other in (idx + 1)..rows {
                    assert_ne!(
                        expected_pq2_256[idx].to_bits(),
                        expected_pq2_256[other].to_bits()
                    );
                }
            }
            let dummy = vec![0.0_f32; 256];
            for backend in backends {
                for pinned in [false, true] {
                    let mut scratch = if pinned {
                        MatvecScratch::with_pinned_backend(backend)
                    } else {
                        MatvecScratch::with_backend(backend)
                    };
                    let mut prepared = scratch.prepare(&pq2_tensor, &dummy)?;
                    prepared.scratch.q8k = vec![q8k_block.clone()];
                    prepared.scratch.pq2_consumption.clear();
                    prepared.matvec_into(&pq2_tensor, &mut output)?;
                    assert_eq!(output.len(), rows);
                    for (&actual, &expected) in output.iter().zip(&expected_pq2_256) {
                        assert!((actual - expected).abs() <= 1e-4);
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn pq2_128_multi_row_i8_min_and_weight_two_preserve_distinct_rows() -> crate::Result<()> {
        let backends = [
            super::MatvecBackend::Scalar,
            super::MatvecBackend::Auto,
            super::MatvecBackend::ExperimentalNeon,
        ];
        let make_q8 = || -> Vec<super::Q8Block> {
            (0..4)
                .map(|_| super::Q8Block {
                    scale: 0.25,
                    sum: 0.0,
                    values: [i8::MIN; 32],
                })
                .collect()
        };
        let q8_ref = make_q8();
        let dummy_128 = vec![0.0_f32; 128];
        let mut output = Vec::new();
        for rows in 2_usize..=8 {
            let mut pq2_128 = Vec::with_capacity(rows * 34);
            for row in 0..rows {
                let row_u8 = u8::try_from(row)?;
                let mut block = [0xff_u8; 34];
                block[..2].copy_from_slice(
                    &super::half_bits(0.125_f32.mul_add(f32::from(row_u8), 1.0)).to_le_bytes(),
                );
                block[2 + row] = 0x00;
                block[18 + row] = 0xaa;
                pq2_128.extend_from_slice(&block);
            }
            let pq2_128_tensor = Tensor {
                name: "pq2_128".to_owned(),
                dimensions: vec![128, rows],
                kind: super::PQ2,
                data: Arc::<[u8]>::from(pq2_128).into(),
            };
            let expected_pq2_128: Vec<f32> = pq2_128_tensor
                .data
                .as_chunks::<34>()
                .0
                .iter()
                .map(|block| {
                    let d = super::scale(block)?;
                    let weights = super::pq2_values(block);
                    let mut total = 0.0_f32;
                    for (group_w, group_a) in weights.as_chunks::<32>().0.iter().zip(&q8_ref) {
                        total = (d * group_a.scale)
                            .mul_add(super::dot_integer(group_w, &group_a.values), total);
                    }
                    Ok(total)
                })
                .collect::<crate::Result<_>>()?;
            for idx in 0..rows {
                for other in (idx + 1)..rows {
                    assert_ne!(
                        expected_pq2_128[idx].to_bits(),
                        expected_pq2_128[other].to_bits()
                    );
                }
            }
            for backend in backends {
                for pinned in [false, true] {
                    let mut scratch = if pinned {
                        MatvecScratch::with_pinned_backend(backend)
                    } else {
                        MatvecScratch::with_backend(backend)
                    };
                    let mut prepared = scratch.prepare(&pq2_128_tensor, &dummy_128)?;
                    prepared.scratch.q8 = make_q8();
                    prepared.matvec_into(&pq2_128_tensor, &mut output)?;
                    assert_eq!(output.len(), rows);
                    for (&actual, &expected) in output.iter().zip(&expected_pq2_128) {
                        assert!((actual - expected).abs() <= 1e-4);
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn ptq1_multi_row_i8_min_preserve_distinct_rows() -> crate::Result<()> {
        let backends = [
            super::MatvecBackend::Scalar,
            super::MatvecBackend::Auto,
            super::MatvecBackend::ExperimentalNeon,
        ];
        let make_q8 = || -> Vec<super::Q8Block> {
            (0..8_usize)
                .map(|block_idx| {
                    let mut values = [i8::MIN; 32];
                    values[block_idx % 32] = 127;
                    super::Q8Block {
                        scale: 0.25,
                        sum: 0.0,
                        values,
                    }
                })
                .collect()
        };
        let ptq1_ref = make_q8();
        let dummy = vec![0.0_f32; 256];
        let mut output = Vec::new();
        for rows in 2_usize..=8 {
            let mut ptq1_256 = Vec::with_capacity(rows * 56);
            for row in 0..rows {
                let row_u8 = u8::try_from(row)?;
                let scale = 0.125_f32.mul_add(f32::from(row_u8), 1.0);
                let mut row_weights = [0.0_f32; 256];
                for (col, slot) in row_weights.iter_mut().enumerate() {
                    *slot = match (col + row) % 5 {
                        0 | 2 => scale,
                        1 | 4 => -scale,
                        _ => 0.0,
                    };
                }
                ptq1_256.extend_from_slice(&super::quantize_row(super::PTQ1, &row_weights)?);
            }
            let ptq1_tensor = Tensor {
                name: "ptq1_256".to_owned(),
                dimensions: vec![256, rows],
                kind: super::PTQ1,
                data: Arc::<[u8]>::from(ptq1_256).into(),
            };
            let expected_ptq1: Vec<f32> = ptq1_tensor
                .data
                .as_chunks::<56>()
                .0
                .iter()
                .map(|row_bytes| {
                    let mut total = 0.0_f32;
                    for (block, act_group) in row_bytes
                        .as_chunks::<28>()
                        .0
                        .iter()
                        .zip(ptq1_ref.as_chunks::<4>().0)
                    {
                        let d = super::scale(&block[26..])?;
                        let weights = super::ptq1_values(block)?;
                        for (w_chunk, a_block) in weights.as_chunks::<32>().0.iter().zip(act_group)
                        {
                            total = (d * a_block.scale)
                                .mul_add(super::dot_integer(w_chunk, &a_block.values), total);
                        }
                    }
                    Ok(total)
                })
                .collect::<crate::Result<_>>()?;
            for idx in 0..rows {
                for other in (idx + 1)..rows {
                    assert_ne!(expected_ptq1[idx].to_bits(), expected_ptq1[other].to_bits());
                }
            }
            for backend in backends {
                for pinned in [false, true] {
                    let mut scratch = if pinned {
                        MatvecScratch::with_pinned_backend(backend)
                    } else {
                        MatvecScratch::with_backend(backend)
                    };
                    let mut prepared = scratch.prepare(&ptq1_tensor, &dummy)?;
                    prepared.scratch.q8 = make_q8();
                    prepared.matvec_into(&ptq1_tensor, &mut output)?;
                    assert_eq!(output.len(), rows);
                    for (&actual, &expected) in output.iter().zip(&expected_ptq1) {
                        assert!((actual - expected).abs() <= 1e-4);
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn x1_ptq1_sixteen_rows_match_row_reference_across_geometries() -> crate::Result<()> {
        for columns in [128_usize, 256, 384] {
            let input: Vec<f32> = (0..columns)
                .map(|idx| {
                    let signed = match idx % 7 {
                        0 => 1.5,
                        1 => -2.25,
                        2 => 0.75,
                        3 => -1.125,
                        4 => 3.0,
                        5 => -0.5,
                        _ => 0.25,
                    };
                    signed * f32::from(u8::try_from(idx % 5).unwrap_or(0)).mul_add(0.125, 1.0)
                })
                .collect();
            let max_rows = 33_usize;
            let row_bytes = (columns / 128) * 28;
            let mut all_rows = Vec::with_capacity(max_rows * row_bytes);
            let mut single_row_tensors = Vec::with_capacity(max_rows);
            for row in 0..max_rows {
                let scale = 0.125_f32.mul_add(f32::from(u8::try_from(row % 19)?), 0.75);
                let mut weights = vec![0.0_f32; columns];
                for (col, slot) in weights.iter_mut().enumerate() {
                    *slot = match (col * 3 + row * 5) % 6 {
                        0 | 2 => scale,
                        1 | 4 => -scale,
                        _ => 0.0,
                    };
                }
                let encoded = super::quantize_row(super::PTQ1, &weights)?;
                all_rows.extend_from_slice(&encoded);
                single_row_tensors.push(Tensor {
                    name: format!("ptq1_single_{columns}_{row}"),
                    dimensions: vec![columns, 1],
                    kind: super::PTQ1,
                    data: Arc::<[u8]>::from(encoded).into(),
                });
            }

            let mut expected_single_pinned = Vec::with_capacity(max_rows);
            let mut expected_single_source = Vec::with_capacity(max_rows);
            let mut ref_out = Vec::new();
            let mut ref_pinned =
                MatvecScratch::with_pinned_backend(super::MatvecBackend::ExperimentalNeon);
            let mut ref_source =
                MatvecScratch::with_backend(super::MatvecBackend::ExperimentalNeon);
            for single in &single_row_tensors {
                matvec_into(single, &input, &mut ref_out, &mut ref_pinned)?;
                expected_single_pinned.push(ref_out[0].to_bits());
                matvec_into(single, &input, &mut ref_out, &mut ref_source)?;
                expected_single_source.push(ref_out[0].to_bits());
            }

            for rows in 1_usize..=max_rows {
                let tensor = Tensor {
                    name: format!("ptq1_multi_{columns}_{rows}"),
                    dimensions: vec![columns, rows],
                    kind: super::PTQ1,
                    data: Arc::<[u8]>::from(all_rows[..rows * row_bytes].to_vec()).into(),
                };
                for backend in [
                    super::MatvecBackend::Auto,
                    super::MatvecBackend::ExperimentalNeon,
                ] {
                    let mut out = Vec::new();
                    let mut pinned = MatvecScratch::with_pinned_backend(backend);
                    matvec_into(&tensor, &input, &mut out, &mut pinned)?;
                    let actual_pinned: Vec<u32> = out.iter().copied().map(f32::to_bits).collect();
                    assert_eq!(actual_pinned, expected_single_pinned[..rows]);

                    let mut source = MatvecScratch::with_backend(backend);
                    matvec_into(&tensor, &input, &mut out, &mut source)?;
                    let actual_source: Vec<u32> = out.iter().copied().map(f32::to_bits).collect();
                    assert_eq!(actual_source, expected_single_source[..rows]);
                }
            }
        }
        Ok(())
    }

    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    #[test]
    fn x1_ptq1_compact_k_tile_sixteen_rows_and_siblings_match_zero_ulp() -> crate::Result<()> {
        let columns = 2176_usize; // 17 blocks: crosses K_TILE=16 boundary
        let rows_a = 17_usize;
        let rows_b = 33_usize;
        let row_bytes = (columns / 128) * 28;
        let input: Vec<f32> = (0..columns)
            .map(|idx| {
                let s = match idx % 5 {
                    0 => 1.25_f32,
                    1 => -0.75,
                    2 => 2.5,
                    3 => -1.5,
                    _ => 0.5,
                };
                s * f32::from(u8::try_from(idx % 7).unwrap_or(0)).mul_add(0.125, 0.5)
            })
            .collect();
        let make_tensor = |name: &str, rows: usize, offset: usize| -> crate::Result<Tensor> {
            let mut data = Vec::with_capacity(rows * row_bytes);
            for r in 0..rows {
                let scale = 0.0625_f32.mul_add(f32::from(u8::try_from((r + offset) % 17)?), 0.5);
                let mut weights = vec![0.0_f32; columns];
                for (c, slot) in weights.iter_mut().enumerate() {
                    *slot = match (c * 5 + (r + offset) * 3) % 6 {
                        0 | 3 => scale,
                        1 | 4 => -scale,
                        _ => 0.0,
                    };
                }
                data.extend_from_slice(&super::quantize_row(super::PTQ1, &weights)?);
            }
            Ok(Tensor {
                name: name.to_owned(),
                dimensions: vec![columns, rows],
                kind: super::PTQ1,
                data: Arc::<[u8]>::from(data).into(),
            })
        };

        let tensor_a = make_tensor("ptq1_compact_a", rows_a, 0)?;
        let tensor_b = make_tensor("ptq1_compact_b", rows_b, 19)?;
        let tensor_c = make_tensor("ptq1_compact_c", rows_a, 41)?;

        let use_sve = bonsai_neon_dot::Ptq1Dotprod::detect()
            .is_some_and(bonsai_neon_dot::Ptq1Dotprod::has_sve);

        for pinned in [true, false] {
            let make_scratch = |backend| {
                if pinned {
                    MatvecScratch::with_pinned_backend(backend)
                } else {
                    MatvecScratch::with_backend(backend)
                }
            };
            let mut auto_scratch = make_scratch(super::MatvecBackend::Auto);
            let mut neon_scratch = make_scratch(super::MatvecBackend::ExperimentalNeon);

            let mut exp_a = Vec::new();
            let mut got_a = Vec::new();
            matvec_into(&tensor_a, &input, &mut exp_a, &mut auto_scratch)?;
            matvec_into(&tensor_a, &input, &mut got_a, &mut neon_scratch)?;
            assert_eq!(
                got_a.iter().copied().map(f32::to_bits).collect::<Vec<_>>(),
                exp_a.iter().copied().map(f32::to_bits).collect::<Vec<_>>()
            );
            assert_eq!(neon_scratch.ptq1_consumption.is_empty(), !use_sve);
            assert_eq!(neon_scratch.ptq1_compact_consumption.is_empty(), use_sve);

            let mut exp_b = Vec::new();
            let mut got_b = Vec::new();
            matvec_into(&tensor_b, &input, &mut exp_b, &mut auto_scratch)?;
            matvec_into(&tensor_b, &input, &mut got_b, &mut neon_scratch)?;
            assert_eq!(
                got_b.iter().copied().map(f32::to_bits).collect::<Vec<_>>(),
                exp_b.iter().copied().map(f32::to_bits).collect::<Vec<_>>()
            );

            let mut exp_c = Vec::new();
            matvec_into(&tensor_c, &input, &mut exp_c, &mut auto_scratch)?;

            let mut sib_a = Vec::new();
            let mut sib_c = Vec::new();
            let mut prepared = neon_scratch.prepare(&tensor_a, &input)?;
            prepared
                .matvec_q8_siblings_into(&[&tensor_a, &tensor_c], &mut [&mut sib_a, &mut sib_c])?;
            assert_eq!(
                sib_a.iter().copied().map(f32::to_bits).collect::<Vec<_>>(),
                exp_a.iter().copied().map(f32::to_bits).collect::<Vec<_>>()
            );
            assert_eq!(
                sib_c.iter().copied().map(f32::to_bits).collect::<Vec<_>>(),
                exp_c.iter().copied().map(f32::to_bits).collect::<Vec<_>>()
            );
        }
        Ok(())
    }

    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Single parity test checks compact, SVE, pinned, unpinned, and error paths."
    )]
    fn x1_ptq1_single_pass_from_f32_matches_two_pass_zero_ulp() -> crate::Result<()> {
        for columns in [128_usize, 256, 512] {
            let row_bytes = (columns / 128) * 28;
            let rows = 19_usize;
            let mut data = Vec::with_capacity(rows * row_bytes);
            for r in 0..rows {
                let scale = 0.0625_f32.mul_add(f32::from(u8::try_from(r % 17)?), 0.5);
                let mut weights = vec![0.0_f32; columns];
                for (c, slot) in weights.iter_mut().enumerate() {
                    *slot = match (c * 5 + r * 3) % 6 {
                        0 | 3 => scale,
                        1 | 4 => -scale,
                        _ => 0.0,
                    };
                }
                data.extend_from_slice(&super::quantize_row(super::PTQ1, &weights)?);
            }
            let tensor = Tensor {
                name: "ptq1_single_pass".to_owned(),
                dimensions: vec![columns, rows],
                kind: super::PTQ1,
                data: Arc::<[u8]>::from(data).into(),
            };
            let input: Vec<f32> = (0..columns)
                .map(|idx| {
                    [
                        0.0, -0.0, 0.5, -0.5, 1.5, -1.5, 127.0, -128.0, 63.5, -3.25, 0.125,
                    ][idx % 11]
                })
                .collect();
            let block_count = columns / 128;

            for pinned in [false, true] {
                let make_scratch = |backend| {
                    if pinned {
                        MatvecScratch::with_pinned_backend(backend)
                    } else {
                        MatvecScratch::with_backend(backend)
                    }
                };
                // Compare packed activation planes directly (both compact and SVE).
                let mut two_pass = make_scratch(super::MatvecBackend::ExperimentalNeon);
                two_pass.prepare_input(&tensor, &input)?;
                let mut compact_ref = Vec::with_capacity(block_count);
                let mut sve_ref = Vec::with_capacity(block_count);
                for group4 in two_pass.q8.as_chunks::<4>().0 {
                    let scales = [
                        group4[0].scale,
                        group4[1].scale,
                        group4[2].scale,
                        group4[3].scale,
                    ];
                    let groups = [
                        &group4[0].values,
                        &group4[1].values,
                        &group4[2].values,
                        &group4[3].values,
                    ];
                    compact_ref.push(bonsai_neon_dot::Ptq1CompactActivation::from_groups(
                        scales, groups,
                    ));
                    sve_ref.push(bonsai_neon_dot::Ptq1Activation::from_groups(scales, groups));
                }

                let mut single_pass = make_scratch(super::MatvecBackend::ExperimentalNeon);
                if pinned {
                    single_pass.fill_ptq1_compact_from_f32::<true, true>(&input, block_count)?;
                    single_pass.fill_ptq1_sve_from_f32::<true, true>(&input, block_count)?;
                } else {
                    single_pass.fill_ptq1_compact_from_f32::<false, false>(&input, block_count)?;
                    single_pass.fill_ptq1_sve_from_f32::<false, false>(&input, block_count)?;
                }
                assert_eq!(
                    single_pass.ptq1_compact_consumption.len(),
                    compact_ref.len()
                );
                for (actual, expected) in single_pass
                    .ptq1_compact_consumption
                    .iter()
                    .zip(&compact_ref)
                {
                    assert_eq!(
                        actual.scales().map(f32::to_bits),
                        expected.scales().map(f32::to_bits)
                    );
                    assert_eq!(actual.values(), expected.values());
                }
                assert_eq!(single_pass.ptq1_consumption.len(), sve_ref.len());
                for (actual, expected) in single_pass.ptq1_consumption.iter().zip(&sve_ref) {
                    assert_eq!(
                        actual.scales().map(f32::to_bits),
                        expected.scales().map(f32::to_bits)
                    );
                    assert_eq!(actual.values(), expected.values());
                    assert_eq!(format!("{actual:?}"), format!("{expected:?}"));
                }

                // End-to-end matvec_into skips Vec<Q8Block> allocation completely.
                let mut scalar_scratch = make_scratch(super::MatvecBackend::Scalar);
                let mut expected_out = Vec::new();
                matvec_into(&tensor, &input, &mut expected_out, &mut scalar_scratch)?;

                let mut fast_scratch = make_scratch(super::MatvecBackend::ExperimentalNeon);
                let mut actual_out = Vec::new();
                matvec_into(&tensor, &input, &mut actual_out, &mut fast_scratch)?;
                if bonsai_neon_dot::Ptq1Dotprod::detect().is_some() {
                    assert!(fast_scratch.q8.is_empty());
                    assert_eq!(fast_scratch.q8.capacity(), 0);
                }
                assert_eq!(
                    actual_out
                        .iter()
                        .copied()
                        .map(f32::to_bits)
                        .collect::<Vec<_>>(),
                    expected_out
                        .iter()
                        .copied()
                        .map(f32::to_bits)
                        .collect::<Vec<_>>()
                );
                assert_eq!(fast_scratch.statistics().matrix_successes, 1);
                assert_eq!(fast_scratch.statistics().preparations, 1);
                assert!(fast_scratch.diagnostics().succeeded);

                // Error parity on NaN, +Inf, -Inf, f16 scale overflow, and bad length.
                for bad_value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX] {
                    let mut bad_input = vec![0.0_f32; columns];
                    bad_input[columns - 1] = bad_value;
                    let mut err_out = vec![1.0_f32; 4];
                    assert!(
                        matvec_into(&tensor, &bad_input, &mut err_out, &mut fast_scratch).is_err()
                    );
                    assert_eq!(err_out.len(), 0);
                    assert!(fast_scratch.ptq1_consumption.is_empty());
                    assert!(fast_scratch.ptq1_compact_consumption.is_empty());
                    assert!(fast_scratch.q8.is_empty());
                }
                let mut bad_out = vec![1.0_f32; 4];
                assert!(
                    matvec_into(
                        &tensor,
                        &input[..columns - 1],
                        &mut bad_out,
                        &mut fast_scratch
                    )
                    .is_err()
                );
                assert_eq!(bad_out.len(), 0);
            }
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Compares NEON (USE_NEON = true) against scalar (USE_NEON = false) multi-rank LoRA kernels across all F16/F32 matrix shapes."
    )]
    #[test]
    fn multi_rank_lora_f16_and_f32_neon_match_scalar_and_batched_bits() -> crate::Result<()> {
        #[cfg(feature = "parallel-rows")]
        let worker_counts = [1_usize, 4];
        #[cfg(not(feature = "parallel-rows"))]
        let worker_counts = [1_usize];
        for workers in worker_counts {
            let parallelism = super::RowParallelism::new(workers)?;
            for (in_features, rank, out_features) in [
                (1_usize, 1_usize, 1_usize),
                (3, 3, 5),
                (4, 4, 4),
                (7, 5, 9),
                (8, 8, 8),
                (9, 12, 17),
                (16, 16, 31),
                (32, 16, 64),
                (128, 32, 1100),
            ] {
                let a_f16: Vec<u16> = (0..rank * in_features)
                    .map(|idx| {
                        let v = i16::try_from((idx * 7) % 13).unwrap_or(0) - 6;
                        super::half_bits(f32::from(v) * 0.0625)
                    })
                    .collect();
                let a_f32: Vec<f32> = a_f16.iter().map(|&b| super::half_to_float(b)).collect();
                let b_f16: Vec<u16> = (0..out_features * rank)
                    .map(|idx| {
                        let v = i16::try_from((idx * 5) % 11).unwrap_or(0) - 5;
                        super::half_bits(f32::from(v) * 0.03125)
                    })
                    .collect();
                let b_f32: Vec<f32> = b_f16.iter().map(|&b| super::half_to_float(b)).collect();

                for token_count in [1_usize, 4, 32] {
                    let owned_inputs: Vec<Vec<f32>> = (0..token_count)
                        .map(|t| {
                            (0..in_features)
                                .map(|c| {
                                    let num =
                                        i16::try_from((c * 11 + t * 17) % 19).unwrap_or(0) - 9;
                                    f32::from(num) * 0.125
                                })
                                .collect()
                        })
                        .collect();
                    let input_refs: Vec<&[f32]> = owned_inputs.iter().map(Vec::as_slice).collect();
                    let base_outputs: Vec<Vec<f32>> = (0..token_count)
                        .map(|t| {
                            (0..out_features)
                                .map(|r| {
                                    let num = i16::try_from((r * 3 + t * 5) % 15).unwrap_or(0) - 7;
                                    f32::from(num) * 0.25
                                })
                                .collect()
                        })
                        .collect();

                    let mut scalar_ranks_f16 = Vec::new();
                    let mut neon_ranks_f16 = Vec::new();
                    super::lora_multi_a_tokens_impl::<_, false>(
                        &a_f16,
                        in_features,
                        rank,
                        &input_refs,
                        &mut scalar_ranks_f16,
                        &parallelism,
                    )?;
                    super::lora_multi_a_tokens_f16(
                        &a_f16,
                        in_features,
                        rank,
                        &input_refs,
                        &mut neon_ranks_f16,
                        &parallelism,
                    )?;
                    assert_eq!(
                        neon_ranks_f16
                            .iter()
                            .copied()
                            .map(f32::to_bits)
                            .collect::<Vec<_>>(),
                        scalar_ranks_f16
                            .iter()
                            .copied()
                            .map(f32::to_bits)
                            .collect::<Vec<_>>()
                    );

                    let mut scalar_ranks_f32 = Vec::new();
                    let mut neon_ranks_f32 = Vec::new();
                    super::lora_multi_a_tokens_impl::<_, false>(
                        &a_f32,
                        in_features,
                        rank,
                        &input_refs,
                        &mut scalar_ranks_f32,
                        &parallelism,
                    )?;
                    super::lora_multi_a_tokens_f32(
                        &a_f32,
                        in_features,
                        rank,
                        &input_refs,
                        &mut neon_ranks_f32,
                        &parallelism,
                    )?;
                    assert_eq!(
                        neon_ranks_f32
                            .iter()
                            .copied()
                            .map(f32::to_bits)
                            .collect::<Vec<_>>(),
                        scalar_ranks_f32
                            .iter()
                            .copied()
                            .map(f32::to_bits)
                            .collect::<Vec<_>>()
                    );
                    assert_eq!(
                        neon_ranks_f16
                            .iter()
                            .copied()
                            .map(f32::to_bits)
                            .collect::<Vec<_>>(),
                        neon_ranks_f32
                            .iter()
                            .copied()
                            .map(f32::to_bits)
                            .collect::<Vec<_>>()
                    );

                    let mut single_corr = Vec::new();
                    let mut single_ranks = Vec::new();
                    let mut scalar_single_ranks = Vec::new();
                    let mut single_f16_outs = base_outputs.clone();
                    let mut scalar_f16_outs = base_outputs.clone();
                    for (t, input) in input_refs.iter().enumerate() {
                        super::lora_multi_a_f16(
                            &a_f16,
                            in_features,
                            input,
                            &mut single_ranks,
                            &parallelism,
                        )?;
                        super::lora_multi_a_impl::<_, false>(
                            &a_f16,
                            in_features,
                            input,
                            &mut scalar_single_ranks,
                            &parallelism,
                        )?;
                        assert_eq!(
                            single_ranks
                                .iter()
                                .copied()
                                .map(f32::to_bits)
                                .collect::<Vec<_>>(),
                            scalar_single_ranks
                                .iter()
                                .copied()
                                .map(f32::to_bits)
                                .collect::<Vec<_>>()
                        );
                        assert_eq!(
                            single_ranks
                                .iter()
                                .copied()
                                .map(f32::to_bits)
                                .collect::<Vec<_>>(),
                            neon_ranks_f16[t * rank..(t + 1) * rank]
                                .iter()
                                .copied()
                                .map(f32::to_bits)
                                .collect::<Vec<_>>()
                        );

                        super::lora_multi_b_scale_and_finish_f16(
                            &b_f16,
                            &single_ranks,
                            0.5,
                            &mut single_f16_outs[t],
                            &mut single_corr,
                            &parallelism,
                        )?;
                        super::lora_multi_b_impl::<_, false>(
                            &b_f16,
                            &single_ranks,
                            0.5,
                            &mut scalar_f16_outs[t],
                            &mut single_corr,
                            &parallelism,
                        )?;
                        assert_eq!(
                            single_f16_outs[t]
                                .iter()
                                .copied()
                                .map(f32::to_bits)
                                .collect::<Vec<_>>(),
                            scalar_f16_outs[t]
                                .iter()
                                .copied()
                                .map(f32::to_bits)
                                .collect::<Vec<_>>()
                        );

                        let mut single_f32_out = base_outputs[t].clone();
                        let mut scalar_f32_out = base_outputs[t].clone();
                        let mut single_f32_ranks = Vec::new();
                        super::lora_multi_a_f32(
                            &a_f32,
                            in_features,
                            input,
                            &mut single_f32_ranks,
                            &parallelism,
                        )?;
                        super::lora_multi_a_impl::<_, false>(
                            &a_f32,
                            in_features,
                            input,
                            &mut scalar_single_ranks,
                            &parallelism,
                        )?;
                        assert_eq!(
                            single_f32_ranks
                                .iter()
                                .copied()
                                .map(f32::to_bits)
                                .collect::<Vec<_>>(),
                            scalar_single_ranks
                                .iter()
                                .copied()
                                .map(f32::to_bits)
                                .collect::<Vec<_>>()
                        );
                        super::lora_multi_b_scale_and_finish_f32(
                            &b_f32,
                            &single_f32_ranks,
                            0.5,
                            &mut single_f32_out,
                            &mut single_corr,
                            &parallelism,
                        )?;
                        super::lora_multi_b_impl::<_, false>(
                            &b_f32,
                            &single_f32_ranks,
                            0.5,
                            &mut scalar_f32_out,
                            &mut single_corr,
                            &parallelism,
                        )?;
                        assert_eq!(
                            single_f32_out
                                .iter()
                                .copied()
                                .map(f32::to_bits)
                                .collect::<Vec<_>>(),
                            scalar_f32_out
                                .iter()
                                .copied()
                                .map(f32::to_bits)
                                .collect::<Vec<_>>()
                        );
                        assert_eq!(
                            single_f32_out
                                .iter()
                                .copied()
                                .map(f32::to_bits)
                                .collect::<Vec<_>>(),
                            single_f16_outs[t]
                                .iter()
                                .copied()
                                .map(f32::to_bits)
                                .collect::<Vec<_>>()
                        );
                    }

                    let mut batched_corr = Vec::new();
                    let mut batched_f16_outs = base_outputs.clone();
                    let mut scalar_batched_f16_outs = base_outputs.clone();
                    super::lora_multi_b_scale_and_finish_tokens_f16(
                        &b_f16,
                        &neon_ranks_f16,
                        rank,
                        0.5,
                        &mut batched_f16_outs,
                        &mut batched_corr,
                        &parallelism,
                    )?;
                    super::lora_multi_b_tokens_impl::<_, false>(
                        &b_f16,
                        &neon_ranks_f16,
                        rank,
                        0.5,
                        &mut scalar_batched_f16_outs,
                        &mut batched_corr,
                        &parallelism,
                    )?;

                    let mut batched_f32_outs = base_outputs.clone();
                    let mut scalar_batched_f32_outs = base_outputs;
                    super::lora_multi_b_scale_and_finish_tokens_f32(
                        &b_f32,
                        &neon_ranks_f32,
                        rank,
                        0.5,
                        &mut batched_f32_outs,
                        &mut batched_corr,
                        &parallelism,
                    )?;
                    super::lora_multi_b_tokens_impl::<_, false>(
                        &b_f32,
                        &neon_ranks_f32,
                        rank,
                        0.5,
                        &mut scalar_batched_f32_outs,
                        &mut batched_corr,
                        &parallelism,
                    )?;

                    for t in 0..token_count {
                        let expected: Vec<u32> = single_f16_outs[t]
                            .iter()
                            .copied()
                            .map(f32::to_bits)
                            .collect();
                        assert_eq!(
                            batched_f16_outs[t]
                                .iter()
                                .copied()
                                .map(f32::to_bits)
                                .collect::<Vec<_>>(),
                            expected
                        );
                        assert_eq!(
                            scalar_batched_f16_outs[t]
                                .iter()
                                .copied()
                                .map(f32::to_bits)
                                .collect::<Vec<_>>(),
                            expected
                        );
                        assert_eq!(
                            batched_f32_outs[t]
                                .iter()
                                .copied()
                                .map(f32::to_bits)
                                .collect::<Vec<_>>(),
                            expected
                        );
                        assert_eq!(
                            scalar_batched_f32_outs[t]
                                .iter()
                                .copied()
                                .map(f32::to_bits)
                                .collect::<Vec<_>>(),
                            expected
                        );
                    }
                }
            }
        }

        // Non-finite intermediate overflow leaves caller output completely untouched.
        let parallelism = super::RowParallelism::new(1)?;
        let mut output = vec![1.25_f32, -2.5, 3.75, 0.5];
        let before = output.clone();
        let b_weights = vec![0.0_f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, f32::MAX];
        let ranks = vec![1.0_f32, 1.0];
        let mut corr = Vec::new();
        assert!(
            super::lora_multi_b_scale_and_finish_f32(
                &b_weights,
                &ranks,
                f32::MAX,
                &mut output,
                &mut corr,
                &parallelism,
            )
            .is_err()
        );
        assert_eq!(output, before);
        Ok(())
    }

    fn build_q8_0_matvec_fixture(
        rows: usize,
        blocks: usize,
    ) -> crate::Result<(Tensor, Vec<f32>, Vec<u32>)> {
        let columns = blocks * 32;
        let row_bytes = blocks * 34;
        let f16_scales = [
            0x0000_u16, 0x8000, 0x0001, 0x8001, 0x3555, 0xb787, 0x3c00, 0xbc00,
        ];
        let mut raw = vec![0_u8; rows * row_bytes];
        for r in 0..rows {
            for b in 0..blocks {
                let off = r * row_bytes + b * 34;
                raw[off..off + 2]
                    .copy_from_slice(&f16_scales[(r * 7 + b * 3) % f16_scales.len()].to_le_bytes());
                for i in 0..32 {
                    raw[off + 2 + i] = ((r * 37 + b * 19 + i * 11) % 256).to_le_bytes()[0];
                }
            }
        }
        let input: Vec<f32> = (0..columns)
            .map(|col| {
                let signed = match col % 7 {
                    0 => 1.5,
                    1 => -2.25,
                    2 => 0.75,
                    3 => -1.125,
                    4 => 3.0,
                    5 => -0.5,
                    _ => 0.0,
                };
                signed * f32::from(u8::try_from(col % 5).unwrap_or(0)).mul_add(0.125, 1.0)
            })
            .collect();
        let mut q8 = Vec::new();
        q8_into(&input, &mut q8)?;
        let expected_bits = (0..rows)
            .map(|r| {
                super::dot_legacy(super::Q8_0, &raw[r * row_bytes..(r + 1) * row_bytes], &q8)
                    .map(f32::to_bits)
            })
            .collect::<crate::Result<Vec<u32>>>()?;
        let tensor = Tensor {
            name: format!("q8_0_{columns}x{rows}"),
            dimensions: vec![columns, rows],
            kind: super::Q8_0,
            data: Arc::<[u8]>::from(raw).into(),
        };
        Ok((tensor, input, expected_bits))
    }

    #[test]
    fn q8_0_matvec_fill_sixteen_rows_matches_scalar_zero_ulp() -> crate::Result<()> {
        let row_counts = [
            1_usize, 2, 3, 4, 5, 7, 8, 9, 12, 13, 15, 16, 17, 20, 24, 28, 29, 31, 32, 33, 63,
        ];
        for blocks in [1_usize, 2, 3, 7, 64] {
            let max_rows = *row_counts
                .last()
                .ok_or_else(|| crate::invalid("nonempty"))?;
            let (full_tensor, input, full_expected) = build_q8_0_matvec_fixture(max_rows, blocks)?;
            let columns = blocks * 32;
            let row_bytes = blocks * 34;

            for rows in row_counts {
                let tensor = Tensor {
                    name: format!("q8_0_{columns}x{rows}"),
                    dimensions: vec![columns, rows],
                    kind: super::Q8_0,
                    data: Arc::<[u8]>::from(full_tensor.data[..rows * row_bytes].to_vec()).into(),
                };
                for backend in [
                    super::MatvecBackend::Scalar,
                    super::MatvecBackend::Auto,
                    super::MatvecBackend::ExperimentalNeon,
                ] {
                    let mut scratch = MatvecScratch::with_backend(backend);
                    let mut out = Vec::new();
                    matvec_into(&tensor, &input, &mut out, &mut scratch)?;
                    let bits: Vec<u32> = out.iter().copied().map(f32::to_bits).collect();
                    assert_eq!(bits, full_expected[..rows]);
                }
            }

            #[cfg(feature = "parallel-rows")]
            {
                let mut par_scratch = MatvecScratch::with_backend(super::MatvecBackend::Auto);
                par_scratch.set_row_parallelism(super::RowParallelism::new(4)?);
                let mut par_out = Vec::new();
                matvec_into(&full_tensor, &input, &mut par_out, &mut par_scratch)?;
                let par_bits: Vec<u32> = par_out.iter().copied().map(f32::to_bits).collect();
                assert_eq!(par_bits, full_expected);
            }
        }
        Ok(())
    }

    #[test]
    fn q8_0_matvec_rejects_nonfinite_scale_and_clears_output() -> crate::Result<()> {
        let (mut tensor, input, _) = build_q8_0_matvec_fixture(31, 7)?;
        let row_bytes = 7 * 34;
        let mut raw = tensor.data.to_vec();
        let bad_off = 19 * row_bytes + 4 * 34;
        raw[bad_off..bad_off + 2].copy_from_slice(&0x7e00_u16.to_le_bytes());
        tensor.data = Arc::<[u8]>::from(raw).into();

        let empty: [f32; 0] = [];
        let mut scratch = MatvecScratch::with_backend(super::MatvecBackend::Auto);
        let mut out = vec![123.0_f32; 31];
        assert!(matvec_into(&tensor, &input, &mut out, &mut scratch).is_err());
        assert_eq!(out, empty);

        #[cfg(feature = "parallel-rows")]
        {
            let mut par_scratch = MatvecScratch::with_backend(super::MatvecBackend::Auto);
            par_scratch.set_row_parallelism(super::RowParallelism::new(4)?);
            let mut par_out = vec![123.0_f32; 31];
            assert!(matvec_into(&tensor, &input, &mut par_out, &mut par_scratch).is_err());
            assert_eq!(par_out, empty);
        }
        Ok(())
    }

    #[test]
    fn lora_multi_b_decode_late_rejection_keeps_output_and_retries() -> crate::Result<()> {
        #[cfg(feature = "parallel-rows")]
        let workers = [1, 4, 8];
        #[cfg(not(feature = "parallel-rows"))]
        let workers = [1];
        let empty: [f32; 0] = [];
        let rows = 1029;
        let rank = 8;
        let input = [1.0_f32, -0.0, 0.5, -1.0, 2.0, 0.0, -0.5, 1.0];
        let mut weights_f32 = vec![0.0_f32; rows * rank];
        let mut weights_f16 = vec![0_u16; rows * rank];
        let last = rows * rank - 1;
        let base: Vec<f32> = (0..rows)
            .map(|index| [0.0, -0.0, 1.0, -1.0][index % 4])
            .collect();
        let expected: Vec<u32> = base.iter().map(|value| value.to_bits()).collect();
        let recovered: Vec<u32> = base
            .iter()
            .map(|&value| 0.0_f32.mul_add(-1.0, value).to_bits())
            .collect();
        for count in workers {
            let parallelism = super::RowParallelism::new(count)?;
            let mut correction = Vec::new();
            let mut output = base.clone();
            weights_f32[last] = f32::INFINITY;
            weights_f16[last] = 0x7c00;
            assert!(
                super::lora_multi_b_scale_and_finish_f32(
                    &weights_f32,
                    &input,
                    -1.0,
                    &mut output,
                    &mut correction,
                    &parallelism,
                )
                .is_err()
            );
            assert!(
                output
                    .iter()
                    .map(|value| value.to_bits())
                    .eq(expected.iter().copied())
            );
            assert_eq!(correction, empty);
            assert!(
                super::lora_multi_b_scale_and_finish_f16(
                    &weights_f16,
                    &input,
                    -1.0,
                    &mut output,
                    &mut correction,
                    &parallelism,
                )
                .is_err()
            );
            assert!(
                output
                    .iter()
                    .map(|value| value.to_bits())
                    .eq(expected.iter().copied())
            );
            assert_eq!(correction, empty);
            weights_f32[last] = 0.0;
            weights_f16[last] = 0;
            super::lora_multi_b_scale_and_finish_f32(
                &weights_f32,
                &input,
                -1.0,
                &mut output,
                &mut correction,
                &parallelism,
            )?;
            assert!(
                output
                    .iter()
                    .map(|value| value.to_bits())
                    .eq(recovered.iter().copied())
            );
            output.copy_from_slice(&base);
            super::lora_multi_b_scale_and_finish_f16(
                &weights_f16,
                &input,
                -1.0,
                &mut output,
                &mut correction,
                &parallelism,
            )?;
            assert!(
                output
                    .iter()
                    .map(|value| value.to_bits())
                    .eq(recovered.iter().copied())
            );
        }
        Ok(())
    }

    #[test]
    fn lora_multi_a_decode_pairs_match_scalar_and_clear_late_failure() -> crate::Result<()> {
        #[cfg(feature = "parallel-rows")]
        let workers = [1, 4, 8];
        #[cfg(not(feature = "parallel-rows"))]
        let workers = [1];
        let empty: [f32; 0] = [];
        let columns = 4099;
        for rank in [16, 18] {
            let input: Vec<f32> = (0..columns)
                .map(|index| [0.0, -0.0, 0.25, -0.5, 1.0][index % 5])
                .collect();
            let mut a_f32: Vec<f32> = (0..rank * columns)
                .map(|index| [-0.0, 0.5, 1.0, -0.25, 0.0][index % 5])
                .collect();
            let mut a_f16: Vec<u16> = a_f32.iter().copied().map(super::half_bits).collect();
            let mut expected = Vec::new();
            super::lora_multi_a_impl::<_, false>(
                &a_f32,
                columns,
                &input,
                &mut expected,
                &super::RowParallelism::new(1)?,
            )?;
            let expected: Vec<u32> = expected.into_iter().map(f32::to_bits).collect();
            for count in workers {
                let parallelism = super::RowParallelism::new(count)?;
                let mut actual = Vec::new();
                super::lora_multi_a_f32(&a_f32, columns, &input, &mut actual, &parallelism)?;
                assert!(
                    actual
                        .iter()
                        .map(|x| x.to_bits())
                        .eq(expected.iter().copied())
                );
                super::lora_multi_a_f16(&a_f16, columns, &input, &mut actual, &parallelism)?;
                assert!(
                    actual
                        .iter()
                        .map(|x| x.to_bits())
                        .eq(expected.iter().copied())
                );
                let last = rank * columns - 1;
                let (original_f32, original_f16) = (a_f32[last], a_f16[last]);
                a_f32[last] = f32::INFINITY;
                a_f16[last] = 0x7c00;
                assert!(
                    super::lora_multi_a_f32(&a_f32, columns, &input, &mut actual, &parallelism)
                        .is_err()
                );
                assert_eq!(actual, empty);
                assert!(
                    super::lora_multi_a_f16(&a_f16, columns, &input, &mut actual, &parallelism)
                        .is_err()
                );
                assert_eq!(actual, empty);
                a_f32[last] = original_f32;
                a_f16[last] = original_f16;
            }
        }
        Ok(())
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Compares parallel and scalar rank-16 multi-token LoRA-A across token counts."
    )]
    fn lora_multi_a_rank16_parallel_matches_scalar_zero_ulp() -> crate::Result<()> {
        #[cfg(feature = "parallel-rows")]
        let worker_counts = [1_usize, 4];
        #[cfg(not(feature = "parallel-rows"))]
        let worker_counts = [1_usize];
        let in_features = 2051_usize;

        for (rank, token_counts) in [
            (16_usize, [2_usize, 3, 8, 17, 64].as_slice()),
            (33_usize, [2_usize, 64].as_slice()),
        ] {
            let a_f16: Vec<u16> = (0..rank * in_features)
                .map(|idx| {
                    let v = i16::try_from((idx * 7) % 13).unwrap_or(0) - 6;
                    super::half_bits(f32::from(v) * 0.0625)
                })
                .collect();
            let a_f32: Vec<f32> = a_f16.iter().map(|&b| super::half_to_float(b)).collect();

            for &token_count in token_counts {
                let owned_inputs: Vec<Vec<f32>> = (0..token_count)
                    .map(|t| {
                        (0..in_features)
                            .map(|c| {
                                let num = i16::try_from((c * 11 + t * 17) % 19).unwrap_or(0) - 9;
                                f32::from(num) * 0.125
                            })
                            .collect()
                    })
                    .collect();
                let input_refs: Vec<&[f32]> = owned_inputs.iter().map(Vec::as_slice).collect();
                let serial = super::RowParallelism::new(1)?;
                let mut expected_bits = Vec::new();
                super::lora_multi_a_tokens_impl::<_, false>(
                    &a_f16,
                    in_features,
                    rank,
                    &input_refs,
                    &mut expected_bits,
                    &serial,
                )?;
                let expected: Vec<u32> = expected_bits.into_iter().map(f32::to_bits).collect();

                for workers in worker_counts {
                    let parallelism = super::RowParallelism::new(workers)?;
                    let mut out_f16 = Vec::new();
                    let mut out_f32 = Vec::new();
                    super::lora_multi_a_tokens_f16(
                        &a_f16,
                        in_features,
                        rank,
                        &input_refs,
                        &mut out_f16,
                        &parallelism,
                    )?;
                    super::lora_multi_a_tokens_f32(
                        &a_f32,
                        in_features,
                        rank,
                        &input_refs,
                        &mut out_f32,
                        &parallelism,
                    )?;
                    assert_eq!(
                        out_f16
                            .iter()
                            .copied()
                            .map(f32::to_bits)
                            .collect::<Vec<_>>(),
                        expected,
                        "f16 rank={rank} tokens={token_count} workers={workers}"
                    );
                    assert_eq!(
                        out_f32
                            .iter()
                            .copied()
                            .map(f32::to_bits)
                            .collect::<Vec<_>>(),
                        expected,
                        "f32 rank={rank} tokens={token_count} workers={workers}"
                    );
                }
            }

            // Failure atomicity across rank-major parallel workers.
            #[cfg(feature = "parallel-rows")]
            {
                let mut bad_a = a_f32;
                bad_a[rank / 2 * in_features + in_features - 1] = f32::NAN;
                let bad_inputs = vec![vec![0.0_f32; in_features]; 2];
                let bad_refs: Vec<&[f32]> = bad_inputs.iter().map(Vec::as_slice).collect();
                let parallel = super::RowParallelism::new(4)?;
                let mut ranks_out = vec![9.0_f32; 2 * rank];
                assert!(
                    super::lora_multi_a_tokens_f32(
                        &bad_a,
                        in_features,
                        rank,
                        &bad_refs,
                        &mut ranks_out,
                        &parallel,
                    )
                    .is_err()
                );
                assert_eq!(ranks_out, [0.0_f32; 0]);
            }
        }
        Ok(())
    }

    fn make_sibling_test_tensor(
        kind: u32,
        columns: usize,
        rows: usize,
        seed: usize,
    ) -> crate::Result<Tensor> {
        let data = match kind {
            super::F16 => {
                let mut bytes = Vec::with_capacity(columns * rows * 2);
                for row in 0..rows {
                    for col in 0..columns {
                        let bits = [0x3c00_u16, 0xbc00, 0x3555, 0xb800, 0x4000, 0x8000]
                            [(row * 7 + col * 3 + seed) % 6];
                        bytes.extend_from_slice(&bits.to_le_bytes());
                    }
                }
                bytes
            }
            super::Q4_0 => {
                let block_count = columns / 32 * rows;
                let mut bytes = Vec::with_capacity(block_count * 18);
                for blk in 0..block_count {
                    bytes.extend_from_slice(&0x3555_u16.to_le_bytes());
                    for byte_idx in 0..16 {
                        bytes.push(u8::try_from((blk * 19 + byte_idx * 13 + seed) & 0xff)?);
                    }
                }
                bytes
            }
            super::Q8_0 => {
                let block_count = columns / 32 * rows;
                let mut bytes = Vec::with_capacity(block_count * 34);
                for blk in 0..block_count {
                    bytes.extend_from_slice(&0x3555_u16.to_le_bytes());
                    for byte_idx in 0..32 {
                        bytes.push(u8::try_from((blk * 29 + byte_idx * 7 + seed) & 0xff)?);
                    }
                }
                bytes
            }
            10..=14 => {
                let input: Vec<f32> = (0..columns * rows)
                    .map(|idx| [-1.25_f32, 0.5, 2.75, -0.125, 1.5, -3.0][(idx + seed) % 6])
                    .collect();
                super::kquants::quantize(kind, &input)?
            }
            _ => return Err(crate::invalid("unsupported test tensor kind")),
        };
        Ok(Tensor {
            name: format!("sibling-{kind}-{rows}-{seed}"),
            dimensions: vec![columns, rows],
            kind,
            data: Arc::<[u8]>::from(data).into(),
        })
    }

    #[test]
    fn f16_q4_0_q8_0_and_kquant_decode_siblings_match_sequential_zero_ulp() -> crate::Result<()> {
        let columns = 256_usize;
        let input: Vec<f32> = (0..columns)
            .map(|idx| [1.5_f32, -128.0, 0.25, -0.0, 63.5, -3.25][idx % 6])
            .collect();
        for kind in [super::F16, super::Q4_0, super::Q8_0, 10, 11, 12, 13, 14] {
            let tensors = [
                make_sibling_test_tensor(kind, columns, 19, 1)?,
                make_sibling_test_tensor(kind, columns, 7, 2)?,
                make_sibling_test_tensor(kind, columns, 17, 3)?,
            ];
            for backend in [super::MatvecBackend::Scalar, super::MatvecBackend::Auto] {
                for pinned in [false, true] {
                    let mut expected = [Vec::new(), Vec::new(), Vec::new()];
                    for (tensor, out) in tensors.iter().zip(&mut expected) {
                        let mut seq = if pinned {
                            MatvecScratch::with_pinned_backend(backend)
                        } else {
                            MatvecScratch::with_backend(backend)
                        };
                        matvec_into(tensor, &input, out, &mut seq)?;
                    }
                    #[cfg(feature = "parallel-rows")]
                    let workers_to_test = [1, 4];
                    #[cfg(not(feature = "parallel-rows"))]
                    let workers_to_test = [1];
                    for workers in workers_to_test {
                        let mut scratch = if pinned {
                            MatvecScratch::with_pinned_backend(backend)
                        } else {
                            MatvecScratch::with_backend(backend)
                        };
                        scratch.set_row_parallelism(super::RowParallelism::new(workers)?);
                        let mut actual = [vec![f32::NAN], vec![f32::NAN], vec![f32::NAN]];
                        let mut prepared = scratch.prepare_borrowed(&tensors[0], &input)?;
                        let [o0, o1, o2] = &mut actual;
                        match kind {
                            super::F16 => prepared
                                .matvec_f16_siblings_into(&tensors.each_ref(), &mut [o0, o1, o2])?,
                            super::Q4_0 => prepared.matvec_q4_0_siblings_into(
                                &tensors.each_ref(),
                                &mut [o0, o1, o2],
                            )?,
                            super::Q8_0 => prepared.matvec_q8_0_siblings_into(
                                &tensors.each_ref(),
                                &mut [o0, o1, o2],
                            )?,
                            10..=14 => prepared.matvec_kquant_siblings_into(
                                &tensors.each_ref(),
                                &mut [o0, o1, o2],
                            )?,
                            _ => unreachable!(),
                        }
                        for (act, exp) in actual.iter().zip(&expected) {
                            assert_eq!(
                                act.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                                exp.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                                "kind={kind} backend={backend:?} pinned={pinned} workers={workers}"
                            );
                        }
                        assert_eq!(scratch.preparation_count(), 1);
                        if workers > 1 {
                            assert_eq!(scratch.statistics().grouped_row_dispatches, 1);
                            assert_eq!(scratch.statistics().parallel_row_operations, 3);
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
