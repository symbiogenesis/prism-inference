//! Experimental, clean-room rotated scalar quantization for 256-channel KV rows.
//!
//! This is an approximate codec, not Google's `TurboQuant` implementation or its
//! QJL estimator. Three seeded signed, normalized Walsh-Hadamard passes spread
//! a row before a symmetric Gaussian Lloyd-Max scalar codebook quantizes it.
//! Each record contains a positive binary32 scale followed by 256 tightly packed
//! codes. Version 1 uses the original row's Euclidean norm divided by 16.
//! Explicit version 2 fits that scale to the selected codes, with a rounded
//! rotated-reconstruction error guard. Zero has one canonical encoding.
//!
//! [`Quantizer::score`] and [`Quantizer::accumulate`] consume packed codes directly
//! in the rotated basis. Only one 256-channel scratch row is needed; a complete
//! history never needs expanding. Record identity is supplied by the enclosing
//! cache owner and must match [`Quantizer::identity`]. The codec does not encode
//! that identity in every row or silently change the context limit.

use crate::{Result, invalid};

mod fitted_scale;
mod scalar;
mod tables;

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc"
))]
const ORDERED_THREE: Option<bonsai_neon_dot::kv_quant::BoundedOrderedQuantizer> =
    bonsai_neon_dot::kv_quant::BoundedOrderedQuantizer::new(3, &tables::THREE);
#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc"
))]
const ORDERED_FOUR: Option<bonsai_neon_dot::kv_quant::BoundedOrderedQuantizer> =
    bonsai_neon_dot::kv_quant::BoundedOrderedQuantizer::new(4, &tables::FOUR);

#[cfg(test)]
mod tests;

/// Fixed key/value head width supported by this experimental profile.
pub const HEAD_DIM: usize = 256;
const SCALE_BYTES: usize = size_of::<f32>();
const MAX_RECORD_BYTES: usize = SCALE_BYTES + HEAD_DIM / 2;
const ROTATION_PASSES: usize = 3;
const FORMAT_VERSION: u32 = 1;
const FITTED_SCALE_VERSION: u32 = 2;
const COOPTIMIZED_SCALE_VERSION: u32 = 3;

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc"
))]
const MAX_STRIDED_SPAN_BATCH: usize = 64;

fn validate_strided_rows(
    packed_rows: &[u8],
    row_stride: usize,
    head_offset: usize,
    encoded_len: usize,
    count: usize,
) -> Result<()> {
    let end_offset = head_offset
        .checked_add(encoded_len)
        .ok_or_else(|| invalid("KV codec batch offset overflow"))?;
    if row_stride < end_offset {
        return Err(invalid("KV codec batch stride too small"));
    }
    let expected = count
        .checked_mul(row_stride)
        .ok_or_else(|| invalid("KV codec batch byte count overflow"))?;
    if packed_rows.len() != expected {
        return Err(invalid("KV codec batch length mismatch"));
    }
    Ok(())
}

fn validate_value_span_layout<const G: usize>(
    encoded_len: usize,
    spans: &[(&[u8], usize, bool)],
    row_stride: usize,
    head_offset: usize,
    weight_sets: &[&[&[f32]; G]],
) -> Result<usize> {
    let mut total_rows = 0_usize;
    for &(span_bytes, span_rows, _) in spans {
        validate_strided_rows(span_bytes, row_stride, head_offset, encoded_len, span_rows)?;
        total_rows = total_rows
            .checked_add(span_rows)
            .ok_or_else(|| invalid("KV codec batch row count overflow"))?;
    }
    for weights in weight_sets {
        if weights.iter().any(|row| row.len() != total_rows) {
            return Err(invalid("KV codec batch weight length mismatch"));
        }
    }
    Ok(total_rows)
}

fn validate_value_span_rows<const G: usize>(
    quantizer: &Quantizer,
    spans: &[(&[u8], usize, bool)],
    row_stride: usize,
    head_offset: usize,
    weight_sets: &[&[&[f32]; G]],
) -> Result<()> {
    let encoded_len = quantizer.encoded_len();
    let mut token_base = 0_usize;
    for &(span_bytes, span_rows, trusted) in spans {
        for (r, row) in span_bytes.chunks_exact(row_stride).enumerate() {
            let record = &row[head_offset..head_offset + encoded_len];
            let (scale, _codes) = if trusted {
                quantizer.trusted_record(record)?
            } else {
                quantizer.record(record)?
            };
            let token = token_base + r;
            for weights in weight_sets {
                for head_weights in *weights {
                    let weight = head_weights[token];
                    if !weight.is_finite() {
                        return Err(invalid("KV codec weight must be finite"));
                    }
                    if !(weight * scale).is_finite() {
                        return Err(invalid("KV codec weighted scale overflow"));
                    }
                }
            }
        }
        token_base += span_rows;
    }
    Ok(())
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc"
))]
fn validate_untrusted_value_span_rows(
    quantizer: &Quantizer,
    spans: &[(&[u8], usize, bool)],
    row_stride: usize,
    head_offset: usize,
) -> Result<()> {
    let encoded_len = quantizer.encoded_len();
    for &(span_bytes, _, trusted) in spans {
        if !trusted {
            for row in span_bytes.chunks_exact(row_stride) {
                quantizer.record(&row[head_offset..head_offset + encoded_len])?;
            }
        }
    }
    Ok(())
}

/// Packed scalar precision; both key and value precision are explicit policies.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Bits {
    /// Eight symmetric Gaussian reconstruction levels, 96 code bytes per row.
    Three,
    /// Sixteen symmetric Gaussian reconstruction levels, 128 code bytes per row.
    Four,
}

impl Bits {
    /// Number of bits used by each of the 256 scalar codes.
    #[must_use]
    pub const fn bit_width(self) -> u8 {
        match self {
            Self::Three => 3,
            Self::Four => 4,
        }
    }

    const fn levels(self) -> u8 {
        match self {
            Self::Three => 8,
            Self::Four => 16,
        }
    }
}

/// Immutable mathematical and packed-layout identity, independent of CPU ISA.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Identity {
    /// Version binds packing, codebooks, rotation order, scale and arithmetic.
    pub version: u32,
    /// Scalar code precision.
    pub bits: Bits,
    /// `SplitMix64` seed defining all three independent diagonal sign masks.
    pub seed: u64,
}

/// Fixed-size, allocation-free row codec with deterministic rotation identity.
#[derive(Clone)]
pub struct Quantizer {
    identity: Identity,
    negative_signs: [[bool; HEAD_DIM]; ROTATION_PASSES],
    scalar_only: bool,
}

/// A finite rotated query whose immutable borrow spans one attention scan.
pub(crate) struct PreparedQuery<'a> {
    quantizer: &'a Quantizer,
    query: &'a [f32; HEAD_DIM],
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc"
    ))]
    native: Option<bonsai_neon_dot::kv_quant::PreparedQuery<'a>>,
}

impl PreparedQuery<'_> {
    /// Retains per-record validation and result rounding without rescanning the query.
    pub(crate) fn score(&self, packed: &[u8]) -> Result<f32> {
        let record = self.quantizer.record(packed)?;
        self.score_with_record(record)
    }

    /// Scores one already-validated immutable internal page record.
    pub(crate) fn score_trusted(&self, packed: &[u8]) -> Result<f32> {
        let record = self.quantizer.trusted_record(packed)?;
        self.score_with_record(record)
    }

    fn score_with_record(&self, (scale, codes): (f32, &[u8])) -> Result<f32> {
        if scale == 0.0 {
            return Ok(0.0);
        }
        #[cfg(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc"
        ))]
        let unscaled = if let Some(native) = &self.native {
            native
                .dot(codes)
                .ok_or_else(|| invalid("KV codec native dot rejected arithmetic"))?
        } else {
            self.scalar_dot(codes)?
        };
        #[cfg(not(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc"
        )))]
        let unscaled = self.scalar_dot(codes)?;
        let score = unscaled * scale;
        if !score.is_finite() {
            return Err(invalid("KV codec score overflow"));
        }
        Ok(score)
    }

    fn scalar_dot(&self, codes: &[u8]) -> Result<f32> {
        scalar::dot(
            codes,
            self.quantizer.identity.bits.bit_width(),
            self.quantizer.centroids(),
            self.query,
        )
    }
}

/// Finite rotated query group of `G` heads sharing one packed KV head.
pub(crate) struct PreparedQueryGroup<'a, const G: usize> {
    quantizer: &'a Quantizer,
    queries: [&'a [f32; HEAD_DIM]; G],
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc"
    ))]
    native: Option<bonsai_neon_dot::kv_quant::PreparedQueryGroup<'a, G>>,
}

/// Stack-held scanner caching widened binary64 queries and NEON codebook tables
/// once per head-group scan across all KV pages and tail rows.
pub(crate) struct PreparedQueryGroupScanner<'a, const G: usize> {
    quantizer: &'a Quantizer,
    queries: [&'a [f32; HEAD_DIM]; G],
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc"
    ))]
    native: Option<bonsai_neon_dot::kv_quant::PreparedQueryGroupScanner<'a, G>>,
}

impl<'a, const G: usize> PreparedQueryGroup<'a, G> {
    /// Materializes cached widened queries and NEON tables once before scanning KV pages.
    #[cfg_attr(
        not(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc"
        )),
        expect(
            clippy::missing_const_for_fn,
            reason = "Native NEON scanner construction cannot be const when experimental-neon is enabled."
        )
    )]
    pub(crate) fn scanner(&self) -> PreparedQueryGroupScanner<'a, G> {
        PreparedQueryGroupScanner {
            quantizer: self.quantizer,
            queries: self.queries,
            #[cfg(all(
                feature = "experimental-neon",
                target_arch = "aarch64",
                target_os = "windows",
                target_env = "msvc"
            ))]
            native: self
                .native
                .as_ref()
                .map(bonsai_neon_dot::kv_quant::PreparedQueryGroup::scanner),
        }
    }
}

impl<const G: usize> PreparedQueryGroupScanner<'_, G> {
    /// Scores `G` heads from one packed key row while retaining exact per-head
    /// validation and binary32 rounding.
    pub(crate) fn score_group(&self, packed: &[u8]) -> Result<[f32; G]> {
        let record = self.quantizer.record(packed)?;
        self.score_group_with_record(record)
    }

    /// Scores strided packed key records directly into head-major `out[head][token]`.
    pub(crate) fn score_strided_rows(
        &self,
        packed_rows: &[u8],
        row_stride: usize,
        head_offset: usize,
        attn_scale: f32,
        out: &mut [&mut [f32]; G],
    ) -> Result<()> {
        self.score_strided_rows_inner(packed_rows, row_stride, head_offset, false, attn_scale, out)
    }

    /// Scores strided immutable internal page key records directly into head-major `out[head][token]`.
    pub(crate) fn score_strided_rows_trusted(
        &self,
        packed_rows: &[u8],
        row_stride: usize,
        head_offset: usize,
        attn_scale: f32,
        out: &mut [&mut [f32]; G],
    ) -> Result<()> {
        self.score_strided_rows_inner(packed_rows, row_stride, head_offset, true, attn_scale, out)
    }

    fn score_strided_rows_inner(
        &self,
        packed_rows: &[u8],
        row_stride: usize,
        head_offset: usize,
        trusted: bool,
        attn_scale: f32,
        out: &mut [&mut [f32]; G],
    ) -> Result<()> {
        let row_count = out[0].len();
        if out.iter().any(|row| row.len() != row_count) {
            return Err(invalid("KV codec batch output length mismatch"));
        }
        let encoded_len = self.quantizer.encoded_len();
        validate_strided_rows(packed_rows, row_stride, head_offset, encoded_len, row_count)?;
        if row_count == 0 {
            return Ok(());
        }
        if !trusted {
            for row in packed_rows.chunks_exact(row_stride) {
                self.quantizer
                    .record(&row[head_offset..head_offset + encoded_len])?;
            }
        }
        #[cfg(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc"
        ))]
        if let Some(native) = &self.native {
            let span = bonsai_neon_dot::kv_quant::StridedRecordSpan {
                packed_rows,
                row_stride,
                scale_offset: head_offset,
                code_offset: head_offset + SCALE_BYTES,
                rows: row_count,
            };
            if !native.score_strided_records(span, attn_scale, out) {
                return Err(invalid("KV codec native dot rejected arithmetic"));
            }
            return Ok(());
        }
        for (row_idx, row) in packed_rows.chunks_exact(row_stride).enumerate() {
            let (scale, codes) = self
                .quantizer
                .trusted_record(&row[head_offset..head_offset + encoded_len])?;
            if scale == 0.0 {
                let zero_scaled = 0.0_f32 * attn_scale;
                for head_out in out.iter_mut() {
                    head_out[row_idx] = zero_scaled;
                }
            } else {
                let unscaled = self.scalar_dots(codes)?;
                let scaled = scale_dots(unscaled, scale)?;
                for (head_out, score) in out.iter_mut().zip(scaled) {
                    head_out[row_idx] = score * attn_scale;
                }
            }
        }
        Ok(())
    }

    fn score_group_with_record(&self, (scale, codes): (f32, &[u8])) -> Result<[f32; G]> {
        if scale == 0.0 {
            return Ok([0.0; G]);
        }
        #[cfg(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc"
        ))]
        let unscaled = if let Some(native) = &self.native {
            let dots = native.dot(codes);
            let mut out = [0.0; G];
            for (dst, maybe) in out.iter_mut().zip(dots) {
                *dst = maybe.ok_or_else(|| invalid("KV codec native dot rejected arithmetic"))?;
            }
            out
        } else {
            self.scalar_dots(codes)?
        };
        #[cfg(not(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc"
        )))]
        let unscaled = self.scalar_dots(codes)?;
        scale_dots(unscaled, scale)
    }

    fn scalar_dots(&self, codes: &[u8]) -> Result<[f32; G]> {
        let [dots] = scalar::dot_groups(
            codes,
            self.quantizer.identity.bits.bit_width(),
            self.quantizer.centroids(),
            [self.queries],
        )?;
        Ok(dots)
    }
}

/// Paired finite rotated query groups for two consecutive tokens sharing one KV head.
pub(crate) struct PreparedQueryPair<'a, const G: usize> {
    quantizer: &'a Quantizer,
    queries: [[&'a [f32; HEAD_DIM]; G]; 2],
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc"
    ))]
    native: Option<bonsai_neon_dot::kv_quant::PreparedQueryPair<'a, G>>,
}

/// Stack-held scanner caching widened binary64 query pairs and NEON codebook tables
/// once per 2-token head-group scan across all KV pages and tail rows.
pub(crate) struct PreparedQueryPairScanner<'a, const G: usize> {
    quantizer: &'a Quantizer,
    queries: [[&'a [f32; HEAD_DIM]; G]; 2],
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc"
    ))]
    native: Option<bonsai_neon_dot::kv_quant::PreparedQueryPairScanner<'a, G>>,
}

impl<'a, const G: usize> PreparedQueryPair<'a, G> {
    /// Materializes cached widened query pairs and NEON tables once before scanning KV pages.
    #[cfg_attr(
        not(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc"
        )),
        expect(
            clippy::missing_const_for_fn,
            reason = "Native NEON scanner construction cannot be const when experimental-neon is enabled."
        )
    )]
    pub(crate) fn scanner(&self) -> PreparedQueryPairScanner<'a, G> {
        PreparedQueryPairScanner {
            quantizer: self.quantizer,
            queries: self.queries,
            #[cfg(all(
                feature = "experimental-neon",
                target_arch = "aarch64",
                target_os = "windows",
                target_env = "msvc"
            ))]
            native: self
                .native
                .as_ref()
                .map(bonsai_neon_dot::kv_quant::PreparedQueryPair::scanner),
        }
    }
}

impl<const G: usize> PreparedQueryPairScanner<'_, G> {
    /// Scores both token query groups (`2 * G` heads) from one packed key row.
    pub(crate) fn score_pair(&self, packed: &[u8]) -> Result<([f32; G], [f32; G])> {
        let record = self.quantizer.record(packed)?;
        self.score_pair_with_record(record)
    }

    /// Scores strided packed key records directly into head-major `out0` and `out1`.
    pub(crate) fn score_strided_rows(
        &self,
        packed_rows: &[u8],
        row_stride: usize,
        head_offset: usize,
        attn_scales: [f32; 2],
        out0: &mut [&mut [f32]; G],
        out1: &mut [&mut [f32]; G],
    ) -> Result<()> {
        self.score_strided_rows_inner(
            packed_rows,
            row_stride,
            head_offset,
            false,
            attn_scales,
            out0,
            out1,
        )
    }

    /// Scores strided immutable internal page key records directly into head-major `out0` and `out1`.
    pub(crate) fn score_strided_rows_trusted(
        &self,
        packed_rows: &[u8],
        row_stride: usize,
        head_offset: usize,
        attn_scales: [f32; 2],
        out0: &mut [&mut [f32]; G],
        out1: &mut [&mut [f32]; G],
    ) -> Result<()> {
        self.score_strided_rows_inner(
            packed_rows,
            row_stride,
            head_offset,
            true,
            attn_scales,
            out0,
            out1,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Shared strided pair scoring path keeps trusted and untrusted validation explicit."
    )]
    fn score_strided_rows_inner(
        &self,
        packed_rows: &[u8],
        row_stride: usize,
        head_offset: usize,
        trusted: bool,
        attn_scales: [f32; 2],
        out0: &mut [&mut [f32]; G],
        out1: &mut [&mut [f32]; G],
    ) -> Result<()> {
        let row_count = out0[0].len();
        if out0.iter().any(|row| row.len() != row_count)
            || out1.iter().any(|row| row.len() != row_count)
        {
            return Err(invalid("KV codec batch output length mismatch"));
        }
        let encoded_len = self.quantizer.encoded_len();
        validate_strided_rows(packed_rows, row_stride, head_offset, encoded_len, row_count)?;
        if row_count == 0 {
            return Ok(());
        }
        if !trusted {
            for row in packed_rows.chunks_exact(row_stride) {
                self.quantizer
                    .record(&row[head_offset..head_offset + encoded_len])?;
            }
        }
        #[cfg(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc"
        ))]
        if let Some(native) = &self.native {
            let span = bonsai_neon_dot::kv_quant::StridedRecordSpan {
                packed_rows,
                row_stride,
                scale_offset: head_offset,
                code_offset: head_offset + SCALE_BYTES,
                rows: row_count,
            };
            if !native.score_strided_records(span, attn_scales, out0, out1) {
                return Err(invalid("KV codec native dot rejected arithmetic"));
            }
            return Ok(());
        }
        for (row_idx, row) in packed_rows.chunks_exact(row_stride).enumerate() {
            let (scale, codes) = self
                .quantizer
                .trusted_record(&row[head_offset..head_offset + encoded_len])?;
            if scale == 0.0 {
                let z0 = 0.0_f32 * attn_scales[0];
                let z1 = 0.0_f32 * attn_scales[1];
                for head_out in out0.iter_mut() {
                    head_out[row_idx] = z0;
                }
                for head_out in out1.iter_mut() {
                    head_out[row_idx] = z1;
                }
            } else {
                let [scaled0, scaled1] = scalar::dot_groups_then(
                    codes,
                    self.quantizer.identity.bits.bit_width(),
                    self.quantizer.centroids(),
                    self.queries,
                    |dots| scale_dots(dots, scale),
                )?;
                for (head_out, score) in out0.iter_mut().zip(scaled0) {
                    head_out[row_idx] = score * attn_scales[0];
                }
                for (head_out, score) in out1.iter_mut().zip(scaled1) {
                    head_out[row_idx] = score * attn_scales[1];
                }
            }
        }
        Ok(())
    }

    fn score_pair_with_record(&self, (scale, codes): (f32, &[u8])) -> Result<([f32; G], [f32; G])> {
        if scale == 0.0 {
            return Ok(([0.0; G], [0.0; G]));
        }
        #[cfg(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc"
        ))]
        let (unscaled0, unscaled1) = if let Some(native) = &self.native {
            let (dots0, dots1) = native.dot_both(codes);
            let mut out0 = [0.0; G];
            let mut out1 = [0.0; G];
            for (dst, maybe) in out0.iter_mut().zip(dots0) {
                *dst = maybe.ok_or_else(|| invalid("KV codec native dot rejected arithmetic"))?;
            }
            for (dst, maybe) in out1.iter_mut().zip(dots1) {
                *dst = maybe.ok_or_else(|| invalid("KV codec native dot rejected arithmetic"))?;
            }
            (out0, out1)
        } else {
            self.scalar_pair_dots(codes)?
        };
        #[cfg(not(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc"
        )))]
        let (unscaled0, unscaled1) = self.scalar_pair_dots(codes)?;
        Ok((scale_dots(unscaled0, scale)?, scale_dots(unscaled1, scale)?))
    }

    /// Scores only the second token's `G` heads from its own packed key row.
    pub(crate) fn score_second(&self, packed: &[u8]) -> Result<[f32; G]> {
        let (scale, codes) = self.quantizer.record(packed)?;
        if scale == 0.0 {
            return Ok([0.0; G]);
        }
        #[cfg(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc"
        ))]
        let unscaled = if let Some(native) = &self.native {
            let dots = native.dot_second(codes);
            let mut out = [0.0; G];
            for (dst, maybe) in out.iter_mut().zip(dots) {
                *dst = maybe.ok_or_else(|| invalid("KV codec native dot rejected arithmetic"))?;
            }
            out
        } else {
            self.scalar_dots(codes, 1)?
        };
        #[cfg(not(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc"
        )))]
        let unscaled = self.scalar_dots(codes, 1)?;
        scale_dots(unscaled, scale)
    }

    fn scalar_dots(&self, codes: &[u8], token: usize) -> Result<[f32; G]> {
        let [dots] = scalar::dot_groups(
            codes,
            self.quantizer.identity.bits.bit_width(),
            self.quantizer.centroids(),
            [self.queries[token]],
        )?;
        Ok(dots)
    }

    fn scalar_pair_dots(&self, codes: &[u8]) -> Result<([f32; G], [f32; G])> {
        let pair = scalar::dot_groups(
            codes,
            self.quantizer.identity.bits.bit_width(),
            self.quantizer.centroids(),
            self.queries,
        )?;
        Ok(pair.into())
    }
}

fn scale_dots<const G: usize>(unscaled: [f32; G], scale: f32) -> Result<[f32; G]> {
    let mut scores = [0.0; G];
    for (dst, value) in scores.iter_mut().zip(unscaled) {
        let scaled = value * scale;
        if !scaled.is_finite() {
            return Err(invalid("KV codec score overflow"));
        }
        *dst = scaled;
    }
    Ok(scores)
}

enum GroupPairAccumulatorState<const G: usize> {
    Scalar([[[f32; HEAD_DIM]; G]; 2]),
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc"
    ))]
    Native(bonsai_neon_dot::kv_quant::ValueGroupPairAccumulator<'static, G>),
}

/// Exclusive grouped value sums for two consecutive tokens sharing one KV head.
pub(crate) struct ValueGroupPairAccumulator<'a, const G: usize> {
    quantizer: &'a Quantizer,
    state: GroupPairAccumulatorState<G>,
    failed: bool,
}

impl<const G: usize> ValueGroupPairAccumulator<'_, G> {
    /// Accumulates the second token's own packed value row across its `G` heads.
    pub(crate) fn accumulate_second(&mut self, packed: &[u8], weights1: [f32; G]) -> Result<()> {
        if self.failed {
            return Err(invalid("KV codec accumulation already failed"));
        }
        let result = self.append_second(packed, weights1);
        self.failed = result.is_err();
        result
    }

    fn append_second(&mut self, packed: &[u8], weights1: [f32; G]) -> Result<()> {
        if weights1.iter().any(|weight| !weight.is_finite()) {
            return Err(invalid("KV codec weight must be finite"));
        }
        let (scale, codes) = self.quantizer.record(packed)?;
        let mut weighted_scales = [0.0; G];
        let mut any_nonzero = false;
        for (dst, weight) in weighted_scales.iter_mut().zip(weights1) {
            let weighted = weight * scale;
            if !weighted.is_finite() {
                return Err(invalid("KV codec weighted scale overflow"));
            }
            if weighted != 0.0 {
                any_nonzero = true;
            }
            *dst = weighted;
        }
        if !any_nonzero {
            return Ok(());
        }
        match &mut self.state {
            GroupPairAccumulatorState::Scalar(outputs) => {
                let bits = self.quantizer.identity.bits.bit_width();
                let centroids = self.quantizer.centroids();
                for (output, &weighted_scale) in outputs[1].iter_mut().zip(&weighted_scales) {
                    if weighted_scale != 0.0 {
                        scalar::accumulate_in_place(
                            codes,
                            bits,
                            centroids,
                            weighted_scale,
                            output,
                        )?;
                    }
                }
                Ok(())
            }
            #[cfg(all(
                feature = "experimental-neon",
                target_arch = "aarch64",
                target_os = "windows",
                target_env = "msvc"
            ))]
            GroupPairAccumulatorState::Native(acc) => {
                let ok = acc.accumulate_second(codes, weighted_scales);
                if ok.iter().all(|&head_ok| head_ok) {
                    Ok(())
                } else {
                    Err(invalid("KV codec native accumulation rejected arithmetic"))
                }
            }
        }
    }

    /// Accumulates multiple strided KV spans directly from head-major `score_rows0` and
    /// `score_rows1` without copying packed records or transposing weights.
    pub(crate) fn accumulate_strided_spans(
        &mut self,
        spans: &[(&[u8], usize, bool)],
        row_stride: usize,
        head_offset: usize,
        score_rows0: [&[f32]; G],
        score_rows1: [&[f32]; G],
    ) -> Result<()> {
        if self.failed {
            return Err(invalid("KV codec accumulation already failed"));
        }
        let result = self.accumulate_strided_spans_inner(
            spans,
            row_stride,
            head_offset,
            score_rows0,
            score_rows1,
        );
        self.failed = result.is_err();
        result
    }

    fn accumulate_strided_spans_inner(
        &mut self,
        spans: &[(&[u8], usize, bool)],
        row_stride: usize,
        head_offset: usize,
        score_rows0: [&[f32]; G],
        score_rows1: [&[f32]; G],
    ) -> Result<()> {
        let encoded_len = self.quantizer.encoded_len();
        let total = validate_value_span_layout(
            encoded_len,
            spans,
            row_stride,
            head_offset,
            &[&score_rows0, &score_rows1],
        )?;
        if total == 0 {
            return Ok(());
        }
        match &mut self.state {
            GroupPairAccumulatorState::Scalar(outputs) => {
                validate_value_span_rows(
                    self.quantizer,
                    spans,
                    row_stride,
                    head_offset,
                    &[&score_rows0, &score_rows1],
                )?;
                let bits = self.quantizer.identity.bits.bit_width();
                let centroids = self.quantizer.centroids();
                let mut token_base = 0_usize;
                for &(span_bytes, span_rows, _) in spans {
                    for (r, row) in span_bytes.chunks_exact(row_stride).enumerate() {
                        let (scale, codes) = self
                            .quantizer
                            .trusted_record(&row[head_offset..head_offset + encoded_len])?;
                        if scale == 0.0 {
                            continue;
                        }
                        let token = token_base + r;
                        for (output, weights) in outputs[0].iter_mut().zip(&score_rows0) {
                            let ws = weights[token] * scale;
                            if ws != 0.0 {
                                scalar::accumulate_in_place(codes, bits, centroids, ws, output)?;
                            }
                        }
                        for (output, weights) in outputs[1].iter_mut().zip(&score_rows1) {
                            let ws = weights[token] * scale;
                            if ws != 0.0 {
                                scalar::accumulate_in_place(codes, bits, centroids, ws, output)?;
                            }
                        }
                    }
                    token_base += span_rows;
                }
            }
            #[cfg(all(
                feature = "experimental-neon",
                target_arch = "aarch64",
                target_os = "windows",
                target_env = "msvc"
            ))]
            GroupPairAccumulatorState::Native(acc) => {
                validate_untrusted_value_span_rows(self.quantizer, spans, row_stride, head_offset)?;
                let mut token_base = 0_usize;
                for span_chunk in spans.chunks(MAX_STRIDED_SPAN_BATCH) {
                    let mut neon_spans = [bonsai_neon_dot::kv_quant::StridedRecordSpan {
                        packed_rows: &[],
                        row_stride,
                        scale_offset: head_offset,
                        code_offset: head_offset + SCALE_BYTES,
                        rows: 0,
                    }; MAX_STRIDED_SPAN_BATCH];
                    let mut chunk_rows = 0_usize;
                    for (dst, &(span_bytes, span_rows, _)) in neon_spans.iter_mut().zip(span_chunk)
                    {
                        dst.packed_rows = span_bytes;
                        dst.rows = span_rows;
                        chunk_rows += span_rows;
                    }
                    let w0_slice: [&[f32]; G] = std::array::from_fn(|head| {
                        &score_rows0[head][token_base..token_base + chunk_rows]
                    });
                    let w1_slice: [&[f32]; G] = std::array::from_fn(|head| {
                        &score_rows1[head][token_base..token_base + chunk_rows]
                    });
                    if !acc.accumulate_strided_record_spans(
                        &neon_spans[..span_chunk.len()],
                        w0_slice,
                        w1_slice,
                    ) {
                        return Err(invalid("KV codec native accumulation rejected arithmetic"));
                    }
                    token_base += chunk_rows;
                }
            }
        }
        Ok(())
    }

    /// Publishes both token groups' `G` accumulated output rows if every append succeeded.
    pub(crate) fn finish(self) -> Result<[[[f32; HEAD_DIM]; G]; 2]> {
        if self.failed {
            return Err(invalid("KV codec accumulation already failed"));
        }
        match self.state {
            GroupPairAccumulatorState::Scalar(outputs) => Ok(outputs),
            #[cfg(all(
                feature = "experimental-neon",
                target_arch = "aarch64",
                target_os = "windows",
                target_env = "msvc"
            ))]
            GroupPairAccumulatorState::Native(acc) => {
                let finished = acc.finish();
                let mut out = [[[0.0; HEAD_DIM]; G]; 2];
                for (dst_token, src_token) in out.iter_mut().zip(finished) {
                    for (dst, maybe) in dst_token.iter_mut().zip(src_token) {
                        *dst = maybe.ok_or_else(|| {
                            invalid("KV codec native accumulation rejected arithmetic")
                        })?;
                    }
                }
                Ok(out)
            }
        }
    }
}

enum GroupAccumulatorState<const G: usize> {
    Scalar([[f32; HEAD_DIM]; G]),
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc"
    ))]
    Native(bonsai_neon_dot::kv_quant::ValueGroupAccumulator<'static, G>),
}

/// Exclusive grouped value sums for `G` query heads reading each packed value row once.
pub(crate) struct ValueGroupAccumulator<'a, const G: usize> {
    quantizer: &'a Quantizer,
    state: GroupAccumulatorState<G>,
    failed: bool,
}

impl<const G: usize> ValueGroupAccumulator<'_, G> {
    /// Accumulates multiple strided KV spans directly from head-major `score_rows`
    /// without copying packed records or transposing weights.
    pub(crate) fn accumulate_strided_spans(
        &mut self,
        spans: &[(&[u8], usize, bool)],
        row_stride: usize,
        head_offset: usize,
        score_rows: [&[f32]; G],
    ) -> Result<()> {
        if self.failed {
            return Err(invalid("KV codec accumulation already failed"));
        }
        let result =
            self.accumulate_strided_spans_inner(spans, row_stride, head_offset, score_rows);
        self.failed = result.is_err();
        result
    }

    fn accumulate_strided_spans_inner(
        &mut self,
        spans: &[(&[u8], usize, bool)],
        row_stride: usize,
        head_offset: usize,
        score_rows: [&[f32]; G],
    ) -> Result<()> {
        let encoded_len = self.quantizer.encoded_len();
        let total_rows = validate_value_span_layout(
            encoded_len,
            spans,
            row_stride,
            head_offset,
            &[&score_rows],
        )?;
        if total_rows == 0 {
            return Ok(());
        }
        match &mut self.state {
            GroupAccumulatorState::Scalar(outputs) => {
                validate_value_span_rows(
                    self.quantizer,
                    spans,
                    row_stride,
                    head_offset,
                    &[&score_rows],
                )?;
                let bits = self.quantizer.identity.bits.bit_width();
                let centroids = self.quantizer.centroids();
                let mut token_base = 0_usize;
                for &(span_bytes, span_rows, _) in spans {
                    for (r, row) in span_bytes.chunks_exact(row_stride).enumerate() {
                        let (scale, codes) = self
                            .quantizer
                            .trusted_record(&row[head_offset..head_offset + encoded_len])?;
                        if scale == 0.0 {
                            continue;
                        }
                        let token = token_base + r;
                        for (output, weights) in outputs.iter_mut().zip(&score_rows) {
                            let ws = weights[token] * scale;
                            if ws != 0.0 {
                                scalar::accumulate_in_place(codes, bits, centroids, ws, output)?;
                            }
                        }
                    }
                    token_base += span_rows;
                }
            }
            #[cfg(all(
                feature = "experimental-neon",
                target_arch = "aarch64",
                target_os = "windows",
                target_env = "msvc"
            ))]
            GroupAccumulatorState::Native(acc) => {
                validate_untrusted_value_span_rows(self.quantizer, spans, row_stride, head_offset)?;
                let mut token_base = 0_usize;
                for span_chunk in spans.chunks(MAX_STRIDED_SPAN_BATCH) {
                    let mut neon_spans = [bonsai_neon_dot::kv_quant::StridedRecordSpan {
                        packed_rows: &[],
                        row_stride,
                        scale_offset: head_offset,
                        code_offset: head_offset + SCALE_BYTES,
                        rows: 0,
                    }; MAX_STRIDED_SPAN_BATCH];
                    let mut chunk_rows = 0_usize;
                    for (dst, &(span_bytes, span_rows, _)) in neon_spans.iter_mut().zip(span_chunk)
                    {
                        dst.packed_rows = span_bytes;
                        dst.rows = span_rows;
                        chunk_rows += span_rows;
                    }
                    let w_slice: [&[f32]; G] = std::array::from_fn(|head| {
                        &score_rows[head][token_base..token_base + chunk_rows]
                    });
                    if !acc
                        .accumulate_strided_record_spans(&neon_spans[..span_chunk.len()], w_slice)
                    {
                        return Err(invalid("KV codec native accumulation rejected arithmetic"));
                    }
                    token_base += chunk_rows;
                }
            }
        }
        Ok(())
    }

    /// Publishes all `G` accumulated output rows if every append succeeded.
    pub(crate) fn finish(self) -> Result<[[f32; HEAD_DIM]; G]> {
        if self.failed {
            return Err(invalid("KV codec accumulation already failed"));
        }
        match self.state {
            GroupAccumulatorState::Scalar(outputs) => Ok(outputs),
            #[cfg(all(
                feature = "experimental-neon",
                target_arch = "aarch64",
                target_os = "windows",
                target_env = "msvc"
            ))]
            GroupAccumulatorState::Native(acc) => {
                let finished = acc.finish();
                let mut out = [[0.0; HEAD_DIM]; G];
                for (dst, maybe) in out.iter_mut().zip(finished) {
                    *dst = maybe.ok_or_else(|| {
                        invalid("KV codec native accumulation rejected arithmetic")
                    })?;
                }
                Ok(out)
            }
        }
    }
}

enum AccumulatorState {
    Scalar([f32; HEAD_DIM]),
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc"
    ))]
    Native(bonsai_neon_dot::kv_quant::ValueAccumulator<'static>),
}

/// Owns a provisional finite sum, so prior successful rows need no input rescan.
pub(crate) struct ValueAccumulator<'a> {
    quantizer: &'a Quantizer,
    state: AccumulatorState,
    failed: bool,
}

impl ValueAccumulator<'_> {
    /// Each row still checks its record, weight and resulting finite sum.
    pub(crate) fn accumulate(&mut self, packed: &[u8], weight: f32) -> Result<()> {
        if self.failed {
            return Err(invalid("KV codec accumulation already failed"));
        }
        let result = self
            .quantizer
            .record(packed)
            .and_then(|rec| self.append_with_record(rec, weight));
        self.failed = result.is_err();
        result
    }

    /// Accumulates one already-validated immutable internal page value row.
    pub(crate) fn accumulate_trusted(&mut self, packed: &[u8], weight: f32) -> Result<()> {
        if self.failed {
            return Err(invalid("KV codec accumulation already failed"));
        }
        let result = self
            .quantizer
            .trusted_record(packed)
            .and_then(|rec| self.append_with_record(rec, weight));
        self.failed = result.is_err();
        result
    }

    fn append_with_record(&mut self, (scale, codes): (f32, &[u8]), weight: f32) -> Result<()> {
        if !weight.is_finite() {
            return Err(invalid("KV codec weight must be finite"));
        }
        let weighted_scale = weight * scale;
        if !weighted_scale.is_finite() {
            return Err(invalid("KV codec weighted scale overflow"));
        }
        // This private sum starts at +0 and uses separate binary32 products
        // and additions. Adding finite binary32 operands cannot underflow an
        // exact nonzero sum below the smallest subnormal; exact cancellation
        // produces +0. Thus no successful append can leave a -0 coordinate.
        // Adding either signed zero is consequently bit-preserving, including
        // when weight * scale underflows. Keep all record/weight/scale checks
        // above this shortcut; a zero probability cannot hide malformed rows.
        // Public accumulate accepts caller-owned -0 and retains its full path.
        if weighted_scale == 0.0 {
            return Ok(());
        }
        match &mut self.state {
            AccumulatorState::Scalar(output) => scalar::accumulate_in_place(
                codes,
                self.quantizer.identity.bits.bit_width(),
                self.quantizer.centroids(),
                weighted_scale,
                output,
            ),
            #[cfg(all(
                feature = "experimental-neon",
                target_arch = "aarch64",
                target_os = "windows",
                target_env = "msvc"
            ))]
            AccumulatorState::Native(output) => {
                if output.accumulate(codes, weighted_scale) {
                    Ok(())
                } else {
                    Err(invalid("KV codec native accumulation rejected arithmetic"))
                }
            }
        }
    }

    /// Failure is sticky; no intermediate or invalid sum can be published.
    pub(crate) fn finish(self) -> Result<[f32; HEAD_DIM]> {
        if self.failed {
            return Err(invalid("KV codec accumulation already failed"));
        }
        match self.state {
            AccumulatorState::Scalar(output) => Ok(output),
            #[cfg(all(
                feature = "experimental-neon",
                target_arch = "aarch64",
                target_os = "windows",
                target_env = "msvc"
            ))]
            AccumulatorState::Native(output) => output
                .finish()
                .ok_or_else(|| invalid("KV codec native accumulation rejected arithmetic")),
        }
    }
}

impl Quantizer {
    /// Construct a codec, using native helpers when compiled for Windows ARM64.
    #[must_use]
    pub fn new(bits: Bits, seed: u64) -> Self {
        let mut stream = seed;
        let mut negative_signs = [[false; HEAD_DIM]; ROTATION_PASSES];
        for pass in &mut negative_signs {
            for sign in pass {
                *sign = scalar::splitmix64(&mut stream) & 1 != 0;
            }
        }
        Self {
            identity: Identity {
                version: FORMAT_VERSION,
                bits,
                seed,
            },
            negative_signs,
            scalar_only: false,
        }
    }

    /// Construct the canonical scalar reference, even on a native ARM64 target.
    #[must_use]
    pub fn scalar(bits: Bits, seed: u64) -> Self {
        Self {
            scalar_only: true,
            ..Self::new(bits, seed)
        }
    }

    /// Select version 2's guarded least-squares scale for fixed scalar codes.
    ///
    /// Packing, rotation and decoding are unchanged. Only encoding fits the
    /// scale; owners must bind this different numerical identity to their cache.
    /// The guard measures rotated reconstruction, not attention or answer quality.
    #[must_use]
    pub const fn with_fitted_scale(mut self) -> Self {
        self.identity.version = FITTED_SCALE_VERSION;
        self
    }

    /// Select version 3's two-step co-optimized least-squares scale and codes.
    ///
    /// Alternates least-squares scale fitting and codebook re-quantization
    /// under a strict binary64 rotated-reconstruction error guard while keeping
    /// the identical packed layout and reader arithmetic.
    #[must_use]
    pub const fn with_cooptimized_scale(mut self) -> Self {
        self.identity.version = COOPTIMIZED_SCALE_VERSION;
        self
    }

    /// Mathematical and wire identity; scalar and native paths share it.
    #[must_use]
    pub const fn identity(&self) -> Identity {
        self.identity
    }

    /// Whether this instance selects the compiled Windows ARM64 native helpers.
    #[must_use]
    pub const fn uses_neon(&self) -> bool {
        cfg!(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc"
        )) && !self.scalar_only
    }

    /// Exact record length: 100 bytes at three bits, 132 bytes at four bits.
    #[must_use]
    pub const fn encoded_len(&self) -> usize {
        match self.identity.bits {
            Bits::Three => 100,
            Bits::Four => 132,
        }
    }

    /// Rotate one finite row, without quantization or normalization of its norm.
    ///
    /// # Errors
    /// Rejects non-256 lengths, nonfinite input and nonfinite arithmetic. `out`
    /// is unchanged on failure, including intermediate transform overflow.
    pub fn rotate(&self, input: &[f32], out: &mut [f32; HEAD_DIM]) -> Result<()> {
        let mut row = finite_row(input)?;
        self.forward(&mut row)?;
        *out = row;
        Ok(())
    }

    /// Rotate a query directly in attention scratch that is discarded on failure.
    pub(crate) fn rotate_attention_scratch(
        &self,
        input: &[f32],
        scratch: &mut [f32; HEAD_DIM],
    ) -> Result<()> {
        let row: &[f32; HEAD_DIM] = input
            .try_into()
            .map_err(|_| invalid("KV codec requires exactly 256 channels"))?;
        // The native first butterfly pass rejects nonfinite inputs while
        // writing disposable scratch; only the scalar path needs its scan.
        if !self.uses_neon() {
            finite_values(row)?;
        }
        *scratch = *row;
        self.forward(scratch)
    }

    /// Restore the original basis of one finite rotated row in place.
    ///
    /// # Errors
    /// Rejects nonfinite input or arithmetic; the row is unchanged on failure.
    pub fn inverse(&self, inout: &mut [f32; HEAD_DIM]) -> Result<()> {
        let mut row = finite_row(inout)?;
        self.inverse_row(&mut row)?;
        *inout = row;
        Ok(())
    }

    /// Transform a provisional attention value before the caller publishes its output.
    pub(crate) fn inverse_attention_scratch(&self, scratch: &mut [f32; HEAD_DIM]) -> Result<()> {
        if !self.uses_neon() {
            finite_values(scratch)?;
        }
        self.inverse_row(scratch)
    }

    fn inverse_row(&self, row: &mut [f32; HEAD_DIM]) -> Result<()> {
        #[cfg(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc"
        ))]
        if !self.scalar_only {
            return native_rotation(row, &self.negative_signs, true);
        }
        for signs in self.negative_signs.iter().rev() {
            scalar::hadamard(row)?;
            for (value, sign) in row.iter_mut().zip(signs) {
                *value *= if *sign { -1.0 } else { 1.0 };
            }
        }
        Ok(())
    }

    /// Encode a complete row into an exactly sized, caller-owned packed record.
    ///
    /// A finite all-zero row produces scale `+0` and all-zero codes. For nonzero
    /// rows normalization uses the binary32-rounded Euclidean norm divided by
    /// 16, including for subnormals. Version 1 stores that norm scale unchanged.
    /// Version 2 keeps the same codes and fits the stored scale, accepting only
    /// a finite positive candidate with strictly lower rotated squared error
    /// after binary32 reconstruction products. Otherwise it keeps the norm scale.
    ///
    /// # Errors
    /// Rejects incorrect lengths, nonfinite input, a nonzero row whose scale
    /// underflows to zero, or nonfinite arithmetic. `out` is unchanged on error.
    pub fn encode(&self, input: &[f32], out: &mut [u8]) -> Result<()> {
        if out.len() != self.encoded_len() {
            return Err(invalid("KV codec record length mismatch"));
        }
        let mut row: [f32; HEAD_DIM] = input
            .try_into()
            .map_err(|_| invalid("KV codec requires exactly 256 channels"))?;
        // Retain the exact sequential binary64 FMA order. Any nonfinite
        // input produces nonfinite squared_norm (all squares are >= 0 or NaN),
        // while 256 finite binary32 squares stay well below f64::MAX.
        let mut squared_norm = 0.0_f64;
        for &value in &row {
            squared_norm = f64::from(value).mul_add(f64::from(value), squared_norm);
        }
        if !squared_norm.is_finite() {
            return Err(invalid("KV codec row must contain only finite values"));
        }
        let mut record = [0_u8; MAX_RECORD_BYTES];
        if squared_norm == 0.0 {
            out.copy_from_slice(&record[..self.encoded_len()]);
            return Ok(());
        }
        let scale = scalar::checked_f32(squared_norm.sqrt() / 16.0)?;
        if scale == 0.0 {
            return Err(invalid("nonzero KV row scale underflows"));
        }
        #[cfg(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc"
        ))]
        if self.scalar_only {
            for value in &mut row {
                *value = scalar::checked_f32(f64::from(*value) / f64::from(scale))?;
            }
        } else if !bonsai_neon_dot::kv_quant::normalize(&mut row, scale) {
            return Err(invalid("KV codec binary32 arithmetic overflow"));
        }
        #[cfg(not(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc"
        )))]
        for value in &mut row {
            *value = scalar::checked_f32(f64::from(*value) / f64::from(scale))?;
        }
        self.forward(&mut row)?;
        let codes = &mut record[SCALE_BYTES..self.encoded_len()];
        let centroids = self.centroids();
        let levels = self.identity.bits.levels();
        let bit_width = self.identity.bits.bit_width();
        #[cfg(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc"
        ))]
        let native_packed = !self.scalar_only
            && centroids[..usize::from(levels)]
                .iter()
                .all(|&centroid| (scale * centroid).is_finite())
            && (match self.identity.bits {
                Bits::Three => ORDERED_THREE,
                Bits::Four => ORDERED_FOUR,
            }
            .is_some_and(|prepared| prepared.quantize_pack(&row, codes))
                || bonsai_neon_dot::kv_quant::quantize_pack(&row, bit_width, centroids, codes));
        #[cfg(not(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc"
        )))]
        let native_packed = false;
        if !native_packed {
            // Preserve the explicit scalar codec's exhaustive nearest-code control;
            // ordinary encoding uses the same rounded-distance rule over the
            // immutable, strictly ordered active codebook.
            for (index, &value) in row.iter().enumerate() {
                let code = if self.scalar_only {
                    scalar::nearest(value, centroids, levels)
                } else {
                    scalar::nearest_ordered(value, centroids, levels)
                };
                if !(scale * centroids[usize::from(code)]).is_finite() {
                    return Err(invalid("KV codec reconstructed coordinate overflow"));
                }
                scalar::write_code(codes, bit_width, index, code);
            }
        }
        let scale = self.fit_scale_after_pack(&row, codes, centroids, scale);
        record[..SCALE_BYTES].copy_from_slice(&scale.to_le_bytes());
        out.copy_from_slice(&record[..self.encoded_len()]);
        Ok(())
    }

    fn fit_scale_after_pack(
        &self,
        row: &[f32; HEAD_DIM],
        codes: &mut [u8],
        centroids: &[f32; 16],
        scale: f32,
    ) -> f32 {
        match self.identity.version {
            FITTED_SCALE_VERSION => fitted_scale::select_with_mode(
                row,
                codes,
                self.identity.bits,
                centroids,
                scale,
                self.scalar_only,
            ),
            COOPTIMIZED_SCALE_VERSION => fitted_scale::cooptimize(
                row,
                codes,
                self.identity.bits,
                centroids,
                scale,
                self.scalar_only,
            ),
            _ => scale,
        }
    }

    /// Dot a full-precision, already rotated query with one packed key row.
    ///
    /// Four binary64 lanes accumulate binary32 products, reduce in fixed order,
    /// round to binary32, then apply the record scale. Native helpers preserve
    /// that ordering; this is deliberately not a fused multiply-add contract.
    ///
    /// # Errors
    /// Rejects malformed records, nonfinite queries and nonfinite arithmetic.
    pub fn score(&self, rotated_query: &[f32; HEAD_DIM], packed: &[u8]) -> Result<f32> {
        self.prepare_query(rotated_query)?.score(packed)
    }

    /// Checks an immutable rotated query once before scanning packed history.
    pub(crate) fn prepare_query<'a>(
        &'a self,
        query: &'a [f32; HEAD_DIM],
    ) -> Result<PreparedQuery<'a>> {
        #[cfg(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc"
        ))]
        let native = if self.scalar_only {
            finite_values(query)?;
            None
        } else {
            Some(
                bonsai_neon_dot::kv_quant::PreparedQuery::new(
                    self.identity.bits.bit_width(),
                    self.centroids(),
                    query,
                )
                .ok_or_else(|| invalid("KV codec row must contain only finite values"))?,
            )
        };
        #[cfg(not(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc"
        )))]
        finite_values(query)?;
        Ok(PreparedQuery {
            quantizer: self,
            query,
            #[cfg(all(
                feature = "experimental-neon",
                target_arch = "aarch64",
                target_os = "windows",
                target_env = "msvc"
            ))]
            native,
        })
    }

    /// Checks a group of `G` immutable rotated queries sharing one KV head.
    pub(crate) fn prepare_query_group<'a, const G: usize>(
        &'a self,
        queries: [&'a [f32; HEAD_DIM]; G],
    ) -> Result<PreparedQueryGroup<'a, G>> {
        if G == 0 {
            return Err(invalid("KV codec grouped query requires at least one head"));
        }
        #[cfg(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc"
        ))]
        let native = if self.scalar_only {
            for query in &queries {
                finite_values(*query)?;
            }
            None
        } else {
            Some(
                bonsai_neon_dot::kv_quant::PreparedQueryGroup::new(
                    self.identity.bits.bit_width(),
                    self.centroids(),
                    queries,
                )
                .ok_or_else(|| invalid("KV codec row must contain only finite values"))?,
            )
        };
        #[cfg(not(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc"
        )))]
        for query in &queries {
            finite_values(*query)?;
        }
        Ok(PreparedQueryGroup {
            quantizer: self,
            queries,
            #[cfg(all(
                feature = "experimental-neon",
                target_arch = "aarch64",
                target_os = "windows",
                target_env = "msvc"
            ))]
            native,
        })
    }

    /// Checks a pair of `G`-head immutable rotated queries for 2-token batched scoring.
    pub(crate) fn prepare_query_pair<'a, const G: usize>(
        &'a self,
        first: [&'a [f32; HEAD_DIM]; G],
        second: [&'a [f32; HEAD_DIM]; G],
    ) -> Result<PreparedQueryPair<'a, G>> {
        if G == 0 {
            return Err(invalid("KV codec grouped query requires at least one head"));
        }
        #[cfg(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc"
        ))]
        let native = if self.scalar_only {
            for query in first.iter().chain(second.iter()) {
                finite_values(*query)?;
            }
            None
        } else {
            Some(
                bonsai_neon_dot::kv_quant::PreparedQueryPair::new(
                    self.identity.bits.bit_width(),
                    self.centroids(),
                    first,
                    second,
                )
                .ok_or_else(|| invalid("KV codec row must contain only finite values"))?,
            )
        };
        #[cfg(not(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc"
        )))]
        for query in first.iter().chain(second.iter()) {
            finite_values(*query)?;
        }
        Ok(PreparedQueryPair {
            quantizer: self,
            queries: [first, second],
            #[cfg(all(
                feature = "experimental-neon",
                target_arch = "aarch64",
                target_os = "windows",
                target_env = "msvc"
            ))]
            native,
        })
    }

    /// Add one weighted packed value row into a rotated-space accumulator.
    ///
    /// Products and additions are separate binary32 operations. The caller
    /// applies [`Self::inverse`] once after accumulating all attention weights.
    ///
    /// # Errors
    /// Rejects malformed records, nonfinite weights/accumulators and nonfinite
    /// arithmetic. The complete accumulator is unchanged on failure.
    pub fn accumulate(&self, packed: &[u8], weight: f32, out: &mut [f32; HEAD_DIM]) -> Result<()> {
        finite_values(out)?;
        if !weight.is_finite() {
            return Err(invalid("KV codec weight must be finite"));
        }
        let (scale, codes) = self.record(packed)?;
        let weighted_scale = weight * scale;
        if !weighted_scale.is_finite() {
            return Err(invalid("KV codec weighted scale overflow"));
        }
        if scale == 0.0 {
            return Ok(());
        }
        self.add_codes(codes, weighted_scale, out)
    }

    /// Starts one exclusive packed-value scan without retaining a second row.
    #[cfg_attr(
        not(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc"
        )),
        expect(
            clippy::unnecessary_wraps,
            reason = "The native branch validates its helper codebook before starting the scan; portable construction is infallible."
        )
    )]
    #[cfg_attr(
        not(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc"
        )),
        allow(
            clippy::missing_const_for_fn,
            reason = "The shared native entry performs runtime ISA selection; portable construction keeps the same non-const API."
        )
    )]
    pub(crate) fn value_accumulator(&self) -> Result<ValueAccumulator<'_>> {
        #[cfg(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc"
        ))]
        if !self.scalar_only {
            let state = bonsai_neon_dot::kv_quant::ValueAccumulator::new(
                self.identity.bits.bit_width(),
                self.centroids(),
            )
            .ok_or_else(|| invalid("KV codec native accumulation rejected codebook"))?;
            return Ok(ValueAccumulator {
                quantizer: self,
                state: AccumulatorState::Native(state),
                failed: false,
            });
        }
        Ok(ValueAccumulator {
            quantizer: self,
            state: AccumulatorState::Scalar([0.0; HEAD_DIM]),
            failed: false,
        })
    }

    /// Starts one exclusive grouped packed-value scan across `G` heads.
    #[cfg_attr(
        not(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc"
        )),
        allow(
            clippy::missing_const_for_fn,
            reason = "The shared native entry performs runtime ISA selection; portable construction keeps the same non-const API."
        )
    )]
    pub(crate) fn value_group_accumulator<const G: usize>(
        &self,
    ) -> Result<ValueGroupAccumulator<'_, G>> {
        if G == 0 {
            return Err(invalid(
                "KV codec grouped accumulator requires at least one head",
            ));
        }
        #[cfg(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc"
        ))]
        if !self.scalar_only {
            let state = bonsai_neon_dot::kv_quant::ValueGroupAccumulator::new(
                self.identity.bits.bit_width(),
                self.centroids(),
            )
            .ok_or_else(|| invalid("KV codec native accumulation rejected codebook"))?;
            return Ok(ValueGroupAccumulator {
                quantizer: self,
                state: GroupAccumulatorState::Native(state),
                failed: false,
            });
        }
        Ok(ValueGroupAccumulator {
            quantizer: self,
            state: GroupAccumulatorState::Scalar([[0.0; HEAD_DIM]; G]),
            failed: false,
        })
    }

    /// Starts one exclusive 2-token × `G`-head packed-value scan sharing one KV head.
    #[cfg_attr(
        not(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc"
        )),
        allow(
            clippy::missing_const_for_fn,
            reason = "The shared native entry performs runtime ISA selection; portable construction keeps the same non-const API."
        )
    )]
    pub(crate) fn value_group_pair_accumulator<const G: usize>(
        &self,
    ) -> Result<ValueGroupPairAccumulator<'_, G>> {
        if G == 0 {
            return Err(invalid(
                "KV codec grouped accumulator requires at least one head",
            ));
        }
        #[cfg(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc"
        ))]
        if !self.scalar_only {
            let state = bonsai_neon_dot::kv_quant::ValueGroupPairAccumulator::new(
                self.identity.bits.bit_width(),
                self.centroids(),
            )
            .ok_or_else(|| invalid("KV codec native accumulation rejected codebook"))?;
            return Ok(ValueGroupPairAccumulator {
                quantizer: self,
                state: GroupPairAccumulatorState::Native(state),
                failed: false,
            });
        }
        Ok(ValueGroupPairAccumulator {
            quantizer: self,
            state: GroupPairAccumulatorState::Scalar([[[0.0; HEAD_DIM]; G]; 2]),
            failed: false,
        })
    }

    /// Decode one row into the original basis, for diagnostics or explicit replay.
    ///
    /// # Errors
    /// Rejects malformed records and nonfinite reconstruction arithmetic. `out`
    /// is unchanged on failure; ordinary attention needs no full-history decode.
    pub fn decode(&self, packed: &[u8], out: &mut [f32; HEAD_DIM]) -> Result<()> {
        let mut row = [0.0; HEAD_DIM];
        self.accumulate(packed, 1.0, &mut row)?;
        self.inverse(&mut row)?;
        *out = row;
        Ok(())
    }

    const fn centroids(&self) -> &'static [f32; 16] {
        match self.identity.bits {
            Bits::Three => &tables::THREE,
            Bits::Four => &tables::FOUR,
        }
    }

    fn forward(&self, row: &mut [f32; HEAD_DIM]) -> Result<()> {
        #[cfg(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc"
        ))]
        if !self.scalar_only {
            return native_rotation(row, &self.negative_signs, false);
        }
        for signs in &self.negative_signs {
            for (value, sign) in row.iter_mut().zip(signs) {
                *value *= if *sign { -1.0 } else { 1.0 };
            }
            scalar::hadamard(row)?;
        }
        Ok(())
    }

    fn record<'a>(&self, packed: &'a [u8]) -> Result<(f32, &'a [u8])> {
        let (scale, codes) = self.trusted_record(packed)?;
        if !scale.is_finite() || scale.is_sign_negative() {
            return Err(invalid("KV codec scale must be finite and nonnegative"));
        }
        if scale == 0.0 && codes.iter().any(|&code| code != 0) {
            return Err(invalid("KV codec zero row must be canonical"));
        }
        Ok((scale, codes))
    }

    fn trusted_record<'a>(&self, packed: &'a [u8]) -> Result<(f32, &'a [u8])> {
        if packed.len() != self.encoded_len() {
            return Err(invalid("KV codec record length mismatch"));
        }
        let bytes: [u8; SCALE_BYTES] = packed[..SCALE_BYTES]
            .try_into()
            .map_err(|_| invalid("KV codec scale length mismatch"))?;
        Ok((f32::from_le_bytes(bytes), &packed[SCALE_BYTES..]))
    }

    fn add_codes(&self, codes: &[u8], scale: f32, out: &mut [f32; HEAD_DIM]) -> Result<()> {
        #[cfg(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc"
        ))]
        if !self.scalar_only {
            return if bonsai_neon_dot::kv_quant::accumulate(
                codes,
                self.identity.bits.bit_width(),
                self.centroids(),
                scale,
                out,
            ) {
                Ok(())
            } else {
                Err(invalid("KV codec native accumulation rejected arithmetic"))
            };
        }
        scalar::accumulate(
            codes,
            self.identity.bits.bit_width(),
            self.centroids(),
            scale,
            out,
        )
    }
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc"
))]
fn native_rotation(
    row: &mut [f32; HEAD_DIM],
    negative_signs: &[[bool; HEAD_DIM]; ROTATION_PASSES],
    inverse: bool,
) -> Result<()> {
    if bonsai_neon_dot::kv_quant::rotate_provisional(row, negative_signs, inverse) {
        Ok(())
    } else {
        Err(invalid("KV codec native transform rejected arithmetic"))
    }
}

fn finite_values(row: &[f32]) -> Result<()> {
    if row.iter().any(|value| !value.is_finite()) {
        return Err(invalid("KV codec row must contain only finite values"));
    }
    Ok(())
}

fn finite_row(input: &[f32]) -> Result<[f32; HEAD_DIM]> {
    let row: [f32; HEAD_DIM] = input
        .try_into()
        .map_err(|_| invalid("KV codec requires exactly 256 channels"))?;
    finite_values(&row)?;
    Ok(row)
}

#[cfg(test)]
mod neon_encode_tests {
    use super::{Bits, HEAD_DIM, Quantizer};

    #[test]
    fn neon_assisted_encode_matches_scalar_bit_for_bit_across_sweeps() {
        for bits in [Bits::Three, Bits::Four] {
            for version in [1_u32, 2, 3] {
                let mut native = Quantizer::new(bits, 0x5157_4946_544b_5631);
                let mut scalar = Quantizer::scalar(bits, 0x5157_4946_544b_5631);
                match version {
                    2 => {
                        native = native.with_fitted_scale();
                        scalar = scalar.with_fitted_scale();
                    }
                    3 => {
                        native = native.with_cooptimized_scale();
                        scalar = scalar.with_cooptimized_scale();
                    }
                    _ => {}
                }
                let mut state = 0x1357_9bdf_2468_ace0_u64;
                for case in 0..64 {
                    let input: [f32; HEAD_DIM] = std::array::from_fn(|index| {
                        state = state
                            .wrapping_mul(6_364_136_223_846_793_005)
                            .wrapping_add(1_442_695_040_888_963_407);
                        let signed_byte =
                            i16::from(u8::try_from((state >> 56) & 0xff).unwrap_or(0)) - 128;
                        match case % 4 {
                            0 => f32::from(signed_byte) * 0.0625,
                            1 if index.is_multiple_of(17) => -0.0,
                            1 => f32::from(signed_byte) * 1.0e-35,
                            2 => f32::from(signed_byte) * 1.0e32,
                            _ if index == case % HEAD_DIM => f32::MAX / 64.0,
                            _ => f32::from(signed_byte) * 0.125,
                        }
                    });
                    let mut out_native = vec![0xaa_u8; native.encoded_len()];
                    let mut out_scalar = vec![0x55_u8; scalar.encoded_len()];
                    let res_native = native.encode(&input, &mut out_native);
                    let res_scalar = scalar.encode(&input, &mut out_scalar);
                    assert_eq!(res_native.is_ok(), res_scalar.is_ok(), "case={case}");
                    if res_native.is_ok() {
                        assert_eq!(
                            out_native, out_scalar,
                            "bits={bits:?} version={version} case={case}"
                        );
                    }
                }
            }
        }
    }

    fn build_strided_test_pages(
        quantizer: &Quantizer,
        kv_heads: usize,
        kv_head: usize,
        page_lens: &[usize],
    ) -> crate::Result<(usize, usize, Vec<Vec<u8>>)> {
        let encoded_len = quantizer.encoded_len();
        let row_stride = kv_heads * encoded_len;
        let head_offset = kv_head * encoded_len;
        let mut pages = Vec::with_capacity(page_lens.len());
        let mut state = 0x2468_ace0_1357_9bdf_u64;
        let mut global_row = 0_usize;
        for &rows in page_lens {
            let mut page = vec![0_u8; rows * row_stride];
            for r in 0..rows {
                for kh in 0..kv_heads {
                    let rec_dst = &mut page[r * row_stride + kh * encoded_len
                        ..r * row_stride + (kh + 1) * encoded_len];
                    if kh == kv_head && global_row.is_multiple_of(17) {
                        quantizer.encode(&[0.0_f32; HEAD_DIM], rec_dst)?;
                    } else {
                        let input: [f32; HEAD_DIM] = std::array::from_fn(|idx| {
                            state = state
                                .wrapping_mul(6_364_136_223_846_793_005)
                                .wrapping_add(1_442_695_040_888_963_407);
                            let signed =
                                i16::from(u8::try_from((state >> 56) & 0xff).unwrap_or(0)) - 128;
                            f32::mul_add(
                                f32::from(signed),
                                0.03125,
                                f32::from(u8::try_from(idx & 7).unwrap_or(0)),
                            )
                        });
                        quantizer.encode(&input, rec_dst)?;
                    }
                }
                global_row += 1;
            }
            pages.push(page);
        }
        Ok((row_stride, head_offset, pages))
    }

    struct StridedTestLayout<'a> {
        pages: &'a [Vec<u8>],
        page_lens: &'a [usize],
        row_stride: usize,
        head_offset: usize,
    }

    fn mut_head_slices<const G: usize>(
        rows: &mut [Vec<f32>],
        start: usize,
        len: usize,
    ) -> [&mut [f32]; G] {
        let mut refs: [&mut [f32]; G] = std::array::from_fn(|_| &mut [][..]);
        for (dst, src) in refs.iter_mut().zip(rows.iter_mut()) {
            *dst = &mut src[start..start + len];
        }
        refs
    }

    fn assert_rows_bits_match(actual: &[Vec<f32>], expected: &[Vec<f32>]) {
        for (act, exp) in actual.iter().zip(expected) {
            assert_eq!(
                act.iter().copied().map(f32::to_bits).collect::<Vec<_>>(),
                exp.iter().copied().map(f32::to_bits).collect::<Vec<_>>(),
            );
        }
    }

    struct StridedPageOut<'a, 'b, const G: usize> {
        group: &'a mut [&'b mut [f32]; G],
        pair0: &'a mut [&'b mut [f32]; G],
        pair1: &'a mut [&'b mut [f32]; G],
    }

    struct StridedScoreResults {
        group: Vec<Vec<f32>>,
        pair1: Vec<Vec<f32>>,
    }

    fn score_pair_and_group_page<const G: usize>(
        group_scanner: &super::PreparedQueryGroupScanner<'_, G>,
        pair_scanner: &super::PreparedQueryPairScanner<'_, G>,
        page: &[u8],
        layout: &StridedTestLayout<'_>,
        trusted: bool,
        out: &mut StridedPageOut<'_, '_, G>,
    ) -> crate::Result<()> {
        if trusted {
            group_scanner.score_strided_rows_trusted(
                page,
                layout.row_stride,
                layout.head_offset,
                0.0625,
                out.group,
            )?;
            pair_scanner.score_strided_rows_trusted(
                page,
                layout.row_stride,
                layout.head_offset,
                [0.0625, -0.125],
                out.pair0,
                out.pair1,
            )?;
        } else {
            group_scanner.score_strided_rows(
                page,
                layout.row_stride,
                layout.head_offset,
                0.0625,
                out.group,
            )?;
            pair_scanner.score_strided_rows(
                page,
                layout.row_stride,
                layout.head_offset,
                [0.0625, -0.125],
                out.pair0,
                out.pair1,
            )?;
        }
        Ok(())
    }

    fn verify_strided_scoring<const G: usize>(
        native: &Quantizer,
        scalar: &Quantizer,
        layout: &StridedTestLayout<'_>,
    ) -> crate::Result<StridedScoreResults> {
        let make_queries = |salt: usize| -> [[f32; HEAD_DIM]; G] {
            std::array::from_fn(|head| {
                std::array::from_fn(|idx| {
                    let val =
                        f32::from(u8::try_from((idx * (head + salt)) & 0xff).unwrap_or(0)) - 127.5;
                    val * 0.03125
                })
            })
        };
        let q0 = make_queries(3);
        let q1 = make_queries(7);
        let q0_refs: [&[f32; HEAD_DIM]; G] = std::array::from_fn(|h| &q0[h]);
        let q1_refs: [&[f32; HEAD_DIM]; G] = std::array::from_fn(|h| &q1[h]);

        let nat_g = native.prepare_query_group(q0_refs)?;
        let sca_g = scalar.prepare_query_group(q0_refs)?;
        let nat_group_scanner = nat_g.scanner();
        let sca_group_scanner = sca_g.scanner();
        let nat_p = native.prepare_query_pair(q0_refs, q1_refs)?;
        let sca_p = scalar.prepare_query_pair(q0_refs, q1_refs)?;
        let nat_pair_scanner = nat_p.scanner();
        let sca_pair_scanner = sca_p.scanner();

        let total_rows: usize = layout.page_lens.iter().sum();
        let mut nat_scores = vec![vec![0.0_f32; total_rows]; G];
        let mut sca_scores = vec![vec![0.0_f32; total_rows]; G];
        let mut nat_p0 = vec![vec![0.0_f32; total_rows]; G];
        let mut nat_p1 = vec![vec![0.0_f32; total_rows]; G];
        let mut sca_p0 = vec![vec![0.0_f32; total_rows]; G];
        let mut sca_p1 = vec![vec![0.0_f32; total_rows]; G];

        let mut token_base = 0_usize;
        for (page_idx, (page, &rows)) in layout.pages.iter().zip(layout.page_lens).enumerate() {
            let trusted = page_idx + 1 < layout.page_lens.len();
            let mut n_refs = mut_head_slices::<G>(&mut nat_scores, token_base, rows);
            let mut s_refs = mut_head_slices::<G>(&mut sca_scores, token_base, rows);
            let mut np0 = mut_head_slices::<G>(&mut nat_p0, token_base, rows);
            let mut np1 = mut_head_slices::<G>(&mut nat_p1, token_base, rows);
            let mut sp0 = mut_head_slices::<G>(&mut sca_p0, token_base, rows);
            let mut sp1 = mut_head_slices::<G>(&mut sca_p1, token_base, rows);
            score_pair_and_group_page(
                &nat_group_scanner,
                &nat_pair_scanner,
                page,
                layout,
                trusted,
                &mut StridedPageOut {
                    group: &mut n_refs,
                    pair0: &mut np0,
                    pair1: &mut np1,
                },
            )?;
            score_pair_and_group_page(
                &sca_group_scanner,
                &sca_pair_scanner,
                page,
                layout,
                trusted,
                &mut StridedPageOut {
                    group: &mut s_refs,
                    pair0: &mut sp0,
                    pair1: &mut sp1,
                },
            )?;
            token_base += rows;
        }
        assert_rows_bits_match(&nat_scores, &sca_scores);
        assert_rows_bits_match(&nat_p0, &sca_p0);
        assert_rows_bits_match(&nat_p1, &sca_p1);
        Ok(StridedScoreResults {
            group: nat_scores,
            pair1: nat_p1,
        })
    }

    fn verify_strided_value_and_rejection<const G: usize>(
        native: &Quantizer,
        scalar: &Quantizer,
        layout: &StridedTestLayout<'_>,
        weights: &StridedScoreResults,
    ) -> crate::Result<()> {
        let spans: Vec<(&[u8], usize, bool)> = layout
            .pages
            .iter()
            .zip(layout.page_lens)
            .enumerate()
            .map(|(idx, (page, &rows))| (page.as_slice(), rows, idx + 1 < layout.page_lens.len()))
            .collect();
        let w0: [&[f32]; G] = std::array::from_fn(|h| weights.group[h].as_slice());
        let w1: [&[f32]; G] = std::array::from_fn(|h| weights.pair1[h].as_slice());

        let mut nat_v_g = native.value_group_accumulator::<G>()?;
        let mut sca_v_g = scalar.value_group_accumulator::<G>()?;
        nat_v_g.accumulate_strided_spans(&spans, layout.row_stride, layout.head_offset, w0)?;
        sca_v_g.accumulate_strided_spans(&spans, layout.row_stride, layout.head_offset, w0)?;
        let nat_out_g = nat_v_g.finish()?;
        let sca_out_g = sca_v_g.finish()?;
        for head in 0..G {
            assert_eq!(
                nat_out_g[head].map(f32::to_bits),
                sca_out_g[head].map(f32::to_bits)
            );
        }

        let mut nat_v_p = native.value_group_pair_accumulator::<G>()?;
        let mut sca_v_p = scalar.value_group_pair_accumulator::<G>()?;
        nat_v_p.accumulate_strided_spans(&spans, layout.row_stride, layout.head_offset, w0, w1)?;
        sca_v_p.accumulate_strided_spans(&spans, layout.row_stride, layout.head_offset, w0, w1)?;
        let nat_out_p = nat_v_p.finish()?;
        let sca_out_p = sca_v_p.finish()?;
        for token in 0..2 {
            for head in 0..G {
                assert_eq!(
                    nat_out_p[token][head].map(f32::to_bits),
                    sca_out_p[token][head].map(f32::to_bits),
                );
            }
        }

        let mut with_empty_spans = Vec::with_capacity(spans.len() + 2);
        with_empty_spans.push((&[][..], 0_usize, true));
        with_empty_spans.extend_from_slice(&spans);
        with_empty_spans.push((&[][..], 0_usize, false));
        let mut empty_nat_g = native.value_group_accumulator::<G>()?;
        empty_nat_g.accumulate_strided_spans(
            &with_empty_spans,
            layout.row_stride,
            layout.head_offset,
            w0,
        )?;
        let empty_nat_out_g = empty_nat_g.finish()?;
        for head in 0..G {
            assert_eq!(
                empty_nat_out_g[head].map(f32::to_bits),
                sca_out_g[head].map(f32::to_bits),
            );
        }

        verify_untrusted_strided_rejection::<G>(native, layout)?;
        verify_late_strided_value_rejection::<G>(native, layout)
    }

    fn verify_untrusted_strided_rejection<const G: usize>(
        native: &Quantizer,
        layout: &StridedTestLayout<'_>,
    ) -> crate::Result<()> {
        let q_zero = native.prepare_query_group([&[0.0_f32; HEAD_DIM]; G])?;
        let scan_zero = q_zero.scanner();
        let mut bad_zero_row = vec![0_u8; layout.row_stride];
        bad_zero_row[layout.head_offset + 4] = 1;
        let mut bad_out = vec![vec![0.0_f32; 1]; G];
        let mut bad_refs = mut_head_slices::<G>(&mut bad_out, 0, 1);
        assert!(
            scan_zero
                .score_strided_rows(
                    &bad_zero_row,
                    layout.row_stride,
                    layout.head_offset,
                    1.0,
                    &mut bad_refs,
                )
                .is_err()
        );

        let mixed_weights = vec![0.25_f32; layout.page_lens[0] + 1];
        let mut bad_zero_g = native.value_group_accumulator::<G>()?;
        assert!(
            bad_zero_g
                .accumulate_strided_spans(
                    &[
                        (layout.pages[0].as_slice(), layout.page_lens[0], true),
                        (&bad_zero_row, 1, false),
                    ],
                    layout.row_stride,
                    layout.head_offset,
                    [mixed_weights.as_slice(); G],
                )
                .is_err()
        );
        assert!(bad_zero_g.finish().is_err());

        let one_weight: [&[f32]; G] = std::array::from_fn(|_| &[0.5_f32][..]);
        let mut bad_zero_p = native.value_group_pair_accumulator::<G>()?;
        assert!(
            bad_zero_p
                .accumulate_strided_spans(
                    &[
                        (layout.pages[0].as_slice(), layout.page_lens[0], true),
                        (&bad_zero_row, 1, false),
                    ],
                    layout.row_stride,
                    layout.head_offset,
                    [mixed_weights.as_slice(); G],
                    [mixed_weights.as_slice(); G],
                )
                .is_err()
        );
        assert!(bad_zero_p.finish().is_err());

        let mut bad_neg_row = vec![0_u8; layout.row_stride];
        bad_neg_row[layout.head_offset..layout.head_offset + 4]
            .copy_from_slice(&(-1.0_f32).to_le_bytes());
        let mut bad_acc = native.value_group_accumulator::<G>()?;
        assert!(
            bad_acc
                .accumulate_strided_spans(
                    &[(&bad_neg_row, 1, false)],
                    layout.row_stride,
                    layout.head_offset,
                    one_weight,
                )
                .is_err()
        );
        assert!(bad_acc.finish().is_err());
        Ok(())
    }

    fn verify_late_strided_value_rejection<const G: usize>(
        native: &Quantizer,
        layout: &StridedTestLayout<'_>,
    ) -> crate::Result<()> {
        let head_page = layout.pages[0].as_slice();
        let head_rows = layout.page_lens[0];
        let tail_rows = 65_usize;
        let total_rows = head_rows + tail_rows;
        for (scale, bad_weight) in [
            (f32::NAN, 0.25_f32),
            (f32::INFINITY, 0.25_f32),
            (1.0_f32, f32::NAN),
            (0.0_f32, f32::INFINITY),
            (2.0_f32, f32::MAX),
        ] {
            let mut tail_page = vec![0_u8; tail_rows * layout.row_stride];
            for r in 0..tail_rows {
                let off = r * layout.row_stride + layout.head_offset;
                tail_page[off..off + 4].copy_from_slice(&1.0_f32.to_le_bytes());
            }
            let last_off = (tail_rows - 1) * layout.row_stride + layout.head_offset;
            tail_page[last_off..last_off + 4].copy_from_slice(&scale.to_le_bytes());
            let spans = [
                (head_page, head_rows, true),
                (tail_page.as_slice(), tail_rows, true),
            ];
            let ok_weights = vec![0.25_f32; total_rows];
            let mut bad_weights = ok_weights.clone();
            bad_weights[total_rows - 1] = bad_weight;
            let mut score_rows = [ok_weights.as_slice(); G];
            score_rows[G - 1] = bad_weights.as_slice();

            let mut acc_g = native.value_group_accumulator::<G>()?;
            assert!(
                acc_g
                    .accumulate_strided_spans(
                        &spans,
                        layout.row_stride,
                        layout.head_offset,
                        score_rows
                    )
                    .is_err()
            );
            assert!(acc_g.finish().is_err());

            let mut acc_p = native.value_group_pair_accumulator::<G>()?;
            assert!(
                acc_p
                    .accumulate_strided_spans(
                        &spans,
                        layout.row_stride,
                        layout.head_offset,
                        [ok_weights.as_slice(); G],
                        score_rows,
                    )
                    .is_err()
            );
            assert!(acc_p.finish().is_err());
        }
        Ok(())
    }

    fn verify_strided_group_and_pair<const G: usize>(bits: Bits) -> crate::Result<()> {
        let native = Quantizer::new(bits, 0x5157_4946_544b_5631);
        let scalar = Quantizer::scalar(bits, 0x5157_4946_544b_5631);
        for page_lens in [&[256_usize, 73, 1][..], &[37_usize, 1][..]] {
            let (row_stride, head_offset, pages) =
                build_strided_test_pages(&native, 3, 1, page_lens)?;
            let layout = StridedTestLayout {
                pages: &pages,
                page_lens,
                row_stride,
                head_offset,
            };
            let weights = verify_strided_scoring::<G>(&native, &scalar, &layout)?;
            verify_strided_value_and_rejection::<G>(&native, &scalar, &layout, &weights)?;
        }
        Ok(())
    }

    #[test]
    fn strided_scanner_and_span_accumulators_match_scalar_0_ulp_across_groups() -> crate::Result<()>
    {
        for bits in [Bits::Three, Bits::Four] {
            verify_strided_group_and_pair::<1>(bits)?;
            verify_strided_group_and_pair::<2>(bits)?;
            verify_strided_group_and_pair::<3>(bits)?;
            verify_strided_group_and_pair::<4>(bits)?;
            verify_strided_group_and_pair::<6>(bits)?;
        }
        Ok(())
    }
}
