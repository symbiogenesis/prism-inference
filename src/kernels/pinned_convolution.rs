//! Exact pinned Windows ARM64 SSM convolution accumulation.
//!
//! Reference: Prism `73bfe6cc485554822f80c473a3c0c4f25e80f41b`,
//! `ggml/src/ggml-cpu/ops.cpp`, compiled `ggml_ssm_conv` arithmetic.
//! Upstream MIT terms are retained in `PRISM-LICENSE.txt`.

#![expect(
    clippy::redundant_pub_crate,
    reason = "Keep the exact-model convolution helper crate scoped."
)]

use crate::{Result, invalid};

/// Immutable model coefficients, prepared once without retaining a second copy.
pub(crate) struct Coefficients {
    values: Vec<f32>,
    prepared: bool,
}

impl Coefficients {
    /// Transposes eligible pinned four-tap blocks in their existing allocation.
    /// Other numerical contracts and geometries retain channel-major rows.
    pub(crate) fn new(mut values: Vec<f32>, width: usize, pinned: bool) -> Self {
        let prepared = pinned && width == 4 && values.len().is_multiple_of(16);
        if prepared {
            for block in values.as_chunks_mut::<16>().0 {
                for row in 0..4 {
                    for column in row + 1..4 {
                        block.swap(row * 4 + column, column * 4 + row);
                    }
                }
            }
        }
        Self { values, prepared }
    }

    /// Borrows all coefficients with their exact prepared-layout identity.
    pub(crate) const fn view(&self) -> CoefficientSlice<'_> {
        CoefficientSlice {
            values: self.values.as_slice(),
            prepared: self.prepared,
        }
    }

    /// Borrows an aligned head partition without allocating or changing layout.
    ///
    /// # Panics
    /// Panics if a private graph partition is out of bounds or splits a prepared block.
    pub(crate) fn range(&self, range: std::ops::Range<usize>) -> CoefficientSlice<'_> {
        // Graph head partitions are multiples of four channels. A prepared
        // view must begin/end at a complete 4-channel, 4-tap block.
        assert!(!self.prepared || (range.start.is_multiple_of(16) && range.end.is_multiple_of(16)));
        CoefficientSlice {
            values: &self.values[range],
            prepared: self.prepared,
        }
    }
}

/// Borrowed exact coefficient representation; construction stays with its owner.
#[derive(Clone, Copy)]
pub(crate) struct CoefficientSlice<'a> {
    values: &'a [f32],
    prepared: bool,
}

impl<'a> CoefficientSlice<'a> {
    #[cfg(test)]
    const fn raw(values: &'a [f32]) -> Self {
        Self {
            values,
            prepared: false,
        }
    }

    /// Generic arithmetic only receives unprepared channel-major coefficients.
    ///
    /// # Panics
    /// Panics if a private graph caller requests source rows from a prepared view.
    pub(crate) const fn source(self) -> &'a [f32] {
        assert!(!self.prepared);
        self.values
    }
}

/// Accumulates oldest-first history and the current projection with native FMA.
///
/// # Errors
/// Rejects an empty or mismatched coefficient row, or a nonfinite result.
pub(crate) fn row(history: &[f32], projected: f32, coefficients: &[f32]) -> Result<f32> {
    let Some((&current, previous)) = coefficients.split_last() else {
        return Err(invalid("pinned convolution requires coefficients"));
    };
    if previous.len() != history.len() {
        return Err(invalid("pinned convolution history width mismatch"));
    }
    let mut sum = 0.0;
    for (&value, &coefficient) in history.iter().zip(previous) {
        sum = value.mul_add(coefficient, sum);
    }
    super::finite(projected.mul_add(current, sum))
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
#[inline]
fn transpose_4x4(
    r0: fearless_simd::f32x4<fearless_simd::Neon>,
    r1: fearless_simd::f32x4<fearless_simd::Neon>,
    r2: fearless_simd::f32x4<fearless_simd::Neon>,
    r3: fearless_simd::f32x4<fearless_simd::Neon>,
) -> [fearless_simd::f32x4<fearless_simd::Neon>; 4] {
    use fearless_simd::prelude::*;
    let t0 = r0.zip_low(r2);
    let t1 = r0.zip_high(r2);
    let t2 = r1.zip_low(r3);
    let t3 = r1.zip_high(r3);
    [
        t0.zip_low(t2),
        t0.zip_high(t2),
        t1.zip_low(t3),
        t1.zip_high(t3),
    ]
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
#[inline]
fn coefficient_taps<const PREPARED: bool>(
    neon: fearless_simd::Neon,
    block: &[f32],
) -> [fearless_simd::f32x4<fearless_simd::Neon>; 4] {
    use fearless_simd::{f32x4, prelude::*};
    let taps =
        std::array::from_fn(|index| f32x4::from_slice(neon, &block[index * 4..index * 4 + 4]));
    if PREPARED {
        taps
    } else {
        transpose_4x4(taps[0], taps[1], taps[2], taps[3])
    }
}

fn prepared_coefficient_row(coefficients: &[f32], channel: usize) -> [f32; 4] {
    let base = channel / 4 * 16;
    let lane = channel % 4;
    std::array::from_fn(|tap| coefficients[base + tap * 4 + lane])
}

/// Evaluates all channels of one causal convolution step and writes updated history.
///
/// # Errors
/// Rejects invalid geometry or nonfinite outputs.
#[cfg(test)]
pub(crate) fn step_into(
    history: &[f32],
    mixed: &mut [f32],
    coefficients: &[f32],
    width: usize,
    next_history: &mut [f32],
) -> Result<()> {
    step_into_inner::<false, false, false>(
        history,
        mixed,
        coefficients,
        width,
        0,
        0,
        1.0,
        next_history,
    )
}

/// Evaluates all channels of one causal convolution step, applies pinned `SiLU`
/// in registers before storing `mixed`, and writes updated history.
///
/// # Errors
/// Rejects invalid geometry or nonfinite outputs.
#[cfg(test)]
pub(crate) fn step_silu_into(
    history: &[f32],
    mixed: &mut [f32],
    coefficients: &[f32],
    width: usize,
    next_history: &mut [f32],
) -> Result<()> {
    step_into_inner::<true, false, false>(
        history,
        mixed,
        coefficients,
        width,
        0,
        0,
        1.0,
        next_history,
    )
}

/// Runs the exact one-token convolution using immutable prepared model weights.
///
/// # Errors
/// Rejects invalid geometry or nonfinite outputs.
pub(crate) fn step_silu_into_coefficients(
    history: &[f32],
    mixed: &mut [f32],
    coefficients: CoefficientSlice<'_>,
    width: usize,
    next_history: &mut [f32],
) -> Result<()> {
    if coefficients.prepared {
        step_into_inner::<true, true, false>(
            history,
            mixed,
            coefficients.values,
            width,
            0,
            0,
            1.0,
            next_history,
        )
    } else {
        step_into_inner::<true, false, false>(
            history,
            mixed,
            coefficients.values,
            width,
            0,
            0,
            1.0,
            next_history,
        )
    }
}

/// Runs one-token causal convolution using immutable prepared model weights,
/// fuses pinned `SiLU` in registers before storing `mixed`, and applies per-head
/// clamped L2 normalization over `mixed[..norm_channels]` in exact `f64`
/// increasing-channel order matching [`super::l2_norm_in_place`].
///
/// # Errors
/// Rejects invalid geometry, normalization bounds, nonpositive/nonfinite
/// `epsilon`, or nonfinite inputs and outputs.
#[expect(
    clippy::too_many_arguments,
    reason = "Keep borrowed state, prepared coefficients, and normalization geometry explicit without heap allocation."
)]
pub(crate) fn step_silu_clamped_l2_into_coefficients(
    history: &[f32],
    mixed: &mut [f32],
    coefficients: CoefficientSlice<'_>,
    width: usize,
    norm_channels: usize,
    head_width: usize,
    epsilon: f32,
    next_history: &mut [f32],
) -> Result<()> {
    if coefficients.prepared {
        step_into_inner::<true, true, true>(
            history,
            mixed,
            coefficients.values,
            width,
            norm_channels,
            head_width,
            epsilon,
            next_history,
        )
    } else {
        step_into_inner::<true, false, true>(
            history,
            mixed,
            coefficients.values,
            width,
            norm_channels,
            head_width,
            epsilon,
            next_history,
        )
    }
}

#[inline]
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "The pinned scalar numerical contract explicitly rounds this value to binary32."
)]
fn l2_scale_from_squares(squares: f64, epsilon: f32) -> f32 {
    1.0 / (squares as f32).sqrt().max(epsilon)
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
#[inline]
fn scale_l2_head_neon(neon: fearless_simd::Neon, slice: &mut [f32], scale: f32) {
    use fearless_simd::{f32x4, prelude::*};
    let scale_vec = f32x4::splat(neon, scale);
    let (blocks16, rem16) = slice.as_chunks_mut::<16>();
    for block in blocks16 {
        let v0 = f32x4::from_slice(neon, &block[0..4]) * scale_vec;
        let v1 = f32x4::from_slice(neon, &block[4..8]) * scale_vec;
        let v2 = f32x4::from_slice(neon, &block[8..12]) * scale_vec;
        let v3 = f32x4::from_slice(neon, &block[12..16]) * scale_vec;
        v0.store_slice(&mut block[0..4]);
        v1.store_slice(&mut block[4..8]);
        v2.store_slice(&mut block[8..12]);
        v3.store_slice(&mut block[12..16]);
    }
    let (chunks, tail) = rem16.as_chunks_mut::<4>();
    for chunk in chunks {
        (f32x4::from_slice(neon, chunk) * scale_vec).store_slice(chunk);
    }
    for value in tail {
        *value *= scale;
    }
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
struct ClampedL2State {
    norm_channels: usize,
    head_width: usize,
    epsilon: f32,
    squares: f64,
    head_start: usize,
    in_head: usize,
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
impl ClampedL2State {
    const fn new(norm_channels: usize, head_width: usize, epsilon: f32) -> Self {
        Self {
            norm_channels,
            head_width,
            epsilon,
            squares: 0.0,
            head_start: 0,
            in_head: 0,
        }
    }

    fn finish_head_neon(&mut self, neon: fearless_simd::Neon, mixed: &mut [f32]) -> Result<()> {
        let head_end = self.head_start + self.head_width;
        let head = mixed
            .get_mut(self.head_start..head_end)
            .ok_or_else(|| invalid("pinned convolution normalization head bounds mismatch"))?;
        let scale = l2_scale_from_squares(self.squares, self.epsilon);
        scale_l2_head_neon(neon, head, scale);
        self.head_start = head_end;
        self.in_head = 0;
        self.squares = 0.0;
        Ok(())
    }

    fn accumulate_squares_neon(
        &mut self,
        neon: fearless_simd::Neon,
        mixed: &mut [f32],
        base_ch: usize,
        squares: &[f32],
    ) -> Result<()> {
        for (lane, &sq) in squares.iter().enumerate() {
            if base_ch + lane >= self.norm_channels {
                break;
            }
            self.squares += f64::from(sq);
            self.in_head += 1;
            if self.in_head == self.head_width {
                self.finish_head_neon(neon, mixed)?;
            }
        }
        Ok(())
    }

    fn accumulate_pair_neon(
        &mut self,
        neon: fearless_simd::Neon,
        mixed: &mut [f32],
        base_ch: usize,
        sq0: [f32; 4],
        sq1: [f32; 4],
    ) -> Result<()> {
        if self.norm_channels - base_ch >= 8 && self.in_head + 8 <= self.head_width {
            self.squares += f64::from(sq0[0]);
            self.squares += f64::from(sq0[1]);
            self.squares += f64::from(sq0[2]);
            self.squares += f64::from(sq0[3]);
            self.squares += f64::from(sq1[0]);
            self.squares += f64::from(sq1[1]);
            self.squares += f64::from(sq1[2]);
            self.squares += f64::from(sq1[3]);
            self.in_head += 8;
            if self.in_head == self.head_width {
                self.finish_head_neon(neon, mixed)?;
            }
            return Ok(());
        }
        self.accumulate_squares_neon(neon, mixed, base_ch, &sq0)?;
        self.accumulate_squares_neon(neon, mixed, base_ch + 4, &sq1)
    }

    fn accumulate_quad_neon(
        &mut self,
        neon: fearless_simd::Neon,
        mixed: &mut [f32],
        base_ch: usize,
        sq: [f32; 4],
    ) -> Result<()> {
        if self.norm_channels - base_ch >= 4 && self.in_head + 4 <= self.head_width {
            self.squares += f64::from(sq[0]);
            self.squares += f64::from(sq[1]);
            self.squares += f64::from(sq[2]);
            self.squares += f64::from(sq[3]);
            self.in_head += 4;
            if self.in_head == self.head_width {
                self.finish_head_neon(neon, mixed)?;
            }
            return Ok(());
        }
        self.accumulate_squares_neon(neon, mixed, base_ch, &sq)
    }

    fn accumulate_tail_neon(
        &mut self,
        neon: fearless_simd::Neon,
        mixed: &mut [f32],
        rem_base: usize,
    ) -> Result<()> {
        let end = mixed.len().min(self.norm_channels);
        for ch in rem_base..end {
            let value = mixed[ch];
            self.squares += f64::from(value * value);
            self.in_head += 1;
            if self.in_head == self.head_width {
                self.finish_head_neon(neon, mixed)?;
            }
        }
        Ok(())
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Keep NEON four-channel convolution, optional SiLU/L2 fusion and scalar fallback together."
)]
fn step_into_inner<const SILU: bool, const PREPARED: bool, const CLAMPED_L2: bool>(
    history: &[f32],
    mixed: &mut [f32],
    coefficients: &[f32],
    width: usize,
    norm_channels: usize,
    head_width: usize,
    epsilon: f32,
    next_history: &mut [f32],
) -> Result<()> {
    if width == 0 {
        return Err(invalid("pinned convolution requires coefficients"));
    }
    if CLAMPED_L2 {
        if norm_channels > mixed.len() {
            return Err(invalid(
                "pinned convolution normalization exceeds mixed channels",
            ));
        }
        if norm_channels > 0 && (head_width == 0 || !norm_channels.is_multiple_of(head_width)) {
            return Err(invalid(
                "pinned convolution normalization head width mismatch",
            ));
        }
        if !epsilon.is_finite() || epsilon <= 0.0 {
            return Err(invalid(
                "pinned convolution normalization requires positive finite epsilon",
            ));
        }
    }
    let hist_width = width - 1;
    if coefficients.len() != mixed.len().saturating_mul(width)
        || history.len() != mixed.len().saturating_mul(hist_width)
        || next_history.len() != history.len()
        || (PREPARED && (width != 4 || !mixed.len().is_multiple_of(4)))
    {
        return Err(invalid("pinned convolution history width mismatch"));
    }
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if width == 4
        && let Some(neon) = fearless_simd::Level::baseline().as_neon()
    {
        use fearless_simd::{f32x4, prelude::*};
        let zero = f32x4::splat(neon, 0.0);
        let one = f32x4::splat(neon, 1.0);
        let mut finite_mask = zero.is_finite();
        let channels = mixed.len();
        let pair_count = channels / 8;
        let pair_channels = pair_count * 8;
        let (h_pairs, h_rem24) = history.split_at(pair_count * 24);
        let (n_pairs, n_rem24) = next_history.split_at_mut(pair_count * 24);
        let (c_pairs, c_rem32) = coefficients.split_at(pair_count * 32);
        let mut l2_state = ClampedL2State::new(norm_channels, head_width, epsilon);
        for (pair_idx, ((h_pair, n_pair), c_pair)) in h_pairs
            .as_chunks::<24>()
            .0
            .iter()
            .zip(n_pairs.as_chunks_mut::<24>().0)
            .zip(c_pairs.as_chunks::<32>().0)
            .enumerate()
        {
            let [tap0_0, tap0_1, tap0_2, tap0_3] =
                coefficient_taps::<PREPARED>(neon, &c_pair[0..16]);
            let [tap1_0, tap1_1, tap1_2, tap1_3] =
                coefficient_taps::<PREPARED>(neon, &c_pair[16..32]);
            let h0_t0 = f32x4::load_array(neon, [h_pair[0], h_pair[3], h_pair[6], h_pair[9]]);
            let h0_t1 = f32x4::load_array(neon, [h_pair[1], h_pair[4], h_pair[7], h_pair[10]]);
            let h0_t2 = f32x4::load_array(neon, [h_pair[2], h_pair[5], h_pair[8], h_pair[11]]);
            let h1_t0 = f32x4::load_array(neon, [h_pair[12], h_pair[15], h_pair[18], h_pair[21]]);
            let h1_t1 = f32x4::load_array(neon, [h_pair[13], h_pair[16], h_pair[19], h_pair[22]]);
            let h1_t2 = f32x4::load_array(neon, [h_pair[14], h_pair[17], h_pair[20], h_pair[23]]);
            let base_ch = pair_idx * 8;
            let Some(m_pair) = mixed.get_mut(base_ch..base_ch + 8) else {
                return Err(invalid("pinned convolution mixed slice bounds mismatch"));
            };
            let p0 = f32x4::from_slice(neon, &m_pair[0..4]);
            let p1 = f32x4::from_slice(neon, &m_pair[4..8]);
            let mut sum0 = zero;
            let mut sum1 = zero;
            sum0 = h0_t0.mul_add_precise(tap0_0, sum0);
            sum1 = h1_t0.mul_add_precise(tap1_0, sum1);
            sum0 = h0_t1.mul_add_precise(tap0_1, sum0);
            sum1 = h1_t1.mul_add_precise(tap1_1, sum1);
            sum0 = h0_t2.mul_add_precise(tap0_2, sum0);
            sum1 = h1_t2.mul_add_precise(tap1_2, sum1);
            let out0 = p0.mul_add_precise(tap0_3, sum0);
            let out1 = p1.mul_add_precise(tap1_3, sum1);
            finite_mask = finite_mask & out0.is_finite() & out1.is_finite();
            let [p0_0, p0_1, p0_2, p0_3, p1_0, p1_1, p1_2, p1_3] = [
                m_pair[0], m_pair[1], m_pair[2], m_pair[3], m_pair[4], m_pair[5], m_pair[6],
                m_pair[7],
            ];
            *n_pair = [
                h_pair[1], h_pair[2], p0_0, h_pair[4], h_pair[5], p0_1, h_pair[7], h_pair[8], p0_2,
                h_pair[10], h_pair[11], p0_3, h_pair[13], h_pair[14], p1_0, h_pair[16], h_pair[17],
                p1_1, h_pair[19], h_pair[20], p1_2, h_pair[22], h_pair[23], p1_3,
            ];
            if SILU {
                let s0 = out0 / (one + super::pinned_activations::vector_exp_x4(neon, zero - out0));
                let s1 = out1 / (one + super::pinned_activations::vector_exp_x4(neon, zero - out1));
                s0.store_slice(&mut m_pair[0..4]);
                s1.store_slice(&mut m_pair[4..8]);
                if CLAMPED_L2 && base_ch < norm_channels {
                    if !(out0.is_finite() & out1.is_finite() & s0.is_finite() & s1.is_finite())
                        .all_true()
                    {
                        return Err(invalid("nonfinite kernel output"));
                    }
                    let sq0 = (s0 * s0).to_array();
                    let sq1 = (s1 * s1).to_array();
                    l2_state.accumulate_pair_neon(neon, mixed, base_ch, sq0, sq1)?;
                }
            } else {
                out0.store_slice(&mut m_pair[0..4]);
                out1.store_slice(&mut m_pair[4..8]);
            }
        }
        let chunk_count = (channels - pair_channels) / 4;
        let chunk_channels = chunk_count * 4;
        let chunk_base = pair_channels;
        let rem_base = chunk_base + chunk_channels;
        let (h_chunks, h_rem) = h_rem24.split_at(chunk_count * 12);
        let (n_chunks, n_rem) = n_rem24.split_at_mut(chunk_count * 12);
        let (c_chunks, c_rem) = c_rem32.split_at(chunk_count * 16);
        for (chunk_idx, ((h_chunk, n_chunk), c_chunk)) in h_chunks
            .as_chunks::<12>()
            .0
            .iter()
            .zip(n_chunks.as_chunks_mut::<12>().0)
            .zip(c_chunks.as_chunks::<16>().0)
            .enumerate()
        {
            let [tap0, tap1, tap2, tap3] = coefficient_taps::<PREPARED>(neon, &c_chunk[0..16]);
            let h_t0 = f32x4::load_array(neon, [h_chunk[0], h_chunk[3], h_chunk[6], h_chunk[9]]);
            let h_t1 = f32x4::load_array(neon, [h_chunk[1], h_chunk[4], h_chunk[7], h_chunk[10]]);
            let h_t2 = f32x4::load_array(neon, [h_chunk[2], h_chunk[5], h_chunk[8], h_chunk[11]]);
            let base_ch = chunk_base + chunk_idx * 4;
            let Some(m_chunk) = mixed.get_mut(base_ch..base_ch + 4) else {
                return Err(invalid("pinned convolution mixed chunk bounds mismatch"));
            };
            let p = f32x4::from_slice(neon, m_chunk);
            let mut sum = zero;
            sum = h_t0.mul_add_precise(tap0, sum);
            sum = h_t1.mul_add_precise(tap1, sum);
            sum = h_t2.mul_add_precise(tap2, sum);
            let out = p.mul_add_precise(tap3, sum);
            finite_mask &= out.is_finite();
            let [p0, p1, p2, p3] = [m_chunk[0], m_chunk[1], m_chunk[2], m_chunk[3]];
            *n_chunk = [
                h_chunk[1],
                h_chunk[2],
                p0,
                h_chunk[4],
                h_chunk[5],
                p1,
                h_chunk[7],
                h_chunk[8],
                p2,
                h_chunk[10],
                h_chunk[11],
                p3,
            ];
            if SILU {
                let s = out / (one + super::pinned_activations::vector_exp_x4(neon, zero - out));
                s.store_slice(m_chunk);
                if CLAMPED_L2 && base_ch < norm_channels {
                    if !(out.is_finite() & s.is_finite()).all_true() {
                        return Err(invalid("nonfinite kernel output"));
                    }
                    let sq = (s * s).to_array();
                    l2_state.accumulate_quad_neon(neon, mixed, base_ch, sq)?;
                }
            } else {
                out.store_slice(m_chunk);
            }
        }
        if !finite_mask.all_true() {
            return Err(invalid("nonfinite kernel output"));
        }
        let m_rem = &mut mixed[rem_base..];
        for (((mixed_value, h_slice), n_slice), c_slice) in m_rem
            .iter_mut()
            .zip(h_rem.as_chunks::<3>().0)
            .zip(n_rem.as_chunks_mut::<3>().0)
            .zip(c_rem.as_chunks::<4>().0)
        {
            let projected = *mixed_value;
            *mixed_value = row(h_slice, projected, c_slice)?;
            n_slice[0] = h_slice[1];
            n_slice[1] = h_slice[2];
            n_slice[2] = projected;
        }
        if SILU {
            super::pinned_activations::silu_in_place(m_rem);
        }
        if CLAMPED_L2 && rem_base < norm_channels {
            if !mixed[rem_base..].iter().all(|value| value.is_finite()) {
                return Err(invalid("nonfinite kernel output"));
            }
            l2_state.accumulate_tail_neon(neon, mixed, rem_base)?;
        }
        return Ok(());
    }
    for (channel, mixed_value) in mixed.iter_mut().enumerate() {
        let projected = *mixed_value;
        let start = channel * hist_width;
        let prepared_row;
        let coeff = if PREPARED {
            prepared_row = prepared_coefficient_row(coefficients, channel);
            &prepared_row[..]
        } else {
            &coefficients[channel * width..(channel + 1) * width]
        };
        *mixed_value = row(&history[start..start + hist_width], projected, coeff)?;
        if hist_width == 3 {
            next_history[start] = history[start + 1];
            next_history[start + 1] = history[start + 2];
            next_history[start + 2] = projected;
        } else if hist_width > 0 {
            next_history[start..start + hist_width - 1]
                .copy_from_slice(&history[start + 1..start + hist_width]);
            next_history[start + hist_width - 1] = projected;
        }
    }
    if SILU {
        super::pinned_activations::silu_in_place(mixed);
    }
    if CLAMPED_L2 {
        if !mixed.iter().all(|value| value.is_finite()) {
            return Err(invalid("nonfinite kernel output"));
        }
        if norm_channels > 0 {
            for head in mixed[..norm_channels].chunks_exact_mut(head_width) {
                let mut squares = 0.0_f64;
                for &value in &*head {
                    squares += f64::from(value * value);
                }
                let scale = l2_scale_from_squares(squares, epsilon);
                for value in head {
                    *value *= scale;
                }
            }
        }
    }
    Ok(())
}

/// Evaluates all channels of one causal convolution step and updates history in place.
///
/// # Errors
/// Rejects invalid geometry or nonfinite outputs.
#[cfg(test)]
pub(crate) fn step_in_place(
    history: &mut [f32],
    mixed: &mut [f32],
    coefficients: &[f32],
    width: usize,
) -> Result<()> {
    step_in_place_inner::<false, false>(history, mixed, coefficients, width)
}

/// Evaluates all channels of one causal convolution step, applies pinned `SiLU`
/// in registers before storing `mixed`, and updates history in place.
///
/// # Errors
/// Rejects invalid geometry or nonfinite outputs.
#[cfg(test)]
pub(crate) fn step_silu_in_place(
    history: &mut [f32],
    mixed: &mut [f32],
    coefficients: &[f32],
    width: usize,
) -> Result<()> {
    step_in_place_inner::<true, false>(history, mixed, coefficients, width)
}

/// Runs the exact in-place convolution using immutable prepared model weights.
///
/// # Errors
/// Rejects invalid geometry or nonfinite outputs.
pub(crate) fn step_silu_in_place_coefficients(
    history: &mut [f32],
    mixed: &mut [f32],
    coefficients: CoefficientSlice<'_>,
    width: usize,
) -> Result<()> {
    if coefficients.prepared {
        step_in_place_inner::<true, true>(history, mixed, coefficients.values, width)
    } else {
        step_in_place_inner::<true, false>(history, mixed, coefficients.values, width)
    }
}

/// Evaluates `tokens.len() / channels` contiguous causal convolution steps,
/// applying pinned `SiLU` in registers before storing each token slice and
/// sliding history in NEON registers across tokens before writing updated
/// history once per 4-channel group.
///
/// # Errors
/// Rejects invalid geometry or nonfinite outputs.
#[cfg(test)]
pub(crate) fn step_silu_tokens_in_place(
    history: &mut [f32],
    tokens: &mut [f32],
    channels: usize,
    coefficients: &[f32],
    width: usize,
) -> Result<()> {
    step_tokens_inner::<true, false, false, false>(
        history,
        tokens,
        channels,
        coefficients,
        width,
        1.0,
        ProjectionRows {
            rows: &[],
            offset: 0,
            history: None,
        },
    )
}

/// Convolves a channel range directly from immutable token projection rows.
///
/// The head-major prefill consumer writes transformed values into `output`
/// without first copying the raw projections there. Sliding history, FMA order
/// and pinned `SiLU` retain the in-place kernel's arithmetic. No input row is
/// changed, and the caller discards partial output and history on graph failure.
///
/// # Errors
/// Rejects invalid row ranges or geometry before mutation, or nonfinite outputs.
#[cfg(test)]
pub(crate) fn step_silu_token_rows_into(
    history: &mut [f32],
    rows: &[Vec<f32>],
    channel_range: &std::ops::Range<usize>,
    coefficients: &[f32],
    width: usize,
    output: &mut [f32],
) -> Result<()> {
    step_silu_token_rows_into_coefficients(
        history,
        rows,
        channel_range,
        CoefficientSlice::raw(coefficients),
        width,
        output,
    )
}

/// Convolves immutable projected rows with prepared or raw model coefficients.
///
/// # Errors
/// Rejects invalid geometry before mutation, or nonfinite outputs.
#[cfg(test)]
pub(crate) fn step_silu_token_rows_into_coefficients(
    history: &mut [f32],
    rows: &[Vec<f32>],
    channel_range: &std::ops::Range<usize>,
    coefficients: CoefficientSlice<'_>,
    width: usize,
    output: &mut [f32],
) -> Result<()> {
    let channels = channel_range
        .end
        .checked_sub(channel_range.start)
        .filter(|&channels| channels != 0)
        .ok_or_else(|| invalid("pinned convolution projection range mismatch"))?;
    if rows.iter().any(|row| row.len() < channel_range.end)
        || rows.len().checked_mul(channels) != Some(output.len())
    {
        return Err(invalid("pinned convolution projection row mismatch"));
    }
    let projections = ProjectionRows {
        rows,
        offset: channel_range.start,
        history: None,
    };
    if coefficients.prepared {
        step_tokens_inner::<true, true, true, false>(
            history,
            output,
            channels,
            coefficients.values,
            width,
            1.0,
            projections,
        )
    } else {
        step_tokens_inner::<true, true, false, false>(
            history,
            output,
            channels,
            coefficients.values,
            width,
            1.0,
            projections,
        )
    }
}

/// Convolves projected rows directly from immutable committed history.
///
/// Eligible multi-token NEON execution loads each original history group once
/// and writes its final history directly, without a preliminary history copy.
/// Unsupported shapes retain the copy-then-step path. Failure may change only
/// provisional output and next history; committed history is never mutated.
///
/// # Errors
/// Rejects invalid geometry before mutation, or nonfinite convolution outputs.
pub(crate) fn step_silu_token_rows_from_coefficients(
    previous: &[f32],
    history: &mut [f32],
    rows: &[Vec<f32>],
    channel_range: &std::ops::Range<usize>,
    coefficients: CoefficientSlice<'_>,
    width: usize,
    output: &mut [f32],
) -> Result<()> {
    step_token_rows_from_coefficients::<false>(
        previous,
        history,
        rows,
        channel_range,
        coefficients,
        width,
        1.0,
        output,
    )
}

/// Convolves projected rows directly from immutable committed history, fuses
/// pinned `SiLU` in registers, and applies per-token clamped L2 normalization
/// in exact `f64` increasing-channel order matching [`super::l2_norm_in_place`].
///
/// # Errors
/// Rejects invalid geometry, nonpositive/nonfinite `epsilon`, or nonfinite
/// convolution inputs and outputs.
#[expect(
    clippy::too_many_arguments,
    reason = "Keep committed history, output, projected rows, prepared coefficients, width, and L2 epsilon explicit."
)]
pub(crate) fn step_silu_clamped_l2_token_rows_from_coefficients(
    previous: &[f32],
    history: &mut [f32],
    rows: &[Vec<f32>],
    channel_range: &std::ops::Range<usize>,
    coefficients: CoefficientSlice<'_>,
    width: usize,
    epsilon: f32,
    output: &mut [f32],
) -> Result<()> {
    step_token_rows_from_coefficients::<true>(
        previous,
        history,
        rows,
        channel_range,
        coefficients,
        width,
        epsilon,
        output,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "Share validation and dispatch across plain SiLU and fused SiLU+clamped-L2 multi-token paths."
)]
fn step_token_rows_from_coefficients<const CLAMPED_L2: bool>(
    previous: &[f32],
    history: &mut [f32],
    rows: &[Vec<f32>],
    channel_range: &std::ops::Range<usize>,
    coefficients: CoefficientSlice<'_>,
    width: usize,
    epsilon: f32,
    output: &mut [f32],
) -> Result<()> {
    if CLAMPED_L2 && (!epsilon.is_finite() || epsilon <= 0.0) {
        return Err(invalid(
            "pinned convolution normalization requires positive finite epsilon",
        ));
    }
    let channels = channel_range
        .end
        .checked_sub(channel_range.start)
        .filter(|&channels| channels != 0)
        .ok_or_else(|| invalid("pinned convolution projection range mismatch"))?;
    if previous.len() != history.len()
        || rows.iter().any(|row| row.len() < channel_range.end)
        || rows.len().checked_mul(channels) != Some(output.len())
    {
        return Err(invalid("pinned convolution projection row mismatch"));
    }
    let projections = ProjectionRows {
        rows,
        offset: channel_range.start,
        history: Some(previous),
    };
    if coefficients.prepared {
        step_tokens_inner::<true, true, true, CLAMPED_L2>(
            history,
            output,
            channels,
            coefficients.values,
            width,
            epsilon,
            projections,
        )
    } else {
        step_tokens_inner::<true, true, false, CLAMPED_L2>(
            history,
            output,
            channels,
            coefficients.values,
            width,
            epsilon,
            projections,
        )
    }
}

#[derive(Clone, Copy)]
struct ProjectionRows<'a> {
    rows: &'a [Vec<f32>],
    offset: usize,
    history: Option<&'a [f32]>,
}

impl<'a> ProjectionRows<'a> {
    fn chunk(self, token: usize, column: usize, width: usize) -> &'a [f32] {
        &self.rows[token][self.offset + column..self.offset + column + width]
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Keep multi-token NEON register-sliding convolution, optional SiLU/L2 fusion and fallback together."
)]
fn step_tokens_inner<
    const SILU: bool,
    const DIRECT: bool,
    const PREPARED: bool,
    const CLAMPED_L2: bool,
>(
    history: &mut [f32],
    tokens: &mut [f32],
    channels: usize,
    coefficients: &[f32],
    width: usize,
    epsilon: f32,
    projections: ProjectionRows<'_>,
) -> Result<()> {
    if width == 0 {
        return Err(invalid("pinned convolution requires coefficients"));
    }
    if CLAMPED_L2 && (!epsilon.is_finite() || epsilon <= 0.0) {
        return Err(invalid(
            "pinned convolution normalization requires positive finite epsilon",
        ));
    }
    let hist_width = width - 1;
    if channels == 0
        || !tokens.len().is_multiple_of(channels)
        || coefficients.len() != channels.saturating_mul(width)
        || history.len() != channels.saturating_mul(hist_width)
        || (PREPARED && (width != 4 || !channels.is_multiple_of(4)))
    {
        return Err(invalid("pinned convolution history width mismatch"));
    }
    let count = tokens.len() / channels;
    if count == 0 {
        if let Some(previous) = projections.history {
            history.copy_from_slice(previous);
        }
        return Ok(());
    }
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if width == 4
        && channels.is_multiple_of(4)
        && let Some(neon) = fearless_simd::Level::baseline().as_neon()
    {
        use fearless_simd::{f32x4, prelude::*};
        let zero = f32x4::splat(neon, 0.0);
        let one = f32x4::splat(neon, 1.0);
        let mut finite_mask = zero.is_finite();
        let mut stack_squares = [0.0_f64; 64];
        let mut heap_squares = Vec::new();
        let squares: &mut [f64] = if CLAMPED_L2 {
            if count <= stack_squares.len() {
                &mut stack_squares[..count]
            } else {
                heap_squares.try_reserve_exact(count)?;
                heap_squares.resize(count, 0.0);
                &mut heap_squares
            }
        } else {
            &mut []
        };
        let (h_pairs, h_rem24) = history.as_chunks_mut::<24>();
        let (c_pairs, c_rem32) = coefficients.as_chunks::<32>();
        for (pair_idx, (h_pair, c_pair)) in h_pairs.iter_mut().zip(c_pairs).enumerate() {
            let [tap0_0, tap0_1, tap0_2, tap0_3] =
                coefficient_taps::<PREPARED>(neon, &c_pair[0..16]);
            let [tap1_0, tap1_1, tap1_2, tap1_3] =
                coefficient_taps::<PREPARED>(neon, &c_pair[16..32]);
            let h_source = projections
                .history
                .map_or(&h_pair[..], |previous| &previous[pair_idx * 24..][..24]);
            let mut h0_t0 =
                f32x4::load_array(neon, [h_source[0], h_source[3], h_source[6], h_source[9]]);
            let mut h0_t1 =
                f32x4::load_array(neon, [h_source[1], h_source[4], h_source[7], h_source[10]]);
            let mut h0_t2 =
                f32x4::load_array(neon, [h_source[2], h_source[5], h_source[8], h_source[11]]);
            let mut h1_t0 = f32x4::load_array(
                neon,
                [h_source[12], h_source[15], h_source[18], h_source[21]],
            );
            let mut h1_t1 = f32x4::load_array(
                neon,
                [h_source[13], h_source[16], h_source[19], h_source[22]],
            );
            let mut h1_t2 = f32x4::load_array(
                neon,
                [h_source[14], h_source[17], h_source[20], h_source[23]],
            );
            let col = pair_idx * 8;
            for (token, token_row) in tokens.chunks_exact_mut(channels).take(count).enumerate() {
                let m_slice = &mut token_row[col..col + 8];
                let projected = if DIRECT {
                    projections.chunk(token, col, 8)
                } else {
                    &*m_slice
                };
                let p0 = f32x4::from_slice(neon, &projected[0..4]);
                let p1 = f32x4::from_slice(neon, &projected[4..8]);
                let mut sum0 = zero;
                let mut sum1 = zero;
                sum0 = h0_t0.mul_add_precise(tap0_0, sum0);
                sum1 = h1_t0.mul_add_precise(tap1_0, sum1);
                sum0 = h0_t1.mul_add_precise(tap0_1, sum0);
                sum1 = h1_t1.mul_add_precise(tap1_1, sum1);
                sum0 = h0_t2.mul_add_precise(tap0_2, sum0);
                sum1 = h1_t2.mul_add_precise(tap1_2, sum1);
                let out0 = p0.mul_add_precise(tap0_3, sum0);
                let out1 = p1.mul_add_precise(tap1_3, sum1);
                finite_mask = finite_mask & out0.is_finite() & out1.is_finite();
                if SILU {
                    let s0 =
                        out0 / (one + super::pinned_activations::vector_exp_x4(neon, zero - out0));
                    let s1 =
                        out1 / (one + super::pinned_activations::vector_exp_x4(neon, zero - out1));
                    s0.store_slice(&mut m_slice[0..4]);
                    s1.store_slice(&mut m_slice[4..8]);
                    if CLAMPED_L2 {
                        finite_mask = finite_mask & s0.is_finite() & s1.is_finite();
                        let sq0 = (s0 * s0).to_array();
                        let sq1 = (s1 * s1).to_array();
                        let acc = &mut squares[token];
                        *acc += f64::from(sq0[0]);
                        *acc += f64::from(sq0[1]);
                        *acc += f64::from(sq0[2]);
                        *acc += f64::from(sq0[3]);
                        *acc += f64::from(sq1[0]);
                        *acc += f64::from(sq1[1]);
                        *acc += f64::from(sq1[2]);
                        *acc += f64::from(sq1[3]);
                    }
                } else {
                    out0.store_slice(&mut m_slice[0..4]);
                    out1.store_slice(&mut m_slice[4..8]);
                }
                h0_t0 = h0_t1;
                h0_t1 = h0_t2;
                h0_t2 = p0;
                h1_t0 = h1_t1;
                h1_t1 = h1_t2;
                h1_t2 = p1;
            }
            let t0_0 = h0_t0.to_array();
            let t0_1 = h0_t1.to_array();
            let t0_2 = h0_t2.to_array();
            let t1_0 = h1_t0.to_array();
            let t1_1 = h1_t1.to_array();
            let t1_2 = h1_t2.to_array();
            *h_pair = [
                t0_0[0], t0_1[0], t0_2[0], t0_0[1], t0_1[1], t0_2[1], t0_0[2], t0_1[2], t0_2[2],
                t0_0[3], t0_1[3], t0_2[3], t1_0[0], t1_1[0], t1_2[0], t1_0[1], t1_1[1], t1_2[1],
                t1_0[2], t1_1[2], t1_2[2], t1_0[3], t1_1[3], t1_2[3],
            ];
        }
        let base_group = h_pairs.len() * 2;
        let (h_chunks, _) = h_rem24.as_chunks_mut::<12>();
        let (c_chunks, _) = c_rem32.as_chunks::<16>();
        for (group, (h_chunk, c_chunk)) in h_chunks.iter_mut().zip(c_chunks).enumerate() {
            let [tap0, tap1, tap2, tap3] = coefficient_taps::<PREPARED>(neon, &c_chunk[0..16]);
            let history_offset = (base_group + group) * 12;
            let h_source = projections.history.map_or(&h_chunk[..], |previous| {
                &previous[history_offset..history_offset + 12]
            });
            let mut h_t0 =
                f32x4::load_array(neon, [h_source[0], h_source[3], h_source[6], h_source[9]]);
            let mut h_t1 =
                f32x4::load_array(neon, [h_source[1], h_source[4], h_source[7], h_source[10]]);
            let mut h_t2 =
                f32x4::load_array(neon, [h_source[2], h_source[5], h_source[8], h_source[11]]);
            let col = (base_group + group) * 4;
            for (token, token_row) in tokens.chunks_exact_mut(channels).take(count).enumerate() {
                let m_chunk = &mut token_row[col..col + 4];
                let projected = if DIRECT {
                    projections.chunk(token, col, 4)
                } else {
                    &*m_chunk
                };
                let p = f32x4::from_slice(neon, projected);
                let mut sum = zero;
                sum = h_t0.mul_add_precise(tap0, sum);
                sum = h_t1.mul_add_precise(tap1, sum);
                sum = h_t2.mul_add_precise(tap2, sum);
                let out = p.mul_add_precise(tap3, sum);
                finite_mask &= out.is_finite();
                if SILU {
                    let silu =
                        out / (one + super::pinned_activations::vector_exp_x4(neon, zero - out));
                    silu.store_slice(m_chunk);
                    if CLAMPED_L2 {
                        finite_mask &= silu.is_finite();
                        let sq = (silu * silu).to_array();
                        let acc = &mut squares[token];
                        *acc += f64::from(sq[0]);
                        *acc += f64::from(sq[1]);
                        *acc += f64::from(sq[2]);
                        *acc += f64::from(sq[3]);
                    }
                } else {
                    out.store_slice(m_chunk);
                }
                h_t0 = h_t1;
                h_t1 = h_t2;
                h_t2 = p;
            }
            let t0 = h_t0.to_array();
            let t1 = h_t1.to_array();
            let t2 = h_t2.to_array();
            *h_chunk = [
                t0[0], t1[0], t2[0], t0[1], t1[1], t2[1], t0[2], t1[2], t2[2], t0[3], t1[3], t2[3],
            ];
        }
        if !finite_mask.all_true() {
            return Err(invalid("nonfinite kernel output"));
        }
        if CLAMPED_L2 {
            for (token_out, &sq_sum) in tokens.chunks_exact_mut(channels).zip(&*squares) {
                let scale = l2_scale_from_squares(sq_sum, epsilon);
                scale_l2_head_neon(neon, token_out, scale);
            }
        }
        return Ok(());
    }
    // Unsupported shapes and targets retain the original complete raw staging
    // before scalar execution, including unchanged later tokens on failure.
    if let Some(previous) = projections.history {
        history.copy_from_slice(previous);
    }
    if DIRECT {
        for (token, token_slice) in tokens.chunks_exact_mut(channels).enumerate() {
            token_slice.copy_from_slice(projections.chunk(token, 0, channels));
        }
    }
    // The admitted native kernel also handles a singleton tile directly from
    // its immutable projections and history. Keep copy-then-step only for
    // unsupported geometry or targets, preserving their failure mutation.
    for token_slice in tokens.chunks_exact_mut(channels) {
        step_in_place_inner::<SILU, PREPARED>(history, token_slice, coefficients, width)?;
        if CLAMPED_L2 {
            super::l2_norm_in_place(token_slice, epsilon);
        }
    }
    Ok(())
}

#[expect(
    clippy::too_many_lines,
    reason = "Keep in-place NEON four-channel convolution, optional SiLU fusion and scalar fallback together."
)]
fn step_in_place_inner<const SILU: bool, const PREPARED: bool>(
    history: &mut [f32],
    mixed: &mut [f32],
    coefficients: &[f32],
    width: usize,
) -> Result<()> {
    if width == 0 {
        return Err(invalid("pinned convolution requires coefficients"));
    }
    let hist_width = width - 1;
    if coefficients.len() != mixed.len().saturating_mul(width)
        || history.len() != mixed.len().saturating_mul(hist_width)
        || (PREPARED && (width != 4 || !mixed.len().is_multiple_of(4)))
    {
        return Err(invalid("pinned convolution history width mismatch"));
    }
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if width == 4
        && let Some(neon) = fearless_simd::Level::baseline().as_neon()
    {
        use fearless_simd::{f32x4, prelude::*};
        let zero = f32x4::splat(neon, 0.0);
        let one = f32x4::splat(neon, 1.0);
        {
            let mut finite_mask = zero.is_finite();
            let (m_pairs, m_rem8) = mixed.as_chunks::<8>();
            let (h_pairs, h_rem24) = history.as_chunks::<24>();
            let (c_pairs, c_rem32) = coefficients.as_chunks::<32>();
            for ((m_pair, h_pair), c_pair) in m_pairs.iter().zip(h_pairs).zip(c_pairs) {
                let [tap0_0, tap0_1, tap0_2, tap0_3] =
                    coefficient_taps::<PREPARED>(neon, &c_pair[0..16]);
                let [tap1_0, tap1_1, tap1_2, tap1_3] =
                    coefficient_taps::<PREPARED>(neon, &c_pair[16..32]);
                let h0_t0 = f32x4::load_array(neon, [h_pair[0], h_pair[3], h_pair[6], h_pair[9]]);
                let h0_t1 = f32x4::load_array(neon, [h_pair[1], h_pair[4], h_pair[7], h_pair[10]]);
                let h0_t2 = f32x4::load_array(neon, [h_pair[2], h_pair[5], h_pair[8], h_pair[11]]);
                let h1_t0 =
                    f32x4::load_array(neon, [h_pair[12], h_pair[15], h_pair[18], h_pair[21]]);
                let h1_t1 =
                    f32x4::load_array(neon, [h_pair[13], h_pair[16], h_pair[19], h_pair[22]]);
                let h1_t2 =
                    f32x4::load_array(neon, [h_pair[14], h_pair[17], h_pair[20], h_pair[23]]);
                let p0 = f32x4::from_slice(neon, &m_pair[0..4]);
                let p1 = f32x4::from_slice(neon, &m_pair[4..8]);
                let mut sum0 = zero;
                let mut sum1 = zero;
                sum0 = h0_t0.mul_add_precise(tap0_0, sum0);
                sum1 = h1_t0.mul_add_precise(tap1_0, sum1);
                sum0 = h0_t1.mul_add_precise(tap0_1, sum0);
                sum1 = h1_t1.mul_add_precise(tap1_1, sum1);
                sum0 = h0_t2.mul_add_precise(tap0_2, sum0);
                sum1 = h1_t2.mul_add_precise(tap1_2, sum1);
                let out0 = p0.mul_add_precise(tap0_3, sum0);
                let out1 = p1.mul_add_precise(tap1_3, sum1);
                finite_mask = finite_mask & out0.is_finite() & out1.is_finite();
            }
            let (m_chunks, m_rem) = m_rem8.as_chunks::<4>();
            let (h_chunks, h_rem) = h_rem24.as_chunks::<12>();
            let (c_chunks, c_rem) = c_rem32.as_chunks::<16>();
            for ((m_chunk, h_chunk), c_chunk) in m_chunks.iter().zip(h_chunks).zip(c_chunks) {
                let [tap0, tap1, tap2, tap3] = coefficient_taps::<PREPARED>(neon, &c_chunk[0..16]);
                let h_t0 =
                    f32x4::load_array(neon, [h_chunk[0], h_chunk[3], h_chunk[6], h_chunk[9]]);
                let h_t1 =
                    f32x4::load_array(neon, [h_chunk[1], h_chunk[4], h_chunk[7], h_chunk[10]]);
                let h_t2 =
                    f32x4::load_array(neon, [h_chunk[2], h_chunk[5], h_chunk[8], h_chunk[11]]);
                let p = f32x4::from_slice(neon, m_chunk);
                let mut sum = zero;
                sum = h_t0.mul_add_precise(tap0, sum);
                sum = h_t1.mul_add_precise(tap1, sum);
                sum = h_t2.mul_add_precise(tap2, sum);
                let out = p.mul_add_precise(tap3, sum);
                finite_mask &= out.is_finite();
            }
            if !finite_mask.all_true() {
                return Err(invalid("nonfinite kernel output"));
            }
            for ((&projected, h_slice), c_slice) in m_rem
                .iter()
                .zip(h_rem.as_chunks::<3>().0)
                .zip(c_rem.as_chunks::<4>().0)
            {
                row(h_slice, projected, c_slice)?;
            }
        }
        let (m_pairs, m_rem8) = mixed.as_chunks_mut::<8>();
        let (h_pairs, h_rem24) = history.as_chunks_mut::<24>();
        let (c_pairs, c_rem32) = coefficients.as_chunks::<32>();
        for ((m_pair, h_pair), c_pair) in m_pairs.iter_mut().zip(h_pairs).zip(c_pairs) {
            let [tap0_0, tap0_1, tap0_2, tap0_3] =
                coefficient_taps::<PREPARED>(neon, &c_pair[0..16]);
            let [tap1_0, tap1_1, tap1_2, tap1_3] =
                coefficient_taps::<PREPARED>(neon, &c_pair[16..32]);
            let h0_t0 = f32x4::load_array(neon, [h_pair[0], h_pair[3], h_pair[6], h_pair[9]]);
            let h0_t1 = f32x4::load_array(neon, [h_pair[1], h_pair[4], h_pair[7], h_pair[10]]);
            let h0_t2 = f32x4::load_array(neon, [h_pair[2], h_pair[5], h_pair[8], h_pair[11]]);
            let h1_t0 = f32x4::load_array(neon, [h_pair[12], h_pair[15], h_pair[18], h_pair[21]]);
            let h1_t1 = f32x4::load_array(neon, [h_pair[13], h_pair[16], h_pair[19], h_pair[22]]);
            let h1_t2 = f32x4::load_array(neon, [h_pair[14], h_pair[17], h_pair[20], h_pair[23]]);
            let p0 = f32x4::from_slice(neon, &m_pair[0..4]);
            let p1 = f32x4::from_slice(neon, &m_pair[4..8]);
            let mut sum0 = zero;
            let mut sum1 = zero;
            sum0 = h0_t0.mul_add_precise(tap0_0, sum0);
            sum1 = h1_t0.mul_add_precise(tap1_0, sum1);
            sum0 = h0_t1.mul_add_precise(tap0_1, sum0);
            sum1 = h1_t1.mul_add_precise(tap1_1, sum1);
            sum0 = h0_t2.mul_add_precise(tap0_2, sum0);
            sum1 = h1_t2.mul_add_precise(tap1_2, sum1);
            let out0 = p0.mul_add_precise(tap0_3, sum0);
            let out1 = p1.mul_add_precise(tap1_3, sum1);
            let [p0_0, p0_1, p0_2, p0_3, p1_0, p1_1, p1_2, p1_3] = *m_pair;
            if SILU {
                let s0 = out0 / (one + super::pinned_activations::vector_exp_x4(neon, zero - out0));
                let s1 = out1 / (one + super::pinned_activations::vector_exp_x4(neon, zero - out1));
                s0.store_slice(&mut m_pair[0..4]);
                s1.store_slice(&mut m_pair[4..8]);
            } else {
                out0.store_slice(&mut m_pair[0..4]);
                out1.store_slice(&mut m_pair[4..8]);
            }
            *h_pair = [
                h_pair[1], h_pair[2], p0_0, h_pair[4], h_pair[5], p0_1, h_pair[7], h_pair[8], p0_2,
                h_pair[10], h_pair[11], p0_3, h_pair[13], h_pair[14], p1_0, h_pair[16], h_pair[17],
                p1_1, h_pair[19], h_pair[20], p1_2, h_pair[22], h_pair[23], p1_3,
            ];
        }
        let (m_chunks, m_rem) = m_rem8.as_chunks_mut::<4>();
        let (h_chunks, h_rem) = h_rem24.as_chunks_mut::<12>();
        let (c_chunks, c_rem) = c_rem32.as_chunks::<16>();
        for ((m_chunk, h_chunk), c_chunk) in m_chunks.iter_mut().zip(h_chunks).zip(c_chunks) {
            let [tap0, tap1, tap2, tap3] = coefficient_taps::<PREPARED>(neon, &c_chunk[0..16]);
            let h_t0 = f32x4::load_array(neon, [h_chunk[0], h_chunk[3], h_chunk[6], h_chunk[9]]);
            let h_t1 = f32x4::load_array(neon, [h_chunk[1], h_chunk[4], h_chunk[7], h_chunk[10]]);
            let h_t2 = f32x4::load_array(neon, [h_chunk[2], h_chunk[5], h_chunk[8], h_chunk[11]]);
            let p = f32x4::from_slice(neon, m_chunk);
            let mut sum = zero;
            sum = h_t0.mul_add_precise(tap0, sum);
            sum = h_t1.mul_add_precise(tap1, sum);
            sum = h_t2.mul_add_precise(tap2, sum);
            let out = p.mul_add_precise(tap3, sum);
            let [p0, p1, p2, p3] = *m_chunk;
            if SILU {
                (out / (one + super::pinned_activations::vector_exp_x4(neon, zero - out)))
                    .store_slice(m_chunk);
            } else {
                out.store_slice(m_chunk);
            }
            *h_chunk = [
                h_chunk[1],
                h_chunk[2],
                p0,
                h_chunk[4],
                h_chunk[5],
                p1,
                h_chunk[7],
                h_chunk[8],
                p2,
                h_chunk[10],
                h_chunk[11],
                p3,
            ];
        }
        for ((mixed_value, h_slice), c_slice) in m_rem
            .iter_mut()
            .zip(h_rem.as_chunks_mut::<3>().0)
            .zip(c_rem.as_chunks::<4>().0)
        {
            let projected = *mixed_value;
            *mixed_value = row(h_slice, projected, c_slice)?;
            h_slice[0] = h_slice[1];
            h_slice[1] = h_slice[2];
            h_slice[2] = projected;
        }
        if SILU {
            super::pinned_activations::silu_in_place(m_rem);
        }
        return Ok(());
    }
    for (channel, &projected) in mixed.iter().enumerate() {
        let start = channel * hist_width;
        let prepared_row;
        let coeff = if PREPARED {
            prepared_row = prepared_coefficient_row(coefficients, channel);
            &prepared_row[..]
        } else {
            &coefficients[channel * width..(channel + 1) * width]
        };
        row(&history[start..start + hist_width], projected, coeff)?;
    }
    for (channel, mixed_value) in mixed.iter_mut().enumerate() {
        let projected = *mixed_value;
        let start = channel * hist_width;
        let prepared_row;
        let coeff = if PREPARED {
            prepared_row = prepared_coefficient_row(coefficients, channel);
            &prepared_row[..]
        } else {
            &coefficients[channel * width..(channel + 1) * width]
        };
        *mixed_value = row(&history[start..start + hist_width], projected, coeff)?;
        if hist_width == 3 {
            history[start] = history[start + 1];
            history[start + 1] = history[start + 2];
            history[start + 2] = projected;
        } else if hist_width > 0 {
            history[start..start + hist_width].rotate_left(1);
            history[start + hist_width - 1] = projected;
        }
    }
    if SILU {
        super::pinned_activations::silu_in_place(mixed);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::io::{Cursor, Read};

    use serde::Deserialize;

    use super::{
        Coefficients, row, step_in_place, step_into, step_silu_clamped_l2_into_coefficients,
        step_silu_in_place, step_silu_into, step_silu_into_coefficients, step_silu_token_rows_into,
        step_silu_tokens_in_place,
    };
    use crate::Result;

    #[derive(Deserialize)]
    struct Capture {
        runtime_commit: String,
        runtime_dll_sha256: BTreeMap<String, String>,
        fixture_bytes: usize,
        fixture_sha256: String,
    }

    fn word(input: &mut Cursor<&[u8]>) -> Result<u32> {
        let mut bytes = [0; 4];
        input.read_exact(&mut bytes)?;
        Ok(u32::from_le_bytes(bytes))
    }

    fn values(input: &mut Cursor<&[u8]>, count: usize) -> Result<Vec<f32>> {
        (0..count)
            .map(|_| word(input).map(f32::from_bits))
            .collect()
    }

    fn bits(values: &[f32]) -> Vec<u32> {
        values.iter().copied().map(f32::to_bits).collect()
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Verify row, step_into, step_in_place, step_silu_into and step_silu_in_place together."
    )]
    fn pinned_convolution_matches_native_zero_partial_and_full_history() -> Result<()> {
        let bytes = include_bytes!("../../tests/fixtures/swift-convolution-native.bin");
        let capture: Capture = serde_json::from_str(include_str!(
            "../../tests/fixtures/swift-convolution-native.json"
        ))?;
        let hash = const_hex::encode(bonsai_native_hash::hash_bytes(bytes)?);
        assert_eq!(bytes.len(), capture.fixture_bytes);
        assert_eq!(hash, capture.fixture_sha256);
        assert_eq!(
            hash,
            "02adf53bc96410e4402e3f77a0e4201a0d3cbb4a4b7aa53784025cc65de2119d"
        );
        assert_eq!(
            capture.runtime_commit,
            "73bfe6cc485554822f80c473a3c0c4f25e80f41b"
        );
        assert_eq!(
            capture
                .runtime_dll_sha256
                .get("ggml-cpu.dll")
                .map(String::as_str),
            Some("701b354a38b25e5c6dc57a1559f71cd26b2d0f8d69c1576a0e77a59a4273d2ab")
        );
        let mut input = Cursor::new(bytes.as_slice());
        let mut magic = [0; 8];
        input.read_exact(&mut magic)?;
        assert_eq!(&magic, b"SWCONV01");
        let cases = word(&mut input)?;
        assert_eq!(cases, 15);
        for case in 0..cases {
            let width = usize::try_from(word(&mut input)?)?;
            let channels = usize::try_from(word(&mut input)?)?;
            let history = usize::try_from(word(&mut input)?)?;
            let cancellation = word(&mut input)?;
            assert!(matches!(width, 1 | 2 | 4) && matches!(channels, 64 | 65));
            assert!(history < width && cancellation <= 1);
            let signal = values(&mut input, width * channels)?;
            let coefficients = values(&mut input, width * channels)?;
            let native = values(&mut input, channels)?;
            let hist_width = width - 1;
            let mut flat_history = Vec::with_capacity(channels * hist_width);
            let mut mixed = Vec::with_capacity(channels);
            for (channel, ((signal, coeff), &expected)) in signal
                .chunks_exact(width)
                .zip(coefficients.chunks_exact(width))
                .zip(&native)
                .enumerate()
            {
                assert_eq!(
                    row(&signal[..hist_width], signal[hist_width], coeff)?.to_bits(),
                    expected.to_bits(),
                    "case {case}, channel {channel}"
                );
                flat_history.extend_from_slice(&signal[..hist_width]);
                mixed.push(signal[hist_width]);
            }
            let mut mixed_into = mixed.clone();
            let mut next_history = vec![0.0; flat_history.len()];
            step_into(
                &flat_history,
                &mut mixed_into,
                &coefficients,
                width,
                &mut next_history,
            )?;
            let mut mixed_silu_into = mixed.clone();
            let mut next_silu_history = vec![0.0; flat_history.len()];
            step_silu_into(
                &flat_history,
                &mut mixed_silu_into,
                &coefficients,
                width,
                &mut next_silu_history,
            )?;
            let mut mixed_silu_in_place = mixed.clone();
            let mut in_place_silu_history = flat_history.clone();
            step_silu_in_place(
                &mut in_place_silu_history,
                &mut mixed_silu_in_place,
                &coefficients,
                width,
            )?;
            let mut mixed_in_place = mixed;
            let mut in_place_history = flat_history;
            step_in_place(
                &mut in_place_history,
                &mut mixed_in_place,
                &coefficients,
                width,
            )?;
            let expected_bits = bits(&native);
            assert_eq!(bits(&mixed_into), expected_bits, "step_into case {case}");
            assert_eq!(
                bits(&mixed_in_place),
                expected_bits,
                "step_in_place case {case}"
            );
            assert_eq!(
                bits(&next_history),
                bits(&in_place_history),
                "history update case {case}"
            );
            let mut expected_silu = native;
            super::super::pinned_activations::silu_in_place(&mut expected_silu);
            let expected_silu_bits = bits(&expected_silu);
            assert_eq!(
                bits(&mixed_silu_into),
                expected_silu_bits,
                "step_silu_into case {case}"
            );
            assert_eq!(
                bits(&mixed_silu_in_place),
                expected_silu_bits,
                "step_silu_in_place case {case}"
            );
            assert_eq!(
                bits(&next_silu_history),
                bits(&next_history),
                "step_silu_into history case {case}"
            );
            assert_eq!(
                bits(&in_place_silu_history),
                bits(&in_place_history),
                "step_silu_in_place history case {case}"
            );
        }
        assert_eq!(input.position(), u64::try_from(bytes.len())?);
        Ok(())
    }

    #[test]
    fn pinned_convolution_rejects_invalid_rows_and_nonfinite_results() {
        assert!(row(&[], 1.0, &[]).is_err());
        assert!(row(&[1.0], 2.0, &[3.0]).is_err());
        assert!(row(&[], f32::MAX, &[2.0]).is_err());
        assert!(row(&[f32::NAN], 1.0, &[1.0, 1.0]).is_err());
    }

    #[test]
    fn pinned_convolution_rejects_nonfinite_copied_state_with_zero_coefficients() {
        // Cover the eight-channel loop, four-channel remainder, scalar tail and generic width.
        for (channels, width) in [(8, 4), (12, 4), (13, 4), (1, 2)] {
            let history_len = channels * (width - 1);
            let history = vec![0.0; history_len];
            let mixed = vec![0.0; channels];
            let coefficients = Coefficients::new(vec![-0.0; channels * width], width, true);
            for poison in [f32::NAN, f32::NEG_INFINITY, f32::INFINITY] {
                let mut bad_history = history.clone();
                let mut bad_mixed = mixed.clone();
                bad_history[history_len - 1] = poison;
                bad_mixed[channels - 1] = poison;
                for (prior, projected) in [(&bad_history, &mixed), (&history, &bad_mixed)] {
                    let mut next = vec![0.0; history_len];
                    assert!(
                        step_silu_into_coefficients(
                            prior,
                            &mut projected.clone(),
                            coefficients.view(),
                            width,
                            &mut next,
                        )
                        .is_err()
                    );
                    assert!(
                        step_silu_clamped_l2_into_coefficients(
                            prior,
                            &mut projected.clone(),
                            coefficients.view(),
                            width,
                            channels,
                            channels,
                            1e-6,
                            &mut next,
                        )
                        .is_err()
                    );
                }
            }
        }
    }

    #[test]
    #[expect(
        clippy::as_conversions,
        clippy::cast_precision_loss,
        clippy::suboptimal_flops,
        reason = "Deterministic synthetic test inputs."
    )]
    fn pinned_convolution_multi_token_matches_single_token_steps_bit_for_bit() -> Result<()> {
        for channels in [8, 128, 65] {
            for width in [4, 2] {
                let hist_width = width - 1;
                let history: Vec<f32> = (0..channels * hist_width)
                    .map(|idx| ((idx * 17 + 3) % 31) as f32 * 0.0625 - 0.5)
                    .collect();
                let coefficients: Vec<f32> = (0..channels * width)
                    .map(|idx| ((idx * 23 + 7) % 29) as f32 * 0.03125 - 0.375)
                    .collect();
                let count = 8;
                let tokens: Vec<f32> = (0..count * channels)
                    .map(|idx| ((idx * 41 + 11) % 37) as f32 * 0.0625 - 0.75)
                    .collect();

                let mut expected_history = history.clone();
                let mut expected_tokens = tokens.clone();
                for token_slice in expected_tokens.chunks_exact_mut(channels) {
                    step_silu_in_place(&mut expected_history, token_slice, &coefficients, width)?;
                }

                let mut actual_history = history;
                let mut actual_tokens = tokens;
                step_silu_tokens_in_place(
                    &mut actual_history,
                    &mut actual_tokens,
                    channels,
                    &coefficients,
                    width,
                )?;
                assert_eq!(bits(&actual_tokens), bits(&expected_tokens));
                assert_eq!(bits(&actual_history), bits(&expected_history));
            }
        }
        Ok(())
    }

    fn scalar_projected_rows(
        history: &mut [f32],
        rows: &[Vec<f32>],
        offset: usize,
        channels: usize,
        coefficients: &[f32],
        width: usize,
    ) -> Vec<f32> {
        let mut output = Vec::new();
        let history_width = width - 1;
        for row in rows {
            for channel in 0..channels {
                let projected = row[offset + channel];
                let history_base = channel * history_width;
                let coefficient_base = channel * width;
                let mut sum = 0.0_f32;
                for tap in 0..history_width {
                    sum = history[history_base + tap]
                        .mul_add(coefficients[coefficient_base + tap], sum);
                }
                sum = projected.mul_add(coefficients[coefficient_base + history_width], sum);
                let exponential = if channel < channels / 4 * 4 {
                    crate::kernels::pinned_activations::vector_exp(0.0 - sum)
                } else {
                    (-sum).exp()
                };
                output.push(sum / (1.0 + exponential));
                for tap in 1..history_width {
                    history[history_base + tap - 1] = history[history_base + tap];
                }
                if history_width != 0 {
                    history[history_base + history_width - 1] = projected;
                }
            }
        }
        output
    }

    #[test]
    fn pinned_convolution_projected_rows_match_independent_scalar_bits() -> Result<()> {
        let samples = [
            -0.0,
            0.0,
            f32::from_bits(1),
            -f32::from_bits(1),
            0.125,
            -0.375,
            100.0,
            -100.0,
            0.75,
        ];
        for channels in [1, 4, 8, 12, 65, 128] {
            for width in [1, 2, 4, 5] {
                for count in [0, 1, 2, 8, 16, 32] {
                    let history: Vec<_> = samples
                        .iter()
                        .copied()
                        .cycle()
                        .take(channels * (width - 1))
                        .collect();
                    let coefficients: Vec<_> = [0.125, -0.25, 0.5, 0.0, -0.0]
                        .into_iter()
                        .cycle()
                        .take(channels * width)
                        .collect();
                    let rows: Vec<Vec<_>> = (0..count)
                        .map(|token| {
                            let mut row = vec![f32::NAN; 3];
                            row.extend(samples.iter().copied().cycle().skip(token).take(channels));
                            row.extend([f32::INFINITY; 2]);
                            row
                        })
                        .collect();
                    let original_rows: Vec<_> = rows.iter().map(|row| bits(row)).collect();
                    let mut expected_history = history.clone();
                    let expected = scalar_projected_rows(
                        &mut expected_history,
                        &rows,
                        3,
                        channels,
                        &coefficients,
                        width,
                    );
                    let mut actual_history = history;
                    let mut actual = vec![f32::NAN; count * channels];
                    step_silu_token_rows_into(
                        &mut actual_history,
                        &rows,
                        &(3..3 + channels),
                        &coefficients,
                        width,
                        &mut actual,
                    )?;
                    assert_eq!(bits(&actual), bits(&expected), "{channels}/{width}/{count}");
                    assert_eq!(bits(&actual_history), bits(&expected_history));
                    assert_eq!(
                        rows.iter().map(|row| bits(row)).collect::<Vec<_>>(),
                        original_rows
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn x1_convolution_history_direct_matches_copied_history_bits() -> Result<()> {
        let samples = [-0.0, 0.0, f32::from_bits(1), -0.375, 0.125, 0.75];
        for channels in [1, 4, 8, 12, 65] {
            for width in [1, 2, 4, 5] {
                let previous: Vec<_> = samples
                    .into_iter()
                    .cycle()
                    .take(channels * (width - 1))
                    .collect();
                let raw: Vec<_> = [0.125, -0.25, 0.5, 0.0]
                    .into_iter()
                    .cycle()
                    .take(channels * width)
                    .collect();
                let coefficients = super::Coefficients::new(raw.clone(), width, true);
                for count in [0, 1, 3, 8] {
                    let rows: Vec<Vec<_>> = (0..count)
                        .map(|token| {
                            let mut row = vec![f32::NAN; 2];
                            row.extend(samples.into_iter().cycle().skip(token).take(channels));
                            row.push(f32::INFINITY);
                            row
                        })
                        .collect();
                    let original_rows: Vec<_> = rows.iter().map(|row| bits(row)).collect();
                    let original_previous = bits(&previous);
                    let mut expected_history = previous.clone();
                    let expected = scalar_projected_rows(
                        &mut expected_history,
                        &rows,
                        2,
                        channels,
                        &raw,
                        width,
                    );
                    let mut actual_history = vec![f32::NAN; previous.len()];
                    let mut actual = vec![f32::NAN; count * channels];
                    super::step_silu_token_rows_from_coefficients(
                        &previous,
                        &mut actual_history,
                        &rows,
                        &(2..2 + channels),
                        coefficients.view(),
                        width,
                        &mut actual,
                    )?;
                    assert_eq!(bits(&actual), bits(&expected), "{channels}/{width}/{count}");
                    assert_eq!(bits(&actual_history), bits(&expected_history));
                    assert_eq!(bits(&previous), original_previous);
                    assert_eq!(
                        rows.iter().map(|row| bits(row)).collect::<Vec<_>>(),
                        original_rows
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn x1_convolution_history_failures_preserve_publication_and_inputs() {
        for channels in [4, 8, 12, 65] {
            for width in [2, 4] {
                for count in [1, 3] {
                    for fault in 0..3 {
                        let mut previous = vec![0.25; channels * (width - 1)];
                        let mut rows = vec![vec![0.5; channels + 2]; count];
                        let mut raw = vec![0.125; channels * width];
                        match fault {
                            0 => rows[count - 1][channels] = f32::INFINITY,
                            1 => raw[channels * width - 2] = f32::NAN,
                            _ => previous[channels * (width - 1) - 1] = f32::INFINITY,
                        }
                        let coefficients = super::Coefficients::new(raw, width, true);
                        let original_previous = bits(&previous);
                        let original_rows: Vec<_> = rows.iter().map(|row| bits(row)).collect();
                        let mut expected_history = previous.clone();
                        let mut expected = vec![-999.0; count * channels];
                        assert!(
                            super::step_silu_token_rows_into_coefficients(
                                &mut expected_history,
                                &rows,
                                &(1..1 + channels),
                                coefficients.view(),
                                width,
                                &mut expected,
                            )
                            .is_err()
                        );
                        let mut actual_history = vec![-999.0; previous.len()];
                        let mut actual = vec![-999.0; count * channels];
                        assert!(
                            super::step_silu_token_rows_from_coefficients(
                                &previous,
                                &mut actual_history,
                                &rows,
                                &(1..1 + channels),
                                coefficients.view(),
                                width,
                                &mut actual,
                            )
                            .is_err()
                        );
                        assert_eq!(bits(&actual), bits(&expected));
                        assert_eq!(bits(&actual_history), bits(&expected_history));
                        assert_eq!(bits(&previous), original_previous);
                        assert_eq!(
                            rows.iter().map(|row| bits(row)).collect::<Vec<_>>(),
                            original_rows
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn x1_singleton_convolution_retries_dirty_delta_with_scalar_bits() -> Result<()> {
        let samples = [-0.0, 0.0, f32::from_bits(1), -0.375, 0.125, 0.75];
        for channels in [4, 5, 8, 12, 128] {
            for width in [2, 4] {
                let previous: Vec<_> = samples
                    .into_iter()
                    .cycle()
                    .take(channels * (width - 1))
                    .collect();
                let previous_bits = bits(&previous);
                let raw: Vec<_> = [0.125, -0.25, 0.5, -0.0]
                    .into_iter()
                    .cycle()
                    .take(channels * width)
                    .collect();
                let mut row = vec![f32::INFINITY; 2];
                row.extend(samples.into_iter().cycle().take(channels));
                row.push(f32::NAN);
                let rows = [row];
                let source_bits = bits(&rows[0]);
                let mut oracle_history = previous.clone();
                let oracle =
                    scalar_projected_rows(&mut oracle_history, &rows, 2, channels, &raw, width);
                for prepare in [false, true] {
                    let coefficients = super::Coefficients::new(raw.clone(), width, prepare);
                    let mut next = vec![f32::NAN; previous.len()];
                    let mut output = vec![f32::NAN; channels];
                    let mut bad_rows = rows.clone();
                    bad_rows[0][channels + 1] = f32::NAN;
                    assert!(
                        super::step_silu_token_rows_from_coefficients(
                            &previous,
                            &mut next,
                            &bad_rows,
                            &(2..2 + channels),
                            coefficients.view(),
                            width,
                            &mut output,
                        )
                        .is_err()
                    );
                    assert_eq!(bits(&previous), previous_bits);
                    super::step_silu_token_rows_from_coefficients(
                        &previous,
                        &mut next,
                        &rows,
                        &(2..2 + channels),
                        coefficients.view(),
                        width,
                        &mut output,
                    )?;
                    assert_eq!(bits(&next), bits(&oracle_history));
                    assert_eq!(bits(&output), bits(&oracle));
                    assert_eq!(bits(&previous), previous_bits);
                    assert_eq!(bits(&rows[0]), source_bits);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn x1_convolution_history_rejects_geometry_before_mutation() {
        let coefficients = super::Coefficients::new(vec![0.125; 16], 4, true);
        let previous = vec![0.25; 12];
        for fault in 0..4 {
            let mut next = vec![-999.0; 12];
            let mut output = vec![-999.0; 8];
            let rows = vec![vec![0.5; if fault == 1 { 3 } else { 4 }]; 2];
            assert!(
                super::step_silu_token_rows_from_coefficients(
                    if fault == 0 {
                        &previous[..11]
                    } else {
                        &previous
                    },
                    &mut next,
                    &rows,
                    &(0..4),
                    coefficients.view(),
                    if fault == 2 {
                        0
                    } else if fault == 3 {
                        3
                    } else {
                        4
                    },
                    &mut output,
                )
                .is_err()
            );
            assert_eq!(next, vec![-999.0; 12]);
            assert_eq!(output, vec![-999.0; 8]);
            assert_eq!(previous, vec![0.25; 12]);
        }
    }

    #[test]
    fn x1_convolution_preparation_preserves_storage_and_fallback_layouts() {
        for width in [1, 2, 3, 4, 5] {
            for channels in [1, 3, 4, 8, 12, 128] {
                for pinned in [false, true] {
                    let values: Vec<_> = [0.0, -0.0, f32::from_bits(1), -0.375, 1.25]
                        .into_iter()
                        .cycle()
                        .take(channels * width)
                        .collect();
                    let original = bits(&values);
                    let address = values.as_ptr();
                    let capacity = values.capacity();
                    let coefficients = super::Coefficients::new(values, width, pinned);
                    assert_eq!(coefficients.values.as_ptr(), address);
                    assert_eq!(coefficients.values.capacity(), capacity);
                    assert_eq!(coefficients.values.len(), channels * width);
                    let prepared = pinned && width == 4 && channels.is_multiple_of(4);
                    assert_eq!(coefficients.prepared, prepared);
                    if prepared {
                        for channel in 0..channels {
                            let row =
                                super::prepared_coefficient_row(&coefficients.values, channel);
                            assert_eq!(bits(&row), original[channel * 4..channel * 4 + 4]);
                        }
                        for channel in (0..channels).step_by(4) {
                            let part = coefficients.range(channel * 4..channel * 4 + 16);
                            assert!(part.prepared);
                            for lane in 0..4 {
                                let row = super::prepared_coefficient_row(part.values, lane);
                                assert_eq!(
                                    bits(&row),
                                    original[(channel + lane) * 4..(channel + lane + 1) * 4]
                                );
                            }
                        }
                    } else {
                        assert_eq!(bits(coefficients.view().source()), original);
                    }
                }
            }
        }
    }

    #[test]
    fn x1_prepared_convolution_matches_independent_decode_and_prefill_bits() -> Result<()> {
        let samples = [0.0, -0.0, f32::from_bits(1), -0.375, 0.125, 0.75];
        for channels in [4, 8, 12, 128] {
            let coefficients: Vec<_> = [0.125, -0.25, 0.5, -0.0, 0.75]
                .into_iter()
                .cycle()
                .take(channels * 4)
                .collect();
            let prepared = super::Coefficients::new(coefficients.clone(), 4, true);
            for count in [1, 2, 7, 32] {
                let history: Vec<_> = samples.into_iter().cycle().take(channels * 3).collect();
                let rows: Vec<Vec<_>> = (0..count)
                    .map(|token| {
                        let mut row = vec![f32::NAN; 3];
                        row.extend(samples.into_iter().cycle().skip(token).take(channels));
                        row
                    })
                    .collect();
                let mut expected_history = history.clone();
                let expected = scalar_projected_rows(
                    &mut expected_history,
                    &rows,
                    3,
                    channels,
                    &coefficients,
                    4,
                );
                let mut actual_history = history.clone();
                let mut actual = vec![f32::NAN; channels * count];
                super::step_silu_token_rows_into_coefficients(
                    &mut actual_history,
                    &rows,
                    &(3..3 + channels),
                    prepared.view(),
                    4,
                    &mut actual,
                )?;
                assert_eq!(bits(&actual), bits(&expected));
                assert_eq!(bits(&actual_history), bits(&expected_history));
                let mut previous = history;
                for (token, row) in rows.iter().enumerate() {
                    let mut mixed = row[3..].to_vec();
                    let mut next = vec![f32::NAN; channels * 3];
                    super::step_silu_into_coefficients(
                        &previous,
                        &mut mixed,
                        prepared.view(),
                        4,
                        &mut next,
                    )?;
                    assert_eq!(
                        bits(&mixed),
                        bits(&expected[token * channels..(token + 1) * channels])
                    );
                    let mut in_place = row[3..].to_vec();
                    super::step_silu_in_place_coefficients(
                        &mut previous,
                        &mut in_place,
                        prepared.view(),
                        4,
                    )?;
                    assert_eq!(bits(&in_place), bits(&mixed));
                    assert_eq!(bits(&previous), bits(&next));
                }
                assert_eq!(bits(&previous), bits(&expected_history));
            }
        }
        Ok(())
    }

    #[test]
    fn x1_prepared_convolution_keeps_failure_and_geometry_publication() {
        for channels in [4, 8, 12] {
            for count in [1, 3] {
                for fault in 0..3 {
                    let mut history = vec![0.25; channels * 3];
                    let mut rows = vec![vec![0.5; channels + 2]; count];
                    let mut raw = vec![0.125; channels * 4];
                    match fault {
                        0 => rows[count - 1][channels] = f32::INFINITY,
                        1 => raw[channels * 4 - 2] = f32::NAN,
                        _ => history[channels * 3 - 1] = f32::INFINITY,
                    }
                    let prepared = super::Coefficients::new(raw.clone(), 4, true);
                    let mut expected_history = history.clone();
                    let mut actual = vec![f32::NAN; count * channels];
                    let mut expected = actual.clone();
                    let raw_result = step_silu_token_rows_into(
                        &mut expected_history,
                        &rows,
                        &(1..channels + 1),
                        &raw,
                        4,
                        &mut expected,
                    );
                    let prepared_result = super::step_silu_token_rows_into_coefficients(
                        &mut history,
                        &rows,
                        &(1..channels + 1),
                        prepared.view(),
                        4,
                        &mut actual,
                    );
                    assert!(raw_result.is_err());
                    assert!(prepared_result.is_err());
                    assert_eq!(bits(&actual), bits(&expected));
                    assert_eq!(bits(&history), bits(&expected_history));
                }
            }
        }
        let prepared = super::Coefficients::new(vec![0.125; 16], 4, true);
        for width in [0, 1, 3, 5] {
            let mut history = vec![0.25; 12];
            let mut output = vec![0.5; 4];
            let before_history = bits(&history);
            let before_output = bits(&output);
            assert!(
                super::step_silu_in_place_coefficients(
                    &mut history,
                    &mut output,
                    prepared.view(),
                    width
                )
                .is_err()
            );
            assert_eq!(bits(&history), before_history);
            assert_eq!(bits(&output), before_output);
        }
    }

    #[test]
    fn pinned_convolution_projected_rows_preserve_failure_publication() {
        for channels in [4, 8, 12, 65] {
            for width in [1, 2, 4, 5] {
                for count in [1, 3] {
                    for fault in 0..3 {
                        if fault == 2 && width == 1 {
                            continue;
                        }
                        let mut rows = vec![vec![0.5; channels + 2]; count];
                        let mut history = vec![0.25; channels * (width - 1)];
                        let mut coefficients = vec![0.125; channels * width];
                        match fault {
                            0 => rows[count - 1][channels] = f32::INFINITY,
                            1 => coefficients[channels * width - 1] = f32::MAX,
                            _ => history[channels * (width - 1) - 1] = f32::NAN,
                        }
                        if fault == 1 {
                            rows[count - 1][channels] = 2.0;
                        }
                        let original_rows: Vec<_> = rows.iter().map(|row| bits(row)).collect();
                        let mut expected_history = history.clone();
                        let mut expected: Vec<_> = rows
                            .iter()
                            .flat_map(|row| row[1..=channels].iter().copied())
                            .collect();
                        assert!(
                            step_silu_tokens_in_place(
                                &mut expected_history,
                                &mut expected,
                                channels,
                                &coefficients,
                                width,
                            )
                            .is_err()
                        );
                        let mut actual = vec![-999.0; count * channels];
                        assert!(
                            step_silu_token_rows_into(
                                &mut history,
                                &rows,
                                &(1..1 + channels),
                                &coefficients,
                                width,
                                &mut actual,
                            )
                            .is_err()
                        );
                        assert_eq!(
                            bits(&actual),
                            bits(&expected),
                            "{channels}/{width}/{count}/{fault}"
                        );
                        assert_eq!(bits(&history), bits(&expected_history));
                        assert_eq!(
                            rows.iter().map(|row| bits(row)).collect::<Vec<_>>(),
                            original_rows
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn pinned_convolution_projected_rows_reject_geometry_before_mutation() {
        let rows = vec![vec![0.5; 12]; 2];
        for (start, end, width, history_len, coefficients_len, output_len) in [
            (3, 2, 4, 24, 32, 16),
            (3, 3, 4, 24, 32, 16),
            (5, 13, 4, 24, 32, 16),
            (3, 11, 0, 24, 32, 16),
            (3, 11, 4, 23, 32, 16),
            (3, 11, 4, 24, 31, 16),
            (3, 11, 4, 24, 32, 15),
        ] {
            let mut history = vec![0.25; history_len];
            let coefficients = vec![0.125; coefficients_len];
            let mut output = vec![-999.0; output_len];
            assert!(
                step_silu_token_rows_into(
                    &mut history,
                    &rows,
                    &(start..end),
                    &coefficients,
                    width,
                    &mut output,
                )
                .is_err()
            );
            assert_eq!(history, vec![0.25; history_len]);
            assert_eq!(output, vec![-999.0; output_len]);
        }
        let mut short = rows;
        short[1].truncate(10);
        let mut history = [0.25; 24];
        let mut output = [-999.0; 16];
        assert!(step_silu_token_rows_into(
            &mut history, &short, &(3..11), &[0.125; 32], 4, &mut output,
        ).is_err());
        assert_eq!(history, [0.25; 24]);
        assert_eq!(output, [-999.0; 16]);
    }

    #[test]
    fn overlapping_multi_step_shifts_and_verification_width_match_sequential_and_3_tap_history()
    -> Result<()> {
        for channels in [5, 8, 12, 13] {
            let width = 4;
            let taps = width - 1;
            let history_init: Vec<f32> = (0..channels * taps)
                .map(|index| {
                    let sample = f32::from(u8::try_from((index % 11) + 1)?);
                    Ok(sample.mul_add(0.0625, -0.375))
                })
                .collect::<Result<_>>()?;
            let coefficients: Vec<f32> = (0..channels * width)
                .map(|index| {
                    let sample = f32::from(u8::try_from((index % 7) + 1)?);
                    Ok(sample.mul_add(0.125, -0.5))
                })
                .collect::<Result<_>>()?;

            for steps in [1, 2, 3, 5, 9] {
                let raw_tokens: Vec<f32> = (0..steps * channels)
                    .map(|index| {
                        let sample = f32::from(u8::try_from((index % 17) + 1)?);
                        Ok(sample.mul_add(0.125, -1.0))
                    })
                    .collect::<Result<_>>()?;

                let mut seq_history = history_init.clone();
                let mut seq_tokens = raw_tokens.clone();
                for step in 0..steps {
                    let offset = step * channels;
                    step_silu_in_place(
                        &mut seq_history,
                        &mut seq_tokens[offset..offset + channels],
                        &coefficients,
                        width,
                    )?;
                }

                let mut batch_history = history_init.clone();
                let mut batch_tokens = raw_tokens.clone();
                step_silu_tokens_in_place(
                    &mut batch_history,
                    &mut batch_tokens,
                    channels,
                    &coefficients,
                    width,
                )?;

                assert_eq!(bits(&batch_tokens), bits(&seq_tokens));
                assert_eq!(bits(&batch_history), bits(&seq_history));
                assert_eq!(batch_history.len(), taps * channels);

                if steps >= taps {
                    for channel in 0..channels {
                        for tap in 0..taps {
                            let step = steps - taps + tap;
                            assert_eq!(
                                batch_history[channel * taps + tap].to_bits(),
                                raw_tokens[step * channels + channel].to_bits()
                            );
                        }
                    }
                } else {
                    for channel in 0..channels {
                        let base = channel * taps;
                        for tap in 0..(taps - steps) {
                            assert_eq!(
                                batch_history[base + tap].to_bits(),
                                history_init[base + tap + steps].to_bits()
                            );
                        }
                        for step in 0..steps {
                            assert_eq!(
                                batch_history[base + (taps - steps) + step].to_bits(),
                                raw_tokens[step * channels + channel].to_bits()
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn step_in_place_nonfinite_late_channel_rolls_back_history_and_mixed_atomically() -> Result<()>
    {
        let width = 4;
        for channels in [5, 8, 12, 13] {
            for prepared in [false, true] {
                let raw_coefficients: Vec<f32> = (0..channels * width)
                    .map(|index| Ok(f32::from(u8::try_from((index % 5) + 1)?) * 0.125))
                    .collect::<Result<_>>()?;
                let packed = super::Coefficients::new(raw_coefficients.clone(), width, prepared);
                for fault in [f32::NAN, f32::INFINITY, f32::MAX] {
                    let mut history = vec![0.25; channels * (width - 1)];
                    let mut mixed = vec![0.5; channels];
                    let mut coefficients = raw_coefficients.clone();
                    let is_overflow = fault.to_bits() == f32::MAX.to_bits();
                    if is_overflow {
                        coefficients[channels * width - 1] = f32::MAX;
                        mixed[channels - 1] = 4.0;
                    } else {
                        mixed[channels - 1] = fault;
                    }
                    let expected_history = bits(&history);
                    let expected_mixed = bits(&mixed);

                    if !prepared {
                        assert!(
                            step_in_place(&mut history, &mut mixed, &coefficients, width).is_err()
                        );
                        assert_eq!(bits(&history), expected_history);
                        assert_eq!(bits(&mixed), expected_mixed);
                        assert!(
                            step_silu_in_place(&mut history, &mut mixed, &coefficients, width)
                                .is_err()
                        );
                        assert_eq!(bits(&history), expected_history);
                        assert_eq!(bits(&mixed), expected_mixed);
                    }
                    if !is_overflow {
                        assert!(
                            super::step_silu_in_place_coefficients(
                                &mut history,
                                &mut mixed,
                                packed.view(),
                                width,
                            )
                            .is_err()
                        );
                        assert_eq!(bits(&history), expected_history);
                        assert_eq!(bits(&mixed), expected_mixed);
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Exhaustively checks 0-ULP fused SiLU+clamped L2 parity across prepared/raw, 128/132/134 widths, sub-epsilon clamping, value tails, and fault rejection."
    )]
    fn x1_fused_step_silu_clamped_l2_matches_unfused_bits_and_rejects_faults() -> Result<()> {
        let width = 4_usize;
        let epsilon = 1e-6_f32;
        let cases = [
            // (head_width, norm_heads, value_channels, allow_prepared, tiny_sub_eps)
            (128_usize, 2_usize, 128_usize, true, false),
            (128, 4, 0, true, false),
            (128, 2, 64, true, true),
            (132, 2, 132, true, false),
            (132, 3, 68, true, true),
            (134, 1, 0, false, false),
            (134, 2, 69, false, false),
            (134, 1, 3, false, true),
        ];
        for (head_width, norm_heads, value_channels, allow_prepared, tiny_sub_eps) in cases {
            let norm_channels = head_width * norm_heads;
            let channels = norm_channels + value_channels;
            let history_init: Vec<f32> = (0..channels * (width - 1))
                .map(|idx| {
                    let base = [-0.75_f32, 0.5, -0.25, 1.125, -0.375, 0.0, -0.0][idx % 7];
                    if tiny_sub_eps { base * 1e-10 } else { base }
                })
                .collect();
            let mixed_init: Vec<f32> = (0..channels)
                .map(|ch| {
                    let base = [0.625_f32, -1.25, 0.25, -0.5, 1.5, -0.125][ch % 6];
                    if tiny_sub_eps { base * 1e-10 } else { base }
                })
                .collect();
            let coefficients_raw: Vec<f32> = (0..channels * width)
                .map(|idx| {
                    let base = [0.25_f32, -0.125, 0.5, -0.375, 0.75][idx % 5];
                    if tiny_sub_eps { base * 1e-3 } else { base }
                })
                .collect();
            let prepared_modes: &[bool] = if allow_prepared {
                &[false, true]
            } else {
                &[false]
            };
            for &prepared in prepared_modes {
                let coeff = super::Coefficients::new(coefficients_raw.clone(), width, prepared);
                let mut ref_mixed = mixed_init.clone();
                let mut ref_next_history = vec![0.0_f32; history_init.len()];
                super::step_silu_into_coefficients(
                    &history_init,
                    &mut ref_mixed,
                    coeff.view(),
                    width,
                    &mut ref_next_history,
                )?;
                for head in ref_mixed[..norm_channels].chunks_exact_mut(head_width) {
                    crate::kernels::l2_norm_in_place(head, epsilon);
                }

                let mut fused_mixed = mixed_init.clone();
                let mut fused_next_history = vec![0.0_f32; history_init.len()];
                super::step_silu_clamped_l2_into_coefficients(
                    &history_init,
                    &mut fused_mixed,
                    coeff.view(),
                    width,
                    norm_channels,
                    head_width,
                    epsilon,
                    &mut fused_next_history,
                )?;

                assert_eq!(
                    bits(&fused_mixed),
                    bits(&ref_mixed),
                    "mixed mismatch head_width={head_width} norm_heads={norm_heads} value_channels={value_channels} prepared={prepared} tiny={tiny_sub_eps}"
                );
                assert_eq!(bits(&fused_next_history), bits(&ref_next_history));

                // Fault rejections: invalid norm geometry, invalid epsilon, and non-finite inputs.
                assert!(
                    super::step_silu_clamped_l2_into_coefficients(
                        &history_init,
                        &mut fused_mixed,
                        coeff.view(),
                        width,
                        channels + 1,
                        head_width,
                        epsilon,
                        &mut fused_next_history,
                    )
                    .is_err()
                );
                for bad_eps in [0.0_f32, -1e-6, f32::NAN, f32::INFINITY] {
                    assert!(
                        super::step_silu_clamped_l2_into_coefficients(
                            &history_init,
                            &mut fused_mixed,
                            coeff.view(),
                            width,
                            norm_channels,
                            head_width,
                            bad_eps,
                            &mut fused_next_history,
                        )
                        .is_err()
                    );
                }
                for fault in [f32::NAN, f32::INFINITY] {
                    let mut bad_mixed = mixed_init.clone();
                    bad_mixed[norm_channels.saturating_sub(1)] = fault;
                    let mut bad_next = vec![0.0_f32; history_init.len()];
                    assert!(
                        super::step_silu_clamped_l2_into_coefficients(
                            &history_init,
                            &mut bad_mixed,
                            coeff.view(),
                            width,
                            norm_channels,
                            head_width,
                            epsilon,
                            &mut bad_next,
                        )
                        .is_err()
                    );
                    let mut bad_hist = history_init.clone();
                    bad_hist[0] = fault;
                    let mut clean_mixed = mixed_init.clone();
                    assert!(
                        super::step_silu_clamped_l2_into_coefficients(
                            &bad_hist,
                            &mut clean_mixed,
                            coeff.view(),
                            width,
                            norm_channels,
                            head_width,
                            epsilon,
                            &mut bad_next,
                        )
                        .is_err()
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Verifies 0-ULP parity between fused and unfused token-row conv+SiLU+clamped-L2 across widths, token counts, and faults."
    )]
    fn x1_fused_step_silu_clamped_l2_token_rows_matches_unfused_bits_and_rejects_faults()
    -> Result<()> {
        let epsilon = 1e-6_f32;
        for (channels, width, allow_prepared, tiny_sub_eps) in [
            (4_usize, 4_usize, true, false),
            (128, 4, true, false),
            (128, 4, true, true),
            (132, 4, true, false),
            (132, 2, false, false),
            (132, 2, false, true),
        ] {
            let hist_width = width - 1;
            let previous: Vec<f32> = (0..channels * hist_width)
                .map(|idx| {
                    let base = [-0.75_f32, 0.5, -0.25, 1.125, -0.375, 0.0, -0.0][idx % 7];
                    if tiny_sub_eps { base * 1e-10 } else { base }
                })
                .collect();
            let coefficients_raw: Vec<f32> = (0..channels * width)
                .map(|idx| {
                    let base = [0.25_f32, -0.125, 0.5, -0.375, 0.75][idx % 5];
                    if tiny_sub_eps { base * 1e-3 } else { base }
                })
                .collect();
            let prepared_modes: &[bool] = if allow_prepared {
                &[false, true]
            } else {
                &[false]
            };
            for &prepared in prepared_modes {
                let coeff = super::Coefficients::new(coefficients_raw.clone(), width, prepared);
                for count in [1_usize, 3, 8, 17, 33] {
                    let rows: Vec<Vec<f32>> = (0..count)
                        .map(|tok| {
                            (0..channels + 8)
                                .map(|col| {
                                    let base = [0.625_f32, -1.25, 0.25, -0.5, 1.5, -0.125]
                                        [(tok + col) % 6];
                                    if tiny_sub_eps { base * 1e-10 } else { base }
                                })
                                .collect()
                        })
                        .collect();
                    let range = &(3..3 + channels);

                    let mut ref_history = vec![f32::NAN; previous.len()];
                    let mut ref_output = vec![f32::NAN; count * channels];
                    super::step_silu_token_rows_from_coefficients(
                        &previous,
                        &mut ref_history,
                        &rows,
                        range,
                        coeff.view(),
                        width,
                        &mut ref_output,
                    )?;
                    for head in ref_output.chunks_exact_mut(channels) {
                        crate::kernels::l2_norm_in_place(head, epsilon);
                    }

                    let mut fused_history = vec![f32::NAN; previous.len()];
                    let mut fused_output = vec![f32::NAN; count * channels];
                    super::step_silu_clamped_l2_token_rows_from_coefficients(
                        &previous,
                        &mut fused_history,
                        &rows,
                        range,
                        coeff.view(),
                        width,
                        epsilon,
                        &mut fused_output,
                    )?;

                    assert_eq!(
                        bits(&fused_output),
                        bits(&ref_output),
                        "output mismatch channels={channels} width={width} prepared={prepared} count={count} tiny={tiny_sub_eps}"
                    );
                    assert_eq!(bits(&fused_history), bits(&ref_history));
                }

                // Invalid epsilon and nonfinite rows reject without mutating committed previous.
                let rows = vec![vec![0.5_f32; channels + 8]; 2];
                let range = &(3..3 + channels);
                for bad_eps in [0.0_f32, -1e-6, f32::NAN, f32::INFINITY] {
                    let mut hist = previous.clone();
                    let mut out = vec![-999.0_f32; 2 * channels];
                    assert!(
                        super::step_silu_clamped_l2_token_rows_from_coefficients(
                            &previous,
                            &mut hist,
                            &rows,
                            range,
                            coeff.view(),
                            width,
                            bad_eps,
                            &mut out,
                        )
                        .is_err()
                    );
                    assert_eq!(bits(&hist), bits(&previous));
                    assert_eq!(out, vec![-999.0_f32; 2 * channels]);
                }

                for fault in [f32::NAN, f32::INFINITY] {
                    let mut bad_rows = rows.clone();
                    bad_rows[1][3 + channels - 1] = fault;
                    let mut hist = previous.clone();
                    let mut out = vec![0.0_f32; 2 * channels];
                    assert!(
                        super::step_silu_clamped_l2_token_rows_from_coefficients(
                            &previous,
                            &mut hist,
                            &bad_rows,
                            range,
                            coeff.view(),
                            width,
                            epsilon,
                            &mut out,
                        )
                        .is_err()
                    );
                }
            }
        }
        Ok(())
    }
}
