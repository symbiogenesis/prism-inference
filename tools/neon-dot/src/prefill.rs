//! Borrowed tile proofs for packed projection consumers. Validate the entire
//! active token extent once, then share immutable activation/panel slices
//! across row workers. Weight geometry and result checks remain per tile.

use super::{
    Pq2Activation, Pq2Dotprod, Pq2I8mmPairBlock, Ptq1Dotprod, Ptq1PinnedI8mmPairBlock,
    Q8ActivationView, Q8Dotprod, Q8I8mmPairBlock,
};

// Panels are public, caller-supplied cache entries. Prove that the active
// prefix represents these exact borrowed tokens before choosing the native
// panel consumer; the ordinary fallback consumes the token slices instead.
trait PairPanel {
    fn matches_pair<A: Q8ActivationView>(&self, left: &A, right: &A) -> bool;
}

impl PairPanel for Ptq1PinnedI8mmPairBlock {
    fn matches_pair<A: Q8ActivationView>(&self, left: &A, right: &A) -> bool {
        if self.scales.map(f32::to_bits) != [left.scale().to_bits(), right.scale().to_bits()] {
            return false;
        }
        let left = left.values().as_chunks::<4>().0;
        let right = right.values().as_chunks::<4>().0;
        self.planes.iter().enumerate().all(|(lane, plane)| {
            plane.as_chunks::<4>().0 == [left[lane], left[lane + 4], right[lane], right[lane + 4]]
        })
    }
}

impl PairPanel for Q8I8mmPairBlock {
    fn matches_pair<A: Q8ActivationView>(&self, left: &A, right: &A) -> bool {
        if self.scales.map(f32::to_bits) != [left.scale().to_bits(), right.scale().to_bits()] {
            return false;
        }
        let left = left.values().as_chunks::<8>().0;
        let right = right.values().as_chunks::<8>().0;
        self.planes
            .iter()
            .enumerate()
            .all(|(lane, plane)| plane.as_chunks::<8>().0 == [left[lane], right[lane]])
    }
}

struct Tile<'a, A, P> {
    chunks: [[&'a [A]; 8]; 8],
    tail: [&'a [A]; 8],
    panel_chunks: [[&'a [P]; 4]; 8],
    tail_panels: [&'a [P]; 4],
    tokens: usize,
    row_bytes: usize,
    has_panels: bool,
}

fn validate_prefill_geometry<A>(
    tokens: &[&[A]],
    groups: usize,
    block_bytes: usize,
    scale: &impl Fn(&A) -> f32,
) -> Option<(usize, usize)> {
    if !(1..=64).contains(&tokens.len()) {
        return None;
    }
    let blocks = tokens[0].len();
    if blocks == 0 || !blocks.is_multiple_of(groups) {
        return None;
    }
    let row_bytes = (blocks / groups).checked_mul(block_bytes)?;
    if !tokens
        .iter()
        .all(|token| token.len() == blocks && token.iter().all(|group| scale(group).is_finite()))
    {
        return None;
    }
    Some((blocks, row_bytes))
}

impl<'a, A, P> Tile<'a, A, P> {
    fn new_trusted_panels(
        tokens: &[&'a [A]],
        panels: Option<&'a [P]>,
        groups: usize,
        block_bytes: usize,
        scale: impl Fn(&A) -> f32,
    ) -> Option<Self> {
        let (blocks, row_bytes) = validate_prefill_geometry(tokens, groups, block_bytes, &scale)?;
        Self::build_validated(tokens, panels, blocks, row_bytes)
    }

    fn build_validated(
        tokens: &[&'a [A]],
        panels: Option<&'a [P]>,
        blocks: usize,
        row_bytes: usize,
    ) -> Option<Self> {
        let mut tile = Self {
            chunks: [[&[]; 8]; 8],
            tail: [&[]; 8],
            panel_chunks: [[&[]; 4]; 8],
            tail_panels: [&[]; 4],
            tokens: tokens.len(),
            row_bytes,
            has_panels: panels.is_some(),
        };
        let (chunks, tail) = tokens.as_chunks::<8>();
        tile.chunks[..chunks.len()].copy_from_slice(chunks);
        tile.tail[..tail.len()].copy_from_slice(tail);
        if let Some(panels) = panels {
            let pairs = tokens.len() / 2;
            if panels.len() != pairs.checked_mul(blocks)? {
                return None;
            }
            for (index, panel) in panels.chunks_exact(blocks).enumerate() {
                if index < chunks.len() * 4 {
                    tile.panel_chunks[index / 4][index % 4] = panel;
                } else {
                    tile.tail_panels[index - chunks.len() * 4] = panel;
                }
            }
        }
        Some(tile)
    }

    fn new(
        tokens: &[&'a [A]],
        panels: Option<&'a [P]>,
        groups: usize,
        block_bytes: usize,
        scale: impl Fn(&A) -> f32,
        matches_pair: impl Fn(&P, &A, &A) -> bool,
    ) -> Option<Self> {
        let tile = Self::new_trusted_panels(tokens, panels, groups, block_bytes, scale)?;
        if let Some(panels) = panels {
            let blocks = tokens[0].len();
            if !panels
                .chunks_exact(blocks)
                .zip(tokens.as_chunks::<2>().0)
                .all(|(panel, pair)| {
                    panel
                        .iter()
                        .zip(pair[0].iter().zip(pair[1]))
                        .all(|(packed, (left, right))| matches_pair(packed, left, right))
                })
            {
                return None;
            }
        }
        Some(tile)
    }

    fn dot<const TOKENS: usize>(
        &self,
        rows: [&[u8]; 8],
        dot_chunks: impl FnOnce(&[[&[A]; 8]], Option<&[[&[P]; 4]]>, &mut [[[f32; 8]; 8]]) -> Option<()>,
        dot_tail: impl FnOnce(&[&[A]], Option<&[&[P]]>, &mut [[f32; 8]; 8]) -> Option<()>,
    ) -> Option<[[f32; TOKENS]; 8]> {
        if self.tokens > TOKENS || !rows.iter().all(|row| row.len() == self.row_bytes) {
            return None;
        }
        let mut sums = [[0.0; TOKENS]; 8];
        let count = self.tokens / 8;
        if TOKENS == 8 {
            // The microkernel's eight rows already have the destination
            // stride. Borrow that storage directly, including partial tiles.
            let output = sums
                .as_flattened_mut()
                .as_chunks_mut::<8>()
                .0
                .first_chunk_mut::<8>()?;
            if count == 1 {
                dot_chunks(
                    &self.chunks[..1],
                    self.has_panels.then_some(&self.panel_chunks[..1]),
                    std::slice::from_mut(output),
                )?;
            } else {
                dot_tail(
                    &self.tail[..self.tokens],
                    self.has_panels
                        .then_some(&self.tail_panels[..self.tokens / 2]),
                    output,
                )?;
                for row in output {
                    row[self.tokens..].fill(0.0);
                }
            }
            return Some(sums);
        }
        if count != 0 {
            // The common 16-token prompt tile needs just two chunks.
            // Larger public output strides still have at most 64 tokens.
            let outputs = if TOKENS <= 16 {
                &mut [[[0.0; 8]; 8]; 2][..count]
            } else {
                &mut [[[0.0; 8]; 8]; 8][..count]
            };
            dot_chunks(
                &self.chunks[..count],
                self.has_panels.then_some(&self.panel_chunks[..count]),
                outputs,
            )?;
            for (chunk, values) in outputs.iter().enumerate() {
                for (dest, source) in sums.iter_mut().zip(values) {
                    dest[chunk * 8..chunk * 8 + 8].copy_from_slice(source);
                }
            }
        }
        let tail = self.tokens % 8;
        if tail != 0 {
            let mut outputs = [[0.0; 8]; 8];
            dot_tail(
                &self.tail[..tail],
                self.has_panels.then_some(&self.tail_panels[..tail / 2]),
                &mut outputs,
            )?;
            for (dest, source) in sums.iter_mut().zip(outputs) {
                dest[count * 8..self.tokens].copy_from_slice(&source[..tail]);
            }
        }
        Some(sums)
    }

    fn dot_16<const TOKENS: usize>(
        &self,
        rows: [&[u8]; 16],
        dot_chunks_16: impl FnOnce(
            &[[&[A]; 8]],
            Option<&[[&[P]; 4]]>,
            &mut [[[f32; 8]; 8]],
            &mut [[[f32; 8]; 8]],
        ) -> Option<()>,
        dot_tail_16: impl FnOnce(
            &[&[A]],
            Option<&[&[P]]>,
            &mut [[f32; 8]; 8],
            &mut [[f32; 8]; 8],
        ) -> Option<()>,
    ) -> Option<[[f32; TOKENS]; 16]> {
        if self.tokens > TOKENS || !rows.iter().all(|row| row.len() == self.row_bytes) {
            return None;
        }
        let mut sums = [[0.0_f32; TOKENS]; 16];
        let count = self.tokens / 8;
        if count != 0 {
            let mut out_lo_2 = [[[0.0_f32; 8]; 8]; 2];
            let mut out_hi_2 = [[[0.0_f32; 8]; 8]; 2];
            let mut out_lo_8 = [[[0.0_f32; 8]; 8]; 8];
            let mut out_hi_8 = [[[0.0_f32; 8]; 8]; 8];
            let (out_lo, out_hi) = if TOKENS <= 16 {
                (&mut out_lo_2[..count], &mut out_hi_2[..count])
            } else {
                (&mut out_lo_8[..count], &mut out_hi_8[..count])
            };
            dot_chunks_16(
                &self.chunks[..count],
                self.has_panels.then_some(&self.panel_chunks[..count]),
                out_lo,
                out_hi,
            )?;
            for (chunk, values) in out_lo.iter().enumerate() {
                for (dest, source) in sums[..8].iter_mut().zip(values) {
                    dest[chunk * 8..chunk * 8 + 8].copy_from_slice(source);
                }
            }
            for (chunk, values) in out_hi.iter().enumerate() {
                for (dest, source) in sums[8..].iter_mut().zip(values) {
                    dest[chunk * 8..chunk * 8 + 8].copy_from_slice(source);
                }
            }
        }
        let tail = self.tokens % 8;
        if tail != 0 {
            let mut out_lo = [[0.0_f32; 8]; 8];
            let mut out_hi = [[0.0_f32; 8]; 8];
            dot_tail_16(
                &self.tail[..tail],
                self.has_panels.then_some(&self.tail_panels[..tail / 2]),
                &mut out_lo,
                &mut out_hi,
            )?;
            for (dest, source) in sums[..8].iter_mut().zip(out_lo) {
                dest[count * 8..self.tokens].copy_from_slice(&source[..tail]);
            }
            for (dest, source) in sums[8..].iter_mut().zip(out_hi) {
                dest[count * 8..self.tokens].copy_from_slice(&source[..tail]);
            }
        }
        Some(sums)
    }
}

/// Validated immutable PQ2 prefill tile, including optional I8MM panels.
///
/// Tile construction proves panel bytes, correction sums and scale bits once,
/// rather than rechecking panel geometry for every eight-row dispatch.
pub struct Pq2Prefill<'a> {
    detected: Pq2Dotprod,
    tile: Tile<'a, Pq2Activation, Pq2I8mmPairBlock>,
}

fn pq2_panel_matches(
    panel: &Pq2I8mmPairBlock,
    left: &Pq2Activation,
    right: &Pq2Activation,
) -> bool {
    if panel.scales.map(f32::to_bits) != [left.scale.to_bits(), right.scale.to_bits()]
        || panel.sums != [left.sum, right.sum]
    {
        return false;
    }
    let left = left.values.as_chunks::<8>().0;
    let right = right.values.as_chunks::<8>().0;
    panel.planes.iter().enumerate().all(|(lane, (low, high))| {
        let base = lane * 2;
        low.as_chunks::<8>().0 == [left[base], right[base]]
            && high.as_chunks::<8>().0 == [left[base + 1], right[base + 1]]
    })
}

impl Pq2Dotprod {
    /// Prepares 1–64 aligned tokens and an optional exact active prefix of pair
    /// panels. Returns `None` for invalid geometry, nonfinite scales, or
    /// panels that do not match the borrowed bytes, scale bits and sums.
    #[must_use]
    pub fn prepare_prefill<'a>(
        self,
        tokens: &[&'a [Pq2Activation]],
        panels: Option<&'a [Pq2I8mmPairBlock]>,
    ) -> Option<Pq2Prefill<'a>> {
        Some(Pq2Prefill {
            detected: self,
            tile: Tile::new(
                tokens,
                panels,
                1,
                34,
                |block| block.scale,
                pq2_panel_matches,
            )?,
        })
    }

    /// Packs active token pairs directly into reusable caller storage and prepares
    /// a 1–64 token PQ2 prefill tile without re-verifying packed panel bytes.
    ///
    /// Because this crate packs `panels` from `tokens` and borrows both immutably
    /// for `'a`, panel integrity holds by construction. When `self.has_i8mm()` is
    /// false or fewer than two tokens are supplied, `panels` is cleared and the
    /// tile executes without panels. Returns `None` for invalid geometry or
    /// nonfinite activation scales, leaving `panels` unchanged.
    #[must_use]
    pub fn prepare_prefill_packing<'a>(
        self,
        tokens: &[&'a [Pq2Activation]],
        panels: &'a mut Vec<Pq2I8mmPairBlock>,
    ) -> Option<Pq2Prefill<'a>> {
        let (blocks, row_bytes) = validate_prefill_geometry(tokens, 1, 34, &|block| block.scale)?;
        let pairs = tokens.as_chunks::<2>().0;
        let needed = pairs.len().checked_mul(blocks)?;
        panels.clear();
        let packed = if self.has_i8mm() && !pairs.is_empty() {
            panels.reserve(needed);
            for pair in pairs {
                #[cfg(target_arch = "aarch64")]
                {
                    super::aarch64::pq2_append_i8mm_pair_blocks(pair[0], pair[1], panels);
                }
                #[cfg(not(target_arch = "aarch64"))]
                {
                    super::scaled::portable_append_i8mm_pair_blocks(pair[0], pair[1], panels);
                }
            }
            Some(panels.as_slice())
        } else {
            None
        };
        Some(Pq2Prefill {
            detected: self,
            tile: Tile::build_validated(tokens, packed, blocks, row_bytes)?,
        })
    }
}

impl Pq2Prefill<'_> {
    /// Computes one eight-row tile, preserving the original per-block fused or
    /// unfused arithmetic. Inactive columns are zero. Returns `None` for
    /// mismatched rows or nonfinite weight scales/results.
    #[must_use]
    pub fn dot_rows<const TOKENS: usize, const FUSED: bool>(
        &self,
        rows: [&[u8]; 8],
    ) -> Option<[[f32; TOKENS]; 8]> {
        #[cfg(target_arch = "aarch64")]
        if TOKENS >= 9 && self.tile.tokens == 9 && self.tile.has_panels && self.detected.has_i8mm()
        {
            if !rows.iter().all(|row| row.len() == self.tile.row_bytes) {
                return None;
            }
            let mut outputs = [[[0.0_f32; 8]; 8]; 2];
            super::aarch64::pq2_detected_dot_scaled_8x9_with_panels::<FUSED>(
                self.detected,
                rows,
                &self.tile.panel_chunks[0],
                self.tile.tail[0],
                &mut outputs,
            )?;
            let mut sums = [[0.0_f32; TOKENS]; 8];
            for (dst, (first, second)) in sums
                .iter_mut()
                .zip(outputs[0].iter().zip(outputs[1].iter()))
            {
                dst[..8].copy_from_slice(first);
                dst[8] = second[0];
            }
            return Some(sums);
        }
        self.tile.dot(
            rows,
            |chunks, panels, outputs| {
                #[cfg(target_arch = "aarch64")]
                {
                    if let Some(panels) = panels {
                        return super::aarch64::pq2_detected_dot_scaled_8x8_chunks_with_panels::<
                            FUSED,
                        >(
                            self.detected, rows, chunks, panels, outputs
                        );
                    }
                    super::aarch64::pq2_detected_dot_scaled_8x8_chunks::<FUSED>(
                        self.detected,
                        rows,
                        chunks,
                        outputs,
                    )
                }
                #[cfg(not(target_arch = "aarch64"))]
                {
                    let _ = (self.detected, panels);
                    super::scaled::portable_scaled_8x8_chunks_up_to_8::<FUSED>(
                        rows, chunks, outputs,
                    )
                }
            },
            |tokens, panels, output| {
                #[cfg(target_arch = "aarch64")]
                {
                    if let Some(panels) = panels {
                        return super::aarch64::pq2_detected_dot_scaled_8x_tokens_with_panels::<
                            FUSED,
                        >(
                            self.detected, rows, tokens, panels, output
                        );
                    }
                    super::aarch64::pq2_detected_dot_scaled_8x_tokens::<FUSED>(
                        self.detected,
                        rows,
                        tokens,
                        output,
                    )
                }
                #[cfg(not(target_arch = "aarch64"))]
                {
                    let _ = (self.detected, panels);
                    super::scaled::portable_scaled_8x_tokens::<FUSED>(rows, tokens, output)
                }
            },
        )
    }

    /// Computes one 16-row tile using L1-resident K-tiles (`K_TILE = 16` blocks),
    /// running both eight-row halves against the same packed activation panel
    /// before advancing K. Inactive columns are zero. Returns `None` for
    /// mismatched rows or nonfinite weight scales/results.
    #[must_use]
    pub fn dot_rows_16<const TOKENS: usize, const FUSED: bool>(
        &self,
        rows: [&[u8]; 16],
    ) -> Option<[[f32; TOKENS]; 16]> {
        #[cfg(target_arch = "aarch64")]
        {
            self.tile.dot_16(
                rows,
                |chunks, panels, out_lo, out_hi| {
                    super::aarch64::pq2_detected_dot_scaled_16x_chunks::<FUSED>(
                        self.detected,
                        rows,
                        chunks,
                        panels,
                        out_lo,
                        out_hi,
                    )
                },
                |tokens, panels, out_lo, out_hi| {
                    super::aarch64::pq2_detected_dot_scaled_16x_tokens::<FUSED>(
                        self.detected,
                        rows,
                        tokens,
                        panels,
                        out_lo,
                        out_hi,
                    )
                },
            )
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let lo = self.dot_rows::<TOKENS, FUSED>(std::array::from_fn(|r| rows[r]))?;
            let hi = self.dot_rows::<TOKENS, FUSED>(std::array::from_fn(|r| rows[8 + r]))?;
            Some(std::array::from_fn(
                |r| if r < 8 { lo[r] } else { hi[r - 8] },
            ))
        }
    }
}
/// Validated, immutable Q8 activation tile for `PTQ1_0` prefill. Optional
/// panels retain the original pinned lane ordering; no activation is copied.
pub struct Ptq1Prefill<'a, A> {
    detected: Ptq1Dotprod,
    tile: Tile<'a, A, Ptq1PinnedI8mmPairBlock>,
}

impl Ptq1Dotprod {
    /// Prepares 1–64 aligned tokens and an optional exact active prefix of
    /// pinned pair panels. Returns `None` for invalid extents, nonfinite
    /// scales, or panel bytes/scales that do not match those tokens.
    #[must_use]
    pub fn prepare_prefill<'a, A: Q8ActivationView>(
        self,
        tokens: &[&'a [A]],
        panels: Option<&'a [Ptq1PinnedI8mmPairBlock]>,
    ) -> Option<Ptq1Prefill<'a, A>> {
        Some(Ptq1Prefill {
            detected: self,
            tile: Tile::new(
                tokens,
                panels,
                4,
                28,
                Q8ActivationView::scale,
                PairPanel::matches_pair,
            )?,
        })
    }

    /// Packs active token pairs directly into reusable caller storage and prepares
    /// a 1–64 token `PTQ1_0` prefill tile without re-verifying packed panel bytes.
    ///
    /// Because this crate packs `panels` from `tokens` and borrows both immutably
    /// for `'a`, panel integrity holds by construction. When `self.has_i8mm()` is
    /// false or fewer than two tokens are supplied, `panels` is cleared and the
    /// tile executes without panels. Returns `None` for invalid extents or
    /// nonfinite scales, leaving `panels` unchanged.
    #[must_use]
    pub fn prepare_prefill_packing<'a, A: Q8ActivationView>(
        self,
        tokens: &[&'a [A]],
        panels: &'a mut Vec<Ptq1PinnedI8mmPairBlock>,
    ) -> Option<Ptq1Prefill<'a, A>> {
        let (blocks, row_bytes) =
            validate_prefill_geometry(tokens, 4, 28, &Q8ActivationView::scale)?;
        let pairs = tokens.as_chunks::<2>().0;
        let needed = pairs.len().checked_mul(blocks)?;
        panels.clear();
        let packed = if self.has_i8mm() && !pairs.is_empty() {
            panels.reserve(needed);
            for pair in pairs {
                #[cfg(target_arch = "aarch64")]
                {
                    super::aarch64::ptq1_append_pinned_i8mm_pair_blocks(pair[0], pair[1], panels);
                }
                #[cfg(not(target_arch = "aarch64"))]
                {
                    super::scaled::portable_append_ptq1_pinned_i8mm_pair_blocks(
                        pair[0], pair[1], panels,
                    );
                }
            }
            Some(panels.as_slice())
        } else {
            None
        };
        Some(Ptq1Prefill {
            detected: self,
            tile: Tile::build_validated(tokens, packed, blocks, row_bytes)?,
        })
    }
}

impl<A: Q8ActivationView> Ptq1Prefill<'_, A> {
    /// Computes one eight-row tile with original pinned or source arithmetic.
    /// Inactive output columns are zero. Returns `None` for row mismatch or
    /// nonfinite weights/results. Pinned panels are never used in source mode.
    #[must_use]
    pub fn dot_rows<const TOKENS: usize, const PINNED: bool>(
        &self,
        rows: [&[u8]; 8],
    ) -> Option<[[f32; TOKENS]; 8]> {
        self.tile.dot(
            rows,
            |chunks, panels, outputs| {
                #[cfg(target_arch = "aarch64")]
                {
                    if PINNED && self.detected.has_i8mm() && let Some(panels) = panels {
                        return super::aarch64::ptq1_detected_dot_scaled_8x8_chunks_with_pinned_panels(
                            self.detected, rows, panels, outputs,
                        );
                    }
                    super::aarch64::ptq1_detected_dot_scaled_8x8_chunks::<PINNED, A>(
                        self.detected, rows, chunks, outputs,
                    )
                }
                #[cfg(not(target_arch = "aarch64"))]
                {
                    let _ = (self.detected, panels);
                    for (chunk, output) in chunks.chunks(4).zip(outputs.chunks_mut(4)) {
                        super::scaled::portable_ptq1_8x8_chunks_validated::<PINNED, A>(rows, chunk, output)?;
                    }
                    Some(())
                }
            },
            |tokens, panels, output| {
                #[cfg(target_arch = "aarch64")]
                {
                    if PINNED && let Some(panels) = panels {
                        return super::aarch64::ptq1_detected_dot_scaled_8x_tokens_with_pinned_panels(
                            self.detected, rows, tokens, panels, output,
                        );
                    }
                    super::aarch64::ptq1_detected_dot_scaled_8x_tokens::<PINNED, A>(
                        self.detected, rows, tokens, output,
                    )
                }
                #[cfg(not(target_arch = "aarch64"))]
                {
                    let _ = (self.detected, panels);
                    super::scaled::portable_ptq1_8x_tokens_validated::<PINNED, A>(rows, tokens, output)
                }
            },
        )
    }

    /// Computes one 16-row tile using L1-resident K-tiles (`K_TILE = 16` blocks),
    /// running both eight-row halves against the same packed activation panel
    /// before advancing K. Preserves exact four-lane pinned accumulation across
    /// K-tiles. Inactive output columns are zero. Returns `None` for row
    /// mismatch or nonfinite weights/results.
    #[must_use]
    pub fn dot_rows_16<const TOKENS: usize, const PINNED: bool>(
        &self,
        rows: [&[u8]; 16],
    ) -> Option<[[f32; TOKENS]; 16]> {
        #[cfg(target_arch = "aarch64")]
        {
            self.tile.dot_16(
                rows,
                |chunks, panels, out_lo, out_hi| {
                    super::aarch64::ptq1_detected_dot_scaled_16x_chunks::<PINNED, A>(
                        self.detected,
                        rows,
                        chunks,
                        panels,
                        out_lo,
                        out_hi,
                    )
                },
                |tokens, panels, out_lo, out_hi| {
                    super::aarch64::ptq1_detected_dot_scaled_16x_tokens::<PINNED, A>(
                        self.detected,
                        rows,
                        tokens,
                        panels,
                        out_lo,
                        out_hi,
                    )
                },
            )
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let lo = self.dot_rows::<TOKENS, PINNED>(std::array::from_fn(|r| rows[r]))?;
            let hi = self.dot_rows::<TOKENS, PINNED>(std::array::from_fn(|r| rows[8 + r]))?;
            Some(std::array::from_fn(
                |r| if r < 8 { lo[r] } else { hi[r - 8] },
            ))
        }
    }
}

/// Validated, immutable Q8 activation tile for `Q8_0` prefill. Optional pair
/// panels are borrowed alongside the original token slices for odd tails.
pub struct Q8Prefill<'a, A> {
    detected: Q8Dotprod,
    tile: Tile<'a, A, Q8I8mmPairBlock>,
}

impl Q8Dotprod {
    /// Prepares 1–64 aligned tokens and an optional exact active prefix of
    /// pair panels. Returns `None` for invalid extents, nonfinite scales, or
    /// panel bytes/scales that do not match those tokens.
    #[must_use]
    pub fn prepare_prefill<'a, A: Q8ActivationView>(
        self,
        tokens: &[&'a [A]],
        panels: Option<&'a [Q8I8mmPairBlock]>,
    ) -> Option<Q8Prefill<'a, A>> {
        Some(Q8Prefill {
            detected: self,
            tile: Tile::new(
                tokens,
                panels,
                1,
                34,
                Q8ActivationView::scale,
                PairPanel::matches_pair,
            )?,
        })
    }

    /// Packs active token pairs directly into reusable caller storage and prepares
    /// a 1–64 token `Q8_0` prefill tile without re-verifying packed panel bytes.
    ///
    /// Because this crate packs `panels` from `tokens` and borrows both immutably
    /// for `'a`, panel integrity holds by construction. When `self.has_i8mm()` is
    /// false or fewer than two tokens are supplied, `panels` is cleared and the
    /// tile executes without panels. Returns `None` for invalid extents or
    /// nonfinite scales, leaving `panels` unchanged.
    #[must_use]
    pub fn prepare_prefill_packing<'a, A: Q8ActivationView>(
        self,
        tokens: &[&'a [A]],
        panels: &'a mut Vec<Q8I8mmPairBlock>,
    ) -> Option<Q8Prefill<'a, A>> {
        let (blocks, row_bytes) =
            validate_prefill_geometry(tokens, 1, 34, &Q8ActivationView::scale)?;
        let pairs = tokens.as_chunks::<2>().0;
        let needed = pairs.len().checked_mul(blocks)?;
        panels.clear();
        let packed = if self.has_i8mm() && !pairs.is_empty() {
            panels.reserve(needed);
            for pair in pairs {
                #[cfg(target_arch = "aarch64")]
                {
                    super::aarch64::q8_append_i8mm_pair_blocks(pair[0], pair[1], panels);
                }
                #[cfg(not(target_arch = "aarch64"))]
                {
                    super::scaled::portable_append_q8_i8mm_pair_blocks(pair[0], pair[1], panels);
                }
            }
            Some(panels.as_slice())
        } else {
            None
        };
        Some(Q8Prefill {
            detected: self,
            tile: Tile::build_validated(tokens, packed, blocks, row_bytes)?,
        })
    }
}

impl<A: Q8ActivationView> Q8Prefill<'_, A> {
    /// Computes one eight-row tile with original non-FMA arithmetic. Inactive
    /// output columns are zero. Returns `None` for row mismatch or nonfinite
    /// weights/results.
    #[must_use]
    pub fn dot_rows<const TOKENS: usize>(&self, rows: [&[u8]; 8]) -> Option<[[f32; TOKENS]; 8]> {
        self.tile.dot(
            rows,
            |chunks, panels, outputs| {
                #[cfg(target_arch = "aarch64")]
                {
                    if self.detected.has_i8mm()
                        && let Some(panels) = panels
                    {
                        return super::aarch64::q8_0_detected_dot_scaled_8x8_chunks_with_panels(
                            self.detected,
                            rows,
                            panels,
                            outputs,
                        );
                    }
                    super::aarch64::q8_0_detected_dot_scaled_8x8_chunks(
                        self.detected,
                        rows,
                        chunks,
                        outputs,
                    )
                }
                #[cfg(not(target_arch = "aarch64"))]
                {
                    let _ = (self.detected, panels);
                    for (chunk, output) in chunks.chunks(4).zip(outputs.chunks_mut(4)) {
                        super::scaled::portable_q8_0_8x8_chunks_validated(rows, chunk, output)?;
                    }
                    Some(())
                }
            },
            |tokens, panels, output| {
                #[cfg(target_arch = "aarch64")]
                {
                    if let Some(panels) = panels {
                        return super::aarch64::q8_0_detected_dot_scaled_8x_tokens_with_panels(
                            self.detected,
                            rows,
                            tokens,
                            panels,
                            output,
                        );
                    }
                    super::aarch64::q8_0_detected_dot_scaled_8x_tokens(
                        self.detected,
                        rows,
                        tokens,
                        output,
                    )
                }
                #[cfg(not(target_arch = "aarch64"))]
                {
                    let _ = (self.detected, panels);
                    super::scaled::portable_q8_0_8x_tokens_validated(rows, tokens, output)
                }
            },
        )
    }
}

#[cfg(test)]
mod pq2_tests {
    use super::{Pq2Activation, Pq2Dotprod, Pq2I8mmPairBlock};

    fn source_tokens() -> [[Pq2Activation; 3]; 64] {
        std::array::from_fn(|token| {
            std::array::from_fn(|block| {
                let values = std::array::from_fn(|lane| {
                    i8::from_ne_bytes([
                        u8::try_from((lane + token * 19 + block * 31) % 256).unwrap_or_default()
                    ])
                });
                Pq2Activation {
                    values,
                    sum: values.into_iter().map(i32::from).sum(),
                    scale: if token == 0 { -0.0 } else { 0.125 },
                }
            })
        })
    }

    fn source_rows() -> [[u8; 102]; 8] {
        std::array::from_fn(|row| {
            let mut result = [0; 102];
            for (block, bytes) in result.as_chunks_mut::<34>().0.iter_mut().enumerate() {
                bytes[..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
                for (lane, byte) in bytes[2..].iter_mut().enumerate() {
                    *byte =
                        u8::try_from((row * 13 + block * 5 + lane * 7) % 256).unwrap_or_default();
                }
            }
            result
        })
    }

    fn check_tile<const FUSED: bool>(
        dot: Pq2Dotprod,
        rows: [&[u8]; 8],
        tokens: &[&[Pq2Activation]],
        panels: Option<&[Pq2I8mmPairBlock]>,
    ) -> Result<(), &'static str> {
        let prepared = dot
            .prepare_prefill(tokens, panels)
            .ok_or("valid scoped PQ2 tile")?;
        let actual = prepared
            .dot_rows::<64, FUSED>(rows)
            .ok_or("valid scoped PQ2 rows")?;
        let mut expected = [[0.0_f32; 64]; 8];
        for (chunk, active) in tokens.chunks(8).enumerate() {
            let mut output = [[0.0_f32; 8]; 8];
            crate::scaled::portable_scaled_8x_tokens::<FUSED>(rows, active, &mut output)
                .ok_or("valid scalar rows")?;
            for (dst, src) in expected.iter_mut().zip(output) {
                dst[chunk * 8..chunk * 8 + active.len()].copy_from_slice(&src[..active.len()]);
            }
        }
        assert_eq!(
            actual.map(|row| row.map(f32::to_bits)),
            expected.map(|row| row.map(f32::to_bits))
        );
        assert_eq!(
            prepared
                .dot_rows::<8, FUSED>(rows)
                .map(|tile| tile.map(|row| row.map(f32::to_bits))),
            (tokens.len() <= 8)
                .then(|| expected.map(|row| std::array::from_fn(|i| row[i].to_bits())))
        );
        assert_eq!(
            prepared
                .dot_rows::<16, FUSED>(rows)
                .map(|tile| tile.map(|row| row.map(f32::to_bits))),
            (tokens.len() <= 16)
                .then(|| expected.map(|row| std::array::from_fn(|i| row[i].to_bits())))
        );
        assert!(prepared.dot_rows::<0, FUSED>(rows).is_none());
        let mut wrong_rows = rows;
        wrong_rows[7] = &wrong_rows[7][..101];
        assert!(prepared.dot_rows::<64, FUSED>(wrong_rows).is_none());
        Ok(())
    }

    #[test]
    fn scoped_pq2_prefill_matches_scalar_with_panels_and_odd_tails() -> Result<(), &'static str> {
        #[cfg(target_arch = "aarch64")]
        let Some(dot) = Pq2Dotprod::detect() else {
            return Ok(());
        };
        #[cfg(not(target_arch = "aarch64"))]
        let dot = Pq2Dotprod { _detected: () };
        #[cfg(target_arch = "aarch64")]
        let caps = [dot, Pq2Dotprod { i8mm: false, ..dot }];
        #[cfg(not(target_arch = "aarch64"))]
        let caps = [dot];
        let tokens = source_tokens();
        let owned_rows = source_rows();
        let rows = owned_rows.each_ref().map(<[u8; 102]>::as_slice);
        let refs = tokens.each_ref().map(<[Pq2Activation; 3]>::as_slice);
        let mut panels = Vec::new();
        for pair in refs.as_chunks::<2>().0 {
            dot.append_i8mm_pair_blocks(pair[0], pair[1], &mut panels)
                .ok_or("valid pair panels")?;
        }
        for cap in caps {
            for count in [1, 2, 7, 8, 9, 15, 16, 17, 24, 63, 64] {
                let tokens = &refs[..count];
                check_tile::<true>(cap, rows, tokens, None)?;
                check_tile::<false>(cap, rows, tokens, None)?;
                let panels = Some(&panels[..count / 2 * 3]);
                check_tile::<true>(cap, rows, tokens, panels)?;
                check_tile::<false>(cap, rows, tokens, panels)?;
            }
        }
        Ok(())
    }

    #[test]
    fn scoped_pq2_prefill_rejects_stale_panel_fields_and_late_bad_weights()
    -> Result<(), &'static str> {
        #[cfg(target_arch = "aarch64")]
        let Some(dot) = Pq2Dotprod::detect() else {
            return Ok(());
        };
        #[cfg(not(target_arch = "aarch64"))]
        let dot = Pq2Dotprod { _detected: () };
        let tokens = source_tokens();
        let refs = [&tokens[0][..], &tokens[1][..], &tokens[2][..]];
        let mut panels = Vec::new();
        dot.append_i8mm_pair_blocks(refs[0], refs[1], &mut panels)
            .ok_or("valid pair panels")?;
        let mut stale = panels.clone();
        stale[0].scales[0] = 0.0;
        assert!(dot.prepare_prefill(&refs, Some(&stale)).is_none());
        stale.clone_from(&panels);
        stale[2].sums[1] += 1;
        assert!(dot.prepare_prefill(&refs, Some(&stale)).is_none());
        stale.clone_from(&panels);
        stale[2].planes[7].1[15] ^= 1;
        assert!(dot.prepare_prefill(&refs, Some(&stale)).is_none());
        assert!(dot.prepare_prefill(&refs, Some(&panels[1..])).is_none());
        let prepared = dot
            .prepare_prefill(&refs, Some(&panels))
            .ok_or("retry with real panels")?;
        let mut rows = source_rows();
        rows[7][68..70].copy_from_slice(&0x7c00_u16.to_le_bytes());
        assert!(
            prepared
                .dot_rows::<3, true>(rows.each_ref().map(<[u8; 102]>::as_slice))
                .is_none()
        );
        rows = source_rows();
        assert!(
            prepared
                .dot_rows::<3, true>(rows.each_ref().map(<[u8; 102]>::as_slice))
                .is_some()
        );
        Ok(())
    }

    #[test]
    fn prepare_prefill_packing_matches_verified_and_preserves_on_error() -> Result<(), &'static str>
    {
        #[cfg(target_arch = "aarch64")]
        let Some(dot) = Pq2Dotprod::detect() else {
            return Ok(());
        };
        #[cfg(not(target_arch = "aarch64"))]
        let dot = Pq2Dotprod { _detected: () };
        let tokens = source_tokens();
        let owned_rows = source_rows();
        let rows = owned_rows.each_ref().map(<[u8; 102]>::as_slice);
        let refs = tokens.each_ref().map(<[Pq2Activation; 3]>::as_slice);
        let mut panels = Vec::new();
        for count in [1, 2, 7, 8, 9, 15, 16, 17, 24, 63, 64] {
            let active = &refs[..count];
            let packed_tile = dot
                .prepare_prefill_packing(active, &mut panels)
                .ok_or("valid packed PQ2 tile")?;
            let expected = dot
                .prepare_prefill(active, None)
                .ok_or("valid reference PQ2 tile")?;
            let got_f = packed_tile
                .dot_rows::<64, true>(rows)
                .ok_or("fused packed dot")?;
            let exp_f = expected
                .dot_rows::<64, true>(rows)
                .ok_or("fused reference dot")?;
            assert_eq!(
                got_f.map(|r| r.map(f32::to_bits)),
                exp_f.map(|r| r.map(f32::to_bits))
            );
            let got_u = packed_tile
                .dot_rows::<64, false>(rows)
                .ok_or("unfused packed dot")?;
            let exp_u = expected
                .dot_rows::<64, false>(rows)
                .ok_or("unfused reference dot")?;
            assert_eq!(
                got_u.map(|r| r.map(f32::to_bits)),
                exp_u.map(|r| r.map(f32::to_bits))
            );
            if dot.has_i8mm() && count >= 2 {
                assert_eq!(panels.len(), (count / 2) * 3);
            } else {
                assert!(panels.is_empty());
            }
        }
        let saved_len = panels.len();
        let bad_tok: [Pq2Activation; 3] = std::array::from_fn(|_| Pq2Activation {
            scale: f32::NAN,
            values: [0; 128],
            sum: 0,
        });
        let bad_refs = [&tokens[0][..], &bad_tok[..]];
        assert!(
            dot.prepare_prefill_packing(&bad_refs, &mut panels)
                .is_none()
        );
        assert_eq!(panels.len(), saved_len);
        Ok(())
    }

    fn make_pq2_rows_16(blocks: usize) -> Vec<Vec<u8>> {
        (0..16)
            .map(|row| {
                let mut result = vec![0_u8; blocks * 34];
                for (block, bytes) in result.as_chunks_mut::<34>().0.iter_mut().enumerate() {
                    let scale = [0x3c00_u16, 0x3555, 0xbc00, 0x3801][(row + block) % 4];
                    bytes[..2].copy_from_slice(&scale.to_le_bytes());
                    for (lane, byte) in bytes[2..].iter_mut().enumerate() {
                        *byte = u8::try_from((row * 17 + block * 7 + lane * 13) % 256)
                            .unwrap_or_default();
                    }
                }
                result
            })
            .collect()
    }

    fn make_pq2_tokens_32(blocks: usize) -> Vec<Vec<Pq2Activation>> {
        (0..32)
            .map(|tok| {
                (0..blocks)
                    .map(|blk| {
                        let values = std::array::from_fn(|lane| {
                            i8::from_ne_bytes([u8::try_from(
                                (lane * 3 + tok * 19 + blk * 31) % 256,
                            )
                            .unwrap_or_default()])
                        });
                        Pq2Activation {
                            values,
                            sum: values.into_iter().map(i32::from).sum(),
                            scale: if tok == 0 {
                                -0.0
                            } else {
                                [0.125_f32, -0.375, f32::from_bits(0x3f80_0001), 0.0625]
                                    [(tok + blk) % 4]
                            },
                        }
                    })
                    .collect()
            })
            .collect()
    }

    fn check_pq2_16<const TOKENS: usize, const FUSED: bool>(
        cap: Pq2Dotprod,
        rows: [&[u8]; 16],
        tokens: &[&[Pq2Activation]],
        panels: Option<&[Pq2I8mmPairBlock]>,
    ) -> Result<(), &'static str> {
        let prepared = cap
            .prepare_prefill(tokens, panels)
            .ok_or("valid scoped PQ2 16-row tile")?;
        let actual = prepared
            .dot_rows_16::<TOKENS, FUSED>(rows)
            .ok_or("valid scoped PQ2 16-row dot")?;
        let lo = prepared
            .dot_rows::<TOKENS, FUSED>(std::array::from_fn(|r| rows[r]))
            .ok_or("valid lo half")?;
        let hi = prepared
            .dot_rows::<TOKENS, FUSED>(std::array::from_fn(|r| rows[8 + r]))
            .ok_or("valid hi half")?;
        for r in 0..8 {
            assert_eq!(actual[r].map(f32::to_bits), lo[r].map(f32::to_bits));
            assert_eq!(actual[8 + r].map(f32::to_bits), hi[r].map(f32::to_bits));
        }
        Ok(())
    }

    #[test]
    fn pq2_dot_rows_16_matches_8row_and_scalar_across_token_shapes() -> Result<(), &'static str> {
        #[cfg(target_arch = "aarch64")]
        let Some(dot) = Pq2Dotprod::detect() else {
            return Ok(());
        };
        #[cfg(not(target_arch = "aarch64"))]
        let dot = Pq2Dotprod { _detected: () };
        #[cfg(target_arch = "aarch64")]
        let caps = [dot, Pq2Dotprod { i8mm: false, ..dot }];
        #[cfg(not(target_arch = "aarch64"))]
        let caps = [dot];
        for blocks in [1_usize, 16, 17, 33] {
            let owned_rows = make_pq2_rows_16(blocks);
            let rows: [&[u8]; 16] = std::array::from_fn(|r| owned_rows[r].as_slice());
            let owned_tokens = make_pq2_tokens_32(blocks);
            let refs: Vec<&[Pq2Activation]> = owned_tokens.iter().map(Vec::as_slice).collect();
            let mut panels = Vec::new();
            for pair in refs.as_chunks::<2>().0 {
                dot.append_i8mm_pair_blocks(pair[0], pair[1], &mut panels)
                    .ok_or("valid PQ2 pair panels")?;
            }
            for cap in caps {
                for count in [2_usize, 4, 8, 9, 16, 32] {
                    let active = &refs[..count];
                    let panel_slice = Some(&panels[..count / 2 * blocks]);
                    for use_panels in [None, panel_slice] {
                        check_pq2_16::<32, true>(cap, rows, active, use_panels)?;
                        check_pq2_16::<32, false>(cap, rows, active, use_panels)?;
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn ptq1_dot_rows_16_matches_8row_across_token_shapes() -> Result<(), &'static str> {
        use crate::{Ptq1Dotprod, Q8ActivationBlock};

        #[cfg(target_arch = "aarch64")]
        let Some(dot) = Ptq1Dotprod::detect() else {
            return Ok(());
        };
        #[cfg(not(target_arch = "aarch64"))]
        let dot = Ptq1Dotprod { _detected: () };
        #[cfg(target_arch = "aarch64")]
        let caps = [dot, Ptq1Dotprod { i8mm: false, ..dot }];
        #[cfg(not(target_arch = "aarch64"))]
        let caps = [dot];
        for blocks in [1_usize, 16, 17, 33] {
            let owned_rows: Vec<Vec<u8>> = (0..16)
                .map(|row| {
                    let mut out = vec![0_u8; blocks * 28];
                    for (blk, bytes) in out.as_chunks_mut::<28>().0.iter_mut().enumerate() {
                        for (j, byte) in bytes[..26].iter_mut().enumerate() {
                            *byte = u8::try_from((row * 29 + blk * 17 + j * 11) % 243)
                                .unwrap_or_default();
                        }
                        let sb = [0x3c00_u16, 0x3555, 0xbc00, 0x3801][(row + blk) % 4];
                        bytes[26..28].copy_from_slice(&sb.to_le_bytes());
                    }
                    out
                })
                .collect();
            let rows: [&[u8]; 16] = std::array::from_fn(|r| owned_rows[r].as_slice());
            let groups = blocks * 4;
            let owned_tokens: Vec<Vec<Q8ActivationBlock>> = (0..32)
                .map(|tok| {
                    (0..groups)
                        .map(|g| Q8ActivationBlock {
                            scale: if tok == 0 {
                                -0.0
                            } else {
                                [0.125_f32, -0.25, f32::from_bits(0x3f80_0001), 0.5][(tok + g) % 4]
                            },
                            values: std::array::from_fn(|i| {
                                i8::from_ne_bytes([u8::try_from((i * 5 + tok * 13 + g * 23) % 256)
                                    .unwrap_or_default()])
                            }),
                        })
                        .collect()
                })
                .collect();
            let refs: Vec<&[Q8ActivationBlock]> = owned_tokens.iter().map(Vec::as_slice).collect();
            let mut panels = Vec::new();
            for pair in refs.as_chunks::<2>().0 {
                dot.append_pinned_i8mm_pair_blocks(pair[0], pair[1], &mut panels)
                    .ok_or("valid PTQ1 pair panels")?;
            }
            for cap in caps {
                for count in [2_usize, 4, 8, 9, 16, 32] {
                    let active = &refs[..count];
                    let panel_slice = Some(&panels[..count / 2 * groups]);
                    for use_panels in [None, panel_slice] {
                        let prepared = cap
                            .prepare_prefill(active, use_panels)
                            .ok_or("valid PTQ1 16-row tile")?;
                        let got_p = prepared
                            .dot_rows_16::<32, true>(rows)
                            .ok_or("valid PTQ1 16-row pinned")?;
                        let lo_p = prepared
                            .dot_rows::<32, true>(std::array::from_fn(|r| rows[r]))
                            .ok_or("valid PTQ1 lo pinned")?;
                        let hi_p = prepared
                            .dot_rows::<32, true>(std::array::from_fn(|r| rows[8 + r]))
                            .ok_or("valid PTQ1 hi pinned")?;
                        for r in 0..8 {
                            assert_eq!(got_p[r].map(f32::to_bits), lo_p[r].map(f32::to_bits));
                            assert_eq!(got_p[8 + r].map(f32::to_bits), hi_p[r].map(f32::to_bits));
                        }
                        let got_s = prepared
                            .dot_rows_16::<32, false>(rows)
                            .ok_or("valid PTQ1 16-row source")?;
                        let lo_s = prepared
                            .dot_rows::<32, false>(std::array::from_fn(|r| rows[r]))
                            .ok_or("valid PTQ1 lo source")?;
                        let hi_s = prepared
                            .dot_rows::<32, false>(std::array::from_fn(|r| rows[8 + r]))
                            .ok_or("valid PTQ1 hi source")?;
                        for r in 0..8 {
                            assert_eq!(got_s[r].map(f32::to_bits), lo_s[r].map(f32::to_bits));
                            assert_eq!(got_s[8 + r].map(f32::to_bits), hi_s[r].map(f32::to_bits));
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
