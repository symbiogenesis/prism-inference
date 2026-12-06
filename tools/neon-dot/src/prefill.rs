//! Borrowed tile proofs for Q8-based projection consumers. Validate the entire
//! active token extent once, then share immutable activation/panel slices
//! across row workers. Weight geometry and result checks remain per tile.

use super::{Ptq1Dotprod, Ptq1PinnedI8mmPairBlock, Q8ActivationView, Q8Dotprod, Q8I8mmPairBlock};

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

impl<'a, A: Q8ActivationView, P: PairPanel> Tile<'a, A, P> {
    fn new(
        tokens: &[&'a [A]],
        panels: Option<&'a [P]>,
        groups: usize,
        block_bytes: usize,
    ) -> Option<Self> {
        if !(1..=64).contains(&tokens.len()) {
            return None;
        }
        let blocks = tokens[0].len();
        if blocks == 0 || !blocks.is_multiple_of(groups) {
            return None;
        }
        let row_bytes = (blocks / groups).checked_mul(block_bytes)?;
        if !tokens.iter().all(|token| {
            token.len() == blocks && token.iter().all(|group| group.scale().is_finite())
        }) {
            return None;
        }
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
            for (index, (panel, pair)) in panels
                .chunks_exact(blocks)
                .zip(tokens.as_chunks::<2>().0)
                .enumerate()
            {
                if !panel
                    .iter()
                    .zip(pair[0].iter().zip(pair[1]))
                    .all(|(packed, (left, right))| packed.matches_pair(left, right))
                {
                    return None;
                }
                if index < chunks.len() * 4 {
                    tile.panel_chunks[index / 4][index % 4] = panel;
                } else {
                    tile.tail_panels[index - chunks.len() * 4] = panel;
                }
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
        if count != 0 {
            let mut outputs = [[[0.0; 8]; 8]; 8];
            dot_chunks(
                &self.chunks[..count],
                self.has_panels.then_some(&self.panel_chunks[..count]),
                &mut outputs[..count],
            )?;
            for (chunk, values) in outputs[..count].iter().enumerate() {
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
            tile: Tile::new(tokens, panels, 4, 28)?,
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
            tile: Tile::new(tokens, panels, 1, 34)?,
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
