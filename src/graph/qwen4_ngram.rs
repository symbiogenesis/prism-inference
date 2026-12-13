//! Qwen 4 text per-layer embedding (PLE) table geometry and row lookup.
//!
//! The metadata and hash follow llama.cpp's `qwen4exp.cpp` at revision
//! `74e7f44650e264c311e777cd894e24f9847dc050`.

use bonsai_gguf::{Metadata, MetadataArray};

use super::{array, integer, metadata_usize, optional_array, string};
use crate::model::{Tensor, TensorBytes};
use crate::{Result, invalid, kernels};

const LAYERS: &str = "qwen4exp.ple.layers";
const MAX_NGRAM_SIZE: usize = 8;
const MAX_HEADS: usize = 64;
const MAX_LOOKAHEAD_TOKENS: usize = 32;
const MAX_ROW_END: u64 = 2_147_483_647;

/// Geometry and hash constants for one text per-layer embedding table.
#[derive(Debug)]
pub struct Qwen4Ngram {
    layer: usize,
    head_width: usize,
    minimum_rows: usize,
    convolution_history: usize,
    vocab_size: usize,
    eos: u32,
    heads_per_order: usize,
    multipliers: Vec<u64>,
    heads: Vec<HeadRange>,
}

impl Qwen4Ngram {
    /// Read the published `qwen4exp` GGUF layout for one PLE layer, if present.
    ///
    /// `recurrent_layers` describes the admitted text trunk with draft layers
    /// excluded. The caller supplies the token embedding's vocabulary extent.
    ///
    /// # Errors
    /// Rejects invalid or partial PLE metadata, unsupported shapes, and table
    /// ranges outside the signed 32-bit gather domain.
    pub fn from_metadata(
        metadata: &Metadata,
        recurrent_layers: &[bool],
        vocab_size: usize,
    ) -> Result<Option<Self>> {
        if string(metadata, "general.architecture")? != "qwen4exp" {
            return Err(invalid("Qwen 4 PLE requires general.architecture=qwen4exp"));
        }
        let Some(layers) = optional_array(metadata, LAYERS)?.filter(|layers| !layers.is_empty())
        else {
            if metadata
                .keys()
                .any(|key| key.starts_with("qwen4exp.ple.") && key != LAYERS)
            {
                return Err(invalid("Qwen 4 PLE metadata is missing its layer"));
            }
            return Ok(None);
        };
        let Some(layer) = layers.get(0).filter(|_| layers.len() == 1) else {
            return Err(invalid("Qwen 4 text supports one PLE layer"));
        };
        let layer = metadata_usize(layer, LAYERS)?;
        if recurrent_layers.get(layer) != Some(&true) {
            return Err(invalid(
                "Qwen 4 PLE layer must be in the recurrent text trunk",
            ));
        }

        let order = integer(metadata, "qwen4exp.ple.ngram_size")?;
        if !(2..=MAX_NGRAM_SIZE).contains(&order) {
            return Err(invalid("Qwen 4 PLE n-gram order is outside 2..=8"));
        }
        let per_order = integer(metadata, "qwen4exp.ple.heads_per_ngram")?;
        let head_count = per_order
            .checked_mul(order - 1)
            .filter(|count| (1..=MAX_HEADS).contains(count))
            .ok_or_else(|| invalid("Qwen 4 PLE head count is outside 1..=64"))?;
        let head_width = integer(metadata, "qwen4exp.embedding_length_per_layer_input")?;
        if head_width == 0 || head_width.checked_mul(head_count).is_none() {
            return Err(invalid("Qwen 4 PLE projection width is invalid"));
        }
        let convolution_history = integer(metadata, "qwen4exp.ple.conv_kernel")?
            .checked_sub(1)
            .and_then(|lag| lag.checked_mul(order))
            .ok_or_else(|| invalid("Qwen 4 PLE convolution history is invalid"))?;
        let eos = integer(metadata, "qwen4exp.ple.eos_token_id")?;
        if eos >= vocab_size {
            return Err(invalid("Qwen 4 PLE EOS lies outside the token vocabulary"));
        }
        let eos = u32::try_from(eos)?;
        let multipliers = constants(
            metadata,
            "qwen4exp.ple.layer_multipliers",
            order,
            MAX_NGRAM_SIZE,
        )?;
        let offsets = constants(metadata, "qwen4exp.ple.head_offsets", head_count, MAX_HEADS)?;
        let sizes = constants(
            metadata,
            "qwen4exp.ple.head_vocab_sizes",
            head_count,
            MAX_HEADS,
        )?;
        let mut heads = Vec::new();
        heads.try_reserve_exact(head_count)?;
        let mut minimum_rows = 0;
        for (&offset, &size) in offsets.iter().zip(sizes) {
            let end = offset
                .checked_add(size)
                .filter(|&end| size != 0 && end <= MAX_ROW_END)
                .ok_or_else(|| invalid("Qwen 4 PLE head range exceeds the signed row domain"))?;
            minimum_rows = minimum_rows.max(usize::try_from(end)?);
            heads.push(HeadRange { offset, size });
        }
        let mut owned_multipliers = Vec::new();
        owned_multipliers.try_reserve_exact(order)?;
        owned_multipliers.extend_from_slice(multipliers);
        Ok(Some(Self {
            layer,
            head_width,
            minimum_rows,
            convolution_history,
            vocab_size,
            eos,
            heads_per_order: per_order,
            multipliers: owned_multipliers,
            heads,
        }))
    }

    /// Zero-based recurrent layer that applies per-layer embeddings.
    #[must_use]
    pub const fn layer(&self) -> usize {
        self.layer
    }

    /// Number of rows gathered for each token.
    #[must_use]
    pub const fn head_count(&self) -> usize {
        self.heads.len()
    }

    /// Number of previous token positions required for the n-gram hash.
    #[must_use]
    pub const fn token_history(&self) -> usize {
        self.multipliers.len() - 1
    }

    /// Number of past convolution inputs retained for the dilated PLE convolution.
    #[must_use]
    pub const fn convolution_history(&self) -> usize {
        self.convolution_history
    }

    /// Minimum table extents in GGUF dimension order.
    #[must_use]
    pub const fn minimum_table_dimensions(&self) -> [usize; 2] {
        [self.head_width, self.minimum_rows]
    }

    /// Validate the rank and extents of `per_layer_token_embd.weight`.
    ///
    /// # Errors
    /// Rejects a wrong head extent or a row count smaller than the lookup ranges.
    pub fn validate_table_dimensions(&self, dimensions: &[usize]) -> Result<()> {
        if !matches!(dimensions, [width, rows] if *width == self.head_width && *rows >= self.minimum_rows)
        {
            return Err(invalid(
                "Qwen 4 PLE table dimensions do not cover the hash layout",
            ));
        }
        Ok(())
    }

    /// Write a token's n-gram row IDs in order of n-gram length and head.
    ///
    /// `previous` contains contiguous predecessor token IDs, oldest first.
    /// Only the final [`Self::token_history`] predecessors are read. Missing
    /// positions and predecessors at or beyond the nearest EOS read as EOS.
    /// The current token always uses its own predecessor window, including EOS.
    ///
    /// # Errors
    /// Rejects an output length other than [`Self::head_count`].
    pub fn rows_into(&self, token: u32, previous: &[u32], rows: &mut [usize]) -> Result<()> {
        self.row_layout().lookup(token, previous, rows)
    }

    /// Prepare the exact rows of a known prompt tile before evaluating its first layer.
    ///
    /// Supply the verified PLE tensor and up to 32 consecutive token IDs. The
    /// caller retains the row IDs in token and head order for [`kernels::row_into`].
    /// Only a scratch copy is reordered for page hints. This neither advances
    /// the causal history nor requires the hints to succeed.
    ///
    /// Returns the number of mapped ranges offered to the OS, zero for owned
    /// storage or skipped hints. This count says nothing about residency.
    ///
    /// # Errors
    /// Rejects a wrong tensor, invalid token IDs, an empty or oversized tile,
    /// or a row buffer whose length differs from tokens times heads.
    pub fn prefetch_tile_into(
        &self,
        table: &Tensor,
        tokens: &[u32],
        previous: &[u32],
        rows: &mut [usize],
    ) -> Result<usize> {
        if table.name != "per_layer_token_embd.weight" {
            return Err(invalid("expected the Qwen 4 PLE embedding table"));
        }
        self.validate_table_dimensions(&table.dimensions)?;
        kernels::validate_tensor_dimensions(table)?;
        let history = previous
            .iter()
            .rev()
            .take(self.token_history())
            .take_while(|&&id| id != self.eos);
        if tokens.len() > MAX_LOOKAHEAD_TOKENS {
            return Err(invalid("Qwen 4 PLE lookahead exceeds 32 tokens"));
        }
        for &token in tokens.iter().chain(history) {
            if usize::try_from(token)? >= self.vocab_size {
                return Err(invalid("Qwen 4 PLE token outside the vocabulary"));
            }
        }
        self.row_layout().lookup_tile(tokens, previous, rows)?;
        let TensorBytes::Mapped(mapped) = &table.data else {
            return Ok(0);
        };
        let row_bytes = mapped.len() / table.dimensions[1];
        let mut scratch = [0; MAX_LOOKAHEAD_TOKENS * MAX_HEADS];
        let ordered = &mut scratch[..rows.len()];
        ordered.copy_from_slice(rows);
        Ok(mapped.prefetch_rows(ordered, row_bytes))
    }

    fn row_layout(&self) -> NgramRows<'_> {
        NgramRows {
            eos: self.eos,
            heads_per_order: self.heads_per_order,
            multipliers: &self.multipliers,
            heads: &self.heads,
        }
    }
}

fn constants<'a>(metadata: &'a Metadata, key: &str, count: usize, max: usize) -> Result<&'a [u64]> {
    match array(metadata, key)? {
        MetadataArray::U64(values) if (count..=max).contains(&values.len()) => Ok(&values[..count]),
        _ => Err(invalid(format!(
            "Qwen 4 PLE metadata length or type is invalid: {key}"
        ))),
    }
}

#[derive(Debug)]
pub(super) struct HeadRange {
    pub(super) offset: u64,
    pub(super) size: u64,
}

pub(super) struct NgramRows<'a> {
    pub(super) eos: u32,
    pub(super) heads_per_order: usize,
    pub(super) multipliers: &'a [u64],
    pub(super) heads: &'a [HeadRange],
}

impl NgramRows<'_> {
    pub(super) fn lookup_tile(
        &self,
        tokens: &[u32],
        previous: &[u32],
        rows: &mut [usize],
    ) -> Result<()> {
        if tokens.is_empty() || tokens.len().checked_mul(self.heads.len()) != Some(rows.len()) {
            return Err(invalid(
                "Qwen 4 PLE tile must have one row per token and head",
            ));
        }
        for (index, out) in rows.chunks_exact_mut(self.heads.len()).enumerate() {
            let history = tokens[..index].iter().rev().chain(previous.iter().rev());
            self.lookup_from(tokens[index], history.copied(), out)?;
        }
        Ok(())
    }

    pub(super) fn lookup(&self, token: u32, previous: &[u32], rows: &mut [usize]) -> Result<()> {
        self.lookup_from(token, previous.iter().rev().copied(), rows)
    }

    fn lookup_from(
        &self,
        token: u32,
        predecessors: impl Iterator<Item = u32>,
        rows: &mut [usize],
    ) -> Result<()> {
        if rows.len() != self.heads.len() {
            return Err(invalid(
                "Qwen 4 PLE row output length must match the head count",
            ));
        }
        let history = predecessors
            .take_while(|&token| token != self.eos)
            .chain(std::iter::repeat(self.eos));
        let per_order = self.heads_per_order;
        let mut hash = u64::from(token).wrapping_mul(self.multipliers[0]);
        for (((token, &multiplier), heads), rows) in history
            .zip(&self.multipliers[1..])
            .zip(self.heads.chunks_exact(per_order))
            .zip(rows.chunks_exact_mut(per_order))
        {
            hash ^= u64::from(token).wrapping_mul(multiplier);
            for (head, row) in heads.iter().zip(rows) {
                *row = usize::try_from(head.offset + hash % head.size)?;
            }
        }
        Ok(())
    }
}
