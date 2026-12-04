//! Multi-direction, CAST-gated, half-space runtime residual steering (`SB2STR02`).
//!
//! Operates in the plain unrotated hidden basis at residual-writer outputs
//! (`attn_output`, `ssm_out`, `ffn_down`) with optional per-layer CAST gating,
//! rectified half-space thresholds, adaptive decode-step withdrawal, and F64
//! norm preservation.

use std::{fs::File, io::Read as _, path::Path};

use super::{
    hash_len_bytes,
    residual_projection::{
        ResidualProjectionSite, ResidualProjectionSites, dot_and_optional_norm_sq,
    },
};
use crate::{Result, invalid};

/// Canonical 8-byte binary header magic for v2 multi-direction steering bundles.
pub const STEERING_V2_MAGIC: &[u8; 8] = b"SB2STR02";

const STEERING_V2_VERSION: u32 = 2;
const HEADER_BYTES: usize = 32;
const IDENTITY_DOMAIN: &[u8] = b"prism.residual_steering.v2";
const UNIT_NORM_TOLERANCE: f64 = 1e-5;
const ORTHO_TOLERANCE: f64 = 1e-4;
const NORM_PRESERVE_FLOOR: f64 = 1e-24;
const MAX_RANK: usize = 4;
const FLAG_DEFAULT_NORM_PRESERVING: u32 = 1 << 0;
const FLAG_HAS_WITHDRAWAL_WINDOW: u32 = 1 << 1;
const MODE_FLAG_RECTIFIED_HALF_SPACE: u8 = 1 << 0;

/// One validated per-layer steering entry inside a [`ResidualSteeringBundle`].
#[derive(Clone, Debug, PartialEq)]
pub struct ResidualSteeringEntry {
    layer_idx: usize,
    sites: ResidualProjectionSites,
    rectified_half_space: bool,
    cast_threshold: f32,
    alphas: Box<[f32]>,
    thresholds: Box<[f32]>,
    basis: Box<[Box<[f32]>]>,
    cast_detector: Option<Box<[f32]>>,
}

impl ResidualSteeringEntry {
    /// Constructs and validates one per-layer multi-direction steering entry.
    ///
    /// # Errors
    /// Rejects empty site masks, ranks outside `1..=4`, zero or mismatched vector
    /// dimensions, nonfinite or out-of-range scales/thresholds, non-unit basis or
    /// CAST detector vectors (`|norm - 1.0| > 1e-5`), and non-orthogonal basis
    /// pairs (`|d_i . d_j| > 1e-4`).
    pub fn new(
        layer_idx: usize,
        sites: ResidualProjectionSites,
        rectified_half_space: bool,
        alphas: Vec<f32>,
        thresholds: Vec<f32>,
        basis: Vec<Vec<f32>>,
        cast_gate: Option<(f32, Vec<f32>)>,
    ) -> Result<Self> {
        let (cast_threshold, cast_detector) = match cast_gate {
            Some((threshold, detector)) => (threshold, Some(detector.into_boxed_slice())),
            None => (0.0_f32, None),
        };
        let basis_boxes: Vec<Box<[f32]>> = basis.into_iter().map(Vec::into_boxed_slice).collect();
        Self::new_validated(
            layer_idx,
            sites,
            rectified_half_space,
            cast_threshold,
            alphas.into_boxed_slice(),
            thresholds.into_boxed_slice(),
            basis_boxes.into_boxed_slice(),
            cast_detector,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "All validated entry fields are checked together in one constructor."
    )]
    fn new_validated(
        layer_idx: usize,
        sites: ResidualProjectionSites,
        rectified_half_space: bool,
        cast_threshold: f32,
        alphas: Box<[f32]>,
        thresholds: Box<[f32]>,
        basis: Box<[Box<[f32]>]>,
        cast_detector: Option<Box<[f32]>>,
    ) -> Result<Self> {
        if !(1..=15).contains(&sites.to_mask()) {
            return Err(invalid(
                "residual steering entry site_mask must be in 1..=15",
            ));
        }
        let rank = basis.len();
        if !(1..=MAX_RANK).contains(&rank) {
            return Err(invalid("residual steering entry rank must be in 1..=4"));
        }
        if alphas.len() != rank || thresholds.len() != rank {
            return Err(invalid(
                "residual steering entry alphas/thresholds length must match rank",
            ));
        }
        let dim = basis[0].len();
        if dim == 0 {
            return Err(invalid(
                "residual steering entry requires nonzero dimension",
            ));
        }
        for &alpha in &alphas {
            if !alpha.is_finite() || !(0.0..=2.0).contains(&alpha) {
                return Err(invalid(
                    "residual steering entry alpha must be finite and within 0..=2",
                ));
            }
        }
        for &threshold in &thresholds {
            if !threshold.is_finite() {
                return Err(invalid("residual steering entry threshold must be finite"));
            }
            if rectified_half_space && threshold < 0.0 {
                return Err(invalid(
                    "residual steering rectified half-space threshold must be >= 0.0",
                ));
            }
        }
        if !cast_threshold.is_finite() {
            return Err(invalid("residual steering cast_threshold must be finite"));
        }
        if cast_detector.is_none() && cast_threshold.to_bits() != 0 {
            return Err(invalid(
                "residual steering cast_threshold must be +0.0 when has_cast_gate == 0",
            ));
        }
        for vec in &basis {
            if vec.len() != dim {
                return Err(invalid("residual steering basis vector dimension mismatch"));
            }
            validate_unit_vector(vec, "basis")?;
        }
        for i in 0..rank {
            for j in (i + 1)..rank {
                let (dot_ij, _) = dot_and_optional_norm_sq(&basis[i], &basis[j], false);
                if !dot_ij.is_finite() || dot_ij.abs() > ORTHO_TOLERANCE {
                    return Err(invalid(
                        "residual steering basis vectors must be pairwise orthogonal (|d_i . d_j| <= 1e-4)",
                    ));
                }
            }
        }
        if let Some(detector) = &cast_detector {
            if detector.len() != dim {
                return Err(invalid(
                    "residual steering cast_detector dimension mismatch",
                ));
            }
            validate_unit_vector(detector, "cast_detector")?;
        }
        Ok(Self {
            layer_idx,
            sites,
            rectified_half_space,
            cast_threshold,
            alphas,
            thresholds,
            basis,
            cast_detector,
        })
    }

    /// Transformer block index targeted by this entry.
    #[must_use]
    pub const fn layer_idx(&self) -> usize {
        self.layer_idx
    }

    /// Residual writer sites enabled on this layer.
    #[must_use]
    pub const fn sites(&self) -> ResidualProjectionSites {
        self.sites
    }

    /// Number of orthogonal steering directions (`1..=4`).
    #[must_use]
    pub const fn rank(&self) -> usize {
        self.basis.len()
    }

    /// Whether coefficients use rectified half-space excess `max(0, y . d_j - tau_j)`.
    #[must_use]
    pub const fn rectified_half_space(&self) -> bool {
        self.rectified_half_space
    }

    /// Whether this layer carries a CAST activation gate detector.
    #[must_use]
    pub const fn has_cast_gate(&self) -> bool {
        self.cast_detector.is_some()
    }

    /// Scalar CAST gate threshold (`0.0` when ungated).
    #[must_use]
    pub const fn cast_threshold(&self) -> f32 {
        self.cast_threshold
    }

    /// Per-direction scaling factors (`alphas.len() == rank()`).
    #[must_use]
    pub const fn alphas(&self) -> &[f32] {
        &self.alphas
    }

    /// Per-direction thresholds (`thresholds.len() == rank()`).
    #[must_use]
    pub const fn thresholds(&self) -> &[f32] {
        &self.thresholds
    }

    /// Orthonormal steering basis vectors (`basis.len() == rank()`).
    #[must_use]
    pub const fn basis(&self) -> &[Box<[f32]>] {
        &self.basis
    }

    /// Optional unit CAST gate detector vector.
    #[must_use]
    pub fn cast_detector(&self) -> Option<&[f32]> {
        self.cast_detector.as_deref()
    }
}

/// Verified immutable `SB2STR02` multi-direction runtime residual steering bundle.
#[derive(Clone, Debug, PartialEq)]
pub struct ResidualSteeringBundle {
    dim: usize,
    num_layers: usize,
    default_norm_preserving: bool,
    withdrawal_tokens: u32,
    entries: Box<[ResidualSteeringEntry]>,
    raw_sha256: String,
    execution_identity: String,
}

impl ResidualSteeringBundle {
    /// Builds and validates a steering bundle from pre-constructed entries.
    ///
    /// # Errors
    /// Rejects zero width/layer counts, empty or out-of-range entry counts,
    /// non-ascending or out-of-range `layer_idx`, vector width mismatches, or
    /// encoding/hashing failures.
    pub fn from_entries(
        dim: usize,
        num_layers: usize,
        default_norm_preserving: bool,
        withdrawal_tokens: u32,
        entries: Vec<ResidualSteeringEntry>,
    ) -> Result<Self> {
        validate_bundle_shape(dim, num_layers, &entries)?;
        let bytes = encode_bundle_bytes(
            dim,
            num_layers,
            default_norm_preserving,
            withdrawal_tokens,
            &entries,
        )?;
        let (raw_sha256, execution_identity) = compute_digests(&bytes)?;
        Ok(Self {
            dim,
            num_layers,
            default_norm_preserving,
            withdrawal_tokens,
            entries: entries.into_boxed_slice(),
            raw_sha256,
            execution_identity,
        })
    }

    /// Reads, verifies SHA-256 and exact byte length, and parses an `SB2STR02` bundle file.
    ///
    /// # Errors
    /// Rejects non-absolute paths, invalid SHA-256 hex digests, byte length or
    /// digest mismatches, malformed `SB2STR02` contents, or trailing bytes.
    pub fn from_file_verified(
        path: &Path,
        expected_bytes: u64,
        expected_sha256: &str,
    ) -> Result<Self> {
        if !path.is_absolute() {
            return Err(invalid(
                "residual steering bundle requires an absolute path",
            ));
        }
        if expected_sha256.len() != 64
            || !expected_sha256
                .bytes()
                .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        {
            return Err(invalid(
                "residual steering expected_sha256 must be lowercase 64-hex",
            ));
        }
        let expected_len = usize::try_from(expected_bytes)
            .map_err(|_| invalid("residual steering expected_bytes exceeds addressable range"))?;
        let file = File::open(path)?;
        let metadata = file.metadata()?;
        if metadata.len() != expected_bytes {
            return Err(invalid(
                "residual steering file length does not match expected_bytes",
            ));
        }
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(
            expected_len
                .checked_add(1)
                .ok_or_else(|| invalid("residual steering byte length overflow"))?,
        )?;
        let mut limited = file.take(expected_bytes.saturating_add(1));
        limited.read_to_end(&mut bytes)?;
        if bytes.len() != expected_len {
            return Err(invalid(
                "residual steering read length does not match expected_bytes",
            ));
        }
        let bundle = Self::from_bytes(&bytes)?;
        if bundle.raw_sha256 != expected_sha256 {
            return Err(invalid(
                "residual steering SHA-256 digest mismatch against pinned lock",
            ));
        }
        Ok(bundle)
    }

    /// Parses and validates an `SB2STR02` binary steering bundle.
    ///
    /// # Errors
    /// Rejects truncated headers/entries, wrong magic/version, unsupported flags,
    /// invalid withdrawal counts, non-ascending layer indices, invalid site/rank/mode
    /// fields, nonfinite or out-of-range floats, non-unit or non-orthogonal vectors,
    /// and trailing bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < HEADER_BYTES {
            return Err(invalid("SB2STR02 header is truncated"));
        }
        let mut cursor = 0_usize;
        let magic = take_slice(bytes, &mut cursor, 8)?;
        if magic != STEERING_V2_MAGIC {
            return Err(invalid("invalid SB2STR02 magic"));
        }
        let version = read_u32(bytes, &mut cursor)?;
        if version != STEERING_V2_VERSION {
            return Err(invalid("unsupported SB2STR02 version"));
        }
        let dim_u32 = read_u32(bytes, &mut cursor)?;
        let num_layers_u32 = read_u32(bytes, &mut cursor)?;
        let entry_count_u32 = read_u32(bytes, &mut cursor)?;
        let flags = read_u32(bytes, &mut cursor)?;
        let withdrawal_tokens = read_u32(bytes, &mut cursor)?;

        if dim_u32 == 0 || num_layers_u32 == 0 {
            return Err(invalid("SB2STR02 requires nonzero dim and num_layers"));
        }
        if entry_count_u32 == 0 || entry_count_u32 > num_layers_u32 {
            return Err(invalid("SB2STR02 entry_count must be in 1..=num_layers"));
        }
        if (flags & !(FLAG_DEFAULT_NORM_PRESERVING | FLAG_HAS_WITHDRAWAL_WINDOW)) != 0 {
            return Err(invalid("SB2STR02 contains reserved header flags"));
        }
        let default_norm_preserving = (flags & FLAG_DEFAULT_NORM_PRESERVING) != 0;
        let has_withdrawal_window = (flags & FLAG_HAS_WITHDRAWAL_WINDOW) != 0;
        if (!has_withdrawal_window && withdrawal_tokens != 0)
            || (has_withdrawal_window && withdrawal_tokens == 0)
        {
            return Err(invalid(
                "SB2STR02 withdrawal_tokens disagrees with has_withdrawal_window flag",
            ));
        }

        let dim = usize::try_from(dim_u32)?;
        let num_layers = usize::try_from(num_layers_u32)?;
        let entry_count = usize::try_from(entry_count_u32)?;
        let mut entries = Vec::new();
        entries.try_reserve_exact(entry_count)?;
        let mut prev_layer: Option<usize> = None;

        for _ in 0..entry_count {
            let entry = parse_entry(dim, num_layers, prev_layer, bytes, &mut cursor)?;
            prev_layer = Some(entry.layer_idx);
            entries.push(entry);
        }

        if cursor != bytes.len() {
            return Err(invalid("SB2STR02 contains trailing bytes"));
        }

        let (raw_sha256, execution_identity) = compute_digests(bytes)?;
        Ok(Self {
            dim,
            num_layers,
            default_norm_preserving,
            withdrawal_tokens,
            entries: entries.into_boxed_slice(),
            raw_sha256,
            execution_identity,
        })
    }

    /// Serializes this bundle into canonical little-endian `SB2STR02` bytes.
    ///
    /// # Errors
    /// Rejects integer overflow if dimensions or layer counts exceed `u32`.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        encode_bundle_bytes(
            self.dim,
            self.num_layers,
            self.default_norm_preserving,
            self.withdrawal_tokens,
            &self.entries,
        )
    }

    /// Hidden vector width matching model embedding dimension.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Total decoder layer count declared by this bundle.
    #[must_use]
    pub const fn num_layers(&self) -> usize {
        self.num_layers
    }

    /// Strictly layer-ascending steering entries.
    #[must_use]
    pub const fn entries(&self) -> &[ResidualSteeringEntry] {
        &self.entries
    }

    /// Adaptive withdrawal step threshold (`0` means disabled / always steer).
    #[must_use]
    pub const fn withdrawal_tokens(&self) -> u32 {
        self.withdrawal_tokens
    }

    /// Default norm-preservation hint stored in the bundle header.
    #[must_use]
    pub const fn default_norm_preserving(&self) -> bool {
        self.default_norm_preserving
    }

    /// Lowercase 64-hex SHA-256 digest of the canonical `SB2STR02` bytes.
    #[must_use]
    pub fn raw_sha256(&self) -> &str {
        &self.raw_sha256
    }

    /// Domain-separated SHA-256 identity bound into decoder checkpoints.
    #[must_use]
    pub fn execution_identity(&self) -> &str {
        &self.execution_identity
    }

    /// Returns `true` if this bundle contains an entry covering `(layer_idx, site)`.
    #[must_use]
    pub fn applies_to_layer(&self, layer_idx: usize, site: ResidualProjectionSite) -> bool {
        self.entry_for_layer(layer_idx)
            .is_some_and(|entry| entry.sites.includes(site))
    }

    /// Applies multi-direction CAST-gated steering to `y` in-place when active for `(layer_idx, site)`.
    ///
    /// Returns immediately without touching `y` when `scale == 0.0`, when adaptive
    /// withdrawal applies (`decode_step >= withdrawal_tokens > 0`), when `(layer_idx, site)`
    /// has no entry, when the CAST gate is below threshold, or when every rectified
    /// coefficient evaluates to `0.0`.
    ///
    /// # Errors
    /// Rejects nonfinite/out-of-range `scale`, slice width mismatches, or nonfinite
    /// activation inputs/outputs.
    pub fn apply_layer_in_place(
        &self,
        layer_idx: usize,
        site: ResidualProjectionSite,
        y: &mut [f32],
        scale: f32,
        norm_preserving: bool,
        decode_step: Option<usize>,
    ) -> Result<()> {
        if !scale.is_finite() || !(0.0..=2.0).contains(&scale) {
            return Err(invalid(
                "residual steering scale must be finite and within 0..=2",
            ));
        }
        if scale == 0.0 {
            return Ok(());
        }
        if self.withdrawal_tokens > 0 {
            let limit = usize::try_from(self.withdrawal_tokens)?;
            if decode_step.is_some_and(|step| step >= limit) {
                return Ok(());
            }
        }
        let Some(entry) = self.entry_for_layer(layer_idx) else {
            return Ok(());
        };
        if !entry.sites.includes(site) {
            return Ok(());
        }
        if y.len() != self.dim {
            return Err(invalid("residual steering target width mismatch"));
        }

        let Some((coeffs, rank)) = compute_entry_coefficients(entry, y, scale)? else {
            return Ok(());
        };
        apply_entry_perturbation(entry, y, &coeffs[..rank], norm_preserving)
    }

    fn entry_for_layer(&self, layer_idx: usize) -> Option<&ResidualSteeringEntry> {
        self.entries
            .binary_search_by_key(&layer_idx, |entry| entry.layer_idx)
            .ok()
            .map(|idx| &self.entries[idx])
    }
}

fn parse_entry(
    dim: usize,
    num_layers: usize,
    prev_layer: Option<usize>,
    bytes: &[u8],
    cursor: &mut usize,
) -> Result<ResidualSteeringEntry> {
    let layer_idx_u32 = read_u32(bytes, cursor)?;
    let layer_idx = usize::try_from(layer_idx_u32)?;
    if layer_idx >= num_layers {
        return Err(invalid("SB2STR02 entry layer_idx >= num_layers"));
    }
    if let Some(prev) = prev_layer
        && layer_idx <= prev
    {
        return Err(invalid(
            "SB2STR02 entry layer_idx must be strictly ascending",
        ));
    }

    let site_mask = read_u8(bytes, cursor)?;
    if site_mask == 0 {
        return Err(invalid("SB2STR02 entry site_mask must be in 1..=15"));
    }
    let sites = ResidualProjectionSites::from_mask(site_mask)?;
    let rank = usize::from(read_u8(bytes, cursor)?);
    if !(1..=MAX_RANK).contains(&rank) {
        return Err(invalid("SB2STR02 entry rank must be in 1..=4"));
    }
    let has_cast_gate = read_u8(bytes, cursor)?;
    if has_cast_gate > 1 {
        return Err(invalid("SB2STR02 entry has_cast_gate must be 0 or 1"));
    }
    let mode_flags = read_u8(bytes, cursor)?;
    if (mode_flags & !MODE_FLAG_RECTIFIED_HALF_SPACE) != 0 {
        return Err(invalid("SB2STR02 entry contains reserved mode_flags"));
    }
    let rectified_half_space = (mode_flags & MODE_FLAG_RECTIFIED_HALF_SPACE) != 0;
    let cast_threshold = read_f32(bytes, cursor)?;
    let alphas = read_f32_box(bytes, cursor, rank)?;
    let thresholds = read_f32_box(bytes, cursor, rank)?;

    let mut basis = Vec::new();
    basis.try_reserve_exact(rank)?;
    for _ in 0..rank {
        basis.push(read_f32_box(bytes, cursor, dim)?);
    }
    let cast_detector = if has_cast_gate == 1 {
        Some(read_f32_box(bytes, cursor, dim)?)
    } else {
        None
    };

    ResidualSteeringEntry::new_validated(
        layer_idx,
        sites,
        rectified_half_space,
        cast_threshold,
        alphas,
        thresholds,
        basis.into_boxed_slice(),
        cast_detector,
    )
}

fn compute_entry_coefficients(
    entry: &ResidualSteeringEntry,
    y: &[f32],
    scale: f32,
) -> Result<Option<([f64; MAX_RANK], usize)>> {
    if let Some(detector) = &entry.cast_detector {
        let (g_dot, _) = dot_and_optional_norm_sq(y, detector, false);
        if !g_dot.is_finite() {
            return Err(invalid(
                "residual steering CAST gate produced nonfinite dot product",
            ));
        }
        if g_dot <= f64::from(entry.cast_threshold) {
            return Ok(None);
        }
    }

    let rank = entry.basis.len();
    let mut coeffs = [0.0_f64; MAX_RANK];
    let scale_f64 = f64::from(scale);
    let mut any_nonzero = false;
    for j in 0..rank {
        let (dot_j, _) = dot_and_optional_norm_sq(y, &entry.basis[j], false);
        if !dot_j.is_finite() {
            return Err(invalid(
                "residual steering basis dot product produced nonfinite value",
            ));
        }
        let alpha_j = f64::from(entry.alphas[j]);
        let c_j = if entry.rectified_half_space {
            let excess = dot_j - f64::from(entry.thresholds[j]);
            if excess <= 0.0 {
                0.0
            } else {
                scale_f64 * alpha_j * excess
            }
        } else {
            scale_f64 * alpha_j * dot_j
        };
        if !c_j.is_finite() {
            return Err(invalid("residual steering coefficient overflow"));
        }
        if c_j != 0.0 {
            any_nonzero = true;
        }
        coeffs[j] = c_j;
    }
    Ok(any_nonzero.then_some((coeffs, rank)))
}

fn apply_entry_perturbation(
    entry: &ResidualSteeringEntry,
    y: &mut [f32],
    coeffs: &[f64],
    norm_preserving: bool,
) -> Result<()> {
    let mut norm_sq_before = 0.0_f64;
    let mut norm_sq_after = 0.0_f64;
    for (i, yi_mut) in y.iter_mut().enumerate() {
        let yi = f64::from(*yi_mut);
        if !yi.is_finite() {
            return Err(invalid(
                "residual steering input contains nonfinite activation value",
            ));
        }
        if norm_preserving {
            norm_sq_before = f64::mul_add(yi, yi, norm_sq_before);
        }
        let mut delta = 0.0_f64;
        for (j, &coeff_j) in coeffs.iter().enumerate() {
            delta = f64::mul_add(coeff_j, f64::from(entry.basis[j][i]), delta);
        }
        let updated_f64 = yi - delta;
        if !updated_f64.is_finite() {
            return Err(invalid(
                "residual steering produced nonfinite activation value",
            ));
        }
        if norm_preserving {
            norm_sq_after = f64::mul_add(updated_f64, updated_f64, norm_sq_after);
        }
        #[expect(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            reason = "Updated activation narrowed once from validated finite f64 value."
        )]
        let updated = updated_f64 as f32;
        if !updated.is_finite() {
            return Err(invalid(
                "residual steering produced nonfinite f32 activation value",
            ));
        }
        *yi_mut = updated;
    }

    if norm_preserving && norm_sq_after > NORM_PRESERVE_FLOOR && norm_sq_before > 0.0 {
        let rescale_f64 = (norm_sq_before / norm_sq_after).sqrt();
        if !rescale_f64.is_finite() {
            return Err(invalid("residual steering norm rescale overflow"));
        }
        #[expect(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            reason = "Norm-preservation multiplier narrowed once from finite f64 computation."
        )]
        let rescale = rescale_f64 as f32;
        for yi_mut in y.iter_mut() {
            let rescaled = *yi_mut * rescale;
            if !rescaled.is_finite() {
                return Err(invalid(
                    "residual steering norm rescale produced nonfinite activation value",
                ));
            }
            *yi_mut = rescaled;
        }
    }
    Ok(())
}

fn validate_unit_vector(vec: &[f32], label: &str) -> Result<()> {
    let mut norm_sq = 0.0_f64;
    for &val in vec {
        if !val.is_finite() {
            return Err(invalid(format!(
                "residual steering {label} contains nonfinite float"
            )));
        }
        let v64 = f64::from(val);
        norm_sq = f64::mul_add(v64, v64, norm_sq);
    }
    let norm = norm_sq.sqrt();
    if !norm.is_finite() || (norm - 1.0).abs() > UNIT_NORM_TOLERANCE {
        return Err(invalid(format!(
            "residual steering {label} L2 norm deviates more than 1e-5 from 1.0"
        )));
    }
    Ok(())
}

fn validate_bundle_shape(
    dim: usize,
    num_layers: usize,
    entries: &[ResidualSteeringEntry],
) -> Result<()> {
    if dim == 0 || num_layers == 0 {
        return Err(invalid("SB2STR02 requires nonzero dim and num_layers"));
    }
    if entries.is_empty() || entries.len() > num_layers {
        return Err(invalid("SB2STR02 entry_count must be in 1..=num_layers"));
    }
    let mut prev: Option<usize> = None;
    for entry in entries {
        if entry.layer_idx >= num_layers {
            return Err(invalid("SB2STR02 entry layer_idx >= num_layers"));
        }
        if let Some(prev_idx) = prev
            && entry.layer_idx <= prev_idx
        {
            return Err(invalid(
                "SB2STR02 entry layer_idx must be strictly ascending",
            ));
        }
        prev = Some(entry.layer_idx);
        if entry.basis[0].len() != dim {
            return Err(invalid("SB2STR02 entry vector dimension mismatch"));
        }
    }
    Ok(())
}

fn encode_bundle_bytes(
    dim: usize,
    num_layers: usize,
    default_norm_preserving: bool,
    withdrawal_tokens: u32,
    entries: &[ResidualSteeringEntry],
) -> Result<Vec<u8>> {
    let dim_u32 = u32::try_from(dim)?;
    let num_layers_u32 = u32::try_from(num_layers)?;
    let entry_count_u32 = u32::try_from(entries.len())?;
    let mut flags = 0_u32;
    if default_norm_preserving {
        flags |= FLAG_DEFAULT_NORM_PRESERVING;
    }
    if withdrawal_tokens > 0 {
        flags |= FLAG_HAS_WITHDRAWAL_WINDOW;
    }

    let mut total_bytes = HEADER_BYTES;
    for entry in entries {
        let rank = entry.rank();
        let entry_header = 4 + 4 + 4 + rank * 4 * 2;
        let vec_count = rank + usize::from(entry.has_cast_gate());
        let vec_bytes = vec_count
            .checked_mul(dim)
            .and_then(|n| n.checked_mul(size_of::<f32>()))
            .ok_or_else(|| invalid("SB2STR02 encoded byte count overflow"))?;
        total_bytes = total_bytes
            .checked_add(entry_header)
            .and_then(|n| n.checked_add(vec_bytes))
            .ok_or_else(|| invalid("SB2STR02 total byte count overflow"))?;
    }

    let mut out = Vec::new();
    out.try_reserve_exact(total_bytes)?;
    out.extend_from_slice(STEERING_V2_MAGIC);
    out.extend_from_slice(&STEERING_V2_VERSION.to_le_bytes());
    out.extend_from_slice(&dim_u32.to_le_bytes());
    out.extend_from_slice(&num_layers_u32.to_le_bytes());
    out.extend_from_slice(&entry_count_u32.to_le_bytes());
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&withdrawal_tokens.to_le_bytes());

    for entry in entries {
        out.extend_from_slice(&u32::try_from(entry.layer_idx)?.to_le_bytes());
        out.push(entry.sites.to_mask());
        out.push(u8::try_from(entry.rank())?);
        out.push(u8::from(entry.has_cast_gate()));
        out.push(if entry.rectified_half_space {
            MODE_FLAG_RECTIFIED_HALF_SPACE
        } else {
            0
        });
        let cast_threshold_bytes = if entry.has_cast_gate() {
            entry.cast_threshold.to_le_bytes()
        } else {
            0.0_f32.to_le_bytes()
        };
        out.extend_from_slice(&cast_threshold_bytes);
        for &alpha in &entry.alphas {
            out.extend_from_slice(&alpha.to_le_bytes());
        }
        for &threshold in &entry.thresholds {
            out.extend_from_slice(&threshold.to_le_bytes());
        }
        for vec in &entry.basis {
            for &val in vec {
                out.extend_from_slice(&val.to_le_bytes());
            }
        }
        if let Some(detector) = &entry.cast_detector {
            for &val in detector {
                out.extend_from_slice(&val.to_le_bytes());
            }
        }
    }

    Ok(out)
}

fn compute_digests(bytes: &[u8]) -> Result<(String, String)> {
    let mut raw_hasher = bonsai_native_hash::Hasher::new()?;
    raw_hasher.update(bytes)?;
    let raw_sha256 = const_hex::encode(raw_hasher.finish()?);

    let mut id_hasher = bonsai_native_hash::Hasher::new()?;
    hash_len_bytes(&mut id_hasher, IDENTITY_DOMAIN)?;
    hash_len_bytes(&mut id_hasher, bytes)?;
    let execution_identity = const_hex::encode(id_hasher.finish()?);

    Ok((raw_sha256, execution_identity))
}

fn take_slice<'a>(bytes: &'a [u8], cursor: &mut usize, len: usize) -> Result<&'a [u8]> {
    let end = cursor
        .checked_add(len)
        .ok_or_else(|| invalid("SB2STR02 byte offset overflow"))?;
    let slice = bytes
        .get(*cursor..end)
        .ok_or_else(|| invalid("SB2STR02 unexpected end of input"))?;
    *cursor = end;
    Ok(slice)
}

fn read_u8(bytes: &[u8], cursor: &mut usize) -> Result<u8> {
    let slice = take_slice(bytes, cursor, 1)?;
    Ok(slice[0])
}

fn read_u32(bytes: &[u8], cursor: &mut usize) -> Result<u32> {
    let slice = take_slice(bytes, cursor, 4)?;
    let array: [u8; 4] = slice
        .try_into()
        .map_err(|_| invalid("SB2STR02 failed to decode u32"))?;
    Ok(u32::from_le_bytes(array))
}

fn read_f32(bytes: &[u8], cursor: &mut usize) -> Result<f32> {
    let slice = take_slice(bytes, cursor, 4)?;
    let array: [u8; 4] = slice
        .try_into()
        .map_err(|_| invalid("SB2STR02 failed to decode f32"))?;
    Ok(f32::from_le_bytes(array))
}

fn read_f32_box(bytes: &[u8], cursor: &mut usize, count: usize) -> Result<Box<[f32]>> {
    let byte_len = count
        .checked_mul(size_of::<f32>())
        .ok_or_else(|| invalid("SB2STR02 vector byte count overflow"))?;
    let slice = take_slice(bytes, cursor, byte_len)?;
    let mut values = Vec::new();
    values.try_reserve_exact(count)?;
    let (chunks, rem) = slice.as_chunks::<4>();
    if !rem.is_empty() {
        return Err(invalid("SB2STR02 unaligned f32 chunk"));
    }
    for &chunk in chunks {
        values.push(f32::from_le_bytes(chunk));
    }
    Ok(values.into_boxed_slice())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn basis_vector(dim: usize, axis: usize) -> Vec<f32> {
        let mut v = vec![0.0_f32; dim];
        v[axis] = 1.0;
        v
    }

    #[test]
    fn roundtrip_and_validation_rejects_malformed_bundles() -> Result<()> {
        let e0 = ResidualSteeringEntry::new(
            1,
            ResidualProjectionSites {
                token_embd: false,
                attn_output: true,
                ssm_out: false,
                ffn_down: true,
            },
            true,
            vec![1.0, 0.5],
            vec![0.25, 0.0],
            vec![basis_vector(8, 0), basis_vector(8, 1)],
            Some((0.5, basis_vector(8, 2))),
        )?;
        let e1 = ResidualSteeringEntry::new(
            3,
            ResidualProjectionSites {
                token_embd: false,
                attn_output: false,
                ssm_out: true,
                ffn_down: true,
            },
            false,
            vec![1.25],
            vec![0.0],
            vec![basis_vector(8, 3)],
            None,
        )?;
        let bundle = ResidualSteeringBundle::from_entries(8, 4, true, 12, vec![e0, e1])?;
        assert_eq!(bundle.dim(), 8);
        assert_eq!(bundle.num_layers(), 4);
        assert_eq!(bundle.entries().len(), 2);
        assert_eq!(bundle.withdrawal_tokens(), 12);
        assert!(bundle.default_norm_preserving());
        assert_eq!(bundle.raw_sha256().len(), 64);
        assert_eq!(bundle.execution_identity().len(), 64);
        assert_ne!(bundle.raw_sha256(), bundle.execution_identity());
        assert!(bundle.applies_to_layer(1, ResidualProjectionSite::FfnDown));
        assert!(!bundle.applies_to_layer(1, ResidualProjectionSite::SsmOut));
        assert!(!bundle.applies_to_layer(2, ResidualProjectionSite::FfnDown));

        let encoded = bundle.to_bytes()?;
        let decoded = ResidualSteeringBundle::from_bytes(&encoded)?;
        assert_eq!(decoded, bundle);
        assert_eq!(decoded.to_bytes()?, encoded);

        // Trailing byte rejection
        let mut with_tail = encoded.clone();
        with_tail.push(0);
        assert!(ResidualSteeringBundle::from_bytes(&with_tail).is_err());

        // Truncated rejection
        assert!(ResidualSteeringBundle::from_bytes(&encoded[..encoded.len() - 1]).is_err());

        // Bad magic
        let mut bad_magic = encoded.clone();
        bad_magic[7] = b'1';
        assert!(ResidualSteeringBundle::from_bytes(&bad_magic).is_err());

        // Reserved header flag bit
        let mut bad_flags = encoded.clone();
        bad_flags[24] |= 0x04;
        assert!(ResidualSteeringBundle::from_bytes(&bad_flags).is_err());

        // Withdrawal mismatch (bit 1 = 1, withdrawal_tokens = 0)
        let mut bad_withdrawal = encoded.clone();
        bad_withdrawal[28..32].copy_from_slice(&0_u32.to_le_bytes());
        assert!(ResidualSteeringBundle::from_bytes(&bad_withdrawal).is_err());

        // -0.0 cast_threshold when has_cast_gate == 0 (entry 1)
        let e1_offset = 32 + (4 + 4 + 4 + 2 * 4 * 2 + 3 * 8 * 4);
        let mut neg_zero_cast = encoded;
        neg_zero_cast[e1_offset + 8..e1_offset + 12].copy_from_slice(&(-0.0_f32).to_le_bytes());
        assert!(ResidualSteeringBundle::from_bytes(&neg_zero_cast).is_err());

        // Non-orthogonal basis rejection
        let mut bad_ortho = basis_vector(8, 0);
        bad_ortho[1] = 1e-2;
        let norm = bad_ortho.iter().map(|v| v * v).sum::<f32>().sqrt();
        for v in &mut bad_ortho {
            *v /= norm;
        }
        assert!(
            ResidualSteeringEntry::new(
                0,
                ResidualProjectionSites::ALL,
                false,
                vec![1.0, 1.0],
                vec![0.0, 0.0],
                vec![basis_vector(8, 0), bad_ortho],
                None,
            )
            .is_err()
        );

        // Negative threshold in rectified half-space rejection
        assert!(
            ResidualSteeringEntry::new(
                0,
                ResidualProjectionSites::ALL,
                true,
                vec![1.0],
                vec![-0.1],
                vec![basis_vector(8, 0)],
                None,
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn cast_gate_half_space_withdrawal_and_norm_preservation() -> Result<()> {
        let entry = ResidualSteeringEntry::new(
            2,
            ResidualProjectionSites {
                token_embd: false,
                attn_output: false,
                ssm_out: false,
                ffn_down: true,
            },
            true,
            vec![1.0, 0.5],
            vec![0.5, 0.25],
            vec![basis_vector(6, 0), basis_vector(6, 1)],
            Some((0.4, basis_vector(6, 2))),
        )?;
        let bundle = ResidualSteeringBundle::from_entries(6, 4, true, 3, vec![entry])?;

        // 1. CAST gate below/equal threshold -> bit-exact bypass
        let base_below_cast = vec![2.0_f32, 1.0, 0.4, -0.0, 3.0, -1.0];
        let mut y = base_below_cast.clone();
        bundle.apply_layer_in_place(
            2,
            ResidualProjectionSite::FfnDown,
            &mut y,
            1.0,
            false,
            None,
        )?;
        assert_eq!(
            y.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            base_below_cast
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );

        // 2. CAST gate passed, but all half-space projections <= thresholds -> bit-exact bypass
        let base_below_tau = vec![0.5_f32, 0.1, 0.8, -0.0, 2.0, 1.0];
        let mut y_tau = base_below_tau.clone();
        bundle.apply_layer_in_place(
            2,
            ResidualProjectionSite::FfnDown,
            &mut y_tau,
            1.0,
            false,
            Some(0),
        )?;
        assert_eq!(
            y_tau.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            base_below_tau
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );

        // 3. Adaptive withdrawal at decode_step >= withdrawal_tokens -> bit-exact bypass
        let active_orig = vec![2.5_f32, 1.25, 0.9, 1.0, -2.0, 0.5];
        let mut y_withdrawn = active_orig.clone();
        bundle.apply_layer_in_place(
            2,
            ResidualProjectionSite::FfnDown,
            &mut y_withdrawn,
            1.0,
            true,
            Some(3),
        )?;
        assert_eq!(
            y_withdrawn.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            active_orig.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );

        // 4. Active multi-direction half-space steering + norm preservation
        let mut y_steered = active_orig.clone();
        bundle.apply_layer_in_place(
            2,
            ResidualProjectionSite::FfnDown,
            &mut y_steered,
            1.0,
            false,
            Some(2),
        )?;
        // y[0] = 2.5 - 1.0*(2.5 - 0.5) = 0.5
        // y[1] = 1.25 - 0.5*(1.25 - 0.25) = 0.75
        assert!((y_steered[0] - 0.5).abs() < 1e-6);
        assert!((y_steered[1] - 0.75).abs() < 1e-6);
        assert_eq!(y_steered[2].to_bits(), active_orig[2].to_bits());

        let orig_norm = active_orig.iter().map(|v| v * v).sum::<f32>().sqrt();
        let mut y_np = active_orig;
        bundle.apply_layer_in_place(
            2,
            ResidualProjectionSite::FfnDown,
            &mut y_np,
            1.0,
            true,
            Some(2),
        )?;
        let np_norm = y_np.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((np_norm - orig_norm).abs() < 1e-5);
        Ok(())
    }

    #[test]
    fn from_file_verified_checks_digest_and_bytes() -> Result<()> {
        let entry = ResidualSteeringEntry::new(
            0,
            ResidualProjectionSites::ALL,
            false,
            vec![1.0],
            vec![0.0],
            vec![basis_vector(4, 0)],
            None,
        )?;
        let bundle = ResidualSteeringBundle::from_entries(4, 2, false, 0, vec![entry])?;
        let bytes = bundle.to_bytes()?;
        let path = std::env::temp_dir().join(format!(
            "sb2str02_test_{}_{}.bin",
            std::process::id(),
            bundle.raw_sha256()
        ));
        std::fs::write(&path, &bytes)?;
        let loaded = ResidualSteeringBundle::from_file_verified(
            &path,
            u64::try_from(bytes.len())?,
            bundle.raw_sha256(),
        )?;
        assert_eq!(loaded, bundle);
        assert!(
            ResidualSteeringBundle::from_file_verified(
                &path,
                u64::try_from(bytes.len())?,
                &"0".repeat(64)
            )
            .is_err()
        );
        let _ = std::fs::remove_file(&path);
        Ok(())
    }
}
