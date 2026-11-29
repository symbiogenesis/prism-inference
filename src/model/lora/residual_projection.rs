//! Runtime unit-direction residual output projection (`y' = y - alpha * (y . d) * d`).
//!
//! Operates in the plain unrotated hidden basis at residual-writer outputs
//! (`token_embd`, `attn_output`, `ssm_out`, `ffn_down`) with zero coupling to
//! packed base weights and optional exact residual norm preservation.

use std::{fs::File, io::Read as _, path::Path};

use super::hash_len_bytes;
use crate::{Result, invalid};

const IDENTITY_DOMAIN: &[u8] = b"prism.residual_projection.v1";
const UNIT_NORM_TOLERANCE: f64 = 1e-5;
const NORM_PRESERVE_FLOOR: f64 = 1e-24;

/// Residual writer family where a runtime direction projection can be applied.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResidualProjectionSite {
    /// Post-embedding hidden state after any `inverse_embedding` basis restore.
    TokenEmbd,
    /// Full-attention output projection (`attn_output.weight`) before residual add.
    AttnOutput,
    /// Recurrent GDN output projection (`ssm_out.weight`) before residual add.
    SsmOut,
    /// FFN down projection (`ffn_down.weight`) before residual add.
    FfnDown,
}

/// Bitmask selection of residual writer families eligible for runtime projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "Four independent boolean flags represent the four transformer residual writer sites."
)]
pub struct ResidualProjectionSites {
    /// Apply after `token_embd` lookup / inverse basis restore.
    pub token_embd: bool,
    /// Apply after `attn_output` linear writer.
    pub attn_output: bool,
    /// Apply after `ssm_out` linear writer.
    pub ssm_out: bool,
    /// Apply after `ffn_down` linear writer.
    pub ffn_down: bool,
}

impl ResidualProjectionSites {
    /// Enable all four plain-basis residual writer sites.
    pub const ALL: Self = Self {
        token_embd: true,
        attn_output: true,
        ssm_out: true,
        ffn_down: true,
    };

    /// Packs the four site flags into a canonical 4-bit mask (`0..=15`).
    #[must_use]
    pub const fn to_mask(self) -> u8 {
        (if self.token_embd { 1_u8 } else { 0_u8 })
            | (if self.attn_output { 2_u8 } else { 0_u8 })
            | (if self.ssm_out { 4_u8 } else { 0_u8 })
            | (if self.ffn_down { 8_u8 } else { 0_u8 })
    }

    /// Unpacks a canonical 4-bit site mask (`0..=15`).
    ///
    /// # Errors
    /// Rejects bits outside `0..=15`.
    pub fn from_mask(mask: u8) -> Result<Self> {
        if mask > 0b1111 {
            return Err(invalid("residual projection site mask out of range"));
        }
        Ok(Self {
            token_embd: (mask & 1) != 0,
            attn_output: (mask & 2) != 0,
            ssm_out: (mask & 4) != 0,
            ffn_down: (mask & 8) != 0,
        })
    }

    /// Returns `true` if `site` is enabled in this mask.
    #[must_use]
    pub const fn includes(self, site: ResidualProjectionSite) -> bool {
        match site {
            ResidualProjectionSite::TokenEmbd => self.token_embd,
            ResidualProjectionSite::AttnOutput => self.attn_output,
            ResidualProjectionSite::SsmOut => self.ssm_out,
            ResidualProjectionSite::FfnDown => self.ffn_down,
        }
    }
}

impl Default for ResidualProjectionSites {
    fn default() -> Self {
        Self::ALL
    }
}

/// Validated runtime configuration for applying a loaded [`ResidualProjection`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResidualProjectionConfig {
    /// Multiplicative projection scale in finite `0.0..=2.0` (`0.0` is bit-exact bypass).
    pub alpha: f32,
    /// Preserve vector L2 norm after subtracting the directional component.
    pub norm_preserving: bool,
    /// Optional inclusive starting transformer block index.
    pub layer_min: Option<usize>,
    /// Optional inclusive ending transformer block index.
    pub layer_max: Option<usize>,
    /// Residual writer families selected for projection.
    pub sites: ResidualProjectionSites,
}

impl Default for ResidualProjectionConfig {
    fn default() -> Self {
        Self::disabled()
    }
}

impl ResidualProjectionConfig {
    /// Returns a bit-exact bypassed configuration (`alpha = 0.0`).
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            alpha: 0.0,
            norm_preserving: false,
            layer_min: None,
            layer_max: None,
            sites: ResidualProjectionSites::ALL,
        }
    }

    /// Validates finite scale bounds (`0.0..=2.0`) and layer bounds against `num_layers`.
    ///
    /// Normalizes `-0.0` to `+0.0`.
    ///
    /// # Errors
    /// Rejects nonfinite/out-of-range scales, out-of-range layer indices, or inverted bounds.
    pub fn validate(mut self, num_layers: usize) -> Result<Self> {
        if !self.alpha.is_finite() || !(0.0..=2.0).contains(&self.alpha) {
            return Err(invalid(
                "residual projection scale must be finite and within 0..=2",
            ));
        }
        if self.alpha == 0.0 {
            self.alpha = 0.0;
        }
        if let Some(lo) = self.layer_min
            && lo >= num_layers
        {
            return Err(invalid(
                "residual projection layer_min exceeds decoder layer count",
            ));
        }
        if let Some(hi) = self.layer_max
            && hi >= num_layers
        {
            return Err(invalid(
                "residual projection layer_max exceeds decoder layer count",
            ));
        }
        if let (Some(lo), Some(hi)) = (self.layer_min, self.layer_max)
            && lo > hi
        {
            return Err(invalid(
                "residual projection requires layer_min <= layer_max",
            ));
        }
        Ok(self)
    }

    /// Returns whether `alpha > 0.0`.
    #[must_use]
    pub const fn is_active(self) -> bool {
        self.alpha > 0.0
    }

    /// Returns `true` when projection applies after token embedding lookup.
    #[must_use]
    pub const fn applies_to_embedding(self) -> bool {
        self.is_active() && self.sites.token_embd
    }

    /// Returns `true` when projection applies to `(layer_idx, site)`.
    #[must_use]
    pub const fn applies_to_layer(self, layer_idx: usize, site: ResidualProjectionSite) -> bool {
        if !self.is_active() || !self.sites.includes(site) {
            return false;
        }
        if let Some(lo) = self.layer_min
            && layer_idx < lo
        {
            return false;
        }
        if let Some(hi) = self.layer_max
            && layer_idx > hi
        {
            return false;
        }
        true
    }

    /// Returns the packed flag byte encoding `norm_preserving` (bit 7) and 4 site bits (`0..=15`).
    #[must_use]
    pub const fn identity_flags(self) -> u8 {
        self.sites.to_mask() | (if self.norm_preserving { 0x80 } else { 0 })
    }
}

/// Verified immutable unit direction vector for runtime residual projection.
#[derive(Clone)]
pub struct ResidualProjection {
    direction: Box<[f32]>,
    d_norm_sq: f64,
    raw_sha256: String,
    execution_identity: String,
}

impl ResidualProjection {
    /// Reads, verifies SHA-256 and exact byte length, and validates an external raw F32 direction file.
    ///
    /// # Errors
    /// Rejects non-absolute paths, invalid byte length (`!= expected_dim * 4`),
    /// invalid SHA-256 hex digest, digest mismatch, nonfinite elements, or non-unit norm.
    pub fn from_file_verified(
        path: &Path,
        expected_bytes: u64,
        expected_sha256: &str,
        expected_dim: usize,
    ) -> Result<Self> {
        if !path.is_absolute() || expected_dim == 0 {
            return Err(invalid(
                "residual projection requires an absolute direction path and nonzero width",
            ));
        }
        let expected_len = expected_dim
            .checked_mul(size_of::<f32>())
            .ok_or_else(|| invalid("residual projection byte count overflow"))?;
        if u64::try_from(expected_len)? != expected_bytes {
            return Err(invalid(
                "residual projection expected_bytes does not match embedding width",
            ));
        }
        if expected_sha256.len() != 64
            || !expected_sha256
                .bytes()
                .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        {
            return Err(invalid(
                "residual projection expected_sha256 must be lowercase 64-hex",
            ));
        }
        let file = File::open(path)?;
        let metadata = file.metadata()?;
        if metadata.len() != expected_bytes {
            return Err(invalid(
                "residual projection file length does not match expected_bytes",
            ));
        }
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(expected_len + 1)?;
        let mut limited = file.take(expected_bytes + 1);
        limited.read_to_end(&mut bytes)?;
        if bytes.len() != expected_len {
            return Err(invalid(
                "residual projection read length does not match expected_bytes",
            ));
        }
        let projection = Self::from_bytes(&bytes, expected_dim)?;
        if projection.raw_sha256 != expected_sha256 {
            return Err(invalid(
                "residual projection SHA-256 digest mismatch against pinned lock",
            ));
        }
        Ok(projection)
    }

    /// Parses and validates little-endian F32 unit direction bytes of length `expected_dim * 4`.
    ///
    /// Never renormalizes; rejects nonfinite entries or L2 norm drifting more than `1e-5` from `1.0`.
    ///
    /// # Errors
    /// Rejects zero width, mismatched byte count, nonfinite elements, non-unit L2 norm, or hash failure.
    pub fn from_bytes(bytes: &[u8], expected_dim: usize) -> Result<Self> {
        if expected_dim == 0 {
            return Err(invalid("residual projection requires nonzero dimension"));
        }
        let expected_len = expected_dim
            .checked_mul(size_of::<f32>())
            .ok_or_else(|| invalid("residual projection byte count overflow"))?;
        if bytes.len() != expected_len {
            return Err(invalid(
                "residual projection byte length does not match expected_dim * 4",
            ));
        }

        let mut direction = Vec::new();
        direction.try_reserve_exact(expected_dim)?;
        let mut d_norm_sq = 0.0_f64;
        let (chunks, remainder) = bytes.as_chunks::<4>();
        if !remainder.is_empty() {
            return Err(invalid("residual projection unaligned byte tail"));
        }
        for &chunk in chunks {
            let val = f32::from_le_bytes(chunk);
            if !val.is_finite() {
                return Err(invalid(
                    "residual projection direction contains nonfinite float",
                ));
            }
            let v64 = f64::from(val);
            d_norm_sq = f64::mul_add(v64, v64, d_norm_sq);
            direction.push(val);
        }
        let norm = d_norm_sq.sqrt();
        if !norm.is_finite() || (norm - 1.0).abs() > UNIT_NORM_TOLERANCE {
            return Err(invalid(
                "residual projection direction L2 norm deviates more than 1e-5 from 1.0",
            ));
        }

        let mut raw_hasher = bonsai_native_hash::Hasher::new()?;
        raw_hasher.update(bytes)?;
        let raw_sha256 = hex::encode(raw_hasher.finish()?);

        let mut id_hasher = bonsai_native_hash::Hasher::new()?;
        hash_len_bytes(&mut id_hasher, IDENTITY_DOMAIN)?;
        id_hasher.update(&u64::try_from(expected_dim)?.to_le_bytes())?;
        hash_len_bytes(&mut id_hasher, bytes)?;
        let execution_identity = hex::encode(id_hasher.finish()?);

        Ok(Self {
            direction: direction.into_boxed_slice(),
            d_norm_sq,
            raw_sha256,
            execution_identity,
        })
    }

    /// Vector width matching model embedding dimension.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.direction.len()
    }

    /// Validated F32 unit direction slice.
    #[must_use]
    pub const fn direction(&self) -> &[f32] {
        &self.direction
    }

    /// Precomputed `||d||_2^2` in `f64` for norm-preserving rescaling.
    #[must_use]
    pub const fn d_norm_sq(&self) -> f64 {
        self.d_norm_sq
    }

    /// Lowercase 64-hex SHA-256 digest of the raw direction bytes.
    #[must_use]
    pub fn raw_sha256(&self) -> &str {
        &self.raw_sha256
    }

    /// Domain-separated SHA-256 identity bound into decoder checkpoints.
    #[must_use]
    pub fn execution_identity(&self) -> &str {
        &self.execution_identity
    }

    /// Applies `y' = y - alpha * (y . d) * d` in-place (and exact norm rescaling if requested).
    ///
    /// Returns immediately without touching `y` when `alpha == 0.0` (bit-exact identity).
    ///
    /// # Errors
    /// Rejects nonfinite/out-of-range `alpha`, slice length mismatches, or nonfinite outputs.
    pub fn apply_in_place(&self, y: &mut [f32], alpha: f32, norm_preserving: bool) -> Result<()> {
        if !alpha.is_finite() || !(0.0..=2.0).contains(&alpha) {
            return Err(invalid(
                "residual projection scale must be finite and within 0..=2",
            ));
        }
        if alpha == 0.0 {
            return Ok(());
        }
        if y.len() != self.direction.len() {
            return Err(invalid("residual projection target width mismatch"));
        }

        let (dot_yd, norm_sq_before) = dot_and_optional_norm_sq(y, &self.direction, norm_preserving);
        let alpha_f64 = f64::from(alpha);
        let coeff_f64 = alpha_f64 * dot_yd;
        if !coeff_f64.is_finite() {
            return Err(invalid("residual projection coefficient overflow"));
        }
        #[expect(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            reason = "Final projection coefficient narrowed once from finite f64 accumulator."
        )]
        let coeff = coeff_f64 as f32;

        if norm_preserving {
            let dot_sq = dot_yd * dot_yd;
            let linear_term = f64::mul_add(-2.0 * alpha_f64, dot_sq, norm_sq_before);
            let norm_sq_after =
                f64::mul_add(alpha_f64 * alpha_f64 * dot_sq, self.d_norm_sq, linear_term).max(0.0);
            let rescale_f64 = if norm_sq_after > NORM_PRESERVE_FLOOR && norm_sq_before > 0.0 {
                (norm_sq_before / norm_sq_after).sqrt()
            } else {
                1.0
            };
            if !rescale_f64.is_finite() {
                return Err(invalid("residual projection norm rescale overflow"));
            }
            #[expect(
                clippy::as_conversions,
                clippy::cast_possible_truncation,
                reason = "Norm-preservation multiplier narrowed once from finite f64 computation."
            )]
            let rescale = rescale_f64 as f32;
            for (yi, &di) in y.iter_mut().zip(self.direction.iter()) {
                let updated = coeff.mul_add(-di, *yi) * rescale;
                if !updated.is_finite() {
                    return Err(invalid(
                        "residual projection produced nonfinite activation value",
                    ));
                }
                *yi = updated;
            }
        } else {
            for (yi, &di) in y.iter_mut().zip(self.direction.iter()) {
                let updated = coeff.mul_add(-di, *yi);
                if !updated.is_finite() {
                    return Err(invalid(
                        "residual projection produced nonfinite activation value",
                    ));
                }
                *yi = updated;
            }
        }
        Ok(())
    }

    /// Computes `|y . d| / (||y||_2 * ||d||_2)` in `f64`, returning `0.0` for zero vectors.
    ///
    /// # Errors
    /// Rejects slice length mismatches or nonfinite elements in `y`.
    pub fn cosine_alignment(&self, y: &[f32]) -> Result<f32> {
        if y.len() != self.direction.len() {
            return Err(invalid("residual alignment target width mismatch"));
        }
        let (dot_yd, norm_sq_y) = dot_and_optional_norm_sq(y, &self.direction, true);
        if !dot_yd.is_finite() || !norm_sq_y.is_finite() {
            return Err(invalid(
                "residual alignment input contains nonfinite value",
            ));
        }
        let denom = (norm_sq_y * self.d_norm_sq).sqrt();
        if denom == 0.0 || !denom.is_finite() {
            return Ok(0.0);
        }
        let ratio = (dot_yd.abs() / denom).clamp(0.0, 1.0);
        #[expect(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            reason = "Normalized cosine alignment in [0.0, 1.0] fits cleanly in f32."
        )]
        Ok(ratio as f32)
    }
}

fn dot_and_optional_norm_sq(y: &[f32], d: &[f32], compute_norm_sq: bool) -> (f64, f64) {
    let mut dot0 = 0.0_f64;
    let mut dot1 = 0.0_f64;
    let mut dot2 = 0.0_f64;
    let mut dot3 = 0.0_f64;
    let mut nsq0 = 0.0_f64;
    let mut nsq1 = 0.0_f64;
    let mut nsq2 = 0.0_f64;
    let mut nsq3 = 0.0_f64;

    let (y_chunks, y_rem) = y.as_chunks::<4>();
    let (d_chunks, d_rem) = d.as_chunks::<4>();
    for (&yc, &dc) in y_chunks.iter().zip(d_chunks.iter()) {
        let (y0, y1, y2, y3) = (
            f64::from(yc[0]),
            f64::from(yc[1]),
            f64::from(yc[2]),
            f64::from(yc[3]),
        );
        let (d0, d1, d2, d3) = (
            f64::from(dc[0]),
            f64::from(dc[1]),
            f64::from(dc[2]),
            f64::from(dc[3]),
        );
        dot0 = f64::mul_add(y0, d0, dot0);
        dot1 = f64::mul_add(y1, d1, dot1);
        dot2 = f64::mul_add(y2, d2, dot2);
        dot3 = f64::mul_add(y3, d3, dot3);
        if compute_norm_sq {
            nsq0 = f64::mul_add(y0, y0, nsq0);
            nsq1 = f64::mul_add(y1, y1, nsq1);
            nsq2 = f64::mul_add(y2, y2, nsq2);
            nsq3 = f64::mul_add(y3, y3, nsq3);
        }
    }
    let mut dot_tail = 0.0_f64;
    let mut nsq_tail = 0.0_f64;
    for (&yi, &di) in y_rem.iter().zip(d_rem.iter()) {
        let yv = f64::from(yi);
        let dv = f64::from(di);
        dot_tail = f64::mul_add(yv, dv, dot_tail);
        if compute_norm_sq {
            nsq_tail = f64::mul_add(yv, yv, nsq_tail);
        }
    }
    (
        (dot0 + dot1) + (dot2 + dot3) + dot_tail,
        (nsq0 + nsq1) + (nsq2 + nsq3) + nsq_tail,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_direction_bytes(values: &[f32]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for &v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn from_bytes_validates_width_finiteness_and_unit_norm() -> Result<()> {
        let dir = vec![0.6_f32, 0.8, 0.0, 0.0, 0.0];
        let bytes = unit_direction_bytes(&dir);
        let loaded = ResidualProjection::from_bytes(&bytes, 5)?;
        assert_eq!(loaded.dim(), 5);
        assert!((loaded.d_norm_sq() - 1.0).abs() < 1e-6);
        assert_eq!(loaded.raw_sha256().len(), 64);
        assert_eq!(loaded.execution_identity().len(), 64);
        assert_ne!(loaded.raw_sha256(), loaded.execution_identity());

        assert!(ResidualProjection::from_bytes(&bytes, 0).is_err());
        assert!(ResidualProjection::from_bytes(&bytes, 4).is_err());

        let non_unit = unit_direction_bytes(&[0.5, 0.5, 0.0, 0.0]);
        assert!(ResidualProjection::from_bytes(&non_unit, 4).is_err());

        let non_finite = unit_direction_bytes(&[f32::NAN, 1.0, 0.0, 0.0]);
        assert!(ResidualProjection::from_bytes(&non_finite, 4).is_err());
        Ok(())
    }

    #[test]
    fn apply_zero_scale_is_bit_exact_and_one_removes_component() -> Result<()> {
        let bytes = unit_direction_bytes(&[0.6_f32, 0.8, 0.0, 0.0, 0.0]);
        let proj = ResidualProjection::from_bytes(&bytes, 5)?;

        let original = vec![3.0_f32, -4.0, 1.5, -0.0, 2.25];
        let mut zero_out = original.clone();
        proj.apply_in_place(&mut zero_out, 0.0, false)?;
        for (a, b) in zero_out.iter().zip(original.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        let mut ablated = original.clone();
        proj.apply_in_place(&mut ablated, 1.0, false)?;
        let cos = proj.cosine_alignment(&ablated)?;
        assert!(cos < 1e-6, "expected residual component ~0, got {cos}");

        let norm_orig: f32 = original.iter().map(|v| v * v).sum::<f32>().sqrt();
        let mut preserved = original;
        proj.apply_in_place(&mut preserved, 1.0, true)?;
        let cos_np = proj.cosine_alignment(&preserved)?;
        let norm_np: f32 = preserved.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(cos_np < 1e-6, "expected orthogonal vector, got {cos_np}");
        assert!(
            (norm_np - norm_orig).abs() < 1e-5,
            "expected preserved norm {norm_orig}, got {norm_np}"
        );
        Ok(())
    }

    #[test]
    fn apply_norm_preserving_handles_collinear_zero_guard() -> Result<()> {
        let dir = vec![0.0_f32, 0.0, 1.0, 0.0];
        let proj = ResidualProjection::from_bytes(&unit_direction_bytes(&dir), 4)?;
        let mut parallel = dir;
        proj.apply_in_place(&mut parallel, 1.0, true)?;
        for value in parallel {
            assert!(value.abs() < 1e-6);
        }
        Ok(())
    }

    #[test]
    fn config_validates_bounds_and_layer_site_gating() -> Result<()> {
        let cfg = ResidualProjectionConfig {
            alpha: 1.0,
            norm_preserving: true,
            layer_min: Some(10),
            layer_max: Some(20),
            sites: ResidualProjectionSites {
                token_embd: false,
                attn_output: true,
                ssm_out: false,
                ffn_down: true,
            },
        }
        .validate(64)?;
        assert_eq!(cfg.identity_flags(), 0x80 | 2 | 8);
        assert_eq!(
            ResidualProjectionSites::from_mask(cfg.sites.to_mask())?,
            cfg.sites
        );
        assert!(ResidualProjectionSites::from_mask(16).is_err());
        assert!(!cfg.applies_to_embedding());
        assert!(!cfg.applies_to_layer(9, ResidualProjectionSite::FfnDown));
        assert!(cfg.applies_to_layer(10, ResidualProjectionSite::FfnDown));
        assert!(cfg.applies_to_layer(20, ResidualProjectionSite::AttnOutput));
        assert!(!cfg.applies_to_layer(15, ResidualProjectionSite::SsmOut));
        assert!(!cfg.applies_to_layer(21, ResidualProjectionSite::FfnDown));

        let neg_zero = ResidualProjectionConfig {
            alpha: -0.0,
            ..ResidualProjectionConfig::disabled()
        }
        .validate(64)?;
        assert!(!neg_zero.alpha.is_sign_negative());
        assert!(!neg_zero.is_active());

        assert!(
            ResidualProjectionConfig {
                alpha: 2.1,
                ..ResidualProjectionConfig::disabled()
            }
            .validate(64)
            .is_err()
        );
        assert!(
            ResidualProjectionConfig {
                alpha: 1.0,
                norm_preserving: false,
                layer_min: Some(30),
                layer_max: Some(20),
                sites: ResidualProjectionSites::ALL,
            }
            .validate(64)
            .is_err()
        );
        assert!(
            ResidualProjectionConfig {
                alpha: 1.0,
                norm_preserving: false,
                layer_min: None,
                layer_max: Some(64),
                sites: ResidualProjectionSites::ALL,
            }
            .validate(64)
            .is_err()
        );
        Ok(())
    }
}
