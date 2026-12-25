//! Bounded 256-channel rotated scalar KV consumption.
//!
//! Three-bit codes occupy 96 bytes and four-bit codes occupy 128 bytes. Codes
//! are contiguous, least-significant-bit first; record scales are supplied by
//! callers separately. Consumers decode only four coordinates at a time and
//! never construct an expanded cache. Both Snapdragon X1 and X2 use this same
//! runtime-detected 128-bit NEON path; no optional ISA or speed claim is assumed.
//! Native key dots use binary64 fused multiply-add. The product of two finite
//! binary32 operands is exact in binary64, including products of subnormals,
//! so fusion preserves each lane's ordered sum and the final reduction.

const DIMENSION: usize = 256;

/// An immutable finite query and codebook checked once for a packed-key scan.
///
/// The borrows prevent mutation of either input while the proof is in use.
/// Packed-row extents and finite dot results remain checked on every call.
pub struct PreparedQuery<'a> {
    bits: u8,
    centroids: &'a [f32; 16],
    query: &'a [f32; DIMENSION],
    #[cfg(target_arch = "aarch64")]
    neon: bool,
}

impl<'a> PreparedQuery<'a> {
    /// Checks a query and codebook without allocating or copying either row.
    ///
    /// Returns `None` for unsupported precision or nonfinite input. Optional
    /// native dispatch is selected once and retained only for this borrow.
    #[must_use]
    pub fn new(bits: u8, centroids: &'a [f32; 16], query: &'a [f32; DIMENSION]) -> Option<Self> {
        if !matches!(bits, 3 | 4)
            || !centroids.iter().all(|value| value.is_finite())
            || !query.iter().all(|value| value.is_finite())
        {
            return None;
        }
        Some(Self {
            bits,
            centroids,
            query,
            #[cfg(target_arch = "aarch64")]
            neon: std::arch::is_aarch64_feature_detected!("neon"),
        })
    }

    /// Computes one code-only dot with the ordinary four-lane arithmetic.
    ///
    /// Returns `None` for an incorrect code extent or nonfinite binary32 result.
    /// The current packed bytes are consumed on every call; pointer identity
    /// never permits stale row reuse.
    #[must_use]
    pub fn dot(&self, packed: &[u8]) -> Option<f32> {
        if packed.len() != DIMENSION * usize::from(self.bits) / 8 {
            return None;
        }
        #[cfg(target_arch = "aarch64")]
        if self.neon {
            return finite_binary32(native::dot(packed, self.bits, self.centroids, self.query));
        }
        finite_binary32(portable_dot(packed, self.bits, self.centroids, self.query))
    }
}

/// Borrowed strided packed KV span containing inline binary32 scales and packed codes.
#[derive(Clone, Copy)]
pub struct StridedRecordSpan<'a> {
    /// Packed byte buffer covering `rows * row_stride` bytes.
    pub packed_rows: &'a [u8],
    /// Byte stride between consecutive token rows.
    pub row_stride: usize,
    /// Byte offset within each row to the 4-byte little-endian binary32 scale.
    pub scale_offset: usize,
    /// Byte offset within each row to the packed code payload (`96` or `128` bytes).
    pub code_offset: usize,
    /// Number of token rows contained in `packed_rows`.
    pub rows: usize,
}

/// An immutable group of `G` finite queries and shared codebook checked once for
/// a grouped-query packed-key scan.
///
/// Unpacks each 4-bit or 3-bit packed KV code block once per group of `G` heads
/// while preserving identical per-lane binary64 multiply/add rounding order.
pub struct PreparedQueryGroup<'a, const G: usize> {
    bits: u8,
    centroids: &'a [f32; 16],
    queries: [&'a [f32; DIMENSION]; G],
    #[cfg(target_arch = "aarch64")]
    neon: bool,
}

/// Stack-held scan state caching widened binary64 queries and NEON codebook tables
/// across multi-page grouped-query scans.
pub struct PreparedQueryGroupScanner<'a, const G: usize> {
    bits: u8,
    centroids: &'a [f32; 16],
    queries: [&'a [f32; DIMENSION]; G],
    #[cfg(target_arch = "aarch64")]
    native: Option<native::GroupScanCache<G>>,
}

impl<'a, const G: usize> PreparedQueryGroup<'a, G> {
    /// Checks `G` query rows and shared centroids without allocating or copying.
    #[must_use]
    pub fn new(
        bits: u8,
        centroids: &'a [f32; 16],
        queries: [&'a [f32; DIMENSION]; G],
    ) -> Option<Self> {
        if G == 0
            || !matches!(bits, 3 | 4)
            || !centroids.iter().all(|value| value.is_finite())
            || queries
                .iter()
                .any(|query| !query.iter().all(|value| value.is_finite()))
        {
            return None;
        }
        Some(Self {
            bits,
            centroids,
            queries,
            #[cfg(target_arch = "aarch64")]
            neon: std::arch::is_aarch64_feature_detected!("neon"),
        })
    }

    /// Materializes widened binary64 query vectors and NEON codebook tables once
    /// on the caller's stack for repeated multi-page row scans.
    #[cfg_attr(
        not(target_arch = "aarch64"),
        expect(
            clippy::missing_const_for_fn,
            reason = "Native NEON scanner construction prepares tables at runtime."
        )
    )]
    #[must_use]
    pub fn scanner(&self) -> PreparedQueryGroupScanner<'a, G> {
        PreparedQueryGroupScanner {
            bits: self.bits,
            centroids: self.centroids,
            queries: self.queries,
            #[cfg(target_arch = "aarch64")]
            native: self.neon.then(|| {
                native::prepare_group_scan_cache(self.bits, self.centroids, &self.queries)
            }),
        }
    }

    /// Computes code-only dots for all `G` query heads from a single key row scan.
    #[must_use]
    pub fn dot(&self, packed: &[u8]) -> [Option<f32>; G] {
        if packed.len() != DIMENSION * usize::from(self.bits) / 8 {
            return [None; G];
        }
        #[cfg(target_arch = "aarch64")]
        if self.neon {
            return native::dot_group(packed, self.bits, self.centroids, &self.queries)
                .map(finite_binary32);
        }
        portable_dot_group(packed, self.bits, self.centroids, &self.queries).map(finite_binary32)
    }

    /// Computes code-only dots for `out.len()` contiguous key rows (`N * row_bytes`).
    ///
    /// Returns `false` if `packed_rows.len()` mismatches `out.len() * row_bytes` or
    /// any computed dot overflows finite binary32.
    #[must_use]
    pub fn score_rows(&self, packed_rows: &[u8], out: &mut [[f32; G]]) -> bool {
        self.scanner().score_rows(packed_rows, out)
    }
}

impl<const G: usize> PreparedQueryGroupScanner<'_, G> {
    /// Computes code-only dots for all `G` query heads from a single key row scan
    /// using the cached widened queries and codebook tables.
    #[must_use]
    pub fn dot(&self, packed: &[u8]) -> [Option<f32>; G] {
        if packed.len() != DIMENSION * usize::from(self.bits) / 8 {
            return [None; G];
        }
        #[cfg(target_arch = "aarch64")]
        if let Some(cache) = &self.native {
            return native::dot_group_cached(packed, self.bits, cache).map(finite_binary32);
        }
        portable_dot_group(packed, self.bits, self.centroids, &self.queries).map(finite_binary32)
    }

    /// Computes code-only dots for `out.len()` contiguous key rows (`N * row_bytes`).
    ///
    /// Returns `false` if `packed_rows.len()` mismatches `out.len() * row_bytes` or
    /// any computed dot overflows finite binary32.
    #[must_use]
    pub fn score_rows(&self, packed_rows: &[u8], out: &mut [[f32; G]]) -> bool {
        let Some(expected_bytes) = out
            .len()
            .checked_mul(DIMENSION * usize::from(self.bits) / 8)
        else {
            return false;
        };
        if packed_rows.len() != expected_bytes {
            return false;
        }
        if out.is_empty() {
            return true;
        }
        #[cfg(target_arch = "aarch64")]
        if let Some(cache) = &self.native {
            return native::score_rows_group_cached(packed_rows, self.bits, cache, out);
        }
        portable_score_rows_group(packed_rows, self.bits, self.centroids, &self.queries, out)
    }

    /// Scores strided packed code rows directly into head-major `out[head][token]` slices.
    ///
    /// Applies `(dot * row_scale) * attn_scale`, skipping `dot` when `row_scale == 0.0`
    /// (`0.0 * attn_scale`). Returns `false` if extents mismatch or any nonzero-scale
    /// dot or `dot * row_scale` overflows finite binary32.
    #[must_use]
    pub fn score_strided_rows(
        &self,
        packed_rows: &[u8],
        row_stride: usize,
        head_offset: usize,
        scales: &[f32],
        attn_scale: f32,
        out: &mut [&mut [f32]; G],
    ) -> bool {
        let code_bytes = DIMENSION * usize::from(self.bits) / 8;
        let rows = scales.len();
        if !valid_strided_code_span(packed_rows, row_stride, head_offset, code_bytes, rows)
            || out.iter().any(|row| row.len() != rows)
        {
            return false;
        }
        if rows == 0 {
            return true;
        }
        #[cfg(target_arch = "aarch64")]
        if let Some(cache) = &self.native {
            return native::score_strided_rows_group(
                packed_rows,
                row_stride,
                head_offset,
                scales,
                attn_scale,
                self.bits,
                cache,
                out,
            );
        }
        portable_score_strided_rows_group(
            packed_rows,
            row_stride,
            head_offset,
            scales,
            attn_scale,
            self.bits,
            self.centroids,
            &self.queries,
            out,
        )
    }

    /// Scores strided packed records containing inline 4-byte LE binary32 scales
    /// directly into head-major `out[head][token]` slices.
    #[must_use]
    pub fn score_strided_records(
        &self,
        span: StridedRecordSpan<'_>,
        attn_scale: f32,
        out: &mut [&mut [f32]; G],
    ) -> bool {
        let code_bytes = DIMENSION * usize::from(self.bits) / 8;
        if !valid_strided_record_span(span, code_bytes)
            || out.iter().any(|row| row.len() != span.rows)
        {
            return false;
        }
        if span.rows == 0 {
            return true;
        }
        #[cfg(target_arch = "aarch64")]
        if let Some(cache) = &self.native {
            return native::score_strided_records_group(span, attn_scale, self.bits, cache, out);
        }
        portable_score_strided_records_group(
            span,
            attn_scale,
            self.bits,
            self.centroids,
            &self.queries,
            out,
        )
    }
}

/// An immutable pair of `G`-head query groups sharing a codebook for 2-token
/// batched packed-key scans.
///
/// Unpacks each 4-bit or 3-bit packed KV code block once across both token groups
/// (`2 * G` heads) while preserving identical per-lane binary64 rounding order.
pub struct PreparedQueryPair<'a, const G: usize> {
    bits: u8,
    centroids: &'a [f32; 16],
    queries: [[&'a [f32; DIMENSION]; G]; 2],
    #[cfg(target_arch = "aarch64")]
    neon: bool,
}

/// Stack-held scan state caching widened binary64 query pairs and NEON codebook
/// tables across multi-page 2-token batched scans.
pub struct PreparedQueryPairScanner<'a, const G: usize> {
    bits: u8,
    centroids: &'a [f32; 16],
    queries: [[&'a [f32; DIMENSION]; G]; 2],
    #[cfg(target_arch = "aarch64")]
    native: Option<native::PairScanCache<G>>,
}

impl<'a, const G: usize> PreparedQueryPair<'a, G> {
    /// Checks two `G`-head query groups and shared centroids without copying.
    #[must_use]
    pub fn new(
        bits: u8,
        centroids: &'a [f32; 16],
        first: [&'a [f32; DIMENSION]; G],
        second: [&'a [f32; DIMENSION]; G],
    ) -> Option<Self> {
        if G == 0
            || !matches!(bits, 3 | 4)
            || !centroids.iter().all(|value| value.is_finite())
            || first
                .iter()
                .chain(second.iter())
                .any(|query| !query.iter().all(|value| value.is_finite()))
        {
            return None;
        }
        Some(Self {
            bits,
            centroids,
            queries: [first, second],
            #[cfg(target_arch = "aarch64")]
            neon: std::arch::is_aarch64_feature_detected!("neon"),
        })
    }

    /// Materializes widened binary64 query pairs and NEON codebook tables once
    /// on the caller's stack for repeated multi-page row scans.
    #[cfg_attr(
        not(target_arch = "aarch64"),
        expect(
            clippy::missing_const_for_fn,
            reason = "Native NEON scanner construction prepares tables at runtime."
        )
    )]
    #[must_use]
    pub fn scanner(&self) -> PreparedQueryPairScanner<'a, G> {
        PreparedQueryPairScanner {
            bits: self.bits,
            centroids: self.centroids,
            queries: self.queries,
            #[cfg(target_arch = "aarch64")]
            native: self.neon.then(|| {
                native::prepare_pair_scan_cache(
                    self.bits,
                    self.centroids,
                    &self.queries[0],
                    &self.queries[1],
                )
            }),
        }
    }

    /// Computes code-only dots for both token groups from a single key row scan.
    #[must_use]
    pub fn dot_both(&self, packed: &[u8]) -> ([Option<f32>; G], [Option<f32>; G]) {
        if packed.len() != DIMENSION * usize::from(self.bits) / 8 {
            return ([None; G], [None; G]);
        }
        #[cfg(target_arch = "aarch64")]
        if self.neon {
            let (first, second) = native::dot_group_pair(
                packed,
                self.bits,
                self.centroids,
                &self.queries[0],
                &self.queries[1],
            );
            return (first.map(finite_binary32), second.map(finite_binary32));
        }
        let (first, second) = portable_dot_group_pair(
            packed,
            self.bits,
            self.centroids,
            &self.queries[0],
            &self.queries[1],
        );
        (first.map(finite_binary32), second.map(finite_binary32))
    }

    /// Computes code-only dots for the second token group from one key row scan.
    #[must_use]
    pub fn dot_second(&self, packed: &[u8]) -> [Option<f32>; G] {
        if packed.len() != DIMENSION * usize::from(self.bits) / 8 {
            return [None; G];
        }
        #[cfg(target_arch = "aarch64")]
        if self.neon {
            return native::dot_group(packed, self.bits, self.centroids, &self.queries[1])
                .map(finite_binary32);
        }
        portable_dot_group(packed, self.bits, self.centroids, &self.queries[1]).map(finite_binary32)
    }

    /// Computes code-only dots for `out0.len()` contiguous key rows (`N * row_bytes`)
    /// across both `G`-head token groups.
    ///
    /// Returns `false` if slice lengths mismatch or any dot overflows finite binary32.
    #[must_use]
    pub fn score_rows(
        &self,
        packed_rows: &[u8],
        out0: &mut [[f32; G]],
        out1: &mut [[f32; G]],
    ) -> bool {
        self.scanner().score_rows(packed_rows, out0, out1)
    }
}

impl<const G: usize> PreparedQueryPairScanner<'_, G> {
    /// Computes code-only dots for both token groups from a single key row scan
    /// using cached widened queries and codebook tables.
    #[must_use]
    pub fn dot_both(&self, packed: &[u8]) -> ([Option<f32>; G], [Option<f32>; G]) {
        if packed.len() != DIMENSION * usize::from(self.bits) / 8 {
            return ([None; G], [None; G]);
        }
        #[cfg(target_arch = "aarch64")]
        if let Some(cache) = &self.native {
            let (first, second) = native::dot_group_pair_cached(packed, self.bits, cache);
            return (first.map(finite_binary32), second.map(finite_binary32));
        }
        let (first, second) = portable_dot_group_pair(
            packed,
            self.bits,
            self.centroids,
            &self.queries[0],
            &self.queries[1],
        );
        (first.map(finite_binary32), second.map(finite_binary32))
    }

    /// Computes code-only dots for the second token group from one key row scan
    /// using cached widened queries and codebook tables.
    #[must_use]
    pub fn dot_second(&self, packed: &[u8]) -> [Option<f32>; G] {
        if packed.len() != DIMENSION * usize::from(self.bits) / 8 {
            return [None; G];
        }
        #[cfg(target_arch = "aarch64")]
        if let Some(cache) = &self.native {
            return native::dot_group_pair_second_cached(packed, self.bits, cache)
                .map(finite_binary32);
        }
        portable_dot_group(packed, self.bits, self.centroids, &self.queries[1]).map(finite_binary32)
    }

    /// Computes code-only dots for `out0.len()` contiguous key rows (`N * row_bytes`)
    /// across both `G`-head token groups.
    #[must_use]
    pub fn score_rows(
        &self,
        packed_rows: &[u8],
        out0: &mut [[f32; G]],
        out1: &mut [[f32; G]],
    ) -> bool {
        let Some(expected_bytes) = out0
            .len()
            .checked_mul(DIMENSION * usize::from(self.bits) / 8)
        else {
            return false;
        };
        if out0.len() != out1.len() || packed_rows.len() != expected_bytes {
            return false;
        }
        if out0.is_empty() {
            return true;
        }
        #[cfg(target_arch = "aarch64")]
        if let Some(cache) = &self.native {
            return native::score_rows_pair_cached(packed_rows, self.bits, cache, out0, out1);
        }
        portable_score_rows_pair(
            packed_rows,
            self.bits,
            self.centroids,
            &self.queries[0],
            &self.queries[1],
            out0,
            out1,
        )
    }

    /// Scores strided packed code rows directly into head-major `out0` and `out1` slices.
    #[must_use]
    #[expect(
        clippy::too_many_arguments,
        reason = "Zero-copy strided pair scoring requires explicit stride, offset, scales, and both head-major output slices."
    )]
    pub fn score_strided_rows(
        &self,
        packed_rows: &[u8],
        row_stride: usize,
        head_offset: usize,
        scales: &[f32],
        attn_scales: [f32; 2],
        out0: &mut [&mut [f32]; G],
        out1: &mut [&mut [f32]; G],
    ) -> bool {
        let code_bytes = DIMENSION * usize::from(self.bits) / 8;
        let rows = scales.len();
        if !valid_strided_code_span(packed_rows, row_stride, head_offset, code_bytes, rows)
            || out0.iter().any(|row| row.len() != rows)
            || out1.iter().any(|row| row.len() != rows)
        {
            return false;
        }
        if rows == 0 {
            return true;
        }
        #[cfg(target_arch = "aarch64")]
        if let Some(cache) = &self.native {
            return native::score_strided_rows_pair(
                packed_rows,
                row_stride,
                head_offset,
                scales,
                attn_scales,
                self.bits,
                cache,
                out0,
                out1,
            );
        }
        portable_score_strided_rows_pair(
            packed_rows,
            row_stride,
            head_offset,
            scales,
            attn_scales,
            self.bits,
            self.centroids,
            &self.queries,
            out0,
            out1,
        )
    }

    /// Scores strided packed records containing inline 4-byte LE binary32 scales
    /// directly into head-major `out0` and `out1` slices.
    #[must_use]
    pub fn score_strided_records(
        &self,
        span: StridedRecordSpan<'_>,
        attn_scales: [f32; 2],
        out0: &mut [&mut [f32]; G],
        out1: &mut [&mut [f32]; G],
    ) -> bool {
        let code_bytes = DIMENSION * usize::from(self.bits) / 8;
        if !valid_strided_record_span(span, code_bytes)
            || out0.iter().any(|row| row.len() != span.rows)
            || out1.iter().any(|row| row.len() != span.rows)
        {
            return false;
        }
        if span.rows == 0 {
            return true;
        }
        #[cfg(target_arch = "aarch64")]
        if let Some(cache) = &self.native {
            return native::score_strided_records_pair(
                span,
                attn_scales,
                self.bits,
                cache,
                out0,
                out1,
            );
        }
        portable_score_strided_records_pair(
            span,
            attn_scales,
            self.bits,
            self.centroids,
            &self.queries,
            out0,
            out1,
        )
    }
}

/// Computes a dot against one code-only rotated KV row, excluding its scale.
///
/// Rejects unsupported widths, incorrect byte lengths, nonfinite centroids or
/// query coordinates, and a result outside finite binary32. Four binary64 lane
/// sums consume indices modulo four; the final reduction is left-associated.
/// Portable and NEON implementations use the same separate multiply/add order.
#[must_use]
pub fn dot(
    packed: &[u8],
    bits: u8,
    centroids: &[f32; 16],
    query: &[f32; DIMENSION],
) -> Option<f32> {
    PreparedQuery::new(bits, centroids, query)?.dot(packed)
}

/// An exclusively owned running value sum for one packed-attention scan.
///
/// The codebook and native dispatch are checked once. Each row retains its
/// extent, scale and finite-result checks, with separate binary32 multiply/add
/// rounding. A failed append permanently prevents publication; no partially
/// accumulated or nonfinite row can be retrieved through this safe API.
pub struct ValueAccumulator<'a> {
    bits: u8,
    centroids: &'a [f32; 16],
    output: [f32; DIMENSION],
    failed: bool,
    #[cfg(target_arch = "aarch64")]
    neon: bool,
}

impl<'a> ValueAccumulator<'a> {
    /// Starts a zero sum, rejecting unsupported precision or nonfinite centroids.
    #[must_use]
    pub fn new(bits: u8, centroids: &'a [f32; 16]) -> Option<Self> {
        if !matches!(bits, 3 | 4) || !centroids.iter().all(|value| value.is_finite()) {
            return None;
        }
        Some(Self {
            bits,
            centroids,
            output: [0.0; DIMENSION],
            failed: false,
            #[cfg(target_arch = "aarch64")]
            neon: std::arch::is_aarch64_feature_detected!("neon"),
        })
    }

    /// Adds one code-only row without copying or rescanning the previous sum.
    ///
    /// Returns false on invalid input, overflow or any earlier failed append.
    /// Failure makes [`Self::finish`] return `None`, including after later valid
    /// appends. The private sum cannot escape while it is being accumulated.
    #[must_use]
    pub fn accumulate(&mut self, packed: &[u8], scale: f32) -> bool {
        if self.failed
            || packed.len() != DIMENSION * usize::from(self.bits) / 8
            || !scale.is_finite()
        {
            self.failed = true;
            return false;
        }
        #[cfg(target_arch = "aarch64")]
        let finite = if self.neon {
            native::accumulate(packed, self.bits, self.centroids, scale, &mut self.output)
        } else {
            portable_accumulate(packed, self.bits, self.centroids, scale, &mut self.output)
        };
        #[cfg(not(target_arch = "aarch64"))]
        let finite =
            portable_accumulate(packed, self.bits, self.centroids, scale, &mut self.output);
        self.failed = !finite;
        !self.failed
    }

    /// Publishes the completed sum only if every append succeeded.
    #[must_use]
    pub const fn finish(self) -> Option<[f32; DIMENSION]> {
        if self.failed { None } else { Some(self.output) }
    }
}

/// Exclusive running value sums for `G` grouped query heads sharing one packed KV head.
///
/// Unpacks each value row once and updates all `G` independent binary32 accumulators
/// with exact per-head isolation and failure atomicity.
pub struct ValueGroupAccumulator<'a, const G: usize> {
    bits: u8,
    centroids: &'a [f32; 16],
    outputs: [[f32; DIMENSION]; G],
    failed: [bool; G],
    #[cfg(target_arch = "aarch64")]
    neon: bool,
}

impl<'a, const G: usize> ValueGroupAccumulator<'a, G> {
    /// Starts zeroed accumulators for `G` heads, rejecting unsupported width or nonfinite codebook.
    #[must_use]
    pub fn new(bits: u8, centroids: &'a [f32; 16]) -> Option<Self> {
        if G == 0 || !matches!(bits, 3 | 4) || !centroids.iter().all(|value| value.is_finite()) {
            return None;
        }
        Some(Self {
            bits,
            centroids,
            outputs: [[0.0; DIMENSION]; G],
            failed: [false; G],
            #[cfg(target_arch = "aarch64")]
            neon: std::arch::is_aarch64_feature_detected!("neon"),
        })
    }

    /// Accumulates one packed value row across all `G` heads with per-head scales.
    #[must_use]
    pub fn accumulate(&mut self, packed: &[u8], scales: [f32; G]) -> [bool; G] {
        if packed.len() != DIMENSION * usize::from(self.bits) / 8 {
            self.failed = [true; G];
            return [false; G];
        }
        let mut active = [false; G];
        let mut any_active = false;
        for (head, (&scale, failed)) in scales.iter().zip(self.failed.iter_mut()).enumerate() {
            if !*failed && scale.is_finite() {
                active[head] = true;
                any_active = true;
            } else {
                *failed = true;
            }
        }
        if !any_active {
            return [false; G];
        }
        #[cfg(target_arch = "aarch64")]
        let ok = if self.neon {
            native::accumulate_group(
                packed,
                self.bits,
                self.centroids,
                scales,
                active,
                &mut self.outputs,
            )
        } else {
            portable_accumulate_group(
                packed,
                self.bits,
                self.centroids,
                scales,
                active,
                &mut self.outputs,
            )
        };
        #[cfg(not(target_arch = "aarch64"))]
        let ok = portable_accumulate_group(
            packed,
            self.bits,
            self.centroids,
            scales,
            active,
            &mut self.outputs,
        );
        for (head, &row_ok) in ok.iter().enumerate() {
            if !active[head] || !row_ok {
                self.failed[head] = true;
            }
        }
        std::array::from_fn(|head| !self.failed[head])
    }

    /// Accumulates `scales.len()` contiguous packed value rows across all `G` heads.
    ///
    /// Validates slice lengths, prior failure state, and scale finiteness upfront.
    /// Returns `false` and poisons all heads if any input is invalid or any output
    /// becomes nonfinite; otherwise preserves exact per-row binary32 rounding.
    #[must_use]
    pub fn accumulate_rows(&mut self, packed_rows: &[u8], scales: &[[f32; G]]) -> bool {
        let Some(expected_bytes) = scales
            .len()
            .checked_mul(DIMENSION * usize::from(self.bits) / 8)
        else {
            self.failed = [true; G];
            return false;
        };
        if packed_rows.len() != expected_bytes
            || self.failed.iter().any(|&failed| failed)
            || scales
                .iter()
                .any(|row| row.iter().any(|scale| !scale.is_finite()))
        {
            self.failed = [true; G];
            return false;
        }
        if scales.is_empty() {
            return true;
        }
        #[cfg(target_arch = "aarch64")]
        let finite = if self.neon {
            native::accumulate_rows_group(
                packed_rows,
                self.bits,
                self.centroids,
                scales,
                &mut self.outputs,
            )
        } else {
            portable_accumulate_rows_group(
                packed_rows,
                self.bits,
                self.centroids,
                scales,
                &mut self.outputs,
            )
        };
        #[cfg(not(target_arch = "aarch64"))]
        let finite = portable_accumulate_rows_group(
            packed_rows,
            self.bits,
            self.centroids,
            scales,
            &mut self.outputs,
        );
        if !finite {
            self.failed = [true; G];
        }
        finite
    }

    /// Accumulates strided packed value rows reading head-major `score_rows[head][token]` directly.
    #[must_use]
    pub fn accumulate_strided_rows(
        &mut self,
        packed_rows: &[u8],
        row_stride: usize,
        head_offset: usize,
        row_scales: &[f32],
        score_rows: [&[f32]; G],
    ) -> bool {
        let code_bytes = DIMENSION * usize::from(self.bits) / 8;
        let rows = row_scales.len();
        if self.failed.iter().any(|&failed| failed)
            || !valid_strided_code_span(packed_rows, row_stride, head_offset, code_bytes, rows)
            || score_rows.iter().any(|weights| weights.len() != rows)
            || !valid_slice_weighted_scales(row_scales, &score_rows)
        {
            self.failed = [true; G];
            return false;
        }
        if rows == 0 {
            return true;
        }
        #[cfg(target_arch = "aarch64")]
        let finite = if self.neon {
            native::accumulate_strided_rows_group(
                packed_rows,
                row_stride,
                head_offset,
                row_scales,
                score_rows,
                self.bits,
                self.centroids,
                &mut self.outputs,
            )
        } else {
            portable_accumulate_strided_rows_group(
                packed_rows,
                row_stride,
                head_offset,
                row_scales,
                score_rows,
                self.bits,
                self.centroids,
                &mut self.outputs,
            )
        };
        #[cfg(not(target_arch = "aarch64"))]
        let finite = portable_accumulate_strided_rows_group(
            packed_rows,
            row_stride,
            head_offset,
            row_scales,
            score_rows,
            self.bits,
            self.centroids,
            &mut self.outputs,
        );
        if !finite {
            self.failed = [true; G];
        }
        finite
    }

    /// Accumulates multiple strided KV spans containing inline 4-byte LE binary32 scales,
    /// keeping `G × 256` FP32 accumulators resident across full KV page spans.
    #[must_use]
    pub fn accumulate_strided_record_spans(
        &mut self,
        spans: &[StridedRecordSpan<'_>],
        score_rows: [&[f32]; G],
    ) -> bool {
        let code_bytes = DIMENSION * usize::from(self.bits) / 8;
        let Some(total_rows) = total_valid_record_spans(spans, code_bytes) else {
            self.failed = [true; G];
            return false;
        };
        if self.failed.iter().any(|&failed| failed)
            || score_rows.iter().any(|weights| weights.len() != total_rows)
        {
            self.failed = [true; G];
            return false;
        }
        if total_rows == 0 {
            return true;
        }
        let accumulate_portable = |outputs: &mut [[f32; DIMENSION]; G]| {
            valid_span_weighted_scales(spans, &score_rows)
                && portable_accumulate_strided_record_spans_group(
                    spans,
                    score_rows,
                    self.bits,
                    self.centroids,
                    outputs,
                )
        };
        #[cfg(target_arch = "aarch64")]
        let finite = if self.neon {
            native::accumulate_strided_record_spans_group(
                spans,
                score_rows,
                self.bits,
                self.centroids,
                &mut self.outputs,
            )
        } else {
            accumulate_portable(&mut self.outputs)
        };
        #[cfg(not(target_arch = "aarch64"))]
        let finite = accumulate_portable(&mut self.outputs);
        if !finite {
            self.failed = [true; G];
        }
        finite
    }

    /// Publishes per-head sums for every head whose appends remained valid and finite.
    #[must_use]
    pub fn finish(self) -> [Option<[f32; DIMENSION]>; G] {
        std::array::from_fn(|head| {
            if self.failed[head] {
                None
            } else {
                Some(self.outputs[head])
            }
        })
    }
}

/// Exclusive running value sums for two consecutive tokens sharing `G` heads per KV head.
///
/// Unpacks each shared value row once across both tokens (`2 * G` heads) with exact
/// per-head isolation and failure atomicity.
pub struct ValueGroupPairAccumulator<'a, const G: usize> {
    bits: u8,
    centroids: &'a [f32; 16],
    outputs: [[[f32; DIMENSION]; G]; 2],
    failed: [[bool; G]; 2],
    #[cfg(target_arch = "aarch64")]
    neon: bool,
}

impl<'a, const G: usize> ValueGroupPairAccumulator<'a, G> {
    /// Starts zeroed accumulators for two token groups of `G` heads each.
    #[must_use]
    pub fn new(bits: u8, centroids: &'a [f32; 16]) -> Option<Self> {
        if G == 0 || !matches!(bits, 3 | 4) || !centroids.iter().all(|value| value.is_finite()) {
            return None;
        }
        Some(Self {
            bits,
            centroids,
            outputs: [[[0.0; DIMENSION]; G]; 2],
            failed: [[false; G]; 2],
            #[cfg(target_arch = "aarch64")]
            neon: std::arch::is_aarch64_feature_detected!("neon"),
        })
    }

    /// Accumulates one shared packed value row across both token groups.
    #[must_use]
    pub fn accumulate_both(
        &mut self,
        packed: &[u8],
        scales0: [f32; G],
        scales1: [f32; G],
    ) -> ([bool; G], [bool; G]) {
        if packed.len() != DIMENSION * usize::from(self.bits) / 8 {
            self.failed = [[true; G]; 2];
            return ([false; G], [false; G]);
        }
        let mut active0 = [false; G];
        let mut active1 = [false; G];
        let mut any_active = false;
        for (head, (&scale, failed)) in scales0.iter().zip(self.failed[0].iter_mut()).enumerate() {
            if !*failed && scale.is_finite() {
                active0[head] = true;
                any_active = true;
            } else {
                *failed = true;
            }
        }
        for (head, (&scale, failed)) in scales1.iter().zip(self.failed[1].iter_mut()).enumerate() {
            if !*failed && scale.is_finite() {
                active1[head] = true;
                any_active = true;
            } else {
                *failed = true;
            }
        }
        if !any_active {
            return ([false; G], [false; G]);
        }
        let scales = [scales0, scales1];
        let active = [active0, active1];
        #[cfg(target_arch = "aarch64")]
        let (ok0, ok1) = if self.neon {
            native::accumulate_group_pair(
                packed,
                self.bits,
                self.centroids,
                scales,
                active,
                &mut self.outputs,
            )
        } else {
            portable_accumulate_group_pair(
                packed,
                self.bits,
                self.centroids,
                scales,
                active,
                &mut self.outputs,
            )
        };
        #[cfg(not(target_arch = "aarch64"))]
        let (ok0, ok1) = portable_accumulate_group_pair(
            packed,
            self.bits,
            self.centroids,
            scales,
            active,
            &mut self.outputs,
        );
        for (head, &row_ok) in ok0.iter().enumerate() {
            if !active0[head] || !row_ok {
                self.failed[0][head] = true;
            }
        }
        for (head, &row_ok) in ok1.iter().enumerate() {
            if !active1[head] || !row_ok {
                self.failed[1][head] = true;
            }
        }
        (
            std::array::from_fn(|head| !self.failed[0][head]),
            std::array::from_fn(|head| !self.failed[1][head]),
        )
    }

    /// Accumulates one packed value row across the second token group only.
    #[must_use]
    pub fn accumulate_second(&mut self, packed: &[u8], scales1: [f32; G]) -> [bool; G] {
        if packed.len() != DIMENSION * usize::from(self.bits) / 8 {
            self.failed[1] = [true; G];
            return [false; G];
        }
        let mut active1 = [false; G];
        let mut any_active = false;
        for (head, (&scale, failed)) in scales1.iter().zip(self.failed[1].iter_mut()).enumerate() {
            if !*failed && scale.is_finite() {
                active1[head] = true;
                any_active = true;
            } else {
                *failed = true;
            }
        }
        if !any_active {
            return [false; G];
        }
        #[cfg(target_arch = "aarch64")]
        let ok1 = if self.neon {
            native::accumulate_group(
                packed,
                self.bits,
                self.centroids,
                scales1,
                active1,
                &mut self.outputs[1],
            )
        } else {
            portable_accumulate_group(
                packed,
                self.bits,
                self.centroids,
                scales1,
                active1,
                &mut self.outputs[1],
            )
        };
        #[cfg(not(target_arch = "aarch64"))]
        let ok1 = portable_accumulate_group(
            packed,
            self.bits,
            self.centroids,
            scales1,
            active1,
            &mut self.outputs[1],
        );
        for (head, &row_ok) in ok1.iter().enumerate() {
            if !active1[head] || !row_ok {
                self.failed[1][head] = true;
            }
        }
        std::array::from_fn(|head| !self.failed[1][head])
    }

    /// Accumulates `scales0.len()` contiguous shared packed value rows across both token groups.
    ///
    /// Validates slice lengths, prior failure state, and scale finiteness upfront.
    /// Returns `false` and poisons both token groups if any input is invalid or any
    /// output becomes nonfinite; otherwise preserves exact per-row binary32 rounding.
    #[must_use]
    pub fn accumulate_rows(
        &mut self,
        packed_rows: &[u8],
        scales0: &[[f32; G]],
        scales1: &[[f32; G]],
    ) -> bool {
        let Some(expected_bytes) = scales0
            .len()
            .checked_mul(DIMENSION * usize::from(self.bits) / 8)
        else {
            self.failed = [[true; G]; 2];
            return false;
        };
        if scales0.len() != scales1.len()
            || packed_rows.len() != expected_bytes
            || self.failed.iter().flatten().any(|&failed| failed)
            || scales0
                .iter()
                .chain(scales1.iter())
                .any(|row| row.iter().any(|scale| !scale.is_finite()))
        {
            self.failed = [[true; G]; 2];
            return false;
        }
        if scales0.is_empty() {
            return true;
        }
        #[cfg(target_arch = "aarch64")]
        let finite = if self.neon {
            native::accumulate_rows_group_pair(
                packed_rows,
                self.bits,
                self.centroids,
                scales0,
                scales1,
                &mut self.outputs,
            )
        } else {
            portable_accumulate_rows_group_pair(
                packed_rows,
                self.bits,
                self.centroids,
                scales0,
                scales1,
                &mut self.outputs,
            )
        };
        #[cfg(not(target_arch = "aarch64"))]
        let finite = portable_accumulate_rows_group_pair(
            packed_rows,
            self.bits,
            self.centroids,
            scales0,
            scales1,
            &mut self.outputs,
        );
        if !finite {
            self.failed = [[true; G]; 2];
        }
        finite
    }

    /// Accumulates strided packed value rows across both token groups reading head-major
    /// `score_rows0[head][token]` and `score_rows1[head][token]` directly.
    #[must_use]
    pub fn accumulate_strided_rows(
        &mut self,
        packed_rows: &[u8],
        row_stride: usize,
        head_offset: usize,
        row_scales: &[f32],
        score_rows0: [&[f32]; G],
        score_rows1: [&[f32]; G],
    ) -> bool {
        let code_bytes = DIMENSION * usize::from(self.bits) / 8;
        let rows = row_scales.len();
        if self.failed.iter().flatten().any(|&failed| failed)
            || !valid_strided_code_span(packed_rows, row_stride, head_offset, code_bytes, rows)
            || score_rows0.iter().any(|weights| weights.len() != rows)
            || score_rows1.iter().any(|weights| weights.len() != rows)
            || !valid_slice_weighted_scales(row_scales, &score_rows0)
            || !valid_slice_weighted_scales(row_scales, &score_rows1)
        {
            self.failed = [[true; G]; 2];
            return false;
        }
        if rows == 0 {
            return true;
        }
        #[cfg(target_arch = "aarch64")]
        let finite = if self.neon {
            native::accumulate_strided_rows_pair(
                packed_rows,
                row_stride,
                head_offset,
                row_scales,
                score_rows0,
                score_rows1,
                self.bits,
                self.centroids,
                &mut self.outputs,
            )
        } else {
            portable_accumulate_strided_rows_pair(
                packed_rows,
                row_stride,
                head_offset,
                row_scales,
                score_rows0,
                score_rows1,
                self.bits,
                self.centroids,
                &mut self.outputs,
            )
        };
        #[cfg(not(target_arch = "aarch64"))]
        let finite = portable_accumulate_strided_rows_pair(
            packed_rows,
            row_stride,
            head_offset,
            row_scales,
            score_rows0,
            score_rows1,
            self.bits,
            self.centroids,
            &mut self.outputs,
        );
        if !finite {
            self.failed = [[true; G]; 2];
        }
        finite
    }

    /// Accumulates multiple strided KV spans containing inline 4-byte LE binary32 scales
    /// across both token groups, keeping `2 * G × 256` accumulators resident across pages.
    #[must_use]
    pub fn accumulate_strided_record_spans(
        &mut self,
        spans: &[StridedRecordSpan<'_>],
        score_rows0: [&[f32]; G],
        score_rows1: [&[f32]; G],
    ) -> bool {
        let code_bytes = DIMENSION * usize::from(self.bits) / 8;
        let Some(total_rows) = total_valid_record_spans(spans, code_bytes) else {
            self.failed = [[true; G]; 2];
            return false;
        };
        if self.failed.iter().flatten().any(|&failed| failed)
            || score_rows0
                .iter()
                .any(|weights| weights.len() != total_rows)
            || score_rows1
                .iter()
                .any(|weights| weights.len() != total_rows)
        {
            self.failed = [[true; G]; 2];
            return false;
        }
        if total_rows == 0 {
            return true;
        }
        let accumulate_portable = |outputs: &mut [[[f32; DIMENSION]; G]; 2]| {
            valid_span_weighted_scales(spans, &score_rows0)
                && valid_span_weighted_scales(spans, &score_rows1)
                && portable_accumulate_strided_record_spans_pair(
                    spans,
                    score_rows0,
                    score_rows1,
                    self.bits,
                    self.centroids,
                    outputs,
                )
        };
        #[cfg(target_arch = "aarch64")]
        let finite = if self.neon {
            native::accumulate_strided_record_spans_pair(
                spans,
                score_rows0,
                score_rows1,
                self.bits,
                self.centroids,
                &mut self.outputs,
            )
        } else {
            accumulate_portable(&mut self.outputs)
        };
        #[cfg(not(target_arch = "aarch64"))]
        let finite = accumulate_portable(&mut self.outputs);
        if !finite {
            self.failed = [[true; G]; 2];
        }
        finite
    }

    /// Publishes per-head sums for both token groups if their appends remained valid.
    #[must_use]
    pub fn finish(self) -> [[Option<[f32; DIMENSION]>; G]; 2] {
        [
            std::array::from_fn(|head| {
                if self.failed[0][head] {
                    None
                } else {
                    Some(self.outputs[0][head])
                }
            }),
            std::array::from_fn(|head| {
                if self.failed[1][head] {
                    None
                } else {
                    Some(self.outputs[1][head])
                }
            }),
        ]
    }
}

/// Adds a scaled code-only rotated value row into the supplied accumulator.
///
/// Every multiply and addition rounds separately to binary32. Invalid input or
/// nonfinite arithmetic returns false with the accumulator entirely unchanged.
/// This is a per-row operation; no complete cache is expanded or retained.
#[must_use]
pub fn accumulate(
    packed: &[u8],
    bits: u8,
    centroids: &[f32; 16],
    scale: f32,
    output: &mut [f32; DIMENSION],
) -> bool {
    if !valid(packed, bits, centroids)
        || !scale.is_finite()
        || !output.iter().all(|value| value.is_finite())
    {
        return false;
    }
    let mut staged = *output;
    #[cfg(target_arch = "aarch64")]
    let finite = if std::arch::is_aarch64_feature_detected!("neon") {
        native::accumulate(packed, bits, centroids, scale, &mut staged)
    } else {
        portable_accumulate(packed, bits, centroids, scale, &mut staged)
    };
    #[cfg(not(target_arch = "aarch64"))]
    let finite = portable_accumulate(packed, bits, centroids, scale, &mut staged);
    if !finite {
        return false;
    }
    *output = staged;
    true
}

/// Applies a normalized 256-coordinate Walsh-Hadamard transform in place.
///
/// Butterflies visit increasing half-widths from one through 128, followed by
/// exact power-of-two normalization by 1/16. Both backends preserve that order.
/// Nonfinite input or arithmetic returns false without changing any coordinate.
#[must_use]
pub fn hadamard(values: &mut [f32; DIMENSION]) -> bool {
    if !values.iter().all(|value| value.is_finite()) {
        return false;
    }
    let mut staged = *values;
    #[cfg(target_arch = "aarch64")]
    let finite = if std::arch::is_aarch64_feature_detected!("neon") {
        native::hadamard(&mut staged)
    } else {
        portable_hadamard(&mut staged);
        staged.iter().all(|value| value.is_finite())
    };
    #[cfg(not(target_arch = "aarch64"))]
    let finite = {
        portable_hadamard(&mut staged);
        staged.iter().all(|value| value.is_finite())
    };
    if !finite {
        return false;
    }
    *values = staged;
    true
}

/// Applies three signed, normalized Hadamard passes in one transaction.
///
/// Each boolean selects a negative diagonal sign before its forward pass.
/// Inverse execution reverses the passes and applies each sign after its
/// Hadamard. Sign-bit toggles preserve finite multiplication by `-1` exactly,
/// including signed zero and subnormals. Every pass retains increasing-width
/// butterflies, normalization by `1/16` and its finite-result boundary.
///
/// Native dispatch is selected once. The first pass validates input and one staging
/// row serves all passes; there are no per-pass row copies. Nonfinite input or
/// arithmetic returns false without changing any caller-owned coordinate.
#[must_use]
pub fn rotate(
    values: &mut [f32; DIMENSION],
    negative_signs: &[[bool; DIMENSION]; 3],
    inverse: bool,
) -> bool {
    let mut staged = *values;
    if !rotate_provisional(&mut staged, negative_signs, inverse) {
        return false;
    }
    *values = staged;
    true
}

/// Applies the exact three-pass transform directly to disposable scratch.
///
/// Unlike [`rotate`], this entry point may change the row on failure. Every
/// pass still rejects nonfinite arithmetic: a NaN or infinity in any
/// input butterfly cannot become finite in subsequent add/subtract stages
/// or in the nonzero normalization. No separate finite-input scan is needed.
#[must_use]
pub fn rotate_provisional(
    values: &mut [f32; DIMENSION],
    negative_signs: &[[bool; DIMENSION]; 3],
    inverse: bool,
) -> bool {
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        return native::rotate_provisional(values, negative_signs, inverse);
    }
    for pass in 0..negative_signs.len() {
        let signs = &negative_signs[if inverse {
            negative_signs.len() - 1 - pass
        } else {
            pass
        }];
        if !inverse {
            apply_signs(values, signs);
        }
        portable_hadamard(values);
        if values.iter().any(|value| !value.is_finite()) {
            return false;
        }
        if inverse {
            apply_signs(values, signs);
        }
    }
    true
}

/// Divides every coordinate by `scale` in binary64, rounding once to binary32.
///
/// The portable oracle uses IEEE-754 binary64 division followed by
/// round-to-nearest narrowing. NEON uses equivalent correctly rounded binary32
/// division, avoiding the intermediate widening. Returns `false` without changing `values` when
/// `scale` is nonfinite or nonpositive, or any input/normalized element is nonfinite.
#[must_use]
pub fn normalize(values: &mut [f32; DIMENSION], scale: f32) -> bool {
    if !scale.is_finite() || scale <= 0.0 {
        return false;
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        return native::normalize(values, scale);
    }
    portable_normalize(values, scale)
}

/// Quantizes 256 rotated coordinates to nearest centroids and packs 3-bit or 4-bit codes.
///
/// Uses exact binary32 rounded absolute-distance comparisons (`(value - centroid).abs()`)
/// with lowest-code tie-breaking, producing bit-exact packed codes matching scalar encoding.
/// Returns `false` without changing `packed` on unsupported width, mismatched slice length,
/// or nonfinite input/codebook coordinates.
#[must_use]
pub fn quantize_pack(
    values: &[f32; DIMENSION],
    bits: u8,
    centroids: &[f32; 16],
    packed: &mut [u8],
) -> bool {
    if !valid(packed, bits, centroids) {
        return false;
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        return native::quantize_pack(values, bits, centroids, packed);
    }
    portable_quantize_pack(values, bits, centroids, packed)
}

// Normalized and rotated KV rows normally stay in this interval. Use a
// conservative bound rather than trusting a caller's normalization arithmetic.
const ORDERED_PACK_LIMIT: f32 = 32.0;

/// Prepared decision boundaries for a bounded, strictly ordered codebook.
///
/// Adjacent centroids must lie in [-32, 32] with gaps of at least 1/64. For a
/// coordinate in this interval, a distance is at most 64 and its binary32
/// rounding error is at most 2^-18, far smaller than the gap. Outside the
/// interval between adjacent centroids their rounded distances are therefore
/// strictly ordered; inside it the lower distance is nondecreasing and the
/// upper distance nonincreasing. This permits an exact monotone search for the
/// first coordinate whose rounded distance to the upper centroid is strictly
/// smaller. In particular, this is *not* a rounded mathematical midpoint.
///
/// Construction is const so callers with immutable codebooks can prepare this
/// once. Encoding retains the ordinary distance rule and first-code ties;
/// callers must use ordinary [`quantize_pack`] for rows outside the bound.
pub struct BoundedOrderedQuantizer {
    bits: u8,
    thresholds: [f32; 16],
}

impl BoundedOrderedQuantizer {
    /// Prepares exact rounded-distance thresholds, rejecting unsupported widths,
    /// nonfinite, too-close, out-of-range or unordered active centroids.
    #[must_use]
    pub const fn new(bits: u8, centroids: &[f32; 16]) -> Option<Self> {
        let levels = match bits {
            3 => 8,
            4 => 16,
            _ => return None,
        };
        let mut thresholds = [-ORDERED_PACK_LIMIT; 16];
        let mut index = 0;
        while index < levels {
            let centroid = centroids[index];
            if !centroid.is_finite() || centroid.abs() > ORDERED_PACK_LIMIT {
                return None;
            }
            if index != 0 {
                let lower = centroids[index - 1];
                if centroid - lower < 1.0 / 64.0 {
                    return None;
                }
                thresholds[index] = first_strict_nearest(lower, centroid);
            }
            index += 1;
        }
        Some(Self { bits, thresholds })
    }

    /// Encodes a bounded 256-coordinate row. Returns `false` without changing
    /// output for a nonfinite or out-of-range coordinate or a bad output extent.
    #[must_use]
    pub fn quantize_pack(&self, values: &[f32; DIMENSION], packed: &mut [u8]) -> bool {
        if packed.len() != DIMENSION * usize::from(self.bits) / 8 {
            return false;
        }
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("neon") {
            return native::quantize_pack_thresholds(values, self.bits, &self.thresholds, packed);
        }
        self.quantize_pack_portable(values, packed)
    }

    // The caller validates the packed extent. Keep the bounded portable
    // implementation available to the native tests as an independent path.
    fn quantize_pack_portable(&self, values: &[f32; DIMENSION], packed: &mut [u8]) -> bool {
        if values
            .iter()
            .any(|value| !value.is_finite() || value.abs() > ORDERED_PACK_LIMIT)
        {
            return false;
        }
        let thresholds = &self.thresholds[1..1_usize << self.bits];
        let unpacked = std::array::from_fn(|index| {
            u8::try_from(thresholds.partition_point(|threshold| *threshold <= values[index]))
                .unwrap_or(0)
        });
        portable_pack_codes(&unpacked, self.bits, packed);
        true
    }
}

const fn ordered_float_bits(value: f32) -> u32 {
    let bits = value.to_bits();
    if bits & 0x8000_0000 != 0 {
        !bits
    } else {
        bits | 0x8000_0000
    }
}

const fn float_from_ordered_bits(bits: u32) -> f32 {
    f32::from_bits(if bits & 0x8000_0000 == 0 {
        !bits
    } else {
        bits & 0x7fff_ffff
    })
}

const fn first_strict_nearest(lower: f32, upper: f32) -> f32 {
    // In [lower, upper], the two rounded distances are monotone in opposite
    // directions. Search the actual binary32 domain (including subnormals),
    // preserving strict comparison and the lower-code tie rule.
    let mut left = ordered_float_bits(lower);
    let mut right = ordered_float_bits(upper);
    while left < right {
        let middle = u32::midpoint(left, right);
        let value = float_from_ordered_bits(middle);
        if (value - upper).abs() < (value - lower).abs() {
            right = middle;
        } else {
            left = middle + 1;
        }
    }
    float_from_ordered_bits(left)
}

/// Unpacks 256 packed 3-bit or 4-bit codes (`96` or `128` bytes) into one byte per coordinate.
///
/// Returns `false` without modifying `out` when `bits` or `packed.len()` is invalid.
#[must_use]
pub fn unpack_codes(packed: &[u8], bits: u8, out: &mut [u8; DIMENSION]) -> bool {
    if !matches!((bits, packed.len()), (3, 96) | (4, 128)) {
        return false;
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        return native::unpack_codes(packed, bits, out);
    }
    portable_unpack_codes(packed, bits, out);
    true
}

/// Packs 256 per-coordinate codes into contiguous 3-bit or 4-bit bytes (`96` or `128` bytes).
///
/// Returns `false` without modifying `packed` when `bits`, `packed.len()`, or any code exceeds range.
#[must_use]
pub fn pack_codes(unpacked: &[u8; DIMENSION], bits: u8, packed: &mut [u8]) -> bool {
    if !matches!((bits, packed.len()), (3, 96) | (4, 128)) {
        return false;
    }
    let limit = 1_u8 << bits;
    if unpacked.iter().any(|&code| code >= limit) {
        return false;
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        return native::pack_codes(unpacked, bits, packed);
    }
    portable_pack_codes(unpacked, bits, packed);
    true
}

/// Computes exact binary64 scale-fitting targets `f64::from(row[i]) * f64::from(norm_scale)`.
pub fn precompute_targets(row: &[f32; DIMENSION], norm_scale: f32, targets: &mut [f64; DIMENSION]) {
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        native::precompute_targets(row, norm_scale, targets);
        return;
    }
    let scale_f64 = f64::from(norm_scale);
    for (dst, &value) in targets.iter_mut().zip(row) {
        *dst = f64::from(value) * scale_f64;
    }
}

/// Expands 256 unpacked codebook indices (`0..16`) into their binary32 centroids.
///
/// Returns `false` without modifying `out` if any code is `>= 16`.
#[must_use]
pub fn lookup_centroids_f32(
    unpacked_codes: &[u8; DIMENSION],
    centroids: &[f32; 16],
    out: &mut [f32; DIMENSION],
) -> bool {
    if unpacked_codes.iter().any(|&code| usize::from(code) >= 16) {
        return false;
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        native::lookup_centroids_f32(unpacked_codes, centroids, out);
        return true;
    }
    for (dst, &code) in out.iter_mut().zip(unpacked_codes) {
        *dst = centroids[usize::from(code)];
    }
    true
}

/// Computes exact binary64 reconstruction deltas `targets[i] - f64::from(scale * centroids[code])`.
///
/// Returns `false` without modifying `deltas` if `scale` is nonpositive/nonfinite, `centroids`
/// contain nonfinite values, any code is `>= 16`, or any `scale * centroid` overflows binary32.
#[must_use]
pub fn reconstruction_deltas(
    targets: &[f64; DIMENSION],
    unpacked_codes: &[u8; DIMENSION],
    centroids: &[f32; 16],
    scale: f32,
    deltas: &mut [f64; DIMENSION],
) -> bool {
    if !scale.is_finite()
        || scale <= 0.0
        || !centroids.iter().all(|c| c.is_finite())
        || unpacked_codes.iter().any(|&code| usize::from(code) >= 16)
    {
        return false;
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        return native::reconstruction_deltas(targets, unpacked_codes, centroids, scale, deltas);
    }
    portable_reconstruction_deltas(targets, unpacked_codes, centroids, scale, deltas)
}

/// Sums squared reconstruction deltas in coordinate order with a binary64 FMA per coordinate.
///
/// Reconstruction rounds `scale * centroid` to binary32 before subtraction. Returns `None`
/// for an invalid scale, nonfinite centroid, out-of-range code or nonfinite accumulated error.
#[must_use]
pub fn ordered_reconstruction_error(
    targets: &[f64; DIMENSION],
    unpacked_codes: &[u8; DIMENSION],
    centroids: &[f32; 16],
    scale: f32,
) -> Option<f64> {
    if !scale.is_finite() || scale <= 0.0 || !centroids.iter().all(|c| c.is_finite()) {
        return None;
    }
    let reconstructed = centroids.map(|centroid| scale * centroid);
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        return native::ordered_reconstruction_error(targets, unpacked_codes, &reconstructed);
    }
    portable_ordered_reconstruction_error(targets, unpacked_codes, &reconstructed)
}

/// Evaluates two reconstruction scales in one traversal of the same row.
///
/// Each result uses the coordinate order and binary32 products of
/// [`ordered_reconstruction_error`]. Invalid scales and nonfinite errors are
/// rejected independently.
#[must_use]
pub fn ordered_reconstruction_errors(
    targets: &[f64; DIMENSION],
    unpacked_codes: &[u8; DIMENSION],
    centroids: &[f32; 16],
    scales: [f32; 2],
) -> [Option<f64>; 2] {
    if !centroids.iter().all(|c| c.is_finite()) {
        return [None; 2];
    }
    #[cfg(target_arch = "aarch64")]
    if scales.iter().all(|&scale| scale.is_finite() && scale > 0.0)
        && std::arch::is_aarch64_feature_detected!("neon")
    {
        return native::ordered_reconstruction_errors(targets, unpacked_codes, centroids, scales);
    }
    scales.map(|scale| ordered_reconstruction_error(targets, unpacked_codes, centroids, scale))
}

/// Rescales binary64 targets by `scale` (`vdivq_f64` + round to binary32) and quantizes to
/// nearest centroids using lowest-code plateau tie-breaking.
///
/// Returns `false` without modifying `out_codes` on invalid inputs, binary32 rescaling overflow,
/// or nonfinite reconstructed `scale * centroid`.
#[must_use]
pub fn rescale_and_quantize_ordered(
    targets: &[f64; DIMENSION],
    scale: f32,
    bits: u8,
    centroids: &[f32; 16],
    out_codes: &mut [u8; DIMENSION],
) -> bool {
    if !matches!(bits, 3 | 4)
        || !scale.is_finite()
        || scale <= 0.0
        || !centroids.iter().all(|c| c.is_finite())
    {
        return false;
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        return native::rescale_and_quantize_ordered(targets, scale, bits, centroids, out_codes);
    }
    portable_rescale_and_quantize_ordered(targets, scale, bits, centroids, out_codes)
}

fn apply_signs(values: &mut [f32; DIMENSION], negative_signs: &[bool; DIMENSION]) {
    for (value, &negative) in values.iter_mut().zip(negative_signs) {
        *value = f32::from_bits(value.to_bits() ^ (u32::from(negative) << 31));
    }
}

fn valid(packed: &[u8], bits: u8, centroids: &[f32; 16]) -> bool {
    matches!((bits, packed.len()), (3, 96) | (4, 128))
        && centroids.iter().all(|value| value.is_finite())
}

fn coordinate(packed: &[u8], bits: u8, centroids: &[f32; 16], index: usize) -> f32 {
    let bit = index * usize::from(bits);
    let byte = bit / 8;
    let shift = bit % 8;
    let low = u16::from(packed[byte]);
    let high = if shift + usize::from(bits) > 8 {
        u16::from(packed[byte + 1]) << 8
    } else {
        0
    };
    let code = ((low | high) >> shift) & ((1_u16 << bits) - 1);
    centroids[usize::from(code)]
}

fn tile(packed: &[u8], bits: u8, centroids: &[f32; 16], index: usize) -> [f32; 4] {
    std::array::from_fn(|lane| coordinate(packed, bits, centroids, index + lane))
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::as_conversions,
    reason = "Binary64 accumulation is rounded once to binary32 and its finite range is checked immediately."
)]
fn finite_binary32(value: f64) -> Option<f32> {
    let value = value as f32;
    value.is_finite().then_some(value)
}

#[expect(
    clippy::suboptimal_flops,
    reason = "Separate multiplication and addition preserve the deterministic scalar/NEON arithmetic contract."
)]
fn portable_dot(packed: &[u8], bits: u8, centroids: &[f32; 16], query: &[f32; DIMENSION]) -> f64 {
    let mut sums = [0.0_f64; 4];
    for (index, query) in query.as_chunks::<4>().0.iter().enumerate() {
        let values = tile(packed, bits, centroids, index * 4);
        for ((sum, value), query) in sums.iter_mut().zip(values).zip(query) {
            *sum += f64::from(value) * f64::from(*query);
        }
    }
    reduce(sums)
}

#[expect(
    clippy::suboptimal_flops,
    reason = "Separate multiplication and addition preserve the deterministic scalar/NEON arithmetic contract."
)]
fn portable_dot_group<const G: usize>(
    packed: &[u8],
    bits: u8,
    centroids: &[f32; 16],
    queries: &[&[f32; DIMENSION]; G],
) -> [f64; G] {
    let mut sums = [[0.0_f64; 4]; G];
    for index in 0..(DIMENSION / 4) {
        let base = index * 4;
        let values = tile(packed, bits, centroids, base);
        for head in 0..G {
            let query = &queries[head][base..base + 4];
            for ((sum, value), &query_val) in sums[head].iter_mut().zip(values).zip(query) {
                *sum += f64::from(value) * f64::from(query_val);
            }
        }
    }
    sums.map(reduce)
}

#[expect(
    clippy::suboptimal_flops,
    reason = "Separate multiplication and addition preserve the deterministic scalar/NEON arithmetic contract."
)]
fn portable_dot_group_pair<const G: usize>(
    packed: &[u8],
    bits: u8,
    centroids: &[f32; 16],
    first_queries: &[&[f32; DIMENSION]; G],
    second_queries: &[&[f32; DIMENSION]; G],
) -> ([f64; G], [f64; G]) {
    let mut first_sums = [[0.0_f64; 4]; G];
    let mut second_sums = [[0.0_f64; 4]; G];
    for index in 0..(DIMENSION / 4) {
        let base = index * 4;
        let values = tile(packed, bits, centroids, base);
        for head in 0..G {
            let query0 = &first_queries[head][base..base + 4];
            let query1 = &second_queries[head][base..base + 4];
            for (lane, &value) in values.iter().enumerate() {
                first_sums[head][lane] += f64::from(value) * f64::from(query0[lane]);
                second_sums[head][lane] += f64::from(value) * f64::from(query1[lane]);
            }
        }
    }
    (first_sums.map(reduce), second_sums.map(reduce))
}

fn portable_score_rows_group<const G: usize>(
    packed_rows: &[u8],
    bits: u8,
    centroids: &[f32; 16],
    queries: &[&[f32; DIMENSION]; G],
    out: &mut [[f32; G]],
) -> bool {
    let row_bytes = DIMENSION * usize::from(bits) / 8;
    for (dst, row) in out.iter_mut().zip(packed_rows.chunks_exact(row_bytes)) {
        let dots = portable_dot_group(row, bits, centroids, queries);
        for (dst_head, dot_f64) in dst.iter_mut().zip(dots) {
            let Some(val) = finite_binary32(dot_f64) else {
                return false;
            };
            *dst_head = val;
        }
    }
    true
}

fn portable_score_rows_pair<const G: usize>(
    packed_rows: &[u8],
    bits: u8,
    centroids: &[f32; 16],
    first_queries: &[&[f32; DIMENSION]; G],
    second_queries: &[&[f32; DIMENSION]; G],
    out0: &mut [[f32; G]],
    out1: &mut [[f32; G]],
) -> bool {
    let row_bytes = DIMENSION * usize::from(bits) / 8;
    for ((dst0, dst1), row) in out0
        .iter_mut()
        .zip(out1.iter_mut())
        .zip(packed_rows.chunks_exact(row_bytes))
    {
        let (dots0, dots1) =
            portable_dot_group_pair(row, bits, centroids, first_queries, second_queries);
        for (dst_head, dot_f64) in dst0.iter_mut().zip(dots0) {
            let Some(val) = finite_binary32(dot_f64) else {
                return false;
            };
            *dst_head = val;
        }
        for (dst_head, dot_f64) in dst1.iter_mut().zip(dots1) {
            let Some(val) = finite_binary32(dot_f64) else {
                return false;
            };
            *dst_head = val;
        }
    }
    true
}

fn reduce(sums: [f64; 4]) -> f64 {
    ((sums[0] + sums[1]) + sums[2]) + sums[3]
}

#[expect(
    clippy::suboptimal_flops,
    reason = "Value accumulation intentionally retains separate binary32 multiply/add rounding."
)]
fn portable_accumulate(
    packed: &[u8],
    bits: u8,
    centroids: &[f32; 16],
    scale: f32,
    output: &mut [f32; DIMENSION],
) -> bool {
    let mut finite = true;
    for (index, output) in output.iter_mut().enumerate() {
        *output += scale * coordinate(packed, bits, centroids, index);
        finite &= output.is_finite();
    }
    finite
}

#[expect(
    clippy::suboptimal_flops,
    reason = "Value accumulation intentionally retains separate binary32 multiply/add rounding."
)]
fn portable_accumulate_group<const G: usize>(
    packed: &[u8],
    bits: u8,
    centroids: &[f32; 16],
    scales: [f32; G],
    active: [bool; G],
    outputs: &mut [[f32; DIMENSION]; G],
) -> [bool; G] {
    let mut finite = active;
    for tile_index in 0..(DIMENSION / 4) {
        let base = tile_index * 4;
        let values = tile(packed, bits, centroids, base);
        for ((&is_active, &scale), (output, is_finite)) in active
            .iter()
            .zip(&scales)
            .zip(outputs.iter_mut().zip(finite.iter_mut()))
        {
            if is_active {
                for (target, value) in output[base..base + 4].iter_mut().zip(values) {
                    *target += scale * value;
                    *is_finite &= target.is_finite();
                }
            }
        }
    }
    finite
}

#[expect(
    clippy::suboptimal_flops,
    reason = "Value accumulation intentionally retains separate binary32 multiply/add rounding."
)]
fn portable_accumulate_group_pair<const G: usize>(
    packed: &[u8],
    bits: u8,
    centroids: &[f32; 16],
    scales: [[f32; G]; 2],
    active: [[bool; G]; 2],
    outputs: &mut [[[f32; DIMENSION]; G]; 2],
) -> ([bool; G], [bool; G]) {
    let mut finite = active;
    for tile_index in 0..(DIMENSION / 4) {
        let base = tile_index * 4;
        let values = tile(packed, bits, centroids, base);
        for token in 0..2 {
            for ((&is_active, &scale), (output, is_finite)) in active[token]
                .iter()
                .zip(&scales[token])
                .zip(outputs[token].iter_mut().zip(finite[token].iter_mut()))
            {
                if is_active {
                    for (target, value) in output[base..base + 4].iter_mut().zip(values) {
                        *target += scale * value;
                        *is_finite &= target.is_finite();
                    }
                }
            }
        }
    }
    finite.into()
}

fn portable_accumulate_rows_group<const G: usize>(
    packed_rows: &[u8],
    bits: u8,
    centroids: &[f32; 16],
    scales: &[[f32; G]],
    outputs: &mut [[f32; DIMENSION]; G],
) -> bool {
    let row_bytes = DIMENSION * usize::from(bits) / 8;
    for (row, &row_scales) in packed_rows.chunks_exact(row_bytes).zip(scales) {
        let ok = portable_accumulate_group(row, bits, centroids, row_scales, [true; G], outputs);
        if !ok.iter().all(|&head_ok| head_ok) {
            return false;
        }
    }
    true
}

fn portable_accumulate_rows_group_pair<const G: usize>(
    packed_rows: &[u8],
    bits: u8,
    centroids: &[f32; 16],
    scales0: &[[f32; G]],
    scales1: &[[f32; G]],
    outputs: &mut [[[f32; DIMENSION]; G]; 2],
) -> bool {
    let row_bytes = DIMENSION * usize::from(bits) / 8;
    for ((row, &row_scales0), &row_scales1) in packed_rows
        .chunks_exact(row_bytes)
        .zip(scales0)
        .zip(scales1)
    {
        let (ok0, ok1) = portable_accumulate_group_pair(
            row,
            bits,
            centroids,
            [row_scales0, row_scales1],
            [[true; G]; 2],
            outputs,
        );
        if !ok0.iter().chain(ok1.iter()).all(|&head_ok| head_ok) {
            return false;
        }
    }
    true
}

fn valid_strided_code_span(
    packed_rows: &[u8],
    row_stride: usize,
    code_offset: usize,
    code_bytes: usize,
    rows: usize,
) -> bool {
    let Some(code_end) = code_offset.checked_add(code_bytes) else {
        return false;
    };
    if row_stride < code_end {
        return false;
    }
    rows.checked_mul(row_stride) == Some(packed_rows.len())
}

fn valid_strided_record_span(span: StridedRecordSpan<'_>, code_bytes: usize) -> bool {
    let Some(scale_end) = span.scale_offset.checked_add(size_of::<f32>()) else {
        return false;
    };
    span.row_stride >= scale_end
        && valid_strided_code_span(
            span.packed_rows,
            span.row_stride,
            span.code_offset,
            code_bytes,
            span.rows,
        )
}

fn total_valid_record_spans(spans: &[StridedRecordSpan<'_>], code_bytes: usize) -> Option<usize> {
    let mut total = 0_usize;
    for &span in spans {
        if !valid_strided_record_span(span, code_bytes) {
            return None;
        }
        total = total.checked_add(span.rows)?;
    }
    Some(total)
}

#[inline]
const fn read_inline_scale(row: &[u8], scale_offset: usize) -> f32 {
    f32::from_le_bytes([
        row[scale_offset],
        row[scale_offset + 1],
        row[scale_offset + 2],
        row[scale_offset + 3],
    ])
}

fn valid_slice_weighted_scales<const G: usize>(
    row_scales: &[f32],
    score_rows: &[&[f32]; G],
) -> bool {
    for (r, &row_scale) in row_scales.iter().enumerate() {
        if !row_scale.is_finite() {
            return false;
        }
        for weights in score_rows {
            let weight = weights[r];
            if !weight.is_finite() || !(weight * row_scale).is_finite() {
                return false;
            }
        }
    }
    true
}

fn valid_span_weighted_scales<const G: usize>(
    spans: &[StridedRecordSpan<'_>],
    score_rows: &[&[f32]; G],
) -> bool {
    let mut token_base = 0_usize;
    for &span in spans {
        for (r, row) in span.packed_rows.chunks_exact(span.row_stride).enumerate() {
            let row_scale = read_inline_scale(row, span.scale_offset);
            if !row_scale.is_finite() {
                return false;
            }
            let token = token_base + r;
            for weights in score_rows {
                let weight = weights[token];
                if !weight.is_finite() || !(weight * row_scale).is_finite() {
                    return false;
                }
            }
        }
        token_base += span.rows;
    }
    true
}

trait RowScaleReader: Copy {
    fn row_scale(self, row: &[u8], row_idx: usize) -> f32;
    fn inline_scale_offset(self) -> Option<usize>;
}

#[derive(Clone, Copy)]
struct SliceScaleReader<'a>(&'a [f32]);

impl RowScaleReader for SliceScaleReader<'_> {
    #[inline]
    fn row_scale(self, _row: &[u8], row_idx: usize) -> f32 {
        self.0[row_idx]
    }

    #[inline]
    fn inline_scale_offset(self) -> Option<usize> {
        None
    }
}

#[derive(Clone, Copy)]
struct InlineScaleReader(usize);

impl RowScaleReader for InlineScaleReader {
    #[inline]
    fn row_scale(self, row: &[u8], _row_idx: usize) -> f32 {
        read_inline_scale(row, self.0)
    }

    #[inline]
    fn inline_scale_offset(self) -> Option<usize> {
        Some(self.0)
    }
}

const STRIDED_SCORE_BATCH_ROWS: usize = 4;

fn stage_strided_scores<const G: usize>(
    dots: [f64; G],
    row_scale: f32,
    attn_scale: f32,
    staged: &mut [f32; G],
) -> bool {
    for (output, dot) in staged.iter_mut().zip(dots) {
        let Some(unscaled) = finite_binary32(dot) else {
            return false;
        };
        let scaled = unscaled * row_scale;
        if !scaled.is_finite() {
            return false;
        }
        *output = scaled * attn_scale;
    }
    true
}

fn publish_strided_scores<const G: usize>(
    out: &mut [&mut [f32]; G],
    row: usize,
    scores: &[f32; G],
) {
    for (head, score) in out.iter_mut().zip(scores) {
        head[row] = *score;
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "Shared portable reference mirrors the native strided scoring kernel."
)]
fn portable_score_strided_group_with_scales<const G: usize, S: RowScaleReader>(
    packed_rows: &[u8],
    row_stride: usize,
    code_offset: usize,
    scale_reader: S,
    attn_scale: f32,
    bits: u8,
    centroids: &[f32; 16],
    queries: &[&[f32; DIMENSION]; G],
    out: &mut [&mut [f32]; G],
) -> bool {
    let code_bytes = DIMENSION * usize::from(bits) / 8;
    let batch_rows = if G == 6 { STRIDED_SCORE_BATCH_ROWS } else { 1 };
    for (batch, block) in packed_rows
        .chunks(row_stride.saturating_mul(batch_rows))
        .enumerate()
    {
        let start = batch * batch_rows;
        let len = block.len() / row_stride;
        let mut staged = [[0.0; G]; STRIDED_SCORE_BATCH_ROWS];
        for (index, row) in block.chunks_exact(row_stride).enumerate() {
            let row_scale = scale_reader.row_scale(row, start + index);
            if row_scale == 0.0 {
                staged[index].fill(0.0 * attn_scale);
                continue;
            }
            let codes = &row[code_offset..code_offset + code_bytes];
            let dots = portable_dot_group(codes, bits, centroids, queries);
            if !stage_strided_scores(dots, row_scale, attn_scale, &mut staged[index]) {
                return false;
            }
        }
        for (offset, scores) in staged[..len].iter().enumerate() {
            publish_strided_scores(out, start + offset, scores);
        }
    }
    true
}

#[expect(
    clippy::too_many_arguments,
    reason = "Portable strided group scorer retains explicit slice, stride, and scale parameters."
)]
fn portable_score_strided_rows_group<const G: usize>(
    packed_rows: &[u8],
    row_stride: usize,
    code_offset: usize,
    scales: &[f32],
    attn_scale: f32,
    bits: u8,
    centroids: &[f32; 16],
    queries: &[&[f32; DIMENSION]; G],
    out: &mut [&mut [f32]; G],
) -> bool {
    portable_score_strided_group_with_scales(
        packed_rows,
        row_stride,
        code_offset,
        SliceScaleReader(scales),
        attn_scale,
        bits,
        centroids,
        queries,
        out,
    )
}

fn portable_score_strided_records_group<const G: usize>(
    span: StridedRecordSpan<'_>,
    attn_scale: f32,
    bits: u8,
    centroids: &[f32; 16],
    queries: &[&[f32; DIMENSION]; G],
    out: &mut [&mut [f32]; G],
) -> bool {
    portable_score_strided_group_with_scales(
        span.packed_rows,
        span.row_stride,
        span.code_offset,
        InlineScaleReader(span.scale_offset),
        attn_scale,
        bits,
        centroids,
        queries,
        out,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "Shared portable reference mirrors the native strided pair scoring kernel."
)]
fn portable_score_strided_pair_with_scales<const G: usize, S: RowScaleReader>(
    packed_rows: &[u8],
    row_stride: usize,
    code_offset: usize,
    scale_reader: S,
    attn_scales: [f32; 2],
    bits: u8,
    centroids: &[f32; 16],
    queries: &[[&[f32; DIMENSION]; G]; 2],
    out0: &mut [&mut [f32]; G],
    out1: &mut [&mut [f32]; G],
) -> bool {
    let code_bytes = DIMENSION * usize::from(bits) / 8;
    let batch_rows = if G == 6 { STRIDED_SCORE_BATCH_ROWS } else { 1 };
    for (batch, block) in packed_rows
        .chunks(row_stride.saturating_mul(batch_rows))
        .enumerate()
    {
        let start = batch * batch_rows;
        let len = block.len() / row_stride;
        let mut staged = [[[0.0; G]; 2]; STRIDED_SCORE_BATCH_ROWS];
        for (index, row) in block.chunks_exact(row_stride).enumerate() {
            let row_scale = scale_reader.row_scale(row, start + index);
            if row_scale == 0.0 {
                staged[index][0].fill(0.0 * attn_scales[0]);
                staged[index][1].fill(0.0 * attn_scales[1]);
                continue;
            }
            let codes = &row[code_offset..code_offset + code_bytes];
            let (dots0, dots1) =
                portable_dot_group_pair(codes, bits, centroids, &queries[0], &queries[1]);
            if !stage_strided_scores(dots0, row_scale, attn_scales[0], &mut staged[index][0])
                || !stage_strided_scores(dots1, row_scale, attn_scales[1], &mut staged[index][1])
            {
                return false;
            }
        }
        for (offset, scores) in staged[..len].iter().enumerate() {
            publish_strided_scores(out0, start + offset, &scores[0]);
            publish_strided_scores(out1, start + offset, &scores[1]);
        }
    }
    true
}

#[expect(
    clippy::too_many_arguments,
    reason = "Portable strided pair scorer retains explicit slice, stride, and scale parameters."
)]
fn portable_score_strided_rows_pair<const G: usize>(
    packed_rows: &[u8],
    row_stride: usize,
    code_offset: usize,
    scales: &[f32],
    attn_scales: [f32; 2],
    bits: u8,
    centroids: &[f32; 16],
    queries: &[[&[f32; DIMENSION]; G]; 2],
    out0: &mut [&mut [f32]; G],
    out1: &mut [&mut [f32]; G],
) -> bool {
    portable_score_strided_pair_with_scales(
        packed_rows,
        row_stride,
        code_offset,
        SliceScaleReader(scales),
        attn_scales,
        bits,
        centroids,
        queries,
        out0,
        out1,
    )
}

fn portable_score_strided_records_pair<const G: usize>(
    span: StridedRecordSpan<'_>,
    attn_scales: [f32; 2],
    bits: u8,
    centroids: &[f32; 16],
    queries: &[[&[f32; DIMENSION]; G]; 2],
    out0: &mut [&mut [f32]; G],
    out1: &mut [&mut [f32]; G],
) -> bool {
    portable_score_strided_pair_with_scales(
        span.packed_rows,
        span.row_stride,
        span.code_offset,
        InlineScaleReader(span.scale_offset),
        attn_scales,
        bits,
        centroids,
        queries,
        out0,
        out1,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "Portable strided group accumulator mirrors the native kernel."
)]
fn portable_accumulate_strided_rows_group<const G: usize>(
    packed_rows: &[u8],
    row_stride: usize,
    code_offset: usize,
    row_scales: &[f32],
    score_rows: [&[f32]; G],
    bits: u8,
    centroids: &[f32; 16],
    outputs: &mut [[f32; DIMENSION]; G],
) -> bool {
    let code_bytes = DIMENSION * usize::from(bits) / 8;
    for (r, (row, &row_scale)) in packed_rows
        .chunks_exact(row_stride)
        .zip(row_scales)
        .enumerate()
    {
        let codes = &row[code_offset..code_offset + code_bytes];
        let weighted: [f32; G] = std::array::from_fn(|head| score_rows[head][r] * row_scale);
        let ok = portable_accumulate_group(codes, bits, centroids, weighted, [true; G], outputs);
        if !ok.iter().all(|&head_ok| head_ok) {
            return false;
        }
    }
    true
}

fn portable_accumulate_strided_record_spans_group<const G: usize>(
    spans: &[StridedRecordSpan<'_>],
    score_rows: [&[f32]; G],
    bits: u8,
    centroids: &[f32; 16],
    outputs: &mut [[f32; DIMENSION]; G],
) -> bool {
    let code_bytes = DIMENSION * usize::from(bits) / 8;
    let mut token_base = 0_usize;
    for &span in spans {
        for (r, row) in span.packed_rows.chunks_exact(span.row_stride).enumerate() {
            let row_scale = read_inline_scale(row, span.scale_offset);
            let codes = &row[span.code_offset..span.code_offset + code_bytes];
            let token = token_base + r;
            let weighted: [f32; G] =
                std::array::from_fn(|head| score_rows[head][token] * row_scale);
            let ok =
                portable_accumulate_group(codes, bits, centroids, weighted, [true; G], outputs);
            if !ok.iter().all(|&head_ok| head_ok) {
                return false;
            }
        }
        token_base += span.rows;
    }
    true
}

#[expect(
    clippy::too_many_arguments,
    reason = "Portable strided pair accumulator mirrors the native kernel."
)]
fn portable_accumulate_strided_rows_pair<const G: usize>(
    packed_rows: &[u8],
    row_stride: usize,
    code_offset: usize,
    row_scales: &[f32],
    score_rows0: [&[f32]; G],
    score_rows1: [&[f32]; G],
    bits: u8,
    centroids: &[f32; 16],
    outputs: &mut [[[f32; DIMENSION]; G]; 2],
) -> bool {
    let code_bytes = DIMENSION * usize::from(bits) / 8;
    for (r, (row, &row_scale)) in packed_rows
        .chunks_exact(row_stride)
        .zip(row_scales)
        .enumerate()
    {
        let codes = &row[code_offset..code_offset + code_bytes];
        let w0: [f32; G] = std::array::from_fn(|head| score_rows0[head][r] * row_scale);
        let w1: [f32; G] = std::array::from_fn(|head| score_rows1[head][r] * row_scale);
        let (ok0, ok1) = portable_accumulate_group_pair(
            codes,
            bits,
            centroids,
            [w0, w1],
            [[true; G]; 2],
            outputs,
        );
        if !ok0.iter().chain(ok1.iter()).all(|&head_ok| head_ok) {
            return false;
        }
    }
    true
}

fn portable_accumulate_strided_record_spans_pair<const G: usize>(
    spans: &[StridedRecordSpan<'_>],
    score_rows0: [&[f32]; G],
    score_rows1: [&[f32]; G],
    bits: u8,
    centroids: &[f32; 16],
    outputs: &mut [[[f32; DIMENSION]; G]; 2],
) -> bool {
    let code_bytes = DIMENSION * usize::from(bits) / 8;
    let mut token_base = 0_usize;
    for &span in spans {
        for (r, row) in span.packed_rows.chunks_exact(span.row_stride).enumerate() {
            let row_scale = read_inline_scale(row, span.scale_offset);
            let codes = &row[span.code_offset..span.code_offset + code_bytes];
            let token = token_base + r;
            let w0: [f32; G] = std::array::from_fn(|head| score_rows0[head][token] * row_scale);
            let w1: [f32; G] = std::array::from_fn(|head| score_rows1[head][token] * row_scale);
            let (ok0, ok1) = portable_accumulate_group_pair(
                codes,
                bits,
                centroids,
                [w0, w1],
                [[true; G]; 2],
                outputs,
            );
            if !ok0.iter().chain(ok1.iter()).all(|&head_ok| head_ok) {
                return false;
            }
        }
        token_base += span.rows;
    }
    true
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::as_conversions,
    reason = "Binary64 division is rounded once to binary32 and its finite range is checked immediately."
)]
fn portable_normalize(values: &mut [f32; DIMENSION], scale: f32) -> bool {
    let mut staged = [0.0_f32; DIMENSION];
    let scale_f64 = f64::from(scale);
    for (dst, &value) in staged.iter_mut().zip(values.iter()) {
        if !value.is_finite() {
            return false;
        }
        let normalized = (f64::from(value) / scale_f64) as f32;
        if !normalized.is_finite() {
            return false;
        }
        *dst = normalized;
    }
    *values = staged;
    true
}

fn portable_quantize_pack(
    values: &[f32; DIMENSION],
    bits: u8,
    centroids: &[f32; 16],
    packed: &mut [u8],
) -> bool {
    if !values.iter().all(|value| value.is_finite()) {
        return false;
    }
    let levels = 1_u8 << bits;
    packed.fill(0);
    for (index, &value) in values.iter().enumerate() {
        let mut best_code = 0_u8;
        let mut best_dist = (value - centroids[0]).abs();
        for candidate in 1..levels {
            let dist = (value - centroids[usize::from(candidate)]).abs();
            if dist < best_dist {
                best_code = candidate;
                best_dist = dist;
            }
        }
        let offset = index * usize::from(bits);
        let byte = offset / 8;
        let shift = offset % 8;
        packed[byte] |= best_code << shift;
        if shift + usize::from(bits) > 8 {
            packed[byte + 1] |= best_code >> (8 - shift);
        }
    }
    true
}

fn portable_unpack_codes(packed: &[u8], bits: u8, out: &mut [u8; DIMENSION]) {
    let bits_usize = usize::from(bits);
    let mask = (1_u16 << bits) - 1;
    for (index, dst) in out.iter_mut().enumerate() {
        let bit = index * bits_usize;
        let byte = bit / 8;
        let shift = bit % 8;
        let low = u16::from(packed[byte]);
        let high = if shift + bits_usize > 8 {
            u16::from(packed[byte + 1]) << 8
        } else {
            0
        };
        let code = ((low | high) >> shift) & mask;
        *dst = u8::try_from(code).unwrap_or(0);
    }
}

fn portable_pack_codes(unpacked: &[u8; DIMENSION], bits: u8, packed: &mut [u8]) {
    let bits_usize = usize::from(bits);
    packed.fill(0);
    for (index, &code) in unpacked.iter().enumerate() {
        let offset = index * bits_usize;
        let byte = offset / 8;
        let shift = offset % 8;
        packed[byte] |= code << shift;
        if shift + bits_usize > 8 {
            packed[byte + 1] |= code >> (8 - shift);
        }
    }
}

fn portable_reconstruction_deltas(
    targets: &[f64; DIMENSION],
    unpacked_codes: &[u8; DIMENSION],
    centroids: &[f32; 16],
    scale: f32,
    deltas: &mut [f64; DIMENSION],
) -> bool {
    let mut staged = [0.0_f64; DIMENSION];
    for ((dst, &target), &code) in staged
        .iter_mut()
        .zip(targets.iter())
        .zip(unpacked_codes.iter())
    {
        let reconstructed = scale * centroids[usize::from(code)];
        if !reconstructed.is_finite() {
            return false;
        }
        *dst = target - f64::from(reconstructed);
    }
    *deltas = staged;
    true
}

fn portable_ordered_reconstruction_error(
    targets: &[f64; DIMENSION],
    unpacked_codes: &[u8; DIMENSION],
    reconstructed: &[f32; 16],
) -> Option<f64> {
    let mut error = 0.0;
    for (&target, &code) in targets.iter().zip(unpacked_codes) {
        let delta = target - f64::from(*reconstructed.get(usize::from(code))?);
        error = delta.mul_add(delta, error);
    }
    error.is_finite().then_some(error)
}

#[expect(
    clippy::float_cmp,
    reason = "Exact rounded-distance equality identifies the codec's first-code tie plateau."
)]
fn portable_nearest_ordered(value: f32, centroids: &[f32; 16], levels: u8) -> u8 {
    let mut low = 0_u8;
    let mut high = levels;
    while low < high {
        let middle = u8::midpoint(low, high);
        if centroids[usize::from(middle)] < value {
            low = middle + 1;
        } else {
            high = middle;
        }
    }
    let upper = low;
    let mut code = upper.saturating_sub(1);
    let mut distance = (value - centroids[usize::from(code)]).abs();
    if upper < levels {
        let upper_distance = (value - centroids[usize::from(upper)]).abs();
        if upper_distance < distance {
            code = upper;
            distance = upper_distance;
        }
    }
    if code > 0 && (value - centroids[usize::from(code - 1)]).abs() == distance {
        low = 0;
        high = code;
        while low < high {
            let middle = u8::midpoint(low, high);
            if (value - centroids[usize::from(middle)]).abs() > distance {
                low = middle + 1;
            } else {
                high = middle;
            }
        }
        code = low;
    }
    code
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::as_conversions,
    reason = "Binary64 division is rounded once to binary32 and its finite range is checked immediately."
)]
fn portable_rescale_and_quantize_ordered(
    targets: &[f64; DIMENSION],
    scale: f32,
    bits: u8,
    centroids: &[f32; 16],
    out_codes: &mut [u8; DIMENSION],
) -> bool {
    let levels = 1_u8 << bits;
    let ascending = centroids[..usize::from(levels)]
        .windows(2)
        .all(|pair| pair[0] < pair[1]);
    let scale_f64 = f64::from(scale);
    let mut staged = [0_u8; DIMENSION];
    for (dst, &target) in staged.iter_mut().zip(targets.iter()) {
        let rescaled = (target / scale_f64) as f32;
        if !rescaled.is_finite() {
            return false;
        }
        let code = if ascending {
            portable_nearest_ordered(rescaled, centroids, levels)
        } else {
            let mut best_code = 0_u8;
            let mut best_dist = (rescaled - centroids[0]).abs();
            for candidate in 1..levels {
                let dist = (rescaled - centroids[usize::from(candidate)]).abs();
                if dist < best_dist {
                    best_code = candidate;
                    best_dist = dist;
                }
            }
            best_code
        };
        if !(scale * centroids[usize::from(code)]).is_finite() {
            return false;
        }
        *dst = code;
    }
    *out_codes = staged;
    true
}

fn butterfly(values: &mut [f32; DIMENSION], half: usize) {
    for block in values.chunks_exact_mut(half * 2) {
        let (left, right) = block.split_at_mut(half);
        for (left, right) in left.iter_mut().zip(right) {
            let a = *left;
            let b = *right;
            *left = a + b;
            *right = a - b;
        }
    }
}

fn portable_hadamard(values: &mut [f32; DIMENSION]) {
    let mut half = 1;
    while half < DIMENSION {
        butterfly(values, half);
        half *= 2;
    }
    for value in values {
        *value *= 0.0625;
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(
    unsafe_code,
    reason = "Private baseline-NEON intrinsics use checked fixed-size tiles behind runtime detection and failure-atomic safe public APIs."
)]
mod native {
    use core::arch::aarch64::{
        float32x4_t, float64x2_t, int32x4_t, uint8x16_t, uint8x16x2_t, uint8x16x4_t, uint32x4_t,
        vabdq_f32, vabsq_f32, vaddq_f32, vaddq_u32, vaddvq_u32, vandq_u8, vandq_u32, vbslq_f32,
        vbslq_u32, vceqq_f32, vcgeq_f32, vcgtq_u32, vcleq_f32, vcltq_f32, vcltq_u32, vcombine_u16,
        vcvt_f32_f64, vcvt_f64_f32, vcvt_high_f32_f64, vcvt_high_f64_f32, vdivq_f32, vdivq_f64,
        vdupq_laneq_f32, vdupq_laneq_f64, vdupq_n_f32, vdupq_n_f64, vdupq_n_u8, vdupq_n_u32,
        vdupq_n_u64, veorq_u32, vfmaq_f64, vget_high_u16, vget_low_f32, vget_low_u16,
        vgetq_lane_f64, vld1_u8, vld1q_f32, vld1q_f64, vld1q_s32, vld1q_u8, vld1q_u8_x2,
        vld1q_u8_x4, vld3q_u8, vld4q_f32, vld4q_u8, vmaxq_u8, vmaxq_u32, vmaxvq_u8, vmaxvq_u32,
        vminq_u32, vminvq_u32, vmovl_u8, vmovl_u16, vmulq_f32, vmulq_f64, vmulq_u32, vorrq_u8,
        vorrq_u32, vqmovn_u16, vqmovn_u32, vqsubq_u32, vqtbl1q_u8, vqtbl2q_u8, vqtbl4q_u8,
        vreinterpretq_f32_u8, vreinterpretq_f32_u32, vreinterpretq_u8_u16, vreinterpretq_u8_u32,
        vreinterpretq_u8_u64, vreinterpretq_u16_u8, vreinterpretq_u32_f32, vreinterpretq_u32_u8,
        vshlq_n_u8, vshlq_n_u32, vshlq_u32, vshrq_n_u8, vsliq_n_u8, vst1_u8, vst1q_f32, vst1q_f64,
        vst1q_u8, vsubq_f32, vsubq_f64, vuzp1q_u8, vuzp2q_u8, vzip1q_f32, vzip1q_u8, vzip1q_u16,
        vzip1q_u32, vzip2q_f32, vzip2q_u8, vzip2q_u16, vzip2q_u32,
    };

    use super::{
        DIMENSION, InlineScaleReader, RowScaleReader, STRIDED_SCORE_BATCH_ROWS, SliceScaleReader,
        StridedRecordSpan, publish_strided_scores,
    };

    const TILE_OFFSETS: [u8; 16] = [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3];
    const THREE_BIT_UNPACK_SHIFTS_LO: [i32; 4] = [0, -3, -6, -9];
    const THREE_BIT_UNPACK_SHIFTS_HI: [i32; 4] = [-12, -15, -18, -21];
    const THREE_BIT_PACK_SHIFTS_LO: [i32; 4] = [0, 3, 6, 9];
    const THREE_BIT_PACK_SHIFTS_HI: [i32; 4] = [12, 15, 18, 21];
    const FOUR_BIT_PACK_SHIFTS_LO: [i32; 4] = [0, 4, 8, 12];
    const FOUR_BIT_PACK_SHIFTS_HI: [i32; 4] = [16, 20, 24, 28];

    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    #[inline]
    fn prefetch_l1(ptr: *const u8) {
        // SAFETY: `prfm pldl1keep` is a non-faulting architectural read prefetch hint.
        unsafe {
            core::arch::asm!(
                "prfm pldl1keep, [{ptr}]",
                ptr = in(reg) ptr,
                options(nostack, readonly, preserves_flags),
            );
        }
    }

    #[cfg(not(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    )))]
    #[inline]
    const fn prefetch_l1(_ptr: *const u8) {}

    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    #[inline]
    fn prefetch_strided_record_lines(
        packed_rows: &[u8],
        pf_row_off: usize,
        scale_offset: Option<usize>,
        code_offset: usize,
        code_bytes: usize,
    ) {
        if let Some(scale_off) = scale_offset {
            prefetch_l1(packed_rows[pf_row_off + scale_off..].as_ptr());
        }
        let pf_off = pf_row_off + code_offset;
        prefetch_l1(packed_rows[pf_off..].as_ptr());
        prefetch_l1(packed_rows[pf_off + 64..].as_ptr());
        if code_bytes == 128 {
            prefetch_l1(packed_rows[pf_off + 124..].as_ptr());
        }
    }

    #[cfg(not(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    )))]
    #[inline]
    const fn prefetch_strided_record_lines(
        _packed_rows: &[u8],
        _pf_row_off: usize,
        _scale_offset: Option<usize>,
        _code_offset: usize,
        _code_bytes: usize,
    ) {
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn codebook_bytes(centroids: &[f32; 16]) -> uint8x16x4_t {
        // SAFETY: sixteen initialized binary32 centroids occupy exactly the
        // sixty-four bytes required by the four unaligned vector loads.
        unsafe { vld1q_u8_x4(centroids.as_ptr().cast()) }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn codebook_bytes_3(centroids: &[f32; 16]) -> uint8x16x2_t {
        // SAFETY: the first eight initialized binary32 centroids occupy thirty-two
        // bytes required by the two unaligned vector loads.
        unsafe { vld1q_u8_x2(centroids.as_ptr().cast()) }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn tile_offsets() -> uint8x16_t {
        // SAFETY: TILE_OFFSETS is a static sixteen-byte array.
        unsafe { vld1q_u8(TILE_OFFSETS.as_ptr()) }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn expand_4bit_16(
        scaled_codes: uint8x16_t,
        table: uint8x16x4_t,
        offsets: uint8x16_t,
    ) -> [float32x4_t; 4] {
        let dup_lo = vzip1q_u8(scaled_codes, scaled_codes);
        let dup_hi = vzip2q_u8(scaled_codes, scaled_codes);
        [
            vreinterpretq_f32_u8(vqtbl4q_u8(
                table,
                vorrq_u8(vzip1q_u8(dup_lo, dup_lo), offsets),
            )),
            vreinterpretq_f32_u8(vqtbl4q_u8(
                table,
                vorrq_u8(vzip2q_u8(dup_lo, dup_lo), offsets),
            )),
            vreinterpretq_f32_u8(vqtbl4q_u8(
                table,
                vorrq_u8(vzip1q_u8(dup_hi, dup_hi), offsets),
            )),
            vreinterpretq_f32_u8(vqtbl4q_u8(
                table,
                vorrq_u8(vzip2q_u8(dup_hi, dup_hi), offsets),
            )),
        ]
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn unpack_4bit_32(
        chunk: &[u8; 16],
        table: uint8x16x4_t,
        mask_3c: uint8x16_t,
        offsets: uint8x16_t,
    ) -> [float32x4_t; 8] {
        // SAFETY: chunk is a sixteen-byte array slice covering one NEON load.
        let packed_bytes = unsafe { vld1q_u8(chunk.as_ptr()) };
        let low_codes = vandq_u8(vshlq_n_u8::<2>(packed_bytes), mask_3c);
        let high_codes = vandq_u8(vshrq_n_u8::<2>(packed_bytes), mask_3c);
        let first_16 = expand_4bit_16(vzip1q_u8(low_codes, high_codes), table, offsets);
        let second_16 = expand_4bit_16(vzip2q_u8(low_codes, high_codes), table, offsets);
        [
            first_16[0],
            first_16[1],
            first_16[2],
            first_16[3],
            second_16[0],
            second_16[1],
            second_16[2],
            second_16[3],
        ]
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn unpack_3bit_128(chunk: &[u8; 48], mask_1c: uint8x16_t) -> [[uint8x16_t; 2]; 4] {
        // SAFETY: chunk is a forty-eight-byte array covering sixteen 3-byte tuples.
        let tuples = unsafe { vld3q_u8(chunk.as_ptr()) };
        let byte0 = tuples.0;
        let byte1 = tuples.1;
        let byte2 = tuples.2;

        let c0 = vandq_u8(vshlq_n_u8::<2>(byte0), mask_1c);
        let c1 = vandq_u8(vshrq_n_u8::<1>(byte0), mask_1c);
        let c2 = vandq_u8(vsliq_n_u8::<4>(vshrq_n_u8::<4>(byte0), byte1), mask_1c);
        let c3 = vandq_u8(vshlq_n_u8::<1>(byte1), mask_1c);
        let c4 = vandq_u8(vshrq_n_u8::<2>(byte1), mask_1c);
        let c5 = vandq_u8(vsliq_n_u8::<3>(vshrq_n_u8::<5>(byte1), byte2), mask_1c);
        let c6 = vandq_u8(byte2, mask_1c);
        let c7 = vandq_u8(vshrq_n_u8::<3>(byte2), mask_1c);

        let p01_lo = vreinterpretq_u16_u8(vzip1q_u8(c0, c1));
        let p01_hi = vreinterpretq_u16_u8(vzip2q_u8(c0, c1));
        let p23_lo = vreinterpretq_u16_u8(vzip1q_u8(c2, c3));
        let p23_hi = vreinterpretq_u16_u8(vzip2q_u8(c2, c3));
        let p45_lo = vreinterpretq_u16_u8(vzip1q_u8(c4, c5));
        let p45_hi = vreinterpretq_u16_u8(vzip2q_u8(c4, c5));
        let p67_lo = vreinterpretq_u16_u8(vzip1q_u8(c6, c7));
        let p67_hi = vreinterpretq_u16_u8(vzip2q_u8(c6, c7));

        [
            [
                vreinterpretq_u8_u16(vzip1q_u16(p01_lo, p23_lo)),
                vreinterpretq_u8_u16(vzip1q_u16(p45_lo, p67_lo)),
            ],
            [
                vreinterpretq_u8_u16(vzip2q_u16(p01_lo, p23_lo)),
                vreinterpretq_u8_u16(vzip2q_u16(p45_lo, p67_lo)),
            ],
            [
                vreinterpretq_u8_u16(vzip1q_u16(p01_hi, p23_hi)),
                vreinterpretq_u8_u16(vzip1q_u16(p45_hi, p67_hi)),
            ],
            [
                vreinterpretq_u8_u16(vzip2q_u16(p01_hi, p23_hi)),
                vreinterpretq_u8_u16(vzip2q_u16(p45_hi, p67_hi)),
            ],
        ]
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn expand_3bit_32(
        pair: [uint8x16_t; 2],
        table: uint8x16x2_t,
        offsets: uint8x16_t,
    ) -> [float32x4_t; 8] {
        let low_dup0 = vzip1q_u8(pair[0], pair[0]);
        let high_dup0 = vzip1q_u8(pair[1], pair[1]);
        let low_dup1 = vzip2q_u8(pair[0], pair[0]);
        let high_dup1 = vzip2q_u8(pair[1], pair[1]);
        [
            vreinterpretq_f32_u8(vqtbl2q_u8(
                table,
                vorrq_u8(vzip1q_u8(low_dup0, low_dup0), offsets),
            )),
            vreinterpretq_f32_u8(vqtbl2q_u8(
                table,
                vorrq_u8(vzip1q_u8(high_dup0, high_dup0), offsets),
            )),
            vreinterpretq_f32_u8(vqtbl2q_u8(
                table,
                vorrq_u8(vzip2q_u8(low_dup0, low_dup0), offsets),
            )),
            vreinterpretq_f32_u8(vqtbl2q_u8(
                table,
                vorrq_u8(vzip2q_u8(high_dup0, high_dup0), offsets),
            )),
            vreinterpretq_f32_u8(vqtbl2q_u8(
                table,
                vorrq_u8(vzip1q_u8(low_dup1, low_dup1), offsets),
            )),
            vreinterpretq_f32_u8(vqtbl2q_u8(
                table,
                vorrq_u8(vzip1q_u8(high_dup1, high_dup1), offsets),
            )),
            vreinterpretq_f32_u8(vqtbl2q_u8(
                table,
                vorrq_u8(vzip2q_u8(low_dup1, low_dup1), offsets),
            )),
            vreinterpretq_f32_u8(vqtbl2q_u8(
                table,
                vorrq_u8(vzip2q_u8(high_dup1, high_dup1), offsets),
            )),
        ]
    }

    #[cfg(test)]
    #[inline]
    #[target_feature(enable = "neon")]
    fn decode_row<const BITS: u8>(
        packed: &[u8],
        centroids: &[f32; 16],
        out: &mut [f32; DIMENSION],
    ) {
        let offsets = tile_offsets();
        if BITS == 4 {
            let table = codebook_bytes(centroids);
            let mask_3c = vdupq_n_u8(0x3c);
            for (chunk, dst) in packed
                .as_chunks::<16>()
                .0
                .iter()
                .zip(out.as_chunks_mut::<32>().0)
            {
                let tiles = unpack_4bit_32(chunk, table, mask_3c, offsets);
                for (tile, out_quad) in tiles.into_iter().zip(dst.as_chunks_mut::<4>().0) {
                    // SAFETY: out_quad is a unique four-element slice in out.
                    unsafe { vst1q_f32(out_quad.as_mut_ptr(), tile) };
                }
            }
        } else {
            let table = codebook_bytes_3(centroids);
            let mask_1c = vdupq_n_u8(0x1c);
            for (chunk, dst) in packed
                .as_chunks::<48>()
                .0
                .iter()
                .zip(out.as_chunks_mut::<128>().0)
            {
                let pairs = unpack_3bit_128(chunk, mask_1c);
                for (pair, sub_dst) in pairs.into_iter().zip(dst.as_chunks_mut::<32>().0) {
                    let tiles = expand_3bit_32(pair, table, offsets);
                    for (tile, out_quad) in tiles.into_iter().zip(sub_dst.as_chunks_mut::<4>().0) {
                        // SAFETY: out_quad is a unique four-element slice in out.
                        unsafe { vst1q_f32(out_quad.as_mut_ptr(), tile) };
                    }
                }
            }
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn dot_tile_group<const G: usize>(
        values: float32x4_t,
        base: usize,
        queries: &[&[f32; DIMENSION]; G],
        low_sums: &mut [float64x2_t; G],
        high_sums: &mut [float64x2_t; G],
    ) {
        let values_low = vcvt_f64_f32(vget_low_f32(values));
        let values_high = vcvt_high_f64_f32(values);
        for head in 0..G {
            // SAFETY: callers only pass base offsets where base + 4 <= DIMENSION.
            let query = unsafe { vld1q_f32(queries[head][base..].as_ptr()) };
            low_sums[head] = vfmaq_f64(
                low_sums[head],
                values_low,
                vcvt_f64_f32(vget_low_f32(query)),
            );
            high_sums[head] = vfmaq_f64(high_sums[head], values_high, vcvt_high_f64_f32(query));
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn finish_dot_group<const G: usize>(
        low_sums: &[float64x2_t; G],
        high_sums: &[float64x2_t; G],
    ) -> [f64; G] {
        std::array::from_fn(|head| {
            let mut low = [0.0; 2];
            let mut high = [0.0; 2];
            // SAFETY: low is a unique initialized two-element output array.
            unsafe { vst1q_f64(low.as_mut_ptr(), low_sums[head]) };
            // SAFETY: high is a disjoint unique two-element output array.
            unsafe { vst1q_f64(high.as_mut_ptr(), high_sums[head]) };
            super::reduce([low[0], low[1], high[0], high[1]])
        })
    }

    pub(super) fn dot(
        packed: &[u8],
        bits: u8,
        centroids: &[f32; 16],
        query: &[f32; DIMENSION],
    ) -> f64 {
        dot_group(packed, bits, centroids, &[query])[0]
    }

    pub(super) fn dot_group<const G: usize>(
        packed: &[u8],
        bits: u8,
        centroids: &[f32; 16],
        queries: &[&[f32; DIMENSION]; G],
    ) -> [f64; G] {
        if bits == 4 {
            // SAFETY: the safe public caller proves baseline NEON at runtime and
            // validates exactly 256 four-bit codes and finite fixed-array inputs.
            unsafe { dot_group_neon::<4, G>(packed, centroids, queries) }
        } else {
            // SAFETY: the same caller admits only three- or four-bit codes;
            // this branch has exactly 256 three-bit codes and detected NEON.
            unsafe { dot_group_neon::<3, G>(packed, centroids, queries) }
        }
    }

    #[target_feature(enable = "neon")]
    fn dot_group_neon<const BITS: u8, const G: usize>(
        packed: &[u8],
        centroids: &[f32; 16],
        queries: &[&[f32; DIMENSION]; G],
    ) -> [f64; G] {
        let mut low_sums: [_; G] = std::array::from_fn(|_| vdupq_n_f64(0.0));
        let mut high_sums: [_; G] = std::array::from_fn(|_| vdupq_n_f64(0.0));
        let offsets = tile_offsets();
        if BITS == 4 {
            let table = codebook_bytes(centroids);
            let mask_3c = vdupq_n_u8(0x3c);
            for (chunk_idx, chunk) in packed.as_chunks::<16>().0.iter().take(8).enumerate() {
                let tiles = unpack_4bit_32(chunk, table, mask_3c, offsets);
                let chunk_base = chunk_idx * 32;
                for (tile_idx, values) in tiles.into_iter().enumerate() {
                    dot_tile_group(
                        values,
                        chunk_base + tile_idx * 4,
                        queries,
                        &mut low_sums,
                        &mut high_sums,
                    );
                }
            }
        } else {
            let table = codebook_bytes_3(centroids);
            let mask_1c = vdupq_n_u8(0x1c);
            for (chunk_idx, chunk) in packed.as_chunks::<48>().0.iter().take(2).enumerate() {
                let pairs = unpack_3bit_128(chunk, mask_1c);
                let chunk_base = chunk_idx * 128;
                for (pair_idx, pair) in pairs.into_iter().enumerate() {
                    let tiles = expand_3bit_32(pair, table, offsets);
                    let pair_base = chunk_base + pair_idx * 32;
                    for (tile_idx, values) in tiles.into_iter().enumerate() {
                        dot_tile_group(
                            values,
                            pair_base + tile_idx * 4,
                            queries,
                            &mut low_sums,
                            &mut high_sums,
                        );
                    }
                }
            }
        }
        finish_dot_group(&low_sums, &high_sums)
    }

    pub(super) fn dot_group_pair<const G: usize>(
        packed: &[u8],
        bits: u8,
        centroids: &[f32; 16],
        first_queries: &[&[f32; DIMENSION]; G],
        second_queries: &[&[f32; DIMENSION]; G],
    ) -> ([f64; G], [f64; G]) {
        if bits == 4 {
            // SAFETY: caller detects NEON and validates 256 four-bit codes and queries.
            unsafe { dot_group_pair_neon::<4, G>(packed, centroids, first_queries, second_queries) }
        } else {
            // SAFETY: caller detects NEON and validates 256 three-bit codes and queries.
            unsafe { dot_group_pair_neon::<3, G>(packed, centroids, first_queries, second_queries) }
        }
    }

    #[target_feature(enable = "neon")]
    fn dot_group_pair_neon<const BITS: u8, const G: usize>(
        packed: &[u8],
        centroids: &[f32; 16],
        first_queries: &[&[f32; DIMENSION]; G],
        second_queries: &[&[f32; DIMENSION]; G],
    ) -> ([f64; G], [f64; G]) {
        let mut low0: [_; G] = std::array::from_fn(|_| vdupq_n_f64(0.0));
        let mut high0: [_; G] = std::array::from_fn(|_| vdupq_n_f64(0.0));
        let mut low1: [_; G] = std::array::from_fn(|_| vdupq_n_f64(0.0));
        let mut high1: [_; G] = std::array::from_fn(|_| vdupq_n_f64(0.0));
        let offsets = tile_offsets();
        if BITS == 4 {
            let table = codebook_bytes(centroids);
            let mask_3c = vdupq_n_u8(0x3c);
            for (chunk_idx, chunk) in packed.as_chunks::<16>().0.iter().take(8).enumerate() {
                let tiles = unpack_4bit_32(chunk, table, mask_3c, offsets);
                let chunk_base = chunk_idx * 32;
                for (tile_idx, values) in tiles.into_iter().enumerate() {
                    let base = chunk_base + tile_idx * 4;
                    dot_tile_group(values, base, first_queries, &mut low0, &mut high0);
                    dot_tile_group(values, base, second_queries, &mut low1, &mut high1);
                }
            }
        } else {
            let table = codebook_bytes_3(centroids);
            let mask_1c = vdupq_n_u8(0x1c);
            for (chunk_idx, chunk) in packed.as_chunks::<48>().0.iter().take(2).enumerate() {
                let pairs = unpack_3bit_128(chunk, mask_1c);
                let chunk_base = chunk_idx * 128;
                for (pair_idx, pair) in pairs.into_iter().enumerate() {
                    let tiles = expand_3bit_32(pair, table, offsets);
                    let pair_base = chunk_base + pair_idx * 32;
                    for (tile_idx, values) in tiles.into_iter().enumerate() {
                        let base = pair_base + tile_idx * 4;
                        dot_tile_group(values, base, first_queries, &mut low0, &mut high0);
                        dot_tile_group(values, base, second_queries, &mut low1, &mut high1);
                    }
                }
            }
        }
        (
            finish_dot_group(&low0, &high0),
            finish_dot_group(&low1, &high1),
        )
    }

    #[derive(Clone, Copy)]
    struct FourBitTables {
        planes: uint8x16x4_t,
    }

    // The K4 and V4 scanners retain a transposed codebook. Each table holds
    // one byte of all 16 floats. Nibbles index each plane directly, avoiding
    // four-byte index replication and four-register TBLs in the row loops.
    #[inline]
    #[target_feature(enable = "neon")]
    fn four_bit_tables(centroids: &[f32; 16]) -> FourBitTables {
        // SAFETY: sixteen initialized f32s provide all 64 bytes read by LD4.
        let planes = unsafe { vld4q_u8(centroids.as_ptr().cast()) };
        FourBitTables { planes }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn lookup_4bit_16(codes: uint8x16_t, tables: FourBitTables) -> [float32x4_t; 4] {
        let bytes0 = vqtbl1q_u8(tables.planes.0, codes);
        let bytes1 = vqtbl1q_u8(tables.planes.1, codes);
        let bytes2 = vqtbl1q_u8(tables.planes.2, codes);
        let bytes3 = vqtbl1q_u8(tables.planes.3, codes);
        let low0 = vreinterpretq_u16_u8(vzip1q_u8(bytes0, bytes1));
        let high0 = vreinterpretq_u16_u8(vzip1q_u8(bytes2, bytes3));
        let low1 = vreinterpretq_u16_u8(vzip2q_u8(bytes0, bytes1));
        let high1 = vreinterpretq_u16_u8(vzip2q_u8(bytes2, bytes3));
        [
            vreinterpretq_f32_u8(vreinterpretq_u8_u16(vzip1q_u16(low0, high0))),
            vreinterpretq_f32_u8(vreinterpretq_u8_u16(vzip2q_u16(low0, high0))),
            vreinterpretq_f32_u8(vreinterpretq_u8_u16(vzip1q_u16(low1, high1))),
            vreinterpretq_f32_u8(vreinterpretq_u8_u16(vzip2q_u16(low1, high1))),
        ]
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn lookup_4bit_32(chunk: &[u8; 16], tables: FourBitTables) -> [float32x4_t; 8] {
        // SAFETY: the fixed-size input contains a full unaligned vector.
        let packed = unsafe { vld1q_u8(chunk.as_ptr()) };
        let low = vandq_u8(packed, vdupq_n_u8(15));
        let high = vshrq_n_u8::<4>(packed);
        let first = lookup_4bit_16(vzip1q_u8(low, high), tables);
        let second = lookup_4bit_16(vzip2q_u8(low, high), tables);
        [
            first[0], first[1], first[2], first[3], second[0], second[1], second[2], second[3],
        ]
    }

    #[derive(Clone, Copy)]
    struct ThreeBitTables {
        table: uint8x16x2_t,
        mask_1c: uint8x16_t,
        offsets: uint8x16_t,
    }

    #[derive(Clone, Copy)]
    struct ThreeBitStripTables {
        table: uint8x16x2_t,
        sh_lo: int32x4_t,
        sh_hi: int32x4_t,
        mask_7: uint32x4_t,
        mul_04: uint32x4_t,
        offsets: uint8x16_t,
    }

    pub(super) struct GroupScanCache<const G: usize> {
        widened: [[[float64x2_t; 2]; G]; 64],
        tables4: Option<FourBitTables>,
        tables3: Option<ThreeBitTables>,
        strip_tables3: Option<ThreeBitStripTables>,
    }

    pub(super) struct PairScanCache<const G: usize> {
        widened0: [[[float64x2_t; 2]; G]; 64],
        widened1: [[[float64x2_t; 2]; G]; 64],
        tables4: Option<FourBitTables>,
        tables3: Option<ThreeBitTables>,
        strip_tables3: Option<ThreeBitStripTables>,
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn build_score_tables<const BITS: u8>(
        centroids: &[f32; 16],
    ) -> (Option<FourBitTables>, Option<ThreeBitTables>) {
        let offsets = tile_offsets();
        let tables4 = (BITS == 4).then(|| four_bit_tables(centroids));
        let tables3 = (BITS == 3).then(|| ThreeBitTables {
            table: codebook_bytes_3(centroids),
            mask_1c: vdupq_n_u8(0x1c),
            offsets,
        });
        (tables4, tables3)
    }

    pub(super) fn prepare_group_scan_cache<const G: usize>(
        bits: u8,
        centroids: &[f32; 16],
        queries: &[&[f32; DIMENSION]; G],
    ) -> GroupScanCache<G> {
        if bits == 4 {
            // SAFETY: caller verified NEON at runtime and finite fixed-size inputs.
            unsafe { prepare_group_scan_cache_neon::<4, G>(centroids, queries) }
        } else {
            // SAFETY: caller verified NEON at runtime and finite fixed-size inputs.
            unsafe { prepare_group_scan_cache_neon::<3, G>(centroids, queries) }
        }
    }

    #[target_feature(enable = "neon")]
    fn prepare_group_scan_cache_neon<const BITS: u8, const G: usize>(
        centroids: &[f32; 16],
        queries: &[&[f32; DIMENSION]; G],
    ) -> GroupScanCache<G> {
        let (tables4, tables3) = build_score_tables::<BITS>(centroids);
        let (_, strip_tables3) = build_strip_tables::<BITS>(centroids);
        GroupScanCache {
            widened: widen_queries(queries),
            tables4,
            tables3,
            strip_tables3,
        }
    }

    pub(super) fn prepare_pair_scan_cache<const G: usize>(
        bits: u8,
        centroids: &[f32; 16],
        first_queries: &[&[f32; DIMENSION]; G],
        second_queries: &[&[f32; DIMENSION]; G],
    ) -> PairScanCache<G> {
        if bits == 4 {
            // SAFETY: caller verified NEON at runtime and finite fixed-size inputs.
            unsafe {
                prepare_pair_scan_cache_neon::<4, G>(centroids, first_queries, second_queries)
            }
        } else {
            // SAFETY: caller verified NEON at runtime and finite fixed-size inputs.
            unsafe {
                prepare_pair_scan_cache_neon::<3, G>(centroids, first_queries, second_queries)
            }
        }
    }

    #[target_feature(enable = "neon")]
    fn prepare_pair_scan_cache_neon<const BITS: u8, const G: usize>(
        centroids: &[f32; 16],
        first_queries: &[&[f32; DIMENSION]; G],
        second_queries: &[&[f32; DIMENSION]; G],
    ) -> PairScanCache<G> {
        let (tables4, tables3) = build_score_tables::<BITS>(centroids);
        let (_, strip_tables3) = build_strip_tables::<BITS>(centroids);
        PairScanCache {
            widened0: widen_queries(first_queries),
            widened1: widen_queries(second_queries),
            tables4,
            tables3,
            strip_tables3,
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn widen_queries<const G: usize>(
        queries: &[&[f32; DIMENSION]; G],
    ) -> [[[float64x2_t; 2]; G]; 64] {
        std::array::from_fn(|tile| {
            let base = tile * 4;
            std::array::from_fn(|head| {
                // SAFETY: tile < 64 guarantees base + 4 <= DIMENSION.
                let query = unsafe { vld1q_f32(queries[head][base..].as_ptr()) };
                [vcvt_f64_f32(vget_low_f32(query)), vcvt_high_f64_f32(query)]
            })
        })
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn dot_tile_widened<const G: usize, const H: usize>(
        values: float32x4_t,
        widened_tile: &[[float64x2_t; 2]; G],
        head_start: usize,
        low_sums: &mut [float64x2_t; H],
        high_sums: &mut [float64x2_t; H],
    ) {
        let values_low = vcvt_f64_f32(vget_low_f32(values));
        let values_high = vcvt_high_f64_f32(values);
        for h in 0..H {
            let [q_lo, q_hi] = widened_tile[head_start + h];
            low_sums[h] = vfmaq_f64(low_sums[h], values_low, q_lo);
            high_sums[h] = vfmaq_f64(high_sums[h], values_high, q_hi);
        }
    }

    enum ScoreOutputTarget<'a, 'b, const G: usize> {
        // A single current key returns independent dots. Leave binary32
        // rounding and per-head overflow rejection to the scanner.
        Current(&'a mut [f64; G]),
        RowMajor(&'a mut [[f32; G]]),
        HeadMajor {
            out: &'a mut [&'b mut [f32]; G],
            row_indices: &'a [usize],
            row_scales: &'a [f32],
            attn_scale: f32,
        },
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn reduce_pair_lane(low: float64x2_t, high: float64x2_t) -> f64 {
        let mut lo_arr = [0.0; 2];
        let mut hi_arr = [0.0; 2];
        // SAFETY: lo_arr is a unique initialized two-element output array.
        unsafe { vst1q_f64(lo_arr.as_mut_ptr(), low) };
        // SAFETY: hi_arr is a disjoint unique two-element output array.
        unsafe { vst1q_f64(hi_arr.as_mut_ptr(), high) };
        super::reduce([lo_arr[0], lo_arr[1], hi_arr[0], hi_arr[1]])
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn store_reduced_rows<const G: usize, const R: usize, const H: usize>(
        low_sums: &[[float64x2_t; H]; R],
        high_sums: &[[float64x2_t; H]; R],
        head_start: usize,
        target: &mut ScoreOutputTarget<'_, '_, G>,
    ) -> bool {
        match target {
            ScoreOutputTarget::Current(out) => {
                debug_assert_eq!(R, 1);
                for h in 0..H {
                    out[head_start + h] = reduce_pair_lane(low_sums[0][h], high_sums[0][h]);
                }
            }
            ScoreOutputTarget::RowMajor(out) => {
                for r in 0..R {
                    for h in 0..H {
                        let Some(val) = super::finite_binary32(reduce_pair_lane(
                            low_sums[r][h],
                            high_sums[r][h],
                        )) else {
                            return false;
                        };
                        out[r][head_start + h] = val;
                    }
                }
            }
            ScoreOutputTarget::HeadMajor {
                out,
                row_indices,
                row_scales,
                attn_scale,
            } => {
                for r in 0..R {
                    let row_idx = row_indices[r];
                    let row_scale = row_scales[r];
                    for h in 0..H {
                        let Some(unscaled) = super::finite_binary32(reduce_pair_lane(
                            low_sums[r][h],
                            high_sums[r][h],
                        )) else {
                            return false;
                        };
                        let scaled = unscaled * row_scale;
                        if !scaled.is_finite() {
                            return false;
                        }
                        out[head_start + h][row_idx] = scaled * *attn_scale;
                    }
                }
            }
        }
        true
    }

    #[target_feature(enable = "neon")]
    fn score_rows_chunk_4bit<const G: usize, const R: usize, const H: usize>(
        rows: [&[u8]; R],
        tables: FourBitTables,
        widened: &[[[float64x2_t; 2]; G]; 64],
        head_start: usize,
        target: &mut ScoreOutputTarget<'_, '_, G>,
    ) -> bool {
        let mut low_sums = [[vdupq_n_f64(0.0); H]; R];
        let mut high_sums = [[vdupq_n_f64(0.0); H]; R];
        // For two and four active keys, consume corresponding 16-channel
        // strips together. The same two widened query vectors feed both
        // rows. Keep each row's four binary64 lanes in channel order.
        if R.is_multiple_of(2) {
            for (pair, &[first, second]) in rows.as_chunks::<2>().0.iter().enumerate() {
                let left = pair * 2;
                let right = left + 1;
                for ((a, b), query) in first
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .zip(second.as_chunks::<8>().0)
                    .zip(widened.as_chunks::<4>().0)
                {
                    let first = unpack_4bit_16(a, tables);
                    let second = unpack_4bit_16(b, tables);
                    for ((a, b), tile) in first.into_iter().zip(second).zip(query) {
                        let a_low = vcvt_f64_f32(vget_low_f32(a));
                        let a_high = vcvt_high_f64_f32(a);
                        let b_low = vcvt_f64_f32(vget_low_f32(b));
                        let b_high = vcvt_high_f64_f32(b);
                        for h in 0..H {
                            let [lo, hi] = tile[head_start + h];
                            low_sums[left][h] = vfmaq_f64(low_sums[left][h], a_low, lo);
                            low_sums[right][h] = vfmaq_f64(low_sums[right][h], b_low, lo);
                            high_sums[left][h] = vfmaq_f64(high_sums[left][h], a_high, hi);
                            high_sums[right][h] = vfmaq_f64(high_sums[right][h], b_high, hi);
                        }
                    }
                }
            }
            return store_reduced_rows(&low_sums, &high_sums, head_start, target);
        }
        for chunk_idx in 0..8 {
            let tile_base = chunk_idx * 8;
            for r in 0..R {
                let chunk = &rows[r].as_chunks::<16>().0[chunk_idx];
                for (tile_idx, values) in lookup_4bit_32(chunk, tables).into_iter().enumerate() {
                    dot_tile_widened(
                        values,
                        &widened[tile_base + tile_idx],
                        head_start,
                        &mut low_sums[r],
                        &mut high_sums[r],
                    );
                }
            }
        }
        store_reduced_rows(&low_sums, &high_sums, head_start, target)
    }

    #[target_feature(enable = "neon")]
    fn score_rows_chunk_3bit<const G: usize, const R: usize, const H: usize>(
        rows: [&[u8]; R],
        tables: ThreeBitTables,
        widened: &[[[float64x2_t; 2]; G]; 64],
        head_start: usize,
        target: &mut ScoreOutputTarget<'_, '_, G>,
    ) -> bool {
        let mut low_sums = [[vdupq_n_f64(0.0); H]; R];
        let mut high_sums = [[vdupq_n_f64(0.0); H]; R];
        for chunk_idx in 0..2 {
            let chunk_base = chunk_idx * 32;
            for r in 0..R {
                let chunk_arr = &rows[r].as_chunks::<48>().0[chunk_idx];
                let pairs = unpack_3bit_128(chunk_arr, tables.mask_1c);
                for (pair_idx, pair) in pairs.into_iter().enumerate() {
                    let tiles = expand_3bit_32(pair, tables.table, tables.offsets);
                    let pair_base = chunk_base + pair_idx * 8;
                    for (tile_idx, values) in tiles.into_iter().enumerate() {
                        dot_tile_widened(
                            values,
                            &widened[pair_base + tile_idx],
                            head_start,
                            &mut low_sums[r],
                            &mut high_sums[r],
                        );
                    }
                }
            }
        }
        store_reduced_rows(&low_sums, &high_sums, head_start, target)
    }

    #[target_feature(enable = "neon")]
    fn score_rows_for_head_range<const BITS: u8, const G: usize, const R: usize, const H: usize>(
        rows: [&[u8]; R],
        tables4: Option<FourBitTables>,
        tables3: Option<ThreeBitTables>,
        widened: &[[[float64x2_t; 2]; G]; 64],
        head_start: usize,
        target: &mut ScoreOutputTarget<'_, '_, G>,
    ) -> bool {
        if BITS == 4 {
            let Some(tables) = tables4 else {
                return false;
            };
            score_rows_chunk_4bit::<G, R, H>(rows, tables, widened, head_start, target)
        } else {
            let Some(tables) = tables3 else {
                return false;
            };
            score_rows_chunk_3bit::<G, R, H>(rows, tables, widened, head_start, target)
        }
    }

    #[target_feature(enable = "neon")]
    fn score_rows_dispatch_heads<const BITS: u8, const G: usize, const R: usize>(
        rows: [&[u8]; R],
        tables4: Option<FourBitTables>,
        tables3: Option<ThreeBitTables>,
        widened: &[[[float64x2_t; 2]; G]; 64],
        target: &mut ScoreOutputTarget<'_, '_, G>,
    ) -> bool {
        let max_h = if R == 1 {
            6
        } else if G <= 4 {
            G
        } else {
            3
        };
        let mut head_start = 0_usize;
        while head_start < G {
            let rem = G - head_start;
            let step = rem.min(max_h);
            let ok = match step {
                1 => score_rows_for_head_range::<BITS, G, R, 1>(
                    rows, tables4, tables3, widened, head_start, target,
                ),
                2 => score_rows_for_head_range::<BITS, G, R, 2>(
                    rows, tables4, tables3, widened, head_start, target,
                ),
                3 => score_rows_for_head_range::<BITS, G, R, 3>(
                    rows, tables4, tables3, widened, head_start, target,
                ),
                4 => score_rows_for_head_range::<BITS, G, R, 4>(
                    rows, tables4, tables3, widened, head_start, target,
                ),
                5 => score_rows_for_head_range::<BITS, G, R, 5>(
                    rows, tables4, tables3, widened, head_start, target,
                ),
                _ => score_rows_for_head_range::<BITS, G, R, 6>(
                    rows, tables4, tables3, widened, head_start, target,
                ),
            };
            if !ok {
                return false;
            }
            head_start += step;
        }
        true
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn dot_tile_widened_pair<const G: usize>(
        values: float32x4_t,
        widened0_tile: &[[float64x2_t; 2]; G],
        widened1_tile: &[[float64x2_t; 2]; G],
        low0: &mut [float64x2_t; G],
        high0: &mut [float64x2_t; G],
        low1: &mut [float64x2_t; G],
        high1: &mut [float64x2_t; G],
    ) {
        let values_low = vcvt_f64_f32(vget_low_f32(values));
        let values_high = vcvt_high_f64_f32(values);
        for head in 0..G {
            let [q0_lo, q0_hi] = widened0_tile[head];
            low0[head] = vfmaq_f64(low0[head], values_low, q0_lo);
            high0[head] = vfmaq_f64(high0[head], values_high, q0_hi);
            let [q1_lo, q1_hi] = widened1_tile[head];
            low1[head] = vfmaq_f64(low1[head], values_low, q1_lo);
            high1[head] = vfmaq_f64(high1[head], values_high, q1_hi);
        }
    }

    #[target_feature(enable = "neon")]
    fn score_row_pair_direct<const BITS: u8, const G: usize>(
        row: &[u8],
        tables4: Option<FourBitTables>,
        tables3: Option<ThreeBitTables>,
        widened0: &[[[float64x2_t; 2]; G]; 64],
        widened1: &[[[float64x2_t; 2]; G]; 64],
        target0: &mut ScoreOutputTarget<'_, '_, G>,
        target1: &mut ScoreOutputTarget<'_, '_, G>,
    ) -> bool {
        let mut low0 = [vdupq_n_f64(0.0); G];
        let mut high0 = [vdupq_n_f64(0.0); G];
        let mut low1 = [vdupq_n_f64(0.0); G];
        let mut high1 = [vdupq_n_f64(0.0); G];
        if BITS == 4 {
            let Some(tables) = tables4 else {
                return false;
            };
            for (chunk_idx, chunk) in row.as_chunks::<16>().0.iter().take(8).enumerate() {
                for (tile_idx, values) in lookup_4bit_32(chunk, tables).into_iter().enumerate() {
                    let tile = chunk_idx * 8 + tile_idx;
                    dot_tile_widened_pair(
                        values,
                        &widened0[tile],
                        &widened1[tile],
                        &mut low0,
                        &mut high0,
                        &mut low1,
                        &mut high1,
                    );
                }
            }
        } else {
            let Some(tables) = tables3 else {
                return false;
            };
            for (chunk_idx, chunk_arr) in row.as_chunks::<48>().0.iter().take(2).enumerate() {
                let chunk_base = chunk_idx * 32;
                let pairs = unpack_3bit_128(chunk_arr, tables.mask_1c);
                for (pair_idx, pair) in pairs.into_iter().enumerate() {
                    let tiles = expand_3bit_32(pair, tables.table, tables.offsets);
                    let pair_base = chunk_base + pair_idx * 8;
                    for (tile_idx, values) in tiles.into_iter().enumerate() {
                        let tile = pair_base + tile_idx;
                        dot_tile_widened_pair(
                            values,
                            &widened0[tile],
                            &widened1[tile],
                            &mut low0,
                            &mut high0,
                            &mut low1,
                            &mut high1,
                        );
                    }
                }
            }
        }
        store_reduced_rows(&[low0], &[high0], 0, target0)
            && store_reduced_rows(&[low1], &[high1], 0, target1)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn decode_row_tiles<const BITS: u8>(
        row: &[u8],
        tables4: Option<FourBitTables>,
        tables3: Option<ThreeBitTables>,
        decoded: &mut [float32x4_t; 64],
    ) -> bool {
        if BITS == 4 {
            let Some(tables) = tables4 else {
                return false;
            };
            for (chunk, target) in row
                .as_chunks::<16>()
                .0
                .iter()
                .zip(decoded.as_chunks_mut::<8>().0)
            {
                *target = lookup_4bit_32(chunk, tables);
            }
        } else {
            let Some(tables) = tables3 else {
                return false;
            };
            for (chunk_idx, chunk_arr) in row.as_chunks::<48>().0.iter().take(2).enumerate() {
                let chunk_base = chunk_idx * 32;
                let pairs = unpack_3bit_128(chunk_arr, tables.mask_1c);
                for (pair_idx, pair) in pairs.into_iter().enumerate() {
                    let tiles = expand_3bit_32(pair, tables.table, tables.offsets);
                    let pair_base = chunk_base + pair_idx * 8;
                    for (tile_idx, values) in tiles.into_iter().enumerate() {
                        decoded[pair_base + tile_idx] = values;
                    }
                }
            }
        }
        true
    }

    #[target_feature(enable = "neon")]
    fn score_decoded_row_for_head_range<const G: usize, const H: usize>(
        decoded: &[float32x4_t; 64],
        widened: &[[[float64x2_t; 2]; G]; 64],
        head_start: usize,
        target: &mut ScoreOutputTarget<'_, '_, G>,
    ) -> bool {
        let mut low_sums = [vdupq_n_f64(0.0); H];
        let mut high_sums = [vdupq_n_f64(0.0); H];
        for (tile_idx, &values) in decoded.iter().enumerate() {
            dot_tile_widened(
                values,
                &widened[tile_idx],
                head_start,
                &mut low_sums,
                &mut high_sums,
            );
        }
        store_reduced_rows(&[low_sums], &[high_sums], head_start, target)
    }

    #[target_feature(enable = "neon")]
    fn score_decoded_row<const G: usize>(
        decoded: &[float32x4_t; 64],
        widened: &[[[float64x2_t; 2]; G]; 64],
        target: &mut ScoreOutputTarget<'_, '_, G>,
    ) -> bool {
        let mut head_start = 0_usize;
        while head_start < G {
            let step = (G - head_start).min(6);
            let ok = match step {
                1 => score_decoded_row_for_head_range::<G, 1>(decoded, widened, head_start, target),
                2 => score_decoded_row_for_head_range::<G, 2>(decoded, widened, head_start, target),
                3 => score_decoded_row_for_head_range::<G, 3>(decoded, widened, head_start, target),
                4 => score_decoded_row_for_head_range::<G, 4>(decoded, widened, head_start, target),
                5 => score_decoded_row_for_head_range::<G, 5>(decoded, widened, head_start, target),
                _ => score_decoded_row_for_head_range::<G, 6>(decoded, widened, head_start, target),
            };
            if !ok {
                return false;
            }
            head_start += step;
        }
        true
    }

    #[target_feature(enable = "neon")]
    fn score_rows_batched<const BITS: u8, const G: usize, const R: usize>(
        packed_rows: &[u8],
        tables4: Option<FourBitTables>,
        tables3: Option<ThreeBitTables>,
        widened: &[[[float64x2_t; 2]; G]; 64],
        out: &mut [[f32; G]],
    ) -> bool {
        let row_bytes = if BITS == 4 { 128 } else { 96 };
        let batch_bytes = R * row_bytes;
        let pf_batches = if R == 1 { 4 } else { 2 };
        let mut row_idx = 0_usize;
        let mut batches = packed_rows.chunks_exact(batch_bytes);
        for (batch_idx, chunk) in batches.by_ref().enumerate() {
            let pf_off = (batch_idx + pf_batches) * batch_bytes;
            if pf_off + row_bytes <= packed_rows.len() {
                prefetch_l1(packed_rows[pf_off..].as_ptr());
                prefetch_l1(packed_rows[pf_off + 64..].as_ptr());
            }
            let rows: [&[u8]; R] =
                std::array::from_fn(|r| &chunk[r * row_bytes..(r + 1) * row_bytes]);
            let mut target = ScoreOutputTarget::RowMajor(&mut out[row_idx..row_idx + R]);
            if !score_rows_dispatch_heads::<BITS, G, R>(
                rows,
                tables4,
                tables3,
                widened,
                &mut target,
            ) {
                return false;
            }
            row_idx += R;
        }
        for row in batches.remainder().chunks_exact(row_bytes) {
            let mut target = ScoreOutputTarget::RowMajor(&mut out[row_idx..=row_idx]);
            if !score_rows_dispatch_heads::<BITS, G, 1>(
                [row],
                tables4,
                tables3,
                widened,
                &mut target,
            ) {
                return false;
            }
            row_idx += 1;
        }
        true
    }

    #[target_feature(enable = "neon")]
    fn dot_current_neon<const BITS: u8, const G: usize>(
        packed: &[u8],
        tables4: Option<FourBitTables>,
        tables3: Option<ThreeBitTables>,
        widened: &[[[float64x2_t; 2]; G]; 64],
    ) -> [f64; G] {
        // As in the history scan, widen each decoded four-channel tile
        // once and reuse it across heads. No expanded key row is needed.
        let mut dots = [f64::NAN; G];
        score_rows_for_head_range::<BITS, G, 1, G>(
            [packed],
            tables4,
            tables3,
            widened,
            0,
            &mut ScoreOutputTarget::Current(&mut dots),
        );
        dots
    }

    pub(super) fn dot_group_cached<const G: usize>(
        packed: &[u8],
        bits: u8,
        cache: &GroupScanCache<G>,
    ) -> [f64; G] {
        if bits == 4 {
            // SAFETY: caller verified NEON and cached 4-bit tables/queries with valid 128-byte row.
            unsafe {
                dot_current_neon::<4, G>(packed, cache.tables4, cache.tables3, &cache.widened)
            }
        } else {
            // SAFETY: caller verified NEON and cached 3-bit tables/queries with valid 96-byte row.
            unsafe {
                dot_current_neon::<3, G>(packed, cache.tables4, cache.tables3, &cache.widened)
            }
        }
    }

    #[target_feature(enable = "neon")]
    fn dot_group_pair_cached_neon<const BITS: u8, const G: usize>(
        packed: &[u8],
        cache: &PairScanCache<G>,
    ) -> ([f64; G], [f64; G]) {
        let mut first = [f64::NAN; G];
        let mut second = [f64::NAN; G];
        score_row_pair_direct::<BITS, G>(
            packed,
            cache.tables4,
            cache.tables3,
            &cache.widened0,
            &cache.widened1,
            &mut ScoreOutputTarget::Current(&mut first),
            &mut ScoreOutputTarget::Current(&mut second),
        );
        (first, second)
    }

    pub(super) fn dot_group_pair_cached<const G: usize>(
        packed: &[u8],
        bits: u8,
        cache: &PairScanCache<G>,
    ) -> ([f64; G], [f64; G]) {
        if bits == 4 {
            // SAFETY: caller verified NEON and cached 4-bit tables/queries with valid 128-byte row.
            unsafe { dot_group_pair_cached_neon::<4, G>(packed, cache) }
        } else {
            // SAFETY: caller verified NEON and cached 3-bit tables/queries with valid 96-byte row.
            unsafe { dot_group_pair_cached_neon::<3, G>(packed, cache) }
        }
    }

    pub(super) fn dot_group_pair_second_cached<const G: usize>(
        packed: &[u8],
        bits: u8,
        cache: &PairScanCache<G>,
    ) -> [f64; G] {
        if bits == 4 {
            // SAFETY: caller verified NEON and cached 4-bit tables/queries with valid 128-byte row.
            unsafe {
                dot_current_neon::<4, G>(packed, cache.tables4, cache.tables3, &cache.widened1)
            }
        } else {
            // SAFETY: caller verified NEON and cached 3-bit tables/queries with valid 96-byte row.
            unsafe {
                dot_current_neon::<3, G>(packed, cache.tables4, cache.tables3, &cache.widened1)
            }
        }
    }

    pub(super) fn score_rows_group_cached<const G: usize>(
        packed_rows: &[u8],
        bits: u8,
        cache: &GroupScanCache<G>,
        out: &mut [[f32; G]],
    ) -> bool {
        if bits == 4 {
            // SAFETY: caller detects NEON and validates packed row lengths and finite inputs.
            unsafe { score_rows_group_cached_neon::<4, G>(packed_rows, cache, out) }
        } else {
            // SAFETY: caller detects NEON and validates 3-bit packed row lengths and finite inputs.
            unsafe { score_rows_group_cached_neon::<3, G>(packed_rows, cache, out) }
        }
    }

    #[target_feature(enable = "neon")]
    fn score_rows_group_cached_neon<const BITS: u8, const G: usize>(
        packed_rows: &[u8],
        cache: &GroupScanCache<G>,
        out: &mut [[f32; G]],
    ) -> bool {
        if G <= 2 {
            score_rows_batched::<BITS, G, 4>(
                packed_rows,
                cache.tables4,
                cache.tables3,
                &cache.widened,
                out,
            )
        } else if G <= 4 {
            score_rows_batched::<BITS, G, 2>(
                packed_rows,
                cache.tables4,
                cache.tables3,
                &cache.widened,
                out,
            )
        } else {
            score_rows_batched::<BITS, G, 1>(
                packed_rows,
                cache.tables4,
                cache.tables3,
                &cache.widened,
                out,
            )
        }
    }

    #[target_feature(enable = "neon")]
    #[expect(
        clippy::too_many_arguments,
        reason = "Strided NEON group scorer receives validated row geometry, cached tables, and head-major outputs."
    )]
    fn score_strided_batched<const BITS: u8, const G: usize, const R: usize, S: RowScaleReader>(
        packed_rows: &[u8],
        row_stride: usize,
        code_offset: usize,
        rows: usize,
        scale_reader: S,
        attn_scale: f32,
        cache: &GroupScanCache<G>,
        out: &mut [&mut [f32]; G],
    ) -> bool {
        const LOOKAHEAD: usize = 4;
        let code_bytes = if BITS == 4 { 128 } else { 96 };
        let mut batch_rows: [&[u8]; R] = [&[][..]; R];
        let mut batch_indices = [0_usize; R];
        let mut batch_scales = [0.0_f32; R];
        let mut count = 0_usize;
        for row_idx in 0..rows {
            if row_idx + LOOKAHEAD < rows {
                prefetch_strided_record_lines(
                    packed_rows,
                    (row_idx + LOOKAHEAD) * row_stride,
                    scale_reader.inline_scale_offset(),
                    code_offset,
                    code_bytes,
                );
            }
            let row = &packed_rows[row_idx * row_stride..(row_idx + 1) * row_stride];
            let row_scale = scale_reader.row_scale(row, row_idx);
            if row_scale == 0.0 {
                let zero_scaled = 0.0_f32 * attn_scale;
                for head_out in out.iter_mut() {
                    head_out[row_idx] = zero_scaled;
                }
                continue;
            }
            batch_rows[count] = &row[code_offset..code_offset + code_bytes];
            batch_indices[count] = row_idx;
            batch_scales[count] = row_scale;
            count += 1;
            if count == R {
                let mut target = ScoreOutputTarget::HeadMajor {
                    out,
                    row_indices: &batch_indices,
                    row_scales: &batch_scales,
                    attn_scale,
                };
                if !score_rows_dispatch_heads::<BITS, G, R>(
                    batch_rows,
                    cache.tables4,
                    cache.tables3,
                    &cache.widened,
                    &mut target,
                ) {
                    return false;
                }
                count = 0;
            }
        }
        for i in 0..count {
            let mut target = ScoreOutputTarget::HeadMajor {
                out,
                row_indices: &batch_indices[i..=i],
                row_scales: &batch_scales[i..=i],
                attn_scale,
            };
            if !score_rows_dispatch_heads::<BITS, G, 1>(
                [batch_rows[i]],
                cache.tables4,
                cache.tables3,
                &cache.widened,
                &mut target,
            ) {
                return false;
            }
        }
        true
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn unpack_widen_strip<const BITS: u8, const R: usize>(
        rows: [&[u8]; R],
        byte_off: usize,
        tables4: Option<FourBitTables>,
        tables3: Option<ThreeBitStripTables>,
    ) -> Option<[[[float64x2_t; 2]; 8]; R]> {
        let mut out = [[[vdupq_n_f64(0.0); 2]; 8]; R];
        if BITS == 4 {
            let t4 = tables4?;
            for (row, dst) in rows.iter().zip(out.iter_mut()) {
                let chunk: &[u8; 16] = row.get(byte_off..byte_off + 16)?.try_into().ok()?;
                let tiles = lookup_4bit_32(chunk, t4);
                for (dst_tile, v) in dst.iter_mut().zip(tiles) {
                    *dst_tile = [vcvt_f64_f32(vget_low_f32(v)), vcvt_high_f64_f32(v)];
                }
            }
        } else {
            let t3 = tables3?;
            for (row, dst) in rows.iter().zip(out.iter_mut()) {
                let slice = row.get(byte_off..byte_off + 12)?;
                let first_16 = unpack_3bit_16(&slice[0..6], t3);
                let second_16 = unpack_3bit_16(&slice[6..12], t3);
                let (dst_lo, dst_hi) = dst.split_at_mut(4);
                for (dst_tile, v) in dst_lo.iter_mut().zip(first_16) {
                    *dst_tile = [vcvt_f64_f32(vget_low_f32(v)), vcvt_high_f64_f32(v)];
                }
                for (dst_tile, v) in dst_hi.iter_mut().zip(second_16) {
                    *dst_tile = [vcvt_f64_f32(vget_low_f32(v)), vcvt_high_f64_f32(v)];
                }
            }
        }
        Some(out)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn accumulate_strip_3heads<const G: usize, const R: usize>(
        widened_strip: &[[[float64x2_t; 2]; 8]; R],
        widened_q: &[[[float64x2_t; 2]; G]; 64],
        tile_base: usize,
        head_start: usize,
        low_sums: &mut [[float64x2_t; 3]; R],
        high_sums: &mut [[float64x2_t; 3]; R],
    ) {
        let mut ls = *low_sums;
        let mut hs = *high_sums;
        for tile in 0..8 {
            let q_tile = &widened_q[tile_base + tile];
            let q0_lo = q_tile[head_start][0];
            let q1_lo = q_tile[head_start + 1][0];
            let q2_lo = q_tile[head_start + 2][0];
            for r in 0..R {
                let v_lo = widened_strip[r][tile][0];
                ls[r][0] = vfmaq_f64(ls[r][0], v_lo, q0_lo);
                ls[r][1] = vfmaq_f64(ls[r][1], v_lo, q1_lo);
                ls[r][2] = vfmaq_f64(ls[r][2], v_lo, q2_lo);
            }
            let q0_hi = q_tile[head_start][1];
            let q1_hi = q_tile[head_start + 1][1];
            let q2_hi = q_tile[head_start + 2][1];
            for r in 0..R {
                let v_hi = widened_strip[r][tile][1];
                hs[r][0] = vfmaq_f64(hs[r][0], v_hi, q0_hi);
                hs[r][1] = vfmaq_f64(hs[r][1], v_hi, q1_hi);
                hs[r][2] = vfmaq_f64(hs[r][2], v_hi, q2_hi);
            }
        }
        *low_sums = ls;
        *high_sums = hs;
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn stage_reduced_3heads<const G: usize, const R: usize>(
        low_sums: &[[float64x2_t; 3]; R],
        high_sums: &[[float64x2_t; 3]; R],
        row_scales: &[f32; R],
        attn_scale: f32,
        head_start: usize,
        staged: &mut [[f32; G]; R],
    ) -> bool {
        for r in 0..R {
            let row_scale = row_scales[r];
            for h in 0..3 {
                let Some(unscaled) =
                    super::finite_binary32(reduce_pair_lane(low_sums[r][h], high_sums[r][h]))
                else {
                    return false;
                };
                let scaled = unscaled * row_scale;
                if !scaled.is_finite() {
                    return false;
                }
                staged[r][head_start + h] = scaled * attn_scale;
            }
        }
        true
    }

    #[target_feature(enable = "neon")]
    fn score_strip_batch_group<const BITS: u8, const G: usize, const R: usize>(
        batch_rows: [&[u8]; R],
        batch_indices: [usize; R],
        batch_scales: [f32; R],
        attn_scale: f32,
        cache: &GroupScanCache<G>,
        out: &mut [&mut [f32]; G],
    ) -> bool {
        if G != 6 {
            return false;
        }
        let strip_bytes = if BITS == 4 { 16 } else { 12 };
        let mut low_sums = [[[vdupq_n_f64(0.0); 3]; R]; 2];
        let mut high_sums = [[[vdupq_n_f64(0.0); 3]; R]; 2];
        for strip in 0..8 {
            let Some(widened_strip) = unpack_widen_strip::<BITS, R>(
                batch_rows,
                strip * strip_bytes,
                cache.tables4,
                cache.strip_tables3,
            ) else {
                return false;
            };
            let tile_base = strip * 8;
            accumulate_strip_3heads::<G, R>(
                &widened_strip,
                &cache.widened,
                tile_base,
                0,
                &mut low_sums[0],
                &mut high_sums[0],
            );
            accumulate_strip_3heads::<G, R>(
                &widened_strip,
                &cache.widened,
                tile_base,
                3,
                &mut low_sums[1],
                &mut high_sums[1],
            );
        }
        let mut staged = [[0.0_f32; G]; R];
        if !stage_reduced_3heads::<G, R>(
            &low_sums[0],
            &high_sums[0],
            &batch_scales,
            attn_scale,
            0,
            &mut staged,
        ) || !stage_reduced_3heads::<G, R>(
            &low_sums[1],
            &high_sums[1],
            &batch_scales,
            attn_scale,
            3,
            &mut staged,
        ) {
            return false;
        }
        for (r, &row_idx) in batch_indices.iter().enumerate() {
            for (head_out, &val) in out.iter_mut().zip(&staged[r]) {
                head_out[row_idx] = val;
            }
        }
        true
    }

    struct StridedScoreBatch<'a> {
        codes: [&'a [u8]; STRIDED_SCORE_BATCH_ROWS],
        indices: [usize; STRIDED_SCORE_BATCH_ROWS],
        scales: [f32; STRIDED_SCORE_BATCH_ROWS],
        count: usize,
        zero_mask: u8,
    }

    #[inline]
    fn collect_strided_score_batch<S: RowScaleReader>(
        packed_rows: &[u8],
        row_stride: usize,
        code_offset: usize,
        rows: usize,
        first: usize,
        code_bytes: usize,
        scale_reader: S,
    ) -> Option<StridedScoreBatch<'_>> {
        let mut batch = StridedScoreBatch {
            codes: [&[]; STRIDED_SCORE_BATCH_ROWS],
            indices: [0; STRIDED_SCORE_BATCH_ROWS],
            scales: [0.0; STRIDED_SCORE_BATCH_ROWS],
            count: 0,
            zero_mask: 0,
        };
        for row_idx in first..(first + STRIDED_SCORE_BATCH_ROWS).min(rows) {
            if row_idx + STRIDED_SCORE_BATCH_ROWS < rows {
                prefetch_strided_record_lines(
                    packed_rows,
                    (row_idx + STRIDED_SCORE_BATCH_ROWS) * row_stride,
                    scale_reader.inline_scale_offset(),
                    code_offset,
                    code_bytes,
                );
            }
            let row = &packed_rows[row_idx * row_stride..(row_idx + 1) * row_stride];
            let row_scale = scale_reader.row_scale(row, row_idx);
            if row_scale == 0.0 {
                batch.zero_mask |= 1 << (row_idx - first);
            } else if row_scale.is_finite() {
                batch.codes[batch.count] = &row[code_offset..code_offset + code_bytes];
                batch.indices[batch.count] = row_idx;
                batch.scales[batch.count] = row_scale;
                batch.count += 1;
            } else {
                return None;
            }
        }
        Some(batch)
    }

    #[target_feature(enable = "neon")]
    #[expect(
        clippy::too_many_arguments,
        reason = "Blocked G=6 strip-tiled NEON group scorer receives explicit geometry, cached tables, and head-major outputs."
    )]
    fn score_strided_strip_group<const BITS: u8, const G: usize, S: RowScaleReader>(
        packed_rows: &[u8],
        row_stride: usize,
        code_offset: usize,
        rows: usize,
        scale_reader: S,
        attn_scale: f32,
        cache: &GroupScanCache<G>,
        out: &mut [&mut [f32]; G],
    ) -> bool {
        let code_bytes = if BITS == 4 { 128 } else { 96 };
        for first in (0..rows).step_by(STRIDED_SCORE_BATCH_ROWS) {
            let Some(batch) = collect_strided_score_batch(
                packed_rows,
                row_stride,
                code_offset,
                rows,
                first,
                code_bytes,
                scale_reader,
            ) else {
                return false;
            };
            let StridedScoreBatch {
                codes,
                indices,
                scales,
                count,
                zero_mask,
            } = batch;
            let published = match count {
                0 => true,
                1 => score_strip_batch_group::<BITS, G, 1>(
                    [codes[0]],
                    [indices[0]],
                    [scales[0]],
                    attn_scale,
                    cache,
                    out,
                ),
                2 => score_strip_batch_group::<BITS, G, 2>(
                    [codes[0], codes[1]],
                    [indices[0], indices[1]],
                    [scales[0], scales[1]],
                    attn_scale,
                    cache,
                    out,
                ),
                3 => score_strip_batch_group::<BITS, G, 3>(
                    [codes[0], codes[1], codes[2]],
                    [indices[0], indices[1], indices[2]],
                    [scales[0], scales[1], scales[2]],
                    attn_scale,
                    cache,
                    out,
                ),
                4 => score_strip_batch_group::<BITS, G, 4>(
                    codes, indices, scales, attn_scale, cache, out,
                ),
                _ => unreachable!("strided score batch exceeds its capacity"),
            };
            if !published {
                return false;
            }
            if zero_mask != 0 {
                for offset in 0..STRIDED_SCORE_BATCH_ROWS {
                    if zero_mask & (1 << offset) != 0 {
                        publish_strided_scores(out, first + offset, &[0.0 * attn_scale; G]);
                    }
                }
            }
        }
        true
    }

    #[target_feature(enable = "neon")]
    #[expect(
        clippy::too_many_arguments,
        reason = "Strided NEON group dispatch keeps validated geometry and cached state explicit."
    )]
    fn score_strided_group_neon<const BITS: u8, const G: usize, S: RowScaleReader>(
        packed_rows: &[u8],
        row_stride: usize,
        code_offset: usize,
        rows: usize,
        scale_reader: S,
        attn_scale: f32,
        cache: &GroupScanCache<G>,
        out: &mut [&mut [f32]; G],
    ) -> bool {
        if G == 6 {
            return score_strided_strip_group::<BITS, G, S>(
                packed_rows,
                row_stride,
                code_offset,
                rows,
                scale_reader,
                attn_scale,
                cache,
                out,
            );
        }
        if G <= 2 {
            score_strided_batched::<BITS, G, 4, S>(
                packed_rows,
                row_stride,
                code_offset,
                rows,
                scale_reader,
                attn_scale,
                cache,
                out,
            )
        } else if G <= 4 {
            score_strided_batched::<BITS, G, 2, S>(
                packed_rows,
                row_stride,
                code_offset,
                rows,
                scale_reader,
                attn_scale,
                cache,
                out,
            )
        } else {
            score_strided_batched::<BITS, G, 1, S>(
                packed_rows,
                row_stride,
                code_offset,
                rows,
                scale_reader,
                attn_scale,
                cache,
                out,
            )
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Zero-copy strided NEON entrypoint takes explicit slice, stride, offset, scales, and head-major outputs."
    )]
    pub(super) fn score_strided_rows_group<const G: usize>(
        packed_rows: &[u8],
        row_stride: usize,
        code_offset: usize,
        scales: &[f32],
        attn_scale: f32,
        bits: u8,
        cache: &GroupScanCache<G>,
        out: &mut [&mut [f32]; G],
    ) -> bool {
        let rows = scales.len();
        if bits == 4 {
            // SAFETY: caller verified NEON and validated strided 4-bit row extents.
            unsafe {
                score_strided_group_neon::<4, G, _>(
                    packed_rows,
                    row_stride,
                    code_offset,
                    rows,
                    SliceScaleReader(scales),
                    attn_scale,
                    cache,
                    out,
                )
            }
        } else {
            // SAFETY: caller verified NEON and validated strided 3-bit row extents.
            unsafe {
                score_strided_group_neon::<3, G, _>(
                    packed_rows,
                    row_stride,
                    code_offset,
                    rows,
                    SliceScaleReader(scales),
                    attn_scale,
                    cache,
                    out,
                )
            }
        }
    }

    pub(super) fn score_strided_records_group<const G: usize>(
        span: StridedRecordSpan<'_>,
        attn_scale: f32,
        bits: u8,
        cache: &GroupScanCache<G>,
        out: &mut [&mut [f32]; G],
    ) -> bool {
        if bits == 4 {
            // SAFETY: caller verified NEON and validated strided 4-bit record span extents.
            unsafe {
                score_strided_group_neon::<4, G, _>(
                    span.packed_rows,
                    span.row_stride,
                    span.code_offset,
                    span.rows,
                    InlineScaleReader(span.scale_offset),
                    attn_scale,
                    cache,
                    out,
                )
            }
        } else {
            // SAFETY: caller verified NEON and validated strided 3-bit record span extents.
            unsafe {
                score_strided_group_neon::<3, G, _>(
                    span.packed_rows,
                    span.row_stride,
                    span.code_offset,
                    span.rows,
                    InlineScaleReader(span.scale_offset),
                    attn_scale,
                    cache,
                    out,
                )
            }
        }
    }

    pub(super) fn score_rows_pair_cached<const G: usize>(
        packed_rows: &[u8],
        bits: u8,
        cache: &PairScanCache<G>,
        out0: &mut [[f32; G]],
        out1: &mut [[f32; G]],
    ) -> bool {
        if bits == 4 {
            // SAFETY: caller detects NEON and validates packed row lengths and finite inputs.
            unsafe { score_rows_pair_cached_neon::<4, G>(packed_rows, cache, out0, out1) }
        } else {
            // SAFETY: caller detects NEON and validates 3-bit packed row lengths and finite inputs.
            unsafe { score_rows_pair_cached_neon::<3, G>(packed_rows, cache, out0, out1) }
        }
    }

    #[target_feature(enable = "neon")]
    fn score_rows_pair_cached_neon<const BITS: u8, const G: usize>(
        packed_rows: &[u8],
        cache: &PairScanCache<G>,
        out0: &mut [[f32; G]],
        out1: &mut [[f32; G]],
    ) -> bool {
        let row_bytes = if BITS == 4 { 128 } else { 96 };
        if G <= 3 {
            for (row_idx, ((row, dst0), dst1)) in packed_rows
                .chunks_exact(row_bytes)
                .zip(out0.iter_mut())
                .zip(out1.iter_mut())
                .enumerate()
            {
                let pf_off = (row_idx + 4) * row_bytes;
                if pf_off + row_bytes <= packed_rows.len() {
                    prefetch_l1(packed_rows[pf_off..].as_ptr());
                    prefetch_l1(packed_rows[pf_off + 64..].as_ptr());
                }
                let mut target0 = ScoreOutputTarget::RowMajor(core::slice::from_mut(dst0));
                let mut target1 = ScoreOutputTarget::RowMajor(core::slice::from_mut(dst1));
                if !score_row_pair_direct::<BITS, G>(
                    row,
                    cache.tables4,
                    cache.tables3,
                    &cache.widened0,
                    &cache.widened1,
                    &mut target0,
                    &mut target1,
                ) {
                    return false;
                }
            }
        } else {
            let mut decoded = [vdupq_n_f32(0.0); 64];
            for (row_idx, ((row, dst0), dst1)) in packed_rows
                .chunks_exact(row_bytes)
                .zip(out0.iter_mut())
                .zip(out1.iter_mut())
                .enumerate()
            {
                let pf_off = (row_idx + 4) * row_bytes;
                if pf_off + row_bytes <= packed_rows.len() {
                    prefetch_l1(packed_rows[pf_off..].as_ptr());
                    prefetch_l1(packed_rows[pf_off + 64..].as_ptr());
                }
                if !decode_row_tiles::<BITS>(row, cache.tables4, cache.tables3, &mut decoded) {
                    return false;
                }
                let mut target0 = ScoreOutputTarget::RowMajor(core::slice::from_mut(dst0));
                if !score_decoded_row(&decoded, &cache.widened0, &mut target0) {
                    return false;
                }
                let mut target1 = ScoreOutputTarget::RowMajor(core::slice::from_mut(dst1));
                if !score_decoded_row(&decoded, &cache.widened1, &mut target1) {
                    return false;
                }
            }
        }
        true
    }

    #[target_feature(enable = "neon")]
    fn score_strip_batch_pair<const BITS: u8, const G: usize, const R: usize>(
        batch_rows: [&[u8]; R],
        batch_indices: [usize; R],
        batch_scales: [f32; R],
        attn_scales: [f32; 2],
        cache: &PairScanCache<G>,
        out0: &mut [&mut [f32]; G],
        out1: &mut [&mut [f32]; G],
    ) -> bool {
        if G != 6 {
            return false;
        }
        let strip_bytes = if BITS == 4 { 16 } else { 12 };
        let mut low0 = [[[vdupq_n_f64(0.0); 3]; R]; 2];
        let mut high0 = [[[vdupq_n_f64(0.0); 3]; R]; 2];
        let mut low1 = [[[vdupq_n_f64(0.0); 3]; R]; 2];
        let mut high1 = [[[vdupq_n_f64(0.0); 3]; R]; 2];
        for strip in 0..8 {
            let Some(widened_strip) = unpack_widen_strip::<BITS, R>(
                batch_rows,
                strip * strip_bytes,
                cache.tables4,
                cache.strip_tables3,
            ) else {
                return false;
            };
            let tile_base = strip * 8;
            accumulate_strip_3heads::<G, R>(
                &widened_strip,
                &cache.widened0,
                tile_base,
                0,
                &mut low0[0],
                &mut high0[0],
            );
            accumulate_strip_3heads::<G, R>(
                &widened_strip,
                &cache.widened0,
                tile_base,
                3,
                &mut low0[1],
                &mut high0[1],
            );
            accumulate_strip_3heads::<G, R>(
                &widened_strip,
                &cache.widened1,
                tile_base,
                0,
                &mut low1[0],
                &mut high1[0],
            );
            accumulate_strip_3heads::<G, R>(
                &widened_strip,
                &cache.widened1,
                tile_base,
                3,
                &mut low1[1],
                &mut high1[1],
            );
        }
        let mut staged0 = [[0.0_f32; G]; R];
        let mut staged1 = [[0.0_f32; G]; R];
        if !stage_reduced_3heads::<G, R>(
            &low0[0],
            &high0[0],
            &batch_scales,
            attn_scales[0],
            0,
            &mut staged0,
        ) || !stage_reduced_3heads::<G, R>(
            &low0[1],
            &high0[1],
            &batch_scales,
            attn_scales[0],
            3,
            &mut staged0,
        ) || !stage_reduced_3heads::<G, R>(
            &low1[0],
            &high1[0],
            &batch_scales,
            attn_scales[1],
            0,
            &mut staged1,
        ) || !stage_reduced_3heads::<G, R>(
            &low1[1],
            &high1[1],
            &batch_scales,
            attn_scales[1],
            3,
            &mut staged1,
        ) {
            return false;
        }
        for (r, &row_idx) in batch_indices.iter().enumerate() {
            for (head_out, &val) in out0.iter_mut().zip(&staged0[r]) {
                head_out[row_idx] = val;
            }
            for (head_out, &val) in out1.iter_mut().zip(&staged1[r]) {
                head_out[row_idx] = val;
            }
        }
        true
    }

    #[target_feature(enable = "neon")]
    #[expect(
        clippy::too_many_arguments,
        reason = "Blocked G=6 strip-tiled NEON pair scorer receives explicit geometry, cached tables, and both head-major outputs."
    )]
    fn score_strided_strip_pair<const BITS: u8, const G: usize, S: RowScaleReader>(
        packed_rows: &[u8],
        row_stride: usize,
        code_offset: usize,
        rows: usize,
        scale_reader: S,
        attn_scales: [f32; 2],
        cache: &PairScanCache<G>,
        out0: &mut [&mut [f32]; G],
        out1: &mut [&mut [f32]; G],
    ) -> bool {
        let code_bytes = if BITS == 4 { 128 } else { 96 };
        for first in (0..rows).step_by(STRIDED_SCORE_BATCH_ROWS) {
            let Some(batch) = collect_strided_score_batch(
                packed_rows,
                row_stride,
                code_offset,
                rows,
                first,
                code_bytes,
                scale_reader,
            ) else {
                return false;
            };
            let StridedScoreBatch {
                codes,
                indices,
                scales,
                count,
                zero_mask,
            } = batch;
            let published = match count {
                0 => true,
                1 => score_strip_batch_pair::<BITS, G, 1>(
                    [codes[0]],
                    [indices[0]],
                    [scales[0]],
                    attn_scales,
                    cache,
                    out0,
                    out1,
                ),
                2 => score_strip_batch_pair::<BITS, G, 2>(
                    [codes[0], codes[1]],
                    [indices[0], indices[1]],
                    [scales[0], scales[1]],
                    attn_scales,
                    cache,
                    out0,
                    out1,
                ),
                3 => score_strip_batch_pair::<BITS, G, 3>(
                    [codes[0], codes[1], codes[2]],
                    [indices[0], indices[1], indices[2]],
                    [scales[0], scales[1], scales[2]],
                    attn_scales,
                    cache,
                    out0,
                    out1,
                ),
                4 => score_strip_batch_pair::<BITS, G, 4>(
                    codes,
                    indices,
                    scales,
                    attn_scales,
                    cache,
                    out0,
                    out1,
                ),
                _ => unreachable!("strided score batch exceeds its capacity"),
            };
            if !published {
                return false;
            }
            if zero_mask != 0 {
                for offset in 0..STRIDED_SCORE_BATCH_ROWS {
                    if zero_mask & (1 << offset) != 0 {
                        publish_strided_scores(out0, first + offset, &[0.0 * attn_scales[0]; G]);
                        publish_strided_scores(out1, first + offset, &[0.0 * attn_scales[1]; G]);
                    }
                }
            }
        }
        true
    }

    #[target_feature(enable = "neon")]
    #[expect(
        clippy::too_many_arguments,
        reason = "Strided NEON pair scorer receives validated row geometry, cached tables, and both head-major outputs."
    )]
    fn score_strided_pair_neon<const BITS: u8, const G: usize, S: RowScaleReader>(
        packed_rows: &[u8],
        row_stride: usize,
        code_offset: usize,
        rows: usize,
        scale_reader: S,
        attn_scales: [f32; 2],
        cache: &PairScanCache<G>,
        out0: &mut [&mut [f32]; G],
        out1: &mut [&mut [f32]; G],
    ) -> bool {
        if G == 6 {
            return score_strided_strip_pair::<BITS, G, S>(
                packed_rows,
                row_stride,
                code_offset,
                rows,
                scale_reader,
                attn_scales,
                cache,
                out0,
                out1,
            );
        }
        let code_bytes = if BITS == 4 { 128 } else { 96 };
        let mut decoded = [vdupq_n_f32(0.0); 64];
        for row_idx in 0..rows {
            if row_idx + 3 < rows {
                prefetch_strided_record_lines(
                    packed_rows,
                    (row_idx + 3) * row_stride,
                    scale_reader.inline_scale_offset(),
                    code_offset,
                    code_bytes,
                );
            }
            let row = &packed_rows[row_idx * row_stride..(row_idx + 1) * row_stride];
            let row_scale = scale_reader.row_scale(row, row_idx);
            if row_scale == 0.0 {
                let z0 = 0.0_f32 * attn_scales[0];
                let z1 = 0.0_f32 * attn_scales[1];
                for head_out in out0.iter_mut() {
                    head_out[row_idx] = z0;
                }
                for head_out in out1.iter_mut() {
                    head_out[row_idx] = z1;
                }
                continue;
            }
            let codes = &row[code_offset..code_offset + code_bytes];
            let indices = [row_idx];
            let scales = [row_scale];
            if G <= 3 {
                let mut target0 = ScoreOutputTarget::HeadMajor {
                    out: out0,
                    row_indices: &indices,
                    row_scales: &scales,
                    attn_scale: attn_scales[0],
                };
                let mut target1 = ScoreOutputTarget::HeadMajor {
                    out: out1,
                    row_indices: &indices,
                    row_scales: &scales,
                    attn_scale: attn_scales[1],
                };
                if !score_row_pair_direct::<BITS, G>(
                    codes,
                    cache.tables4,
                    cache.tables3,
                    &cache.widened0,
                    &cache.widened1,
                    &mut target0,
                    &mut target1,
                ) {
                    return false;
                }
            } else {
                if !decode_row_tiles::<BITS>(codes, cache.tables4, cache.tables3, &mut decoded) {
                    return false;
                }
                let mut target0 = ScoreOutputTarget::HeadMajor {
                    out: out0,
                    row_indices: &indices,
                    row_scales: &scales,
                    attn_scale: attn_scales[0],
                };
                if !score_decoded_row(&decoded, &cache.widened0, &mut target0) {
                    return false;
                }
                let mut target1 = ScoreOutputTarget::HeadMajor {
                    out: out1,
                    row_indices: &indices,
                    row_scales: &scales,
                    attn_scale: attn_scales[1],
                };
                if !score_decoded_row(&decoded, &cache.widened1, &mut target1) {
                    return false;
                }
            }
        }
        true
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Zero-copy strided NEON pair entrypoint takes explicit slice, stride, offset, scales, and head-major outputs."
    )]
    pub(super) fn score_strided_rows_pair<const G: usize>(
        packed_rows: &[u8],
        row_stride: usize,
        code_offset: usize,
        scales: &[f32],
        attn_scales: [f32; 2],
        bits: u8,
        cache: &PairScanCache<G>,
        out0: &mut [&mut [f32]; G],
        out1: &mut [&mut [f32]; G],
    ) -> bool {
        let rows = scales.len();
        if bits == 4 {
            // SAFETY: caller verified NEON and validated strided 4-bit row extents.
            unsafe {
                score_strided_pair_neon::<4, G, _>(
                    packed_rows,
                    row_stride,
                    code_offset,
                    rows,
                    SliceScaleReader(scales),
                    attn_scales,
                    cache,
                    out0,
                    out1,
                )
            }
        } else {
            // SAFETY: caller verified NEON and validated strided 3-bit row extents.
            unsafe {
                score_strided_pair_neon::<3, G, _>(
                    packed_rows,
                    row_stride,
                    code_offset,
                    rows,
                    SliceScaleReader(scales),
                    attn_scales,
                    cache,
                    out0,
                    out1,
                )
            }
        }
    }

    pub(super) fn score_strided_records_pair<const G: usize>(
        span: StridedRecordSpan<'_>,
        attn_scales: [f32; 2],
        bits: u8,
        cache: &PairScanCache<G>,
        out0: &mut [&mut [f32]; G],
        out1: &mut [&mut [f32]; G],
    ) -> bool {
        if bits == 4 {
            // SAFETY: caller verified NEON and validated strided 4-bit record span extents.
            unsafe {
                score_strided_pair_neon::<4, G, _>(
                    span.packed_rows,
                    span.row_stride,
                    span.code_offset,
                    span.rows,
                    InlineScaleReader(span.scale_offset),
                    attn_scales,
                    cache,
                    out0,
                    out1,
                )
            }
        } else {
            // SAFETY: caller verified NEON and validated strided 3-bit record span extents.
            unsafe {
                score_strided_pair_neon::<3, G, _>(
                    span.packed_rows,
                    span.row_stride,
                    span.code_offset,
                    span.rows,
                    InlineScaleReader(span.scale_offset),
                    attn_scales,
                    cache,
                    out0,
                    out1,
                )
            }
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn accumulate_tile_single(
        values: float32x4_t,
        scale: float32x4_t,
        magnitude: uint32x4_t,
        infinity: uint32x4_t,
        finite: &mut uint32x4_t,
        dst: &mut [f32; 4],
    ) {
        // SAFETY: dst is a unique four-element chunk of the staging row.
        let previous = unsafe { vld1q_f32(dst.as_ptr()) };
        let product = vmulq_f32(scale, values);
        let result = vaddq_f32(previous, product);
        let absolute = vandq_u32(vreinterpretq_u32_f32(result), magnitude);
        *finite = vandq_u32(*finite, vcltq_u32(absolute, infinity));
        // SAFETY: dst covers the same unique four-element destination.
        unsafe { vst1q_f32(dst.as_mut_ptr(), result) };
    }

    pub(super) fn accumulate(
        packed: &[u8],
        bits: u8,
        centroids: &[f32; 16],
        scale: f32,
        output: &mut [f32; DIMENSION],
    ) -> bool {
        if bits == 4 {
            // SAFETY: caller detects NEON, validates 256 four-bit codes and
            // finite inputs, and supplies a unique 256-coordinate staging array.
            unsafe { accumulate_neon::<4>(packed, centroids, scale, output) }
        } else {
            // SAFETY: the same caller admits only three- or four-bit codes;
            // this branch has exactly 256 three-bit codes and detected NEON.
            unsafe { accumulate_neon::<3>(packed, centroids, scale, output) }
        }
    }

    #[target_feature(enable = "neon")]
    fn accumulate_neon<const BITS: u8>(
        packed: &[u8],
        centroids: &[f32; 16],
        scale: f32,
        output: &mut [f32; DIMENSION],
    ) -> bool {
        let scale = vdupq_n_f32(scale);
        let magnitude = vdupq_n_u32(0x7fff_ffff);
        let infinity = vdupq_n_u32(0x7f80_0000);
        let mut finite = vdupq_n_u32(u32::MAX);
        let offsets = tile_offsets();
        if BITS == 4 {
            let table = codebook_bytes(centroids);
            let mask_3c = vdupq_n_u8(0x3c);
            for (chunk, out_chunk) in packed
                .as_chunks::<16>()
                .0
                .iter()
                .zip(output.as_chunks_mut::<32>().0)
            {
                let tiles = unpack_4bit_32(chunk, table, mask_3c, offsets);
                for (values, dst) in tiles.into_iter().zip(out_chunk.as_chunks_mut::<4>().0) {
                    accumulate_tile_single(values, scale, magnitude, infinity, &mut finite, dst);
                }
            }
        } else {
            let table = codebook_bytes_3(centroids);
            let mask_1c = vdupq_n_u8(0x1c);
            for (chunk, out_chunk) in packed
                .as_chunks::<48>()
                .0
                .iter()
                .zip(output.as_chunks_mut::<128>().0)
            {
                let pairs = unpack_3bit_128(chunk, mask_1c);
                for (pair, sub_out) in pairs.into_iter().zip(out_chunk.as_chunks_mut::<32>().0) {
                    let tiles = expand_3bit_32(pair, table, offsets);
                    for (values, dst) in tiles.into_iter().zip(sub_out.as_chunks_mut::<4>().0) {
                        accumulate_tile_single(
                            values,
                            scale,
                            magnitude,
                            infinity,
                            &mut finite,
                            dst,
                        );
                    }
                }
            }
        }
        vminvq_u32(finite) != 0
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn accumulate_tile_group<const G: usize>(
        values: float32x4_t,
        base: usize,
        active: Option<&[bool; G]>,
        scale_vecs: &[float32x4_t; G],
        finite: &mut [uint32x4_t; G],
        outputs: &mut [[f32; DIMENSION]; G],
    ) {
        let magnitude = vdupq_n_u32(0x7fff_ffff);
        let infinity = vdupq_n_u32(0x7f80_0000);
        match active {
            None => {
                for head in 0..G {
                    let chunk = &mut outputs[head][base..base + 4];
                    // SAFETY: chunk has 4 initialized floats in the caller's row.
                    let previous = unsafe { vld1q_f32(chunk.as_ptr()) };
                    let product = vmulq_f32(scale_vecs[head], values);
                    let result = vaddq_f32(previous, product);
                    let absolute = vandq_u32(vreinterpretq_u32_f32(result), magnitude);
                    finite[head] = vandq_u32(finite[head], vcltq_u32(absolute, infinity));
                    // SAFETY: chunk covers the same unique four-element destination.
                    unsafe { vst1q_f32(chunk.as_mut_ptr(), result) };
                }
            }
            Some(flags) => {
                for head in 0..G {
                    if !flags[head] {
                        continue;
                    }
                    let chunk = &mut outputs[head][base..base + 4];
                    // SAFETY: chunk has 4 initialized floats in the caller's row.
                    let previous = unsafe { vld1q_f32(chunk.as_ptr()) };
                    let product = vmulq_f32(scale_vecs[head], values);
                    let result = vaddq_f32(previous, product);
                    let absolute = vandq_u32(vreinterpretq_u32_f32(result), magnitude);
                    finite[head] = vandq_u32(finite[head], vcltq_u32(absolute, infinity));
                    // SAFETY: chunk covers the same unique four-element destination.
                    unsafe { vst1q_f32(chunk.as_mut_ptr(), result) };
                }
            }
        }
    }

    pub(super) fn accumulate_group<const G: usize>(
        packed: &[u8],
        bits: u8,
        centroids: &[f32; 16],
        scales: [f32; G],
        active: [bool; G],
        outputs: &mut [[f32; DIMENSION]; G],
    ) -> [bool; G] {
        if bits == 4 {
            // SAFETY: caller detects NEON, validates 256 four-bit codes and
            // finite inputs, and supplies disjoint 256-coordinate staging rows.
            unsafe { accumulate_group_neon::<4, G>(packed, centroids, scales, active, outputs) }
        } else {
            // SAFETY: the same caller admits only three- or four-bit codes;
            // this branch has exactly 256 three-bit codes and detected NEON.
            unsafe { accumulate_group_neon::<3, G>(packed, centroids, scales, active, outputs) }
        }
    }

    #[target_feature(enable = "neon")]
    fn accumulate_group_neon<const BITS: u8, const G: usize>(
        packed: &[u8],
        centroids: &[f32; 16],
        scales: [f32; G],
        active: [bool; G],
        outputs: &mut [[f32; DIMENSION]; G],
    ) -> [bool; G] {
        let mut scale_vecs = [vdupq_n_f32(0.0); G];
        for (dst, &scale) in scale_vecs.iter_mut().zip(&scales) {
            *dst = vdupq_n_f32(scale);
        }
        let mut finite: [_; G] = std::array::from_fn(|_| vdupq_n_u32(u32::MAX));
        let active_flags = (!active.iter().all(|&flag| flag)).then_some(&active);
        let offsets = tile_offsets();
        if BITS == 4 {
            let table = codebook_bytes(centroids);
            let mask_3c = vdupq_n_u8(0x3c);
            for (chunk_idx, chunk) in packed.as_chunks::<16>().0.iter().take(8).enumerate() {
                let tiles = unpack_4bit_32(chunk, table, mask_3c, offsets);
                let chunk_base = chunk_idx * 32;
                for (tile_idx, values) in tiles.into_iter().enumerate() {
                    accumulate_tile_group(
                        values,
                        chunk_base + tile_idx * 4,
                        active_flags,
                        &scale_vecs,
                        &mut finite,
                        outputs,
                    );
                }
            }
        } else {
            let table = codebook_bytes_3(centroids);
            let mask_1c = vdupq_n_u8(0x1c);
            for (chunk_idx, chunk) in packed.as_chunks::<48>().0.iter().take(2).enumerate() {
                let pairs = unpack_3bit_128(chunk, mask_1c);
                let chunk_base = chunk_idx * 128;
                for (pair_idx, pair) in pairs.into_iter().enumerate() {
                    let tiles = expand_3bit_32(pair, table, offsets);
                    let pair_base = chunk_base + pair_idx * 32;
                    for (tile_idx, values) in tiles.into_iter().enumerate() {
                        accumulate_tile_group(
                            values,
                            pair_base + tile_idx * 4,
                            active_flags,
                            &scale_vecs,
                            &mut finite,
                            outputs,
                        );
                    }
                }
            }
        }
        std::array::from_fn(|head| active[head] && vminvq_u32(finite[head]) != 0)
    }

    pub(super) fn accumulate_group_pair<const G: usize>(
        packed: &[u8],
        bits: u8,
        centroids: &[f32; 16],
        scales: [[f32; G]; 2],
        active: [[bool; G]; 2],
        outputs: &mut [[[f32; DIMENSION]; G]; 2],
    ) -> ([bool; G], [bool; G]) {
        if bits == 4 {
            // SAFETY: caller detects NEON and validates 256 four-bit codes and outputs.
            unsafe {
                accumulate_group_pair_neon::<4, G>(packed, centroids, scales, active, outputs)
            }
        } else {
            // SAFETY: caller detects NEON and validates 256 three-bit codes and outputs.
            unsafe {
                accumulate_group_pair_neon::<3, G>(packed, centroids, scales, active, outputs)
            }
        }
    }

    #[target_feature(enable = "neon")]
    fn accumulate_group_pair_neon<const BITS: u8, const G: usize>(
        packed: &[u8],
        centroids: &[f32; 16],
        scales: [[f32; G]; 2],
        active: [[bool; G]; 2],
        outputs: &mut [[[f32; DIMENSION]; G]; 2],
    ) -> ([bool; G], [bool; G]) {
        let mut first_scale_vecs = [vdupq_n_f32(0.0); G];
        let mut second_scale_vecs = [vdupq_n_f32(0.0); G];
        for (dst, &scale) in first_scale_vecs.iter_mut().zip(&scales[0]) {
            *dst = vdupq_n_f32(scale);
        }
        for (dst, &scale) in second_scale_vecs.iter_mut().zip(&scales[1]) {
            *dst = vdupq_n_f32(scale);
        }
        let mut finite0: [_; G] = std::array::from_fn(|_| vdupq_n_u32(u32::MAX));
        let mut finite1: [_; G] = std::array::from_fn(|_| vdupq_n_u32(u32::MAX));
        let active_flags0 = (!active[0].iter().all(|&flag| flag)).then_some(&active[0]);
        let active_flags1 = (!active[1].iter().all(|&flag| flag)).then_some(&active[1]);
        let offsets = tile_offsets();
        if BITS == 4 {
            let table = codebook_bytes(centroids);
            let mask_3c = vdupq_n_u8(0x3c);
            for (chunk_idx, chunk) in packed.as_chunks::<16>().0.iter().take(8).enumerate() {
                let tiles = unpack_4bit_32(chunk, table, mask_3c, offsets);
                let chunk_base = chunk_idx * 32;
                for (tile_idx, values) in tiles.into_iter().enumerate() {
                    let base = chunk_base + tile_idx * 4;
                    accumulate_tile_group(
                        values,
                        base,
                        active_flags0,
                        &first_scale_vecs,
                        &mut finite0,
                        &mut outputs[0],
                    );
                    accumulate_tile_group(
                        values,
                        base,
                        active_flags1,
                        &second_scale_vecs,
                        &mut finite1,
                        &mut outputs[1],
                    );
                }
            }
        } else {
            let table = codebook_bytes_3(centroids);
            let mask_1c = vdupq_n_u8(0x1c);
            for (chunk_idx, chunk) in packed.as_chunks::<48>().0.iter().take(2).enumerate() {
                let pairs = unpack_3bit_128(chunk, mask_1c);
                let chunk_base = chunk_idx * 128;
                for (pair_idx, pair) in pairs.into_iter().enumerate() {
                    let tiles = expand_3bit_32(pair, table, offsets);
                    let pair_base = chunk_base + pair_idx * 32;
                    for (tile_idx, values) in tiles.into_iter().enumerate() {
                        let base = pair_base + tile_idx * 4;
                        accumulate_tile_group(
                            values,
                            base,
                            active_flags0,
                            &first_scale_vecs,
                            &mut finite0,
                            &mut outputs[0],
                        );
                        accumulate_tile_group(
                            values,
                            base,
                            active_flags1,
                            &second_scale_vecs,
                            &mut finite1,
                            &mut outputs[1],
                        );
                    }
                }
            }
        }
        (
            std::array::from_fn(|head| active[0][head] && vminvq_u32(finite0[head]) != 0),
            std::array::from_fn(|head| active[1][head] && vminvq_u32(finite1[head]) != 0),
        )
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn unpack_4bit_8(bytes: &[u8], tables: FourBitTables) -> [float32x4_t; 2] {
        let word = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let packed = vreinterpretq_u8_u32(vdupq_n_u32(word));
        let low = vandq_u8(packed, vdupq_n_u8(15));
        let high = vshrq_n_u8::<4>(packed);
        let values = lookup_4bit_16(vzip1q_u8(low, high), tables);
        [values[0], values[1]]
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn unpack_4bit_16_u64(word: u64, tables: FourBitTables) -> [float32x4_t; 4] {
        let packed = vreinterpretq_u8_u64(vdupq_n_u64(word));
        let low = vandq_u8(packed, vdupq_n_u8(15));
        let high = vshrq_n_u8::<4>(packed);
        lookup_4bit_16(vzip1q_u8(low, high), tables)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn unpack_4bit_16(bytes: &[u8], tables: FourBitTables) -> [float32x4_t; 4] {
        let word = u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]);
        unpack_4bit_16_u64(word, tables)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn unpack_3bit_8(bytes: &[u8], tables: ThreeBitStripTables) -> [float32x4_t; 2] {
        let word = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], 0]);
        let vec = vdupq_n_u32(word);
        let codes0 = vandq_u32(vshlq_u32(vec, tables.sh_lo), tables.mask_7);
        let codes1 = vandq_u32(vshlq_u32(vec, tables.sh_hi), tables.mask_7);
        let bases0 = vreinterpretq_u8_u32(vmulq_u32(codes0, tables.mul_04));
        let bases1 = vreinterpretq_u8_u32(vmulq_u32(codes1, tables.mul_04));
        [
            vreinterpretq_f32_u8(vqtbl2q_u8(tables.table, vorrq_u8(bases0, tables.offsets))),
            vreinterpretq_f32_u8(vqtbl2q_u8(tables.table, vorrq_u8(bases1, tables.offsets))),
        ]
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn unpack_3bit_16(bytes: &[u8], tables: ThreeBitStripTables) -> [float32x4_t; 4] {
        let lo = unpack_3bit_8(&bytes[0..3], tables);
        let hi = unpack_3bit_8(&bytes[3..6], tables);
        [lo[0], lo[1], hi[0], hi[1]]
    }

    #[target_feature(enable = "neon")]
    fn accumulate_strip_batch<
        const BITS: u8,
        const G: usize,
        const TILES: usize,
        const H: usize,
    >(
        row_chunk: &[u8],
        scales: &[[f32; G]],
        head_start: usize,
        tables4: Option<FourBitTables>,
        tables3: Option<ThreeBitStripTables>,
        outputs: &mut [[f32; DIMENSION]; G],
    ) -> bool {
        let row_bytes = if BITS == 4 { 128 } else { 96 };
        let strip_chans = TILES * 4;
        let strip_bytes = if BITS == 4 {
            strip_chans / 2
        } else {
            (strip_chans * 3) / 8
        };
        let strips = DIMENSION / strip_chans;
        let magnitude = vdupq_n_u32(0x7fff_ffff);
        let infinity = vdupq_n_u32(0x7f80_0000);
        for strip in 0..strips {
            let chan_base = strip * strip_chans;
            let byte_off = strip * strip_bytes;
            let mut acc: [[float32x4_t; TILES]; H] = std::array::from_fn(|h| {
                std::array::from_fn(|t| {
                    // SAFETY: chan_base + t * 4 + 4 <= DIMENSION.
                    unsafe { vld1q_f32(outputs[head_start + h][chan_base + t * 4..].as_ptr()) }
                })
            });
            for (r, (row, row_scales)) in row_chunk.chunks_exact(row_bytes).zip(scales).enumerate()
            {
                if r + 4 < scales.len() {
                    prefetch_l1(row_chunk[(r + 4) * row_bytes + byte_off..].as_ptr());
                }
                let slice = &row[byte_off..byte_off + strip_bytes];
                let tiles: [float32x4_t; TILES] = if BITS == 4 {
                    let Some(t4) = tables4 else {
                        return false;
                    };
                    if TILES == 4 {
                        let unpacked = unpack_4bit_16(slice, t4);
                        std::array::from_fn(|t| unpacked[t])
                    } else {
                        let unpacked = unpack_4bit_8(slice, t4);
                        std::array::from_fn(|t| unpacked[t])
                    }
                } else {
                    let Some(t3) = tables3 else {
                        return false;
                    };
                    if TILES == 4 {
                        let unpacked = unpack_3bit_16(slice, t3);
                        std::array::from_fn(|t| unpacked[t])
                    } else {
                        let unpacked = unpack_3bit_8(slice, t3);
                        std::array::from_fn(|t| unpacked[t])
                    }
                };
                for h in 0..H {
                    let scale_vec = vdupq_n_f32(row_scales[head_start + h]);
                    for t in 0..TILES {
                        acc[h][t] = vaddq_f32(acc[h][t], vmulq_f32(scale_vec, tiles[t]));
                    }
                }
            }
            let mut strip_finite = vdupq_n_u32(u32::MAX);
            for head_acc in &acc {
                for &vec in head_acc {
                    let abs = vandq_u32(vreinterpretq_u32_f32(vec), magnitude);
                    strip_finite = vandq_u32(strip_finite, vcltq_u32(abs, infinity));
                }
            }
            if vminvq_u32(strip_finite) == 0 {
                return false;
            }
            for (h, head_acc) in acc.iter().enumerate() {
                for (t, &vec) in head_acc.iter().enumerate() {
                    // SAFETY: chan_base + t * 4 + 4 <= DIMENSION.
                    unsafe {
                        vst1q_f32(
                            outputs[head_start + h][chan_base + t * 4..].as_mut_ptr(),
                            vec,
                        );
                    }
                }
            }
        }
        true
    }

    pub(super) fn accumulate_rows_group<const G: usize>(
        packed_rows: &[u8],
        bits: u8,
        centroids: &[f32; 16],
        scales: &[[f32; G]],
        outputs: &mut [[f32; DIMENSION]; G],
    ) -> bool {
        if bits == 4 {
            // SAFETY: caller detects NEON and validates packed row lengths and finite inputs.
            unsafe { accumulate_rows_group_neon::<4, G>(packed_rows, centroids, scales, outputs) }
        } else {
            // SAFETY: caller detects NEON and validates 3-bit packed row lengths and finite inputs.
            unsafe { accumulate_rows_group_neon::<3, G>(packed_rows, centroids, scales, outputs) }
        }
    }

    #[target_feature(enable = "neon")]
    fn accumulate_chunk_neon<const BITS: u8, const G: usize>(
        row_chunk: &[u8],
        scale_chunk: &[[f32; G]],
        tables4: Option<FourBitTables>,
        tables3: Option<ThreeBitStripTables>,
        outputs: &mut [[f32; DIMENSION]; G],
    ) -> bool {
        if G <= 4 {
            return match G {
                1 => accumulate_strip_batch::<BITS, G, 4, 1>(
                    row_chunk,
                    scale_chunk,
                    0,
                    tables4,
                    tables3,
                    outputs,
                ),
                2 => accumulate_strip_batch::<BITS, G, 4, 2>(
                    row_chunk,
                    scale_chunk,
                    0,
                    tables4,
                    tables3,
                    outputs,
                ),
                3 => accumulate_strip_batch::<BITS, G, 4, 3>(
                    row_chunk,
                    scale_chunk,
                    0,
                    tables4,
                    tables3,
                    outputs,
                ),
                _ => accumulate_strip_batch::<BITS, G, 4, 4>(
                    row_chunk,
                    scale_chunk,
                    0,
                    tables4,
                    tables3,
                    outputs,
                ),
            };
        }
        let mut head_start = 0_usize;
        while head_start < G {
            let step = (G - head_start).min(6);
            let ok = match step {
                1 => accumulate_strip_batch::<BITS, G, 2, 1>(
                    row_chunk,
                    scale_chunk,
                    head_start,
                    tables4,
                    tables3,
                    outputs,
                ),
                2 => accumulate_strip_batch::<BITS, G, 2, 2>(
                    row_chunk,
                    scale_chunk,
                    head_start,
                    tables4,
                    tables3,
                    outputs,
                ),
                3 => accumulate_strip_batch::<BITS, G, 2, 3>(
                    row_chunk,
                    scale_chunk,
                    head_start,
                    tables4,
                    tables3,
                    outputs,
                ),
                4 => accumulate_strip_batch::<BITS, G, 2, 4>(
                    row_chunk,
                    scale_chunk,
                    head_start,
                    tables4,
                    tables3,
                    outputs,
                ),
                5 => accumulate_strip_batch::<BITS, G, 2, 5>(
                    row_chunk,
                    scale_chunk,
                    head_start,
                    tables4,
                    tables3,
                    outputs,
                ),
                _ => accumulate_strip_batch::<BITS, G, 2, 6>(
                    row_chunk,
                    scale_chunk,
                    head_start,
                    tables4,
                    tables3,
                    outputs,
                ),
            };
            if !ok {
                return false;
            }
            head_start += step;
        }
        true
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn build_strip_tables<const BITS: u8>(
        centroids: &[f32; 16],
    ) -> (Option<FourBitTables>, Option<ThreeBitStripTables>) {
        let offsets = tile_offsets();
        let tables4 = (BITS == 4).then(|| four_bit_tables(centroids));
        let tables3 = (BITS == 3).then(|| ThreeBitStripTables {
            table: codebook_bytes_3(centroids),
            // SAFETY: THREE_BIT_UNPACK_SHIFTS_LO is a static 4-element initialized array.
            sh_lo: unsafe { vld1q_s32(THREE_BIT_UNPACK_SHIFTS_LO.as_ptr()) },
            // SAFETY: THREE_BIT_UNPACK_SHIFTS_HI is a static 4-element initialized array.
            sh_hi: unsafe { vld1q_s32(THREE_BIT_UNPACK_SHIFTS_HI.as_ptr()) },
            mask_7: vdupq_n_u32(7),
            mul_04: vdupq_n_u32(0x0404_0404),
            offsets,
        });
        (tables4, tables3)
    }

    #[target_feature(enable = "neon")]
    fn accumulate_rows_group_neon<const BITS: u8, const G: usize>(
        packed_rows: &[u8],
        centroids: &[f32; 16],
        scales: &[[f32; G]],
        outputs: &mut [[f32; DIMENSION]; G],
    ) -> bool {
        let row_bytes = if BITS == 4 { 128 } else { 96 };
        let (tables4, tables3) = build_strip_tables::<BITS>(centroids);
        for (row_chunk, scale_chunk) in packed_rows.chunks(64 * row_bytes).zip(scales.chunks(64)) {
            if !accumulate_chunk_neon::<BITS, G>(row_chunk, scale_chunk, tables4, tables3, outputs)
            {
                return false;
            }
        }
        true
    }

    #[target_feature(enable = "neon")]
    fn accumulate_strip_batch_pair<const BITS: u8, const G: usize, const TILES: usize>(
        row_chunk: &[u8],
        scales0: &[[f32; G]],
        scales1: &[[f32; G]],
        tables4: Option<FourBitTables>,
        tables3: Option<ThreeBitStripTables>,
        outputs: &mut [[[f32; DIMENSION]; G]; 2],
    ) -> bool {
        let row_bytes = if BITS == 4 { 128 } else { 96 };
        let strip_chans = TILES * 4;
        let strip_bytes = if BITS == 4 {
            strip_chans / 2
        } else {
            (strip_chans * 3) / 8
        };
        let strips = DIMENSION / strip_chans;
        let magnitude = vdupq_n_u32(0x7fff_ffff);
        let infinity = vdupq_n_u32(0x7f80_0000);
        for strip in 0..strips {
            let chan_base = strip * strip_chans;
            let byte_off = strip * strip_bytes;
            let mut acc0: [[float32x4_t; TILES]; G] = std::array::from_fn(|h| {
                std::array::from_fn(|t| {
                    // SAFETY: chan_base + t * 4 + 4 <= DIMENSION.
                    unsafe { vld1q_f32(outputs[0][h][chan_base + t * 4..].as_ptr()) }
                })
            });
            let mut acc1: [[float32x4_t; TILES]; G] = std::array::from_fn(|h| {
                std::array::from_fn(|t| {
                    // SAFETY: chan_base + t * 4 + 4 <= DIMENSION.
                    unsafe { vld1q_f32(outputs[1][h][chan_base + t * 4..].as_ptr()) }
                })
            });
            for (r, ((row, s0), s1)) in row_chunk
                .chunks_exact(row_bytes)
                .zip(scales0)
                .zip(scales1)
                .enumerate()
            {
                if r + 4 < scales0.len() {
                    prefetch_l1(row_chunk[(r + 4) * row_bytes + byte_off..].as_ptr());
                }
                let slice = &row[byte_off..byte_off + strip_bytes];
                let tiles: [float32x4_t; TILES] = if BITS == 4 {
                    let Some(t4) = tables4 else {
                        return false;
                    };
                    if TILES == 4 {
                        let unpacked = unpack_4bit_16(slice, t4);
                        std::array::from_fn(|t| unpacked[t])
                    } else {
                        let unpacked = unpack_4bit_8(slice, t4);
                        std::array::from_fn(|t| unpacked[t])
                    }
                } else {
                    let Some(t3) = tables3 else {
                        return false;
                    };
                    if TILES == 4 {
                        let unpacked = unpack_3bit_16(slice, t3);
                        std::array::from_fn(|t| unpacked[t])
                    } else {
                        let unpacked = unpack_3bit_8(slice, t3);
                        std::array::from_fn(|t| unpacked[t])
                    }
                };
                for h in 0..G {
                    let first_scale_vec = vdupq_n_f32(s0[h]);
                    for t in 0..TILES {
                        acc0[h][t] = vaddq_f32(acc0[h][t], vmulq_f32(first_scale_vec, tiles[t]));
                    }
                    let second_scale_vec = vdupq_n_f32(s1[h]);
                    for t in 0..TILES {
                        acc1[h][t] = vaddq_f32(acc1[h][t], vmulq_f32(second_scale_vec, tiles[t]));
                    }
                }
            }
            let mut strip_finite = vdupq_n_u32(u32::MAX);
            for head_acc in acc0.iter().chain(acc1.iter()) {
                for &vec in head_acc {
                    let abs = vandq_u32(vreinterpretq_u32_f32(vec), magnitude);
                    strip_finite = vandq_u32(strip_finite, vcltq_u32(abs, infinity));
                }
            }
            if vminvq_u32(strip_finite) == 0 {
                return false;
            }
            for (h, head_acc) in acc0.iter().enumerate() {
                for (t, &vec) in head_acc.iter().enumerate() {
                    // SAFETY: chan_base + t * 4 + 4 <= DIMENSION.
                    unsafe {
                        vst1q_f32(outputs[0][h][chan_base + t * 4..].as_mut_ptr(), vec);
                    }
                }
            }
            for (h, head_acc) in acc1.iter().enumerate() {
                for (t, &vec) in head_acc.iter().enumerate() {
                    // SAFETY: chan_base + t * 4 + 4 <= DIMENSION.
                    unsafe {
                        vst1q_f32(outputs[1][h][chan_base + t * 4..].as_mut_ptr(), vec);
                    }
                }
            }
        }
        true
    }

    #[target_feature(enable = "neon")]
    fn accumulate_buffered_strip_heads<const G: usize, const H: usize>(
        strip_buf: &[[float32x4_t; 2]],
        scales: &[[f32; G]],
        chan_base: usize,
        head_start: usize,
        outputs: &mut [[f32; DIMENSION]; G],
    ) -> bool {
        let magnitude = vdupq_n_u32(0x7fff_ffff);
        let infinity = vdupq_n_u32(0x7f80_0000);
        let mut acc: [[float32x4_t; 2]; H] = std::array::from_fn(|h| {
            std::array::from_fn(|t| {
                // SAFETY: chan_base + t * 4 + 4 <= DIMENSION.
                unsafe { vld1q_f32(outputs[head_start + h][chan_base + t * 4..].as_ptr()) }
            })
        });
        for (tiles, row_scales) in strip_buf.iter().zip(scales) {
            for h in 0..H {
                let scale_vec = vdupq_n_f32(row_scales[head_start + h]);
                acc[h][0] = vaddq_f32(acc[h][0], vmulq_f32(scale_vec, tiles[0]));
                acc[h][1] = vaddq_f32(acc[h][1], vmulq_f32(scale_vec, tiles[1]));
            }
        }
        let mut strip_finite = vdupq_n_u32(u32::MAX);
        for head_acc in &acc {
            for &vec in head_acc {
                let abs = vandq_u32(vreinterpretq_u32_f32(vec), magnitude);
                strip_finite = vandq_u32(strip_finite, vcltq_u32(abs, infinity));
            }
        }
        if vminvq_u32(strip_finite) == 0 {
            return false;
        }
        for (h, head_acc) in acc.iter().enumerate() {
            for (t, &vec) in head_acc.iter().enumerate() {
                // SAFETY: chan_base + t * 4 + 4 <= DIMENSION.
                unsafe {
                    vst1q_f32(
                        outputs[head_start + h][chan_base + t * 4..].as_mut_ptr(),
                        vec,
                    );
                }
            }
        }
        true
    }

    #[target_feature(enable = "neon")]
    fn accumulate_buffered_strip_dispatch<const G: usize>(
        strip_buf: &[[float32x4_t; 2]],
        scales: &[[f32; G]],
        chan_base: usize,
        outputs: &mut [[f32; DIMENSION]; G],
    ) -> bool {
        let mut head_start = 0_usize;
        while head_start < G {
            let step = (G - head_start).min(6);
            let ok = match step {
                1 => accumulate_buffered_strip_heads::<G, 1>(
                    strip_buf, scales, chan_base, head_start, outputs,
                ),
                2 => accumulate_buffered_strip_heads::<G, 2>(
                    strip_buf, scales, chan_base, head_start, outputs,
                ),
                3 => accumulate_buffered_strip_heads::<G, 3>(
                    strip_buf, scales, chan_base, head_start, outputs,
                ),
                4 => accumulate_buffered_strip_heads::<G, 4>(
                    strip_buf, scales, chan_base, head_start, outputs,
                ),
                5 => accumulate_buffered_strip_heads::<G, 5>(
                    strip_buf, scales, chan_base, head_start, outputs,
                ),
                _ => accumulate_buffered_strip_heads::<G, 6>(
                    strip_buf, scales, chan_base, head_start, outputs,
                ),
            };
            if !ok {
                return false;
            }
            head_start += step;
        }
        true
    }

    #[target_feature(enable = "neon")]
    fn accumulate_strip_pair_buffered<const BITS: u8, const G: usize>(
        row_chunk: &[u8],
        scales0: &[[f32; G]],
        scales1: &[[f32; G]],
        tables4: Option<FourBitTables>,
        tables3: Option<ThreeBitStripTables>,
        outputs: &mut [[[f32; DIMENSION]; G]; 2],
    ) -> bool {
        let row_bytes = if BITS == 4 { 128 } else { 96 };
        let strip_chans = 8_usize;
        let strip_bytes = if BITS == 4 { 4 } else { 3 };
        let strips = DIMENSION / strip_chans;
        let row_count = scales0.len();
        let mut strip_buf = [[vdupq_n_f32(0.0); 2]; 64];
        for strip in 0..strips {
            let chan_base = strip * strip_chans;
            let byte_off = strip * strip_bytes;
            for (r, (dst, row)) in strip_buf
                .iter_mut()
                .zip(row_chunk.chunks_exact(row_bytes))
                .enumerate()
            {
                if r + 4 < row_count {
                    prefetch_l1(row_chunk[(r + 4) * row_bytes + byte_off..].as_ptr());
                }
                let slice = &row[byte_off..byte_off + strip_bytes];
                *dst = if BITS == 4 {
                    let Some(t4) = tables4 else {
                        return false;
                    };
                    unpack_4bit_8(slice, t4)
                } else {
                    let Some(t3) = tables3 else {
                        return false;
                    };
                    unpack_3bit_8(slice, t3)
                };
            }
            let active_buf = &strip_buf[..row_count];
            if !accumulate_buffered_strip_dispatch(active_buf, scales0, chan_base, &mut outputs[0])
            {
                return false;
            }
            if !accumulate_buffered_strip_dispatch(active_buf, scales1, chan_base, &mut outputs[1])
            {
                return false;
            }
        }
        true
    }

    pub(super) fn accumulate_rows_group_pair<const G: usize>(
        packed_rows: &[u8],
        bits: u8,
        centroids: &[f32; 16],
        scales0: &[[f32; G]],
        scales1: &[[f32; G]],
        outputs: &mut [[[f32; DIMENSION]; G]; 2],
    ) -> bool {
        if bits == 4 {
            // SAFETY: caller detects NEON and validates packed row lengths and finite inputs.
            unsafe {
                accumulate_rows_group_pair_neon::<4, G>(
                    packed_rows,
                    centroids,
                    scales0,
                    scales1,
                    outputs,
                )
            }
        } else {
            // SAFETY: caller detects NEON and validates 3-bit packed row lengths and finite inputs.
            unsafe {
                accumulate_rows_group_pair_neon::<3, G>(
                    packed_rows,
                    centroids,
                    scales0,
                    scales1,
                    outputs,
                )
            }
        }
    }

    #[target_feature(enable = "neon")]
    fn accumulate_rows_group_pair_neon<const BITS: u8, const G: usize>(
        packed_rows: &[u8],
        centroids: &[f32; 16],
        scales0: &[[f32; G]],
        scales1: &[[f32; G]],
        outputs: &mut [[[f32; DIMENSION]; G]; 2],
    ) -> bool {
        let row_bytes = if BITS == 4 { 128 } else { 96 };
        let chunk_bytes = 64 * row_bytes;
        let (tables4, tables3) = build_strip_tables::<BITS>(centroids);
        for ((row_chunk, s0_chunk), s1_chunk) in packed_rows
            .chunks(chunk_bytes)
            .zip(scales0.chunks(64))
            .zip(scales1.chunks(64))
        {
            let ok = if G <= 2 {
                accumulate_strip_batch_pair::<BITS, G, 4>(
                    row_chunk, s0_chunk, s1_chunk, tables4, tables3, outputs,
                )
            } else if G == 3 {
                accumulate_strip_batch_pair::<BITS, G, 2>(
                    row_chunk, s0_chunk, s1_chunk, tables4, tables3, outputs,
                )
            } else {
                accumulate_strip_pair_buffered::<BITS, G>(
                    row_chunk, s0_chunk, s1_chunk, tables4, tables3, outputs,
                )
            };
            if !ok {
                return false;
            }
        }
        true
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn unpack_strip_tiles<const BITS: u8, const TILES: usize>(
        slice: &[u8],
        tables4: Option<FourBitTables>,
        tables3: Option<ThreeBitStripTables>,
    ) -> Option<[float32x4_t; TILES]> {
        if BITS == 4 {
            let t4 = tables4?;
            if TILES == 4 {
                let unpacked = unpack_4bit_16(slice, t4);
                Some(std::array::from_fn(|t| unpacked[t]))
            } else {
                let unpacked = unpack_4bit_8(slice, t4);
                Some(std::array::from_fn(|t| unpacked[t]))
            }
        } else {
            let t3 = tables3?;
            if TILES == 4 {
                let unpacked = unpack_3bit_16(slice, t3);
                Some(std::array::from_fn(|t| unpacked[t]))
            } else {
                let unpacked = unpack_3bit_8(slice, t3);
                Some(std::array::from_fn(|t| unpacked[t]))
            }
        }
    }

    // Six-head value scans operate on eight channels at a time. Use both
    // halves of the 16-code NEON lookup for consecutive *active* rows.
    // Offsets can be unaligned and nonadjacent after dropping zero products.
    #[inline]
    #[target_feature(enable = "neon")]
    fn unpack_4bit_row_pair(
        packed: &[u8],
        offsets: [usize; 2],
        byte_off: usize,
        tables: FourBitTables,
    ) -> [[float32x4_t; 2]; 2] {
        let [a, b] = offsets.map(|offset| {
            let bytes = &packed[offset + byte_off..offset + byte_off + 4];
            let chunk: [u8; 4] = bytes.try_into().unwrap_or([0; 4]);
            u32::from_ne_bytes(chunk).to_le()
        });
        let word = u64::from(a) | (u64::from(b) << 32);
        let [a0, a1, b0, b1] = unpack_4bit_16_u64(word, tables);
        [[a0, a1], [b0, b1]]
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn unpack_4bit_row_quad_tiles2(
        packed: &[u8],
        offsets: [usize; 4],
        byte_off: usize,
        tables: FourBitTables,
    ) -> [[float32x4_t; 2]; 4] {
        let [a, b, c, d] = offsets.map(|offset| {
            let bytes = &packed[offset + byte_off..offset + byte_off + 4];
            let chunk: [u8; 4] = bytes.try_into().unwrap_or([0; 4]);
            u32::from_ne_bytes(chunk).to_le()
        });
        let word_lo = u64::from(a) | (u64::from(b) << 32);
        let word_hi = u64::from(c) | (u64::from(d) << 32);
        let [a0, a1, b0, b1] = unpack_4bit_16_u64(word_lo, tables);
        let [c0, c1, d0, d1] = unpack_4bit_16_u64(word_hi, tables);
        [[a0, a1], [b0, b1], [c0, c1], [d0, d1]]
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn unpack_4bit_row_quad_tiles4(
        packed: &[u8],
        offsets: [usize; 4],
        byte_off: usize,
        tables: FourBitTables,
    ) -> [[float32x4_t; 4]; 4] {
        offsets.map(|offset| unpack_4bit_16(&packed[offset + byte_off..][..8], tables))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn visit_value_strips<const BITS: u8, const TILES: usize>(
        packed: &[u8],
        offsets: &[usize],
        strip: usize,
        tables: (Option<FourBitTables>, Option<ThreeBitStripTables>),
        mut consume: impl FnMut(usize, [float32x4_t; TILES]),
    ) -> bool {
        let strip_bytes = TILES * usize::from(BITS) / 2;
        let byte_off = strip * strip_bytes;
        for &offset in offsets.iter().skip(4).take(4) {
            prefetch_l1(packed[offset + byte_off..].as_ptr());
        }
        let mut start = 0;
        if BITS == 4 && TILES == 2 {
            let Some(table) = tables.0 else { return false };
            for &quad in offsets.as_chunks::<4>().0 {
                if let Some(next) = offsets
                    .get(start + 4..)
                    .and_then(|tail| tail.first_chunk::<4>())
                {
                    for &offset in next {
                        prefetch_l1(packed[offset + byte_off..].as_ptr());
                    }
                }
                for tiles in unpack_4bit_row_quad_tiles2(packed, quad, byte_off, table) {
                    consume(start, std::array::from_fn(|t| tiles[t]));
                    start += 1;
                }
            }
            for &pair in offsets[start..].as_chunks::<2>().0 {
                for tiles in unpack_4bit_row_pair(packed, pair, byte_off, table) {
                    consume(start, std::array::from_fn(|t| tiles[t]));
                    start += 1;
                }
            }
        } else if BITS == 4 && TILES == 4 {
            let Some(table) = tables.0 else { return false };
            for &quad in offsets.as_chunks::<4>().0 {
                if let Some(next) = offsets
                    .get(start + 4..)
                    .and_then(|tail| tail.first_chunk::<4>())
                {
                    for &offset in next {
                        prefetch_l1(packed[offset + byte_off..].as_ptr());
                    }
                }
                for tiles in unpack_4bit_row_quad_tiles4(packed, quad, byte_off, table) {
                    consume(start, std::array::from_fn(|t| tiles[t]));
                    start += 1;
                }
            }
        }
        // Odd active count and V3 fallback.
        for (index, &offset) in offsets.iter().enumerate().skip(start) {
            if let Some(&next) = offsets.get(index + 4) {
                prefetch_l1(packed[next + byte_off..].as_ptr());
            }
            let slice = &packed[offset + byte_off..][..strip_bytes];
            let Some(tiles) = unpack_strip_tiles::<BITS, TILES>(slice, tables.0, tables.1) else {
                return false;
            };
            consume(index, tiles);
        }
        true
    }

    #[derive(Clone, Copy)]
    struct PreparedGroupWindow<'a, const G: usize> {
        packed_rows: &'a [u8],
        code_offsets: &'a [usize],
        weighted: &'a [[f32; G]],
    }

    trait WindowScaleReader: Copy {
        fn row_scale(self, row: &[u8], token: usize, scale_offset: usize) -> f32;
        fn has_inline_scale(self) -> bool;
    }

    impl WindowScaleReader for SliceScaleReader<'_> {
        #[inline]
        fn row_scale(self, _row: &[u8], token: usize, _scale_offset: usize) -> f32 {
            self.0[token]
        }

        #[inline]
        fn has_inline_scale(self) -> bool {
            false
        }
    }

    #[derive(Clone, Copy)]
    struct SpanInlineScaleReader;

    impl WindowScaleReader for SpanInlineScaleReader {
        #[inline]
        fn row_scale(self, row: &[u8], _token: usize, scale_offset: usize) -> f32 {
            super::read_inline_scale(row, scale_offset)
        }

        #[inline]
        fn has_inline_scale(self) -> bool {
            true
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn accumulate_v4_quad_rows<const G: usize, const TILES: usize, const H: usize>(
        acc: &mut [[float32x4_t; TILES]; H],
        quad_tiles: [[float32x4_t; TILES]; 4],
        weights: &[[f32; G]],
        head_start: usize,
    ) {
        for (row_tiles, row_w) in quad_tiles.into_iter().zip(weights) {
            let head_w = &row_w[head_start..head_start + H];
            for (head_acc, &weight) in acc.iter_mut().zip(head_w) {
                let scale_vec = vdupq_n_f32(weight);
                for (sum, tile) in head_acc.iter_mut().zip(row_tiles) {
                    *sum = vaddq_f32(*sum, vmulq_f32(scale_vec, tile));
                }
            }
        }
    }

    #[target_feature(enable = "neon")]
    #[expect(
        clippy::too_many_lines,
        reason = "Inlines 4-active-row unrolled V4 grouped lookup/accumulate alongside exact pair/tail and V3 fallback."
    )]
    fn accumulate_strided_strip_batch<
        const BITS: u8,
        const G: usize,
        const TILES: usize,
        const H: usize,
    >(
        window: PreparedGroupWindow<'_, G>,
        head_start: usize,
        tables: (Option<FourBitTables>, Option<ThreeBitStripTables>),
        outputs: &mut [[f32; DIMENSION]; G],
    ) -> bool {
        let strip_chans = TILES * 4;
        let strip_bytes = TILES * usize::from(BITS) / 2;
        let strips = DIMENSION / strip_chans;
        let magnitude = vdupq_n_u32(0x7fff_ffff);
        let infinity = vdupq_n_u32(0x7f80_0000);
        for strip in 0..strips {
            let chan_base = strip * strip_chans;
            let byte_off = strip * strip_bytes;
            let mut acc: [[float32x4_t; TILES]; H] = std::array::from_fn(|h| {
                std::array::from_fn(|t| {
                    // SAFETY: chan_base + t * 4 + 4 <= DIMENSION.
                    unsafe { vld1q_f32(outputs[head_start + h][chan_base + t * 4..].as_ptr()) }
                })
            });
            if BITS == 4 && (TILES == 2 || TILES == 4) {
                let Some(table) = tables.0 else {
                    return false;
                };
                let offsets = window.code_offsets;
                for &offset in offsets.iter().skip(4).take(4) {
                    prefetch_l1(window.packed_rows[offset + byte_off..].as_ptr());
                }
                let mut start = 0_usize;
                for &quad in offsets.as_chunks::<4>().0 {
                    if let Some(next) = offsets
                        .get(start + 4..)
                        .and_then(|tail| tail.first_chunk::<4>())
                    {
                        for &offset in next {
                            prefetch_l1(window.packed_rows[offset + byte_off..].as_ptr());
                        }
                    }
                    if TILES == 2 {
                        let unpacked =
                            unpack_4bit_row_quad_tiles2(window.packed_rows, quad, byte_off, table);
                        let tiles: [[float32x4_t; TILES]; 4] =
                            unpacked.map(|row| std::array::from_fn(|t| row[t]));
                        accumulate_v4_quad_rows(
                            &mut acc,
                            tiles,
                            &window.weighted[start..start + 4],
                            head_start,
                        );
                    } else {
                        let unpacked =
                            unpack_4bit_row_quad_tiles4(window.packed_rows, quad, byte_off, table);
                        let tiles: [[float32x4_t; TILES]; 4] =
                            unpacked.map(|row| std::array::from_fn(|t| row[t]));
                        accumulate_v4_quad_rows(
                            &mut acc,
                            tiles,
                            &window.weighted[start..start + 4],
                            head_start,
                        );
                    }
                    start += 4;
                }
                if TILES == 2 {
                    for &pair in offsets[start..].as_chunks::<2>().0 {
                        for tiles in unpack_4bit_row_pair(window.packed_rows, pair, byte_off, table)
                        {
                            let weights = &window.weighted[start][head_start..head_start + H];
                            for (head_acc, &weight) in acc.iter_mut().zip(weights) {
                                let scale_vec = vdupq_n_f32(weight);
                                for (sum, tile) in head_acc.iter_mut().zip(tiles) {
                                    *sum = vaddq_f32(*sum, vmulq_f32(scale_vec, tile));
                                }
                            }
                            start += 1;
                        }
                    }
                }
                for (index, &offset) in offsets.iter().enumerate().skip(start) {
                    let slice = &window.packed_rows[offset + byte_off..][..strip_bytes];
                    let Some(tiles) = unpack_strip_tiles::<BITS, TILES>(slice, tables.0, tables.1)
                    else {
                        return false;
                    };
                    let weights = &window.weighted[index][head_start..head_start + H];
                    for (head_acc, &weight) in acc.iter_mut().zip(weights) {
                        let scale_vec = vdupq_n_f32(weight);
                        for (sum, tile) in head_acc.iter_mut().zip(tiles) {
                            *sum = vaddq_f32(*sum, vmulq_f32(scale_vec, tile));
                        }
                    }
                }
            } else if !visit_value_strips::<BITS, TILES>(
                window.packed_rows,
                window.code_offsets,
                strip,
                tables,
                |index, tiles| {
                    let weights = &window.weighted[index][head_start..head_start + H];
                    for (head_acc, &weight) in acc.iter_mut().zip(weights) {
                        let scale_vec = vdupq_n_f32(weight);
                        for (sum, tile) in head_acc.iter_mut().zip(tiles) {
                            *sum = vaddq_f32(*sum, vmulq_f32(scale_vec, tile));
                        }
                    }
                },
            ) {
                return false;
            }
            let mut strip_finite = vdupq_n_u32(u32::MAX);
            for head_acc in &acc {
                for &vec in head_acc {
                    let abs = vandq_u32(vreinterpretq_u32_f32(vec), magnitude);
                    strip_finite = vandq_u32(strip_finite, vcltq_u32(abs, infinity));
                }
            }
            if vminvq_u32(strip_finite) == 0 {
                return false;
            }
            for (h, head_acc) in acc.iter().enumerate() {
                for (t, &vec) in head_acc.iter().enumerate() {
                    // SAFETY: chan_base + t * 4 + 4 <= DIMENSION.
                    unsafe {
                        vst1q_f32(
                            outputs[head_start + h][chan_base + t * 4..].as_mut_ptr(),
                            vec,
                        );
                    }
                }
            }
        }
        true
    }

    #[target_feature(enable = "neon")]
    fn dispatch_strided_group_window<const BITS: u8, const G: usize>(
        window: PreparedGroupWindow<'_, G>,
        tables: (Option<FourBitTables>, Option<ThreeBitStripTables>),
        outputs: &mut [[f32; DIMENSION]; G],
    ) -> bool {
        if G <= 4 {
            return match G {
                1 => accumulate_strided_strip_batch::<BITS, G, 4, 1>(window, 0, tables, outputs),
                2 => accumulate_strided_strip_batch::<BITS, G, 4, 2>(window, 0, tables, outputs),
                3 => accumulate_strided_strip_batch::<BITS, G, 4, 3>(window, 0, tables, outputs),
                _ => accumulate_strided_strip_batch::<BITS, G, 4, 4>(window, 0, tables, outputs),
            };
        }
        let mut head_start = 0_usize;
        while head_start < G {
            let step = (G - head_start).min(6);
            let ok = match step {
                1 => accumulate_strided_strip_batch::<BITS, G, 2, 1>(
                    window, head_start, tables, outputs,
                ),
                2 => accumulate_strided_strip_batch::<BITS, G, 2, 2>(
                    window, head_start, tables, outputs,
                ),
                3 => accumulate_strided_strip_batch::<BITS, G, 2, 3>(
                    window, head_start, tables, outputs,
                ),
                4 => accumulate_strided_strip_batch::<BITS, G, 2, 4>(
                    window, head_start, tables, outputs,
                ),
                5 => accumulate_strided_strip_batch::<BITS, G, 2, 5>(
                    window, head_start, tables, outputs,
                ),
                _ => accumulate_strided_strip_batch::<BITS, G, 2, 6>(
                    window, head_start, tables, outputs,
                ),
            };
            if !ok {
                return false;
            }
            head_start += step;
        }
        true
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Strided NEON value accumulator accepts explicit slice, stride, offset, scales, and head-major weights."
    )]
    pub(super) fn accumulate_strided_rows_group<const G: usize>(
        packed_rows: &[u8],
        row_stride: usize,
        code_offset: usize,
        row_scales: &[f32],
        score_rows: [&[f32]; G],
        bits: u8,
        centroids: &[f32; 16],
        outputs: &mut [[f32; DIMENSION]; G],
    ) -> bool {
        let span = [StridedRecordSpan {
            packed_rows,
            row_stride,
            scale_offset: 0,
            code_offset,
            rows: row_scales.len(),
        }];
        if bits == 4 {
            // SAFETY: caller detects NEON and validates strided spans, scales, and finite weights.
            unsafe {
                accumulate_strided_preweighted_group::<4, G, _>(
                    &span,
                    SliceScaleReader(row_scales),
                    score_rows,
                    centroids,
                    outputs,
                )
            }
        } else {
            // SAFETY: caller detects NEON and validates strided 3-bit spans, scales, and finite weights.
            unsafe {
                accumulate_strided_preweighted_group::<3, G, _>(
                    &span,
                    SliceScaleReader(row_scales),
                    score_rows,
                    centroids,
                    outputs,
                )
            }
        }
    }

    #[target_feature(enable = "neon")]
    fn accumulate_strided_preweighted_group<
        const BITS: u8,
        const G: usize,
        S: WindowScaleReader,
    >(
        spans: &[StridedRecordSpan<'_>],
        scale_reader: S,
        score_rows: [&[f32]; G],
        centroids: &[f32; 16],
        outputs: &mut [[f32; DIMENSION]; G],
    ) -> bool {
        const ROWS: usize = 64;
        let tables = build_strip_tables::<BITS>(centroids);
        let mut weighted = [[0.0_f32; G]; ROWS];
        let mut code_offsets = [0_usize; ROWS];
        let mut token = 0_usize;
        for &span in spans {
            if span.rows == 0 {
                continue;
            }
            // The validated span already contains rows * row_stride bytes.
            let block_bytes = span.rows.min(ROWS) * span.row_stride;
            for packed_rows in span.packed_rows.chunks(block_bytes) {
                let mut active = 0_usize;
                let window_rows = packed_rows.len() / span.row_stride;
                let code_bytes = if BITS == 4 { 128 } else { 96 };
                for (index, row) in packed_rows.chunks_exact(span.row_stride).enumerate() {
                    if scale_reader.has_inline_scale() && index + 4 < window_rows {
                        prefetch_strided_record_lines(
                            packed_rows,
                            (index + 4) * span.row_stride,
                            Some(span.scale_offset),
                            span.code_offset,
                            code_bytes,
                        );
                    }
                    let scale = scale_reader.row_scale(row, token, span.scale_offset);
                    if !scale.is_finite() {
                        return false;
                    }
                    // Validate as we stage each window. The accumulator remains
                    // private if a malformed row appears in a later window.
                    let products = score_rows.map(|scores| scores[token] * scale);
                    if products.iter().any(|product| !product.is_finite()) {
                        return false;
                    }
                    // Private sums start at +0. Separate finite binary32
                    // additions cannot create -0 from a nonnegative zero
                    // or nonzero finite sum. Adding a weighted +/-0 times a
                    // finite centroid therefore leaves every sum unchanged.
                    // Drop such rows only after checking every product.
                    if products.iter().any(|&product| product != 0.0) {
                        code_offsets[active] = index * span.row_stride + span.code_offset;
                        weighted[active] = products;
                        active += 1;
                    }
                    token += 1;
                }
                if active == 0 {
                    continue;
                }
                let window = PreparedGroupWindow {
                    packed_rows,
                    code_offsets: &code_offsets[..active],
                    weighted: &weighted[..active],
                };
                if !dispatch_strided_group_window::<BITS, G>(window, tables, outputs) {
                    return false;
                }
            }
        }
        true
    }

    pub(super) fn accumulate_strided_record_spans_group<const G: usize>(
        spans: &[StridedRecordSpan<'_>],
        score_rows: [&[f32]; G],
        bits: u8,
        centroids: &[f32; 16],
        outputs: &mut [[f32; DIMENSION]; G],
    ) -> bool {
        if spans.is_empty() {
            return true;
        }
        if bits == 4 {
            // SAFETY: caller detects NEON and validates span and score extents.
            unsafe {
                accumulate_strided_preweighted_group::<4, G, _>(
                    spans,
                    SpanInlineScaleReader,
                    score_rows,
                    centroids,
                    outputs,
                )
            }
        } else {
            // SAFETY: caller detects NEON and validates 3-bit span and score extents.
            unsafe {
                accumulate_strided_preweighted_group::<3, G, _>(
                    spans,
                    SpanInlineScaleReader,
                    score_rows,
                    centroids,
                    outputs,
                )
            }
        }
    }

    #[derive(Clone, Copy)]
    enum PairStrip<'a> {
        Packed {
            rows: &'a [u8],
            offsets: &'a [usize],
            tables: &'a (Option<FourBitTables>, Option<ThreeBitStripTables>),
        },
        Buffered(&'a [[float32x4_t; 2]]),
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn accumulate_pair_strip_heads<const BITS: u8, const G: usize, const H: usize>(
        source: PairStrip<'_>,
        weighted0: &[[f32; G]],
        weighted1: &[[f32; G]],
        chan_base: usize,
        head_start: usize,
        outputs: &mut [[[f32; DIMENSION]; G]; 2],
    ) -> bool {
        let magnitude = vdupq_n_u32(0x7fff_ffff);
        let infinity = vdupq_n_u32(0x7f80_0000);
        let mut acc0: [[float32x4_t; 2]; H] = std::array::from_fn(|h| {
            std::array::from_fn(|t| {
                // SAFETY: chan_base + t * 4 + 4 <= DIMENSION.
                unsafe { vld1q_f32(outputs[0][head_start + h][chan_base + t * 4..].as_ptr()) }
            })
        });
        let mut acc1: [[float32x4_t; 2]; H] = std::array::from_fn(|h| {
            std::array::from_fn(|t| {
                // SAFETY: chan_base + t * 4 + 4 <= DIMENSION.
                unsafe { vld1q_f32(outputs[1][head_start + h][chan_base + t * 4..].as_ptr()) }
            })
        });
        let mut consume = |index: usize, tiles: [float32x4_t; 2]| {
            let w0 = &weighted0[index];
            let w1 = &weighted1[index];
            for h in 0..H {
                let s0_vec = vdupq_n_f32(w0[head_start + h]);
                acc0[h][0] = vaddq_f32(acc0[h][0], vmulq_f32(s0_vec, tiles[0]));
                acc0[h][1] = vaddq_f32(acc0[h][1], vmulq_f32(s0_vec, tiles[1]));
                let s1_vec = vdupq_n_f32(w1[head_start + h]);
                acc1[h][0] = vaddq_f32(acc1[h][0], vmulq_f32(s1_vec, tiles[0]));
                acc1[h][1] = vaddq_f32(acc1[h][1], vmulq_f32(s1_vec, tiles[1]));
            }
        };
        match source {
            PairStrip::Packed {
                rows,
                offsets,
                tables,
            } => {
                if !visit_value_strips::<BITS, 2>(rows, offsets, chan_base / 8, *tables, consume) {
                    return false;
                }
            }
            PairStrip::Buffered(tiles) => {
                for (index, &tile) in tiles.iter().enumerate() {
                    consume(index, tile);
                }
            }
        }
        let mut strip_finite = vdupq_n_u32(u32::MAX);
        for head_acc in acc0.iter().chain(acc1.iter()) {
            for &vec in head_acc {
                let abs = vandq_u32(vreinterpretq_u32_f32(vec), magnitude);
                strip_finite = vandq_u32(strip_finite, vcltq_u32(abs, infinity));
            }
        }
        if vminvq_u32(strip_finite) == 0 {
            return false;
        }
        for (h, head_acc) in acc0.iter().enumerate() {
            for (t, &vec) in head_acc.iter().enumerate() {
                // SAFETY: chan_base + t * 4 + 4 <= DIMENSION.
                unsafe {
                    vst1q_f32(
                        outputs[0][head_start + h][chan_base + t * 4..].as_mut_ptr(),
                        vec,
                    );
                }
            }
        }
        for (h, head_acc) in acc1.iter().enumerate() {
            for (t, &vec) in head_acc.iter().enumerate() {
                // SAFETY: chan_base + t * 4 + 4 <= DIMENSION.
                unsafe {
                    vst1q_f32(
                        outputs[1][head_start + h][chan_base + t * 4..].as_mut_ptr(),
                        vec,
                    );
                }
            }
        }
        true
    }

    #[target_feature(enable = "neon")]
    fn accumulate_pair_window<const BITS: u8, const G: usize>(
        packed_rows: &[u8],
        active_offsets: &[usize],
        active_w0: &[[f32; G]],
        active_w1: &[[f32; G]],
        tables: (Option<FourBitTables>, Option<ThreeBitStripTables>),
        strip_buffer: &mut [[float32x4_t; 2]],
        outputs: &mut [[[f32; DIMENSION]; G]; 2],
    ) -> bool {
        const TILES: usize = 2;
        let strip_chans = TILES * 4;
        let strips = DIMENSION / strip_chans;
        for strip in 0..strips {
            let chan_base = strip * strip_chans;
            // One head block consumes the strip just once. Stream directly
            // into both tokens' sums, retaining the two binary32 roundings.
            if G <= 3 {
                let source = PairStrip::Packed {
                    rows: packed_rows,
                    offsets: active_offsets,
                    tables: &tables,
                };
                if !accumulate_pair_strip_heads::<BITS, G, G>(
                    source, active_w0, active_w1, chan_base, 0, outputs,
                ) {
                    return false;
                }
                continue;
            }
            // Larger groups still decode once and reuse the strip for each
            // subsequent head block.
            let active_unpacked = &mut strip_buffer[..active_offsets.len()];
            if !visit_value_strips::<BITS, TILES>(
                packed_rows,
                active_offsets,
                strip,
                tables,
                |index, tiles| active_unpacked[index] = tiles,
            ) {
                return false;
            }
            let mut head_start = 0_usize;
            while head_start < G {
                let step = (G - head_start).min(3);
                let ok = match step {
                    1 => accumulate_pair_strip_heads::<BITS, G, 1>(
                        PairStrip::Buffered(active_unpacked),
                        active_w0,
                        active_w1,
                        chan_base,
                        head_start,
                        outputs,
                    ),
                    2 => accumulate_pair_strip_heads::<BITS, G, 2>(
                        PairStrip::Buffered(active_unpacked),
                        active_w0,
                        active_w1,
                        chan_base,
                        head_start,
                        outputs,
                    ),
                    _ => accumulate_pair_strip_heads::<BITS, G, 3>(
                        PairStrip::Buffered(active_unpacked),
                        active_w0,
                        active_w1,
                        chan_base,
                        head_start,
                        outputs,
                    ),
                };
                if !ok {
                    return false;
                }
                head_start += step;
            }
        }
        true
    }

    #[target_feature(enable = "neon")]
    fn accumulate_strided_preweighted_pair<const BITS: u8, const G: usize, S: WindowScaleReader>(
        spans: &[StridedRecordSpan<'_>],
        scale_reader: S,
        score_rows0: [&[f32]; G],
        score_rows1: [&[f32]; G],
        centroids: &[f32; 16],
        outputs: &mut [[[f32; DIMENSION]; G]; 2],
    ) -> bool {
        const ROWS: usize = 64;
        const TILES: usize = 2;
        let tables = build_strip_tables::<BITS>(centroids);
        let mut weighted0 = [[0.0_f32; G]; ROWS];
        let mut weighted1 = [[0.0_f32; G]; ROWS];
        let mut active_offsets = [0_usize; ROWS];
        let mut storage;
        let strip_buffer: &mut [_] = if G <= 3 {
            &mut []
        } else {
            storage = [[vdupq_n_f32(0.0); TILES]; ROWS];
            &mut storage
        };
        let mut token = 0_usize;
        for &span in spans {
            if span.rows == 0 {
                continue;
            }
            // The validated span already contains rows * row_stride bytes.
            let block_bytes = span.rows.min(ROWS) * span.row_stride;
            for packed_rows in span.packed_rows.chunks(block_bytes) {
                let mut active_count = 0_usize;
                let window_rows = packed_rows.len() / span.row_stride;
                let code_bytes = if BITS == 4 { 128 } else { 96 };
                for (r, row) in packed_rows.chunks_exact(span.row_stride).enumerate() {
                    if scale_reader.has_inline_scale() && r + 4 < window_rows {
                        prefetch_strided_record_lines(
                            packed_rows,
                            (r + 4) * span.row_stride,
                            Some(span.scale_offset),
                            span.code_offset,
                            code_bytes,
                        );
                    }
                    let scale = scale_reader.row_scale(row, token, span.scale_offset);
                    if !scale.is_finite() {
                        return false;
                    }
                    // Validate as we stage each window. The accumulator remains
                    // private if a malformed row appears in a later window.
                    let p0 = score_rows0.map(|scores| scores[token] * scale);
                    let p1 = score_rows1.map(|scores| scores[token] * scale);
                    if p0
                        .iter()
                        .chain(p1.iter())
                        .any(|product| !product.is_finite())
                    {
                        return false;
                    }
                    // Preserve both tokens' causal row order while dropping
                    // rows whose weighted contributions all round to zero.
                    if p0.iter().chain(p1.iter()).any(|&product| product != 0.0) {
                        active_offsets[active_count] = r * span.row_stride + span.code_offset;
                        weighted0[active_count] = p0;
                        weighted1[active_count] = p1;
                        active_count += 1;
                    }
                    token += 1;
                }
                if active_count == 0 {
                    continue;
                }
                if !accumulate_pair_window::<BITS, G>(
                    packed_rows,
                    &active_offsets[..active_count],
                    &weighted0[..active_count],
                    &weighted1[..active_count],
                    tables,
                    strip_buffer,
                    outputs,
                ) {
                    return false;
                }
            }
        }
        true
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Strided NEON pair accumulator accepts explicit slice, stride, offset, scales, and both head-major weights."
    )]
    pub(super) fn accumulate_strided_rows_pair<const G: usize>(
        packed_rows: &[u8],
        row_stride: usize,
        code_offset: usize,
        row_scales: &[f32],
        score_rows0: [&[f32]; G],
        score_rows1: [&[f32]; G],
        bits: u8,
        centroids: &[f32; 16],
        outputs: &mut [[[f32; DIMENSION]; G]; 2],
    ) -> bool {
        let span = [StridedRecordSpan {
            packed_rows,
            row_stride,
            scale_offset: 0,
            code_offset,
            rows: row_scales.len(),
        }];
        if bits == 4 {
            // SAFETY: caller detects NEON and validates strided spans, scales, and finite weights.
            unsafe {
                accumulate_strided_preweighted_pair::<4, G, _>(
                    &span,
                    SliceScaleReader(row_scales),
                    score_rows0,
                    score_rows1,
                    centroids,
                    outputs,
                )
            }
        } else {
            // SAFETY: caller detects NEON and validates strided 3-bit spans, scales, and finite weights.
            unsafe {
                accumulate_strided_preweighted_pair::<3, G, _>(
                    &span,
                    SliceScaleReader(row_scales),
                    score_rows0,
                    score_rows1,
                    centroids,
                    outputs,
                )
            }
        }
    }

    pub(super) fn accumulate_strided_record_spans_pair<const G: usize>(
        spans: &[StridedRecordSpan<'_>],
        score_rows0: [&[f32]; G],
        score_rows1: [&[f32]; G],
        bits: u8,
        centroids: &[f32; 16],
        outputs: &mut [[[f32; DIMENSION]; G]; 2],
    ) -> bool {
        if spans.is_empty() {
            return true;
        }
        if bits == 4 {
            // SAFETY: caller detects NEON and validates all spans and head-major weights.
            unsafe {
                accumulate_strided_preweighted_pair::<4, G, _>(
                    spans,
                    SpanInlineScaleReader,
                    score_rows0,
                    score_rows1,
                    centroids,
                    outputs,
                )
            }
        } else {
            // SAFETY: caller detects NEON and validates all 3-bit spans and head-major weights.
            unsafe {
                accumulate_strided_preweighted_pair::<3, G, _>(
                    spans,
                    SpanInlineScaleReader,
                    score_rows0,
                    score_rows1,
                    centroids,
                    outputs,
                )
            }
        }
    }

    pub(super) fn normalize(values: &mut [f32; DIMENSION], scale: f32) -> bool {
        // SAFETY: caller detects baseline NEON and passes a unique 256-float array.
        unsafe { normalize_neon(values, scale) }
    }

    #[target_feature(enable = "neon")]
    fn normalize_neon(values: &mut [f32; DIMENSION], scale: f32) -> bool {
        let mut staged = [0.0_f32; DIMENSION];
        let divisor = vdupq_n_f32(scale);
        let magnitude = vdupq_n_u32(0x7fff_ffff);
        let infinity = vdupq_n_u32(0x7f80_0000);
        let mut finite = vdupq_n_u32(u32::MAX);
        for (src, dst) in values
            .as_chunks::<4>()
            .0
            .iter()
            .zip(staged.as_chunks_mut::<4>().0)
        {
            // SAFETY: src is a four-element array slice of initialized coordinates.
            let vec = unsafe { vld1q_f32(src.as_ptr()) };
            // Exact equivalence to the binary64 oracle in round-to-nearest:
            // |x / scale| = (a / b) * 2^k, with positive integer binary32
            // significands a,b < 2^24 (including subnormals). Any positive
            // binary32 rounding midpoint m = c * 2^j has odd c < 2^25,
            // including half-minimum-subnormal and overflow boundaries.
            // The ratio q/m is (a * 2^(k-j))/(b*c). If k >= j its integer
            // denominator is < 2^49. Otherwise, for q/m in [1/2,2], the
            // denominator b*c*2^(j-k) is <= 2*a < 2^25. Thus a non-midpoint
            // quotient differs from m by > 2^-49 relative, too far for
            // binary64 rounding to land on m. A true midpoint is exactly
            // representable in binary64. The finite binary32 quotient range
            // also fits normal binary64, and division preserves signed zero.
            let normalized = vdivq_f32(vec, divisor);
            // A nonfinite numerator divided by an admitted finite positive
            // scale cannot become finite; one result mask covers both.
            let out_abs = vandq_u32(vreinterpretq_u32_f32(normalized), magnitude);
            finite = vandq_u32(finite, vcltq_u32(out_abs, infinity));
            // SAFETY: dst is a unique four-element slice of the staging buffer.
            unsafe { vst1q_f32(dst.as_mut_ptr(), normalized) };
        }
        if vminvq_u32(finite) == 0 {
            return false;
        }
        *values = staged;
        true
    }

    pub(super) fn quantize_pack(
        values: &[f32; DIMENSION],
        bits: u8,
        centroids: &[f32; 16],
        packed: &mut [u8],
    ) -> bool {
        if bits == 4 {
            // SAFETY: caller detects NEON and validates 128-byte output and finite codebook.
            unsafe { quantize_pack_neon::<4>(values, centroids, packed) }
        } else {
            // SAFETY: caller detects NEON and validates 96-byte output and finite codebook.
            unsafe { quantize_pack_neon::<3>(values, centroids, packed) }
        }
    }

    struct NearestState {
        dist0: float32x4_t,
        dist1: float32x4_t,
        code0: uint32x4_t,
        code1: uint32x4_t,
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn step_nearest(
        vals0: float32x4_t,
        vals1: float32x4_t,
        state: &mut NearestState,
        centroid: float32x4_t,
        code: u32,
    ) {
        let cand = vdupq_n_u32(code);
        let dist0 = vabdq_f32(vals0, centroid);
        let dist1 = vabdq_f32(vals1, centroid);
        let lt0 = vcltq_f32(dist0, state.dist0);
        let lt1 = vcltq_f32(dist1, state.dist1);
        state.dist0 = vbslq_f32(lt0, dist0, state.dist0);
        state.dist1 = vbslq_f32(lt1, dist1, state.dist1);
        state.code0 = vbslq_u32(lt0, cand, state.code0);
        state.code1 = vbslq_u32(lt1, cand, state.code1);
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn linear_nearest_block<const BITS: u8>(
        vals0: float32x4_t,
        vals1: float32x4_t,
        c0: float32x4_t,
        c1: float32x4_t,
        c2: float32x4_t,
        c3: float32x4_t,
    ) -> (uint32x4_t, uint32x4_t) {
        let c0_lane0 = vdupq_laneq_f32::<0>(c0);
        let mut state = NearestState {
            dist0: vabdq_f32(vals0, c0_lane0),
            dist1: vabdq_f32(vals1, c0_lane0),
            code0: vdupq_n_u32(0),
            code1: vdupq_n_u32(0),
        };
        step_nearest(vals0, vals1, &mut state, vdupq_laneq_f32::<1>(c0), 1);
        step_nearest(vals0, vals1, &mut state, vdupq_laneq_f32::<2>(c0), 2);
        step_nearest(vals0, vals1, &mut state, vdupq_laneq_f32::<3>(c0), 3);
        step_nearest(vals0, vals1, &mut state, vdupq_laneq_f32::<0>(c1), 4);
        step_nearest(vals0, vals1, &mut state, vdupq_laneq_f32::<1>(c1), 5);
        step_nearest(vals0, vals1, &mut state, vdupq_laneq_f32::<2>(c1), 6);
        step_nearest(vals0, vals1, &mut state, vdupq_laneq_f32::<3>(c1), 7);
        if BITS == 4 {
            step_nearest(vals0, vals1, &mut state, vdupq_laneq_f32::<0>(c2), 8);
            step_nearest(vals0, vals1, &mut state, vdupq_laneq_f32::<1>(c2), 9);
            step_nearest(vals0, vals1, &mut state, vdupq_laneq_f32::<2>(c2), 10);
            step_nearest(vals0, vals1, &mut state, vdupq_laneq_f32::<3>(c2), 11);
            step_nearest(vals0, vals1, &mut state, vdupq_laneq_f32::<0>(c3), 12);
            step_nearest(vals0, vals1, &mut state, vdupq_laneq_f32::<1>(c3), 13);
            step_nearest(vals0, vals1, &mut state, vdupq_laneq_f32::<2>(c3), 14);
            step_nearest(vals0, vals1, &mut state, vdupq_laneq_f32::<3>(c3), 15);
        }
        (state.code0, state.code1)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn lookup_centroid<const BITS: u8>(
        codes: uint32x4_t,
        table4: uint8x16x4_t,
        table3: uint8x16x2_t,
        mul_04: uint32x4_t,
        offsets: uint8x16_t,
    ) -> float32x4_t {
        let bases = vreinterpretq_u8_u32(vmulq_u32(codes, mul_04));
        let idx = vorrq_u8(bases, offsets);
        if BITS == 4 {
            vreinterpretq_f32_u8(vqtbl4q_u8(table4, idx))
        } else {
            vreinterpretq_f32_u8(vqtbl2q_u8(table3, idx))
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    #[expect(
        clippy::too_many_arguments,
        reason = "Binary-search quantization keeps loaded codebook registers and lookup tables in registers."
    )]
    fn binary_nearest_block<const BITS: u8>(
        vals0: float32x4_t,
        vals1: float32x4_t,
        c0: float32x4_t,
        c1: float32x4_t,
        c2: float32x4_t,
        c3: float32x4_t,
        table4: uint8x16x4_t,
        table3: uint8x16x2_t,
        mul_04: uint32x4_t,
        offsets: uint8x16_t,
    ) -> (uint32x4_t, uint32x4_t) {
        let (mut code0, mut code1) = if BITS == 4 {
            let c8 = vdupq_laneq_f32::<0>(c2);
            let c4 = vdupq_laneq_f32::<0>(c1);
            let c12 = vdupq_laneq_f32::<0>(c3);
            let ge8_0 = vcgeq_f32(vals0, c8);
            let ge8_1 = vcgeq_f32(vals1, c8);
            let mut k0 = vandq_u32(ge8_0, vdupq_n_u32(8));
            let mut k1 = vandq_u32(ge8_1, vdupq_n_u32(8));

            let mid4_0 = vbslq_f32(ge8_0, c12, c4);
            let mid4_1 = vbslq_f32(ge8_1, c12, c4);
            k0 = vorrq_u32(k0, vandq_u32(vcgeq_f32(vals0, mid4_0), vdupq_n_u32(4)));
            k1 = vorrq_u32(k1, vandq_u32(vcgeq_f32(vals1, mid4_1), vdupq_n_u32(4)));

            let cand2_0 = vorrq_u32(k0, vdupq_n_u32(2));
            let cand2_1 = vorrq_u32(k1, vdupq_n_u32(2));
            let mid2_0 = lookup_centroid::<4>(cand2_0, table4, table3, mul_04, offsets);
            let mid2_1 = lookup_centroid::<4>(cand2_1, table4, table3, mul_04, offsets);
            k0 = vbslq_u32(vcgeq_f32(vals0, mid2_0), cand2_0, k0);
            k1 = vbslq_u32(vcgeq_f32(vals1, mid2_1), cand2_1, k1);
            (k0, k1)
        } else {
            let c4 = vdupq_laneq_f32::<0>(c1);
            let c2 = vdupq_laneq_f32::<2>(c0);
            let c6 = vdupq_laneq_f32::<2>(c1);
            let ge4_0 = vcgeq_f32(vals0, c4);
            let ge4_1 = vcgeq_f32(vals1, c4);
            let mut k0 = vandq_u32(ge4_0, vdupq_n_u32(4));
            let mut k1 = vandq_u32(ge4_1, vdupq_n_u32(4));

            let mid2_0 = vbslq_f32(ge4_0, c6, c2);
            let mid2_1 = vbslq_f32(ge4_1, c6, c2);
            k0 = vorrq_u32(k0, vandq_u32(vcgeq_f32(vals0, mid2_0), vdupq_n_u32(2)));
            k1 = vorrq_u32(k1, vandq_u32(vcgeq_f32(vals1, mid2_1), vdupq_n_u32(2)));
            (k0, k1)
        };

        let cand1_0 = vorrq_u32(code0, vdupq_n_u32(1));
        let cand1_1 = vorrq_u32(code1, vdupq_n_u32(1));
        let mid1_0 = lookup_centroid::<BITS>(cand1_0, table4, table3, mul_04, offsets);
        let mid1_1 = lookup_centroid::<BITS>(cand1_1, table4, table3, mul_04, offsets);
        code0 = vbslq_u32(vcgeq_f32(vals0, mid1_0), cand1_0, code0);
        code1 = vbslq_u32(vcgeq_f32(vals1, mid1_1), cand1_1, code1);

        let max_code = vdupq_n_u32(if BITS == 4 { 15 } else { 7 });
        let ones = vdupq_n_u32(1);
        let upper0 = vminq_u32(vaddq_u32(code0, ones), max_code);
        let upper1 = vminq_u32(vaddq_u32(code1, ones), max_code);
        let dist_lo0 = vabdq_f32(
            vals0,
            lookup_centroid::<BITS>(code0, table4, table3, mul_04, offsets),
        );
        let dist_lo1 = vabdq_f32(
            vals1,
            lookup_centroid::<BITS>(code1, table4, table3, mul_04, offsets),
        );
        let dist_hi0 = vabdq_f32(
            vals0,
            lookup_centroid::<BITS>(upper0, table4, table3, mul_04, offsets),
        );
        let dist_hi1 = vabdq_f32(
            vals1,
            lookup_centroid::<BITS>(upper1, table4, table3, mul_04, offsets),
        );
        let lt0 = vcltq_f32(dist_hi0, dist_lo0);
        let lt1 = vcltq_f32(dist_hi1, dist_lo1);
        let best_code0 = vbslq_u32(lt0, upper0, code0);
        let best_code1 = vbslq_u32(lt1, upper1, code1);
        let best_dist0 = vbslq_f32(lt0, dist_hi0, dist_lo0);
        let best_dist1 = vbslq_f32(lt1, dist_hi1, dist_lo1);

        // Large coordinates can round multiple adjacent distances to the same f32;
        // if any lane ties its left neighbor, resolve the plateau with the exact linear scan.
        let prev0 = vqsubq_u32(best_code0, ones);
        let prev1 = vqsubq_u32(best_code1, ones);
        let prev_dist0 = vabdq_f32(
            vals0,
            lookup_centroid::<BITS>(prev0, table4, table3, mul_04, offsets),
        );
        let prev_dist1 = vabdq_f32(
            vals1,
            lookup_centroid::<BITS>(prev1, table4, table3, mul_04, offsets),
        );
        let zeros = vdupq_n_u32(0);
        let tie0 = vandq_u32(
            vcgtq_u32(best_code0, zeros),
            vceqq_f32(prev_dist0, best_dist0),
        );
        let tie1 = vandq_u32(
            vcgtq_u32(best_code1, zeros),
            vceqq_f32(prev_dist1, best_dist1),
        );
        if vmaxvq_u32(vorrq_u32(tie0, tie1)) != 0 {
            return linear_nearest_block::<BITS>(vals0, vals1, c0, c1, c2, c3);
        }
        (best_code0, best_code1)
    }

    pub(super) fn quantize_pack_thresholds(
        values: &[f32; DIMENSION],
        bits: u8,
        thresholds: &[f32; 16],
        packed: &mut [u8],
    ) -> bool {
        if bits == 4 {
            // SAFETY: caller detects NEON and validates the 128-byte output.
            unsafe { quantize_pack_thresholds_neon::<4>(values, thresholds, packed) }
        } else {
            // SAFETY: caller detects NEON and validates the 96-byte output.
            unsafe { quantize_pack_thresholds_neon::<3>(values, thresholds, packed) }
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn threshold_codes<const BITS: u8>(
        values: float32x4_t,
        first: float32x4_t,
        second_low: float32x4_t,
        second_high: float32x4_t,
        table4: uint8x16x4_t,
        table3: uint8x16x2_t,
        offsets: uint8x16_t,
    ) -> uint32x4_t {
        let half = vdupq_n_u32(1 << (BITS - 1));
        let quarter = vdupq_n_u32(1 << (BITS - 2));
        let high = vcgeq_f32(values, first);
        let second = vbslq_f32(high, second_high, second_low);
        let mut codes = vorrq_u32(
            vandq_u32(high, half),
            vandq_u32(vcgeq_f32(values, second), quarter),
        );
        let mul_04 = vdupq_n_u32(0x0404_0404);
        if BITS == 4 {
            let candidates = vorrq_u32(codes, vdupq_n_u32(2));
            let thresholds = lookup_centroid::<4>(candidates, table4, table3, mul_04, offsets);
            codes = vbslq_u32(vcgeq_f32(values, thresholds), candidates, codes);
        }
        let candidates = vorrq_u32(codes, vdupq_n_u32(1));
        let thresholds = lookup_centroid::<BITS>(candidates, table4, table3, mul_04, offsets);
        vbslq_u32(vcgeq_f32(values, thresholds), candidates, codes)
    }

    #[target_feature(enable = "neon")]
    fn quantize_pack_thresholds_neon<const BITS: u8>(
        values: &[f32; DIMENSION],
        thresholds: &[f32; 16],
        packed: &mut [u8],
    ) -> bool {
        let mut staged = [0_u8; DIMENSION / 2];
        let table4 = codebook_bytes(thresholds);
        let table3 = codebook_bytes_3(thresholds);
        let offsets = tile_offsets();
        let first = vdupq_n_f32(thresholds[1 << (BITS - 1)]);
        let second_low = vdupq_n_f32(thresholds[1 << (BITS - 2)]);
        let second_high = vdupq_n_f32(thresholds[3 << (BITS - 2)]);
        let (shifts_lo, shifts_hi) = if BITS == 4 {
            (&FOUR_BIT_PACK_SHIFTS_LO, &FOUR_BIT_PACK_SHIFTS_HI)
        } else {
            (&THREE_BIT_PACK_SHIFTS_LO, &THREE_BIT_PACK_SHIFTS_HI)
        };
        // SAFETY: both shift arrays contain four initialized values.
        let sh_lo = unsafe { vld1q_s32(shifts_lo.as_ptr()) };
        // SAFETY: both shift arrays contain four initialized values.
        let sh_hi = unsafe { vld1q_s32(shifts_hi.as_ptr()) };
        let limit = vdupq_n_f32(super::ORDERED_PACK_LIMIT);
        let mut bounded = vdupq_n_u32(u32::MAX);
        let byte_stride = usize::from(BITS);
        for (index, block) in values.as_chunks::<8>().0.iter().enumerate() {
            // SAFETY: each block contains eight initialized binary32 values.
            let vals0 = unsafe { vld1q_f32(block.as_ptr()) };
            // SAFETY: block[4..] contains the remaining four values.
            let vals1 = unsafe { vld1q_f32(block[4..].as_ptr()) };
            // Ordered <= rejects NaNs and infinities as well as finite values
            // outside the proven interval, without a separate row scan.
            bounded = vandq_u32(bounded, vcleq_f32(vabsq_f32(vals0), limit));
            bounded = vandq_u32(bounded, vcleq_f32(vabsq_f32(vals1), limit));
            let code0 = threshold_codes::<BITS>(
                vals0,
                first,
                second_low,
                second_high,
                table4,
                table3,
                offsets,
            );
            let code1 = threshold_codes::<BITS>(
                vals1,
                first,
                second_low,
                second_high,
                table4,
                table3,
                offsets,
            );
            let packed_word =
                vaddvq_u32(vorrq_u32(vshlq_u32(code0, sh_lo), vshlq_u32(code1, sh_hi)));
            let offset = index * byte_stride;
            staged[offset..offset + byte_stride]
                .copy_from_slice(&packed_word.to_le_bytes()[..byte_stride]);
        }
        if vminvq_u32(bounded) == 0 {
            return false;
        }
        packed.copy_from_slice(&staged[..DIMENSION * usize::from(BITS) / 8]);
        true
    }

    #[target_feature(enable = "neon")]
    fn quantize_pack_neon<const BITS: u8>(
        values: &[f32; DIMENSION],
        centroids: &[f32; 16],
        packed: &mut [u8],
    ) -> bool {
        let mut staged = [0_u8; DIMENSION / 2];
        let levels = 1_usize << BITS;
        let ascending = centroids[..levels].windows(2).all(|pair| pair[0] < pair[1]);
        // SAFETY: centroids[0..16] holds sixteen initialized binary32 values.
        let c0 = unsafe { vld1q_f32(centroids.as_ptr()) };
        // SAFETY: centroids[4..8] is initialized within the sixteen-element array.
        let c1 = unsafe { vld1q_f32(centroids[4..].as_ptr()) };
        // SAFETY: centroids[8..12] is initialized within the sixteen-element array.
        let c2 = unsafe { vld1q_f32(centroids[8..].as_ptr()) };
        // SAFETY: centroids[12..16] is initialized within the sixteen-element array.
        let c3 = unsafe { vld1q_f32(centroids[12..].as_ptr()) };
        let table4 = codebook_bytes(centroids);
        let table3 = codebook_bytes_3(centroids);
        let offsets = tile_offsets();
        let mul_04 = vdupq_n_u32(0x0404_0404);
        let sh_lo_arr = if BITS == 4 {
            &FOUR_BIT_PACK_SHIFTS_LO
        } else {
            &THREE_BIT_PACK_SHIFTS_LO
        };
        let sh_hi_arr = if BITS == 4 {
            &FOUR_BIT_PACK_SHIFTS_HI
        } else {
            &THREE_BIT_PACK_SHIFTS_HI
        };
        // SAFETY: static four-element shift array is initialized.
        let sh_lo = unsafe { vld1q_s32(sh_lo_arr.as_ptr()) };
        // SAFETY: static four-element shift array is initialized.
        let sh_hi = unsafe { vld1q_s32(sh_hi_arr.as_ptr()) };
        let magnitude = vdupq_n_u32(0x7fff_ffff);
        let infinity = vdupq_n_u32(0x7f80_0000);
        let mut finite = vdupq_n_u32(u32::MAX);
        let byte_stride = usize::from(BITS);

        for (block_idx, block) in values.as_chunks::<8>().0.iter().enumerate() {
            // SAFETY: block holds eight initialized coordinates; loading first four.
            let vals0 = unsafe { vld1q_f32(block.as_ptr()) };
            // SAFETY: block[4..8] holds the remaining four initialized coordinates.
            let vals1 = unsafe { vld1q_f32(block[4..].as_ptr()) };
            let abs0 = vandq_u32(vreinterpretq_u32_f32(vals0), magnitude);
            let abs1 = vandq_u32(vreinterpretq_u32_f32(vals1), magnitude);
            finite = vandq_u32(finite, vcltq_u32(abs0, infinity));
            finite = vandq_u32(finite, vcltq_u32(abs1, infinity));

            let (code0, code1) = if ascending {
                binary_nearest_block::<BITS>(
                    vals0, vals1, c0, c1, c2, c3, table4, table3, mul_04, offsets,
                )
            } else {
                linear_nearest_block::<BITS>(vals0, vals1, c0, c1, c2, c3)
            };

            let packed_word =
                vaddvq_u32(vorrq_u32(vshlq_u32(code0, sh_lo), vshlq_u32(code1, sh_hi)));
            let bytes = packed_word.to_le_bytes();
            let offset = block_idx * byte_stride;
            staged[offset..offset + byte_stride].copy_from_slice(&bytes[..byte_stride]);
        }
        if vminvq_u32(finite) == 0 {
            return false;
        }
        let expected_bytes = DIMENSION * usize::from(BITS) / 8;
        packed.copy_from_slice(&staged[..expected_bytes]);
        true
    }

    pub(super) fn unpack_codes(packed: &[u8], bits: u8, out: &mut [u8; DIMENSION]) -> bool {
        if bits == 4 {
            // SAFETY: caller detects NEON and validates 128-byte 4-bit packed input.
            unsafe { unpack_codes_4bit_neon(packed, out) }
        } else {
            // SAFETY: caller detects NEON and validates 96-byte 3-bit packed input.
            unsafe { unpack_codes_3bit_neon(packed, out) }
        }
        true
    }

    #[target_feature(enable = "neon")]
    fn unpack_codes_4bit_neon(packed: &[u8], out: &mut [u8; DIMENSION]) {
        let mask_0f = vdupq_n_u8(0x0f);
        for (chunk, dst) in packed
            .as_chunks::<16>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<32>().0)
        {
            // SAFETY: `chunk` holds 16 initialized bytes.
            let bytes = unsafe { vld1q_u8(chunk.as_ptr()) };
            let lo = vandq_u8(bytes, mask_0f);
            let hi = vshrq_n_u8::<4>(bytes);
            let first = vzip1q_u8(lo, hi);
            let second = vzip2q_u8(lo, hi);
            // SAFETY: `dst` has 32 writable bytes; writing the first 16.
            unsafe { vst1q_u8(dst.as_mut_ptr(), first) };
            // SAFETY: `dst[16..]` has the remaining 16 writable bytes.
            unsafe { vst1q_u8(dst[16..].as_mut_ptr(), second) };
        }
    }

    #[target_feature(enable = "neon")]
    fn unpack_codes_3bit_neon(packed: &[u8], out: &mut [u8; DIMENSION]) {
        let mask_1c = vdupq_n_u8(0x1c);
        for (chunk, dst) in packed
            .as_chunks::<48>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<128>().0)
        {
            let pairs = unpack_3bit_128(chunk, mask_1c);
            for (pair, sub_dst) in pairs.into_iter().zip(dst.as_chunks_mut::<32>().0) {
                let p0 = vreinterpretq_u32_u8(pair[0]);
                let p1 = vreinterpretq_u32_u8(pair[1]);
                let first = vshrq_n_u8::<2>(vreinterpretq_u8_u32(vzip1q_u32(p0, p1)));
                let second = vshrq_n_u8::<2>(vreinterpretq_u8_u32(vzip2q_u32(p0, p1)));
                // SAFETY: `sub_dst` has 32 writable bytes; writing the first 16.
                unsafe { vst1q_u8(sub_dst.as_mut_ptr(), first) };
                // SAFETY: `sub_dst[16..]` has the remaining 16 writable bytes.
                unsafe { vst1q_u8(sub_dst[16..].as_mut_ptr(), second) };
            }
        }
    }

    pub(super) fn pack_codes(unpacked: &[u8; DIMENSION], bits: u8, packed: &mut [u8]) -> bool {
        if bits == 4 {
            // SAFETY: caller detects NEON and validates 128-byte output and 4-bit range.
            unsafe { pack_codes_4bit_neon(unpacked, packed) }
        } else {
            // SAFETY: caller detects NEON and validates 96-byte output and 3-bit range.
            unsafe { pack_codes_3bit_neon(unpacked, packed) }
        }
        true
    }

    #[target_feature(enable = "neon")]
    fn pack_codes_4bit_neon(unpacked: &[u8; DIMENSION], packed: &mut [u8]) {
        for (src, dst) in unpacked
            .as_chunks::<32>()
            .0
            .iter()
            .zip(packed.as_chunks_mut::<16>().0)
        {
            // SAFETY: `src` holds 32 initialized bytes; loading first 16.
            let v0 = unsafe { vld1q_u8(src.as_ptr()) };
            // SAFETY: `src[16..]` holds the remaining 16 bytes.
            let v1 = unsafe { vld1q_u8(src[16..].as_ptr()) };
            let even = vuzp1q_u8(v0, v1);
            let odd = vuzp2q_u8(v0, v1);
            let bytes = vorrq_u8(even, vshlq_n_u8::<4>(odd));
            // SAFETY: `dst` has 16 writable bytes.
            unsafe { vst1q_u8(dst.as_mut_ptr(), bytes) };
        }
    }

    #[target_feature(enable = "neon")]
    fn pack_codes_3bit_neon(unpacked: &[u8; DIMENSION], packed: &mut [u8]) {
        // SAFETY: `THREE_BIT_PACK_SHIFTS_LO` is a static 4-element initialized array.
        let sh_lo = unsafe { vld1q_s32(THREE_BIT_PACK_SHIFTS_LO.as_ptr()) };
        // SAFETY: `THREE_BIT_PACK_SHIFTS_HI` is a static 4-element initialized array.
        let sh_hi = unsafe { vld1q_s32(THREE_BIT_PACK_SHIFTS_HI.as_ptr()) };
        for (src, dst) in unpacked
            .as_chunks::<8>()
            .0
            .iter()
            .zip(packed.as_chunks_mut::<3>().0)
        {
            // SAFETY: `src` holds 8 initialized code bytes.
            let bytes8 = unsafe { vld1_u8(src.as_ptr()) };
            let wide16 = vmovl_u8(bytes8);
            let code0 = vmovl_u16(vget_low_u16(wide16));
            let code1 = vmovl_u16(vget_high_u16(wide16));
            let packed_word =
                vaddvq_u32(vorrq_u32(vshlq_u32(code0, sh_lo), vshlq_u32(code1, sh_hi)));
            dst.copy_from_slice(&packed_word.to_le_bytes()[..3]);
        }
    }

    pub(super) fn precompute_targets(
        row: &[f32; DIMENSION],
        norm_scale: f32,
        targets: &mut [f64; DIMENSION],
    ) {
        // SAFETY: caller detects NEON and supplies fixed 256-element arrays.
        unsafe { precompute_targets_neon(row, norm_scale, targets) };
    }

    #[target_feature(enable = "neon")]
    fn precompute_targets_neon(
        row: &[f32; DIMENSION],
        norm_scale: f32,
        targets: &mut [f64; DIMENSION],
    ) {
        let scale_f64 = vdupq_n_f64(f64::from(norm_scale));
        for (src, dst) in row
            .as_chunks::<4>()
            .0
            .iter()
            .zip(targets.as_chunks_mut::<4>().0)
        {
            // SAFETY: `src` holds 4 initialized binary32 values.
            let v = unsafe { vld1q_f32(src.as_ptr()) };
            let lo = vmulq_f64(vcvt_f64_f32(vget_low_f32(v)), scale_f64);
            let hi = vmulq_f64(vcvt_high_f64_f32(v), scale_f64);
            // SAFETY: `dst` holds 4 writable binary64 elements; writing lower 2.
            unsafe { vst1q_f64(dst.as_mut_ptr(), lo) };
            // SAFETY: `dst[2..]` holds the upper 2 writable binary64 elements.
            unsafe { vst1q_f64(dst[2..].as_mut_ptr(), hi) };
        }
    }

    pub(super) fn lookup_centroids_f32(
        unpacked_codes: &[u8; DIMENSION],
        centroids: &[f32; 16],
        out: &mut [f32; DIMENSION],
    ) {
        // SAFETY: caller detects NEON and validates all codes are < 16.
        unsafe { lookup_centroids_f32_neon(unpacked_codes, centroids, out) };
    }

    #[target_feature(enable = "neon")]
    fn lookup_centroids_f32_neon(
        unpacked_codes: &[u8; DIMENSION],
        centroids: &[f32; 16],
        out: &mut [f32; DIMENSION],
    ) {
        let table = codebook_bytes(centroids);
        let offsets = tile_offsets();
        let mask_3c = vdupq_n_u8(0x3c);
        for (src, dst) in unpacked_codes
            .as_chunks::<16>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<16>().0)
        {
            // SAFETY: `src` holds 16 initialized code bytes.
            let codes = unsafe { vld1q_u8(src.as_ptr()) };
            let scaled = vandq_u8(vshlq_n_u8::<2>(codes), mask_3c);
            let vecs = expand_4bit_16(scaled, table, offsets);
            for (t, vec) in vecs.into_iter().enumerate() {
                // SAFETY: `dst[t * 4..]` holds 4 writable binary32 elements.
                unsafe { vst1q_f32(dst[t * 4..].as_mut_ptr(), vec) };
            }
        }
    }

    pub(super) fn reconstruction_deltas(
        targets: &[f64; DIMENSION],
        unpacked_codes: &[u8; DIMENSION],
        centroids: &[f32; 16],
        scale: f32,
        deltas: &mut [f64; DIMENSION],
    ) -> bool {
        // SAFETY: caller detects NEON and validates scale, centroids, and codes < 16.
        unsafe { reconstruction_deltas_neon(targets, unpacked_codes, centroids, scale, deltas) }
    }

    pub(super) fn ordered_reconstruction_error(
        targets: &[f64; DIMENSION],
        unpacked_codes: &[u8; DIMENSION],
        reconstructed: &[f32; 16],
    ) -> Option<f64> {
        // SAFETY: caller detects NEON and the inputs have fixed extents.
        unsafe { ordered_reconstruction_error_neon(targets, unpacked_codes, reconstructed) }
    }

    #[target_feature(enable = "neon")]
    fn ordered_reconstruction_error_neon(
        targets: &[f64; DIMENSION],
        unpacked_codes: &[u8; DIMENSION],
        reconstructed: &[f32; 16],
    ) -> Option<f64> {
        let table = codebook_bytes(reconstructed);
        let offsets = tile_offsets();
        let mask = vdupq_n_u8(0x3c);
        let mut max_code = vdupq_n_u8(0);
        let mut error = 0.0;
        for (codes, targets) in unpacked_codes
            .as_chunks::<16>()
            .0
            .iter()
            .zip(targets.as_chunks::<16>().0)
        {
            // SAFETY: `codes` holds exactly 16 initialized bytes.
            let codes = unsafe { vld1q_u8(codes.as_ptr()) };
            max_code = vmaxq_u8(max_code, codes);
            let indices = vandq_u8(vshlq_n_u8::<2>(codes), mask);
            for (rec, target) in expand_4bit_16(indices, table, offsets)
                .into_iter()
                .zip(targets.as_chunks::<4>().0)
            {
                // SAFETY: `target` holds exactly four initialized binary64 values.
                let lo = unsafe { vld1q_f64(target.as_ptr()) };
                // SAFETY: the slice holds the final two initialized binary64 values.
                let hi = unsafe { vld1q_f64(target[2..].as_ptr()) };
                let delta_lo = vsubq_f64(lo, vcvt_f64_f32(vget_low_f32(rec)));
                let delta_hi = vsubq_f64(hi, vcvt_high_f64_f32(rec));
                let d0 = vgetq_lane_f64::<0>(delta_lo);
                let d1 = vgetq_lane_f64::<1>(delta_lo);
                let d2 = vgetq_lane_f64::<0>(delta_hi);
                let d3 = vgetq_lane_f64::<1>(delta_hi);
                error = d0.mul_add(d0, error);
                error = d1.mul_add(d1, error);
                error = d2.mul_add(d2, error);
                error = d3.mul_add(d3, error);
            }
        }
        // A selected nonfinite product or target makes the ordered sum nonfinite.
        (vmaxvq_u8(max_code) < 16 && error.is_finite()).then_some(error)
    }

    pub(super) fn ordered_reconstruction_errors(
        targets: &[f64; DIMENSION],
        unpacked_codes: &[u8; DIMENSION],
        centroids: &[f32; 16],
        scales: [f32; 2],
    ) -> [Option<f64>; 2] {
        // SAFETY: the caller detects NEON and all arrays have fixed extents.
        unsafe { ordered_reconstruction_errors_neon(targets, unpacked_codes, centroids, scales) }
    }

    #[target_feature(enable = "neon")]
    fn ordered_reconstruction_errors_neon(
        targets: &[f64; DIMENSION],
        unpacked_codes: &[u8; DIMENSION],
        centroids: &[f32; 16],
        [first_scale, second_scale]: [f32; 2],
    ) -> [Option<f64>; 2] {
        let table = codebook_bytes(centroids);
        let offsets = tile_offsets();
        let mask = vdupq_n_u8(0x3c);
        let first_scale = vdupq_n_f32(first_scale);
        let second_scale = vdupq_n_f32(second_scale);
        let mut max_code = vdupq_n_u8(0);
        let mut error = vdupq_n_f64(0.0);
        for (codes, targets) in unpacked_codes
            .as_chunks::<16>()
            .0
            .iter()
            .zip(targets.as_chunks::<16>().0)
        {
            // SAFETY: each code chunk contains sixteen initialized bytes.
            let codes = unsafe { vld1q_u8(codes.as_ptr()) };
            max_code = vmaxq_u8(max_code, codes);
            let indices = vandq_u8(vshlq_n_u8::<2>(codes), mask);
            for (centroid, target) in expand_4bit_16(indices, table, offsets)
                .into_iter()
                .zip(targets.as_chunks::<4>().0)
            {
                let first = vmulq_f32(centroid, first_scale);
                let second = vmulq_f32(centroid, second_scale);
                let rec01 = vzip1q_f32(first, second);
                let rec23 = vzip2q_f32(first, second);
                // SAFETY: each target chunk contains exactly four initialized values.
                let target01 = unsafe { vld1q_f64(target.as_ptr()) };
                // SAFETY: the slice contains the final two initialized values.
                let target23 = unsafe { vld1q_f64(target[2..].as_ptr()) };
                let delta0 = vsubq_f64(
                    vdupq_laneq_f64::<0>(target01),
                    vcvt_f64_f32(vget_low_f32(rec01)),
                );
                let delta1 = vsubq_f64(vdupq_laneq_f64::<1>(target01), vcvt_high_f64_f32(rec01));
                let delta2 = vsubq_f64(
                    vdupq_laneq_f64::<0>(target23),
                    vcvt_f64_f32(vget_low_f32(rec23)),
                );
                let delta3 = vsubq_f64(vdupq_laneq_f64::<1>(target23), vcvt_high_f64_f32(rec23));
                // Each lane visits the coordinates in the single-scale order.
                error = vfmaq_f64(error, delta0, delta0);
                error = vfmaq_f64(error, delta1, delta1);
                error = vfmaq_f64(error, delta2, delta2);
                error = vfmaq_f64(error, delta3, delta3);
            }
        }
        if vmaxvq_u8(max_code) >= 16 {
            return [None; 2];
        }
        [vgetq_lane_f64::<0>(error), vgetq_lane_f64::<1>(error)]
            .map(|error| error.is_finite().then_some(error))
    }

    #[target_feature(enable = "neon")]
    fn reconstruction_deltas_neon(
        targets: &[f64; DIMENSION],
        unpacked_codes: &[u8; DIMENSION],
        centroids: &[f32; 16],
        scale: f32,
        deltas: &mut [f64; DIMENSION],
    ) -> bool {
        let table = codebook_bytes(centroids);
        let offsets = tile_offsets();
        let mask_3c = vdupq_n_u8(0x3c);
        let scale_vec = vdupq_n_f32(scale);
        let magnitude = vdupq_n_u32(0x7fff_ffff);
        let infinity = vdupq_n_u32(0x7f80_0000);
        let mut finite = vdupq_n_u32(u32::MAX);
        let mut staged = [0.0_f64; DIMENSION];

        for ((src_codes, tgt_chunk), dst_chunk) in unpacked_codes
            .as_chunks::<16>()
            .0
            .iter()
            .zip(targets.as_chunks::<16>().0)
            .zip(staged.as_chunks_mut::<16>().0)
        {
            // SAFETY: `src_codes` holds 16 initialized code bytes.
            let codes = unsafe { vld1q_u8(src_codes.as_ptr()) };
            let scaled = vandq_u8(vshlq_n_u8::<2>(codes), mask_3c);
            let c_vecs = expand_4bit_16(scaled, table, offsets);
            for (t, c_vec) in c_vecs.into_iter().enumerate() {
                let rec = vmulq_f32(scale_vec, c_vec);
                let abs = vandq_u32(vreinterpretq_u32_f32(rec), magnitude);
                finite = vandq_u32(finite, vcltq_u32(abs, infinity));
                let rec_lo = vcvt_f64_f32(vget_low_f32(rec));
                let rec_hi = vcvt_high_f64_f32(rec);
                // SAFETY: `tgt_chunk[t * 4..]` holds 4 initialized binary64 values; loading lower 2.
                let tgt_lo = unsafe { vld1q_f64(tgt_chunk[t * 4..].as_ptr()) };
                // SAFETY: `tgt_chunk[t * 4 + 2..]` holds the upper 2 binary64 values.
                let tgt_hi = unsafe { vld1q_f64(tgt_chunk[t * 4 + 2..].as_ptr()) };
                let d_lo = vsubq_f64(tgt_lo, rec_lo);
                let d_hi = vsubq_f64(tgt_hi, rec_hi);
                // SAFETY: `dst_chunk[t * 4..]` holds 4 writable binary64 elements; writing lower 2.
                unsafe { vst1q_f64(dst_chunk[t * 4..].as_mut_ptr(), d_lo) };
                // SAFETY: `dst_chunk[t * 4 + 2..]` holds the upper 2 writable binary64 elements.
                unsafe { vst1q_f64(dst_chunk[t * 4 + 2..].as_mut_ptr(), d_hi) };
            }
        }
        if vminvq_u32(finite) == 0 {
            return false;
        }
        *deltas = staged;
        true
    }

    pub(super) fn rescale_and_quantize_ordered(
        targets: &[f64; DIMENSION],
        scale: f32,
        bits: u8,
        centroids: &[f32; 16],
        out_codes: &mut [u8; DIMENSION],
    ) -> bool {
        if bits == 4 {
            // SAFETY: caller detects NEON and validates finite positive scale and codebook.
            unsafe { rescale_and_quantize_ordered_neon::<4>(targets, scale, centroids, out_codes) }
        } else {
            // SAFETY: caller detects NEON and validates finite positive scale and 3-bit codebook.
            unsafe { rescale_and_quantize_ordered_neon::<3>(targets, scale, centroids, out_codes) }
        }
    }

    #[target_feature(enable = "neon")]
    fn rescale_and_quantize_ordered_neon<const BITS: u8>(
        targets: &[f64; DIMENSION],
        scale: f32,
        centroids: &[f32; 16],
        out_codes: &mut [u8; DIMENSION],
    ) -> bool {
        let levels = 1_usize << BITS;
        let ascending = centroids[..levels].windows(2).all(|pair| pair[0] < pair[1]);
        // SAFETY: `centroids[0..16]` holds sixteen initialized binary32 values.
        let c0 = unsafe { vld1q_f32(centroids.as_ptr()) };
        // SAFETY: `centroids[4..8]` holds initialized values within the 16-element array.
        let c1 = unsafe { vld1q_f32(centroids[4..].as_ptr()) };
        // SAFETY: `centroids[8..12]` holds initialized values within the 16-element array.
        let c2 = unsafe { vld1q_f32(centroids[8..].as_ptr()) };
        // SAFETY: `centroids[12..16]` holds initialized values within the 16-element array.
        let c3 = unsafe { vld1q_f32(centroids[12..].as_ptr()) };
        let table4 = codebook_bytes(centroids);
        let table3 = codebook_bytes_3(centroids);
        let offsets = tile_offsets();
        let mul_04 = vdupq_n_u32(0x0404_0404);
        let scale_f64 = vdupq_n_f64(f64::from(scale));
        let scale_f32 = vdupq_n_f32(scale);
        let magnitude = vdupq_n_u32(0x7fff_ffff);
        let infinity = vdupq_n_u32(0x7f80_0000);
        let mut finite = vdupq_n_u32(u32::MAX);
        let mut staged = [0_u8; DIMENSION];

        for (tgt_block, dst_block) in targets
            .as_chunks::<8>()
            .0
            .iter()
            .zip(staged.as_chunks_mut::<8>().0)
        {
            // SAFETY: `tgt_block` holds 8 binary64 elements; loading [0..2].
            let t0 = unsafe { vld1q_f64(tgt_block.as_ptr()) };
            // SAFETY: loading [2..4].
            let t1 = unsafe { vld1q_f64(tgt_block[2..].as_ptr()) };
            // SAFETY: loading [4..6].
            let t2 = unsafe { vld1q_f64(tgt_block[4..].as_ptr()) };
            // SAFETY: loading [6..8].
            let t3 = unsafe { vld1q_f64(tgt_block[6..].as_ptr()) };
            let q0 = vdivq_f64(t0, scale_f64);
            let q1 = vdivq_f64(t1, scale_f64);
            let q2 = vdivq_f64(t2, scale_f64);
            let q3 = vdivq_f64(t3, scale_f64);
            let vals0 = vcvt_high_f32_f64(vcvt_f32_f64(q0), q1);
            let vals1 = vcvt_high_f32_f64(vcvt_f32_f64(q2), q3);
            let abs0 = vandq_u32(vreinterpretq_u32_f32(vals0), magnitude);
            let abs1 = vandq_u32(vreinterpretq_u32_f32(vals1), magnitude);
            finite = vandq_u32(finite, vcltq_u32(abs0, infinity));
            finite = vandq_u32(finite, vcltq_u32(abs1, infinity));

            let (code0, code1) = if ascending {
                binary_nearest_block::<BITS>(
                    vals0, vals1, c0, c1, c2, c3, table4, table3, mul_04, offsets,
                )
            } else {
                linear_nearest_block::<BITS>(vals0, vals1, c0, c1, c2, c3)
            };

            let cen0 = lookup_centroid::<BITS>(code0, table4, table3, mul_04, offsets);
            let cen1 = lookup_centroid::<BITS>(code1, table4, table3, mul_04, offsets);
            let rec0 = vmulq_f32(scale_f32, cen0);
            let rec1 = vmulq_f32(scale_f32, cen1);
            let rec_abs0 = vandq_u32(vreinterpretq_u32_f32(rec0), magnitude);
            let rec_abs1 = vandq_u32(vreinterpretq_u32_f32(rec1), magnitude);
            finite = vandq_u32(finite, vcltq_u32(rec_abs0, infinity));
            finite = vandq_u32(finite, vcltq_u32(rec_abs1, infinity));

            let u16_vec = vcombine_u16(vqmovn_u32(code0), vqmovn_u32(code1));
            let u8_vec = vqmovn_u16(u16_vec);
            // SAFETY: `dst_block` has 8 writable bytes.
            unsafe { vst1_u8(dst_block.as_mut_ptr(), u8_vec) };
        }
        if vminvq_u32(finite) == 0 {
            return false;
        }
        *out_codes = staged;
        true
    }

    #[cfg(test)]
    #[inline]
    #[target_feature(enable = "neon")]
    fn four_bit_tile(packed: &[u8], index: usize, table: uint8x16x4_t) -> float32x4_t {
        let byte = index * 2;
        let pair = u16::from_le_bytes([packed[byte], packed[byte + 1]]);
        // SAFETY: this initialized fixed array supplies exactly four shifts.
        let shifts = unsafe { vld1q_s32([0, -4, -8, -12].as_ptr()) };
        let codes = vandq_u32(
            vshlq_u32(vdupq_n_u32(u32::from(pair)), shifts),
            vdupq_n_u32(15),
        );
        // Each nibble selects four consecutive bytes of its binary32 centroid.
        // Multiplication broadcasts code * 4 into every byte of its lane; those
        // bases are multiples of four, so OR appends the offsets 0, 1, 2, 3.
        let bases = vreinterpretq_u8_u32(vmulq_u32(codes, vdupq_n_u32(0x0404_0404)));
        // SAFETY: the initialized array supplies sixteen byte offsets. Loading
        // explicit bytes keeps the table order independent of integer endianness.
        let offsets =
            unsafe { vld1q_u8([0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3].as_ptr()) };
        vreinterpretq_f32_u8(vqtbl4q_u8(table, vorrq_u8(bases, offsets)))
    }

    pub(super) fn hadamard(values: &mut [f32; DIMENSION]) -> bool {
        // SAFETY: caller detects baseline NEON and supplies one unique fixed
        // 256-coordinate staging array, retained entirely within this call.
        unsafe { hadamard_neon(values) }
    }

    // Each lane is an independent column. Preserve both original butterfly
    // stages and their binary32 rounding while working on four vectors.
    #[inline]
    #[target_feature(enable = "neon")]
    fn butterfly_four([a, b, c, d]: [float32x4_t; 4]) -> [float32x4_t; 4] {
        let first_sum = vaddq_f32(a, b);
        let second_sum = vaddq_f32(c, d);
        let first_difference = vsubq_f32(a, b);
        let second_difference = vsubq_f32(c, d);
        [
            vaddq_f32(first_sum, second_sum),
            vaddq_f32(first_difference, second_difference),
            vsubq_f32(first_sum, second_sum),
            vsubq_f32(first_difference, second_difference),
        ]
    }

    #[target_feature(enable = "neon")]
    fn hadamard_neon(values: &mut [f32; DIMENSION]) -> bool {
        signed_hadamard_neon(values, None)
    }

    pub(super) fn rotate_provisional(
        values: &mut [f32; DIMENSION],
        signs: &[[bool; DIMENSION]; 3],
        inverse: bool,
    ) -> bool {
        if inverse {
            // Move a completed pass's signs to the next pass's load.
            if !signed_hadamard(values, None)
                || !signed_hadamard(values, Some(&signs[2]))
                || !signed_hadamard(values, Some(&signs[1]))
            {
                return false;
            }
            super::apply_signs(values, &signs[0]);
        } else {
            for signs in signs {
                if !signed_hadamard(values, Some(signs)) {
                    return false;
                }
            }
        }
        true
    }

    #[inline]
    fn signed_hadamard(values: &mut [f32; DIMENSION], signs: Option<&[bool; DIMENSION]>) -> bool {
        // SAFETY: this private wrapper is called only after entry dispatch
        // detected baseline NEON, with an exclusive row and immutable signs.
        unsafe { signed_hadamard_neon(values, signs) }
    }

    const SIGN_LANES: [[u8; 16]; 4] = [
        [0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12],
        [1, 1, 1, 1, 5, 5, 5, 5, 9, 9, 9, 9, 13, 13, 13, 13],
        [2, 2, 2, 2, 6, 6, 6, 6, 10, 10, 10, 10, 14, 14, 14, 14],
        [3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15],
    ];

    #[inline]
    #[target_feature(enable = "neon")]
    fn apply_deinterleaved_signs(
        input: [float32x4_t; 4],
        signs: &[bool; 16],
        indices: [uint8x16_t; 4],
    ) -> [float32x4_t; 4] {
        // SAFETY: Rust bool is one byte, represented by 0 or 1. Reading
        // sixteen initialized bools as bytes does not alter their validity.
        let mask = unsafe { vld1q_u8(signs.as_ptr().cast()) };
        std::array::from_fn(|column| {
            let replicated = vqtbl1q_u8(mask, indices[column]);
            // Isolate the replicated boolean's low bit at the sign position.
            let sign = vshlq_n_u32::<31>(vreinterpretq_u32_u8(replicated));
            vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(input[column]), sign))
        })
    }

    #[target_feature(enable = "neon")]
    fn butterfly_sixteen(
        chunk: &[f32; 16],
        signs: Option<&[bool; 16]>,
        indices: [uint8x16_t; 4],
    ) -> [float32x4_t; 4] {
        // SAFETY: four-way load reads exactly the sixteen initialized values.
        let input = unsafe { vld4q_f32(chunk.as_ptr()) };
        let mut lanes = [input.0, input.1, input.2, input.3];
        if let Some(signs) = signs {
            lanes = apply_deinterleaved_signs(lanes, signs, indices);
        }
        // Half-widths 1 and 2 run across the four interleaved columns.
        // Transpose their results to contiguous rows in registers, preserving
        // the original input order for the half-width-4 and -8 butterflies.
        let [a, b, c, d] = butterfly_four(lanes);
        let even_low = vzip1q_f32(a, c);
        let odd_low = vzip1q_f32(b, d);
        let even_high = vzip2q_f32(a, c);
        let odd_high = vzip2q_f32(b, d);
        butterfly_four([
            vzip1q_f32(even_low, odd_low),
            vzip2q_f32(even_low, odd_low),
            vzip1q_f32(even_high, odd_high),
            vzip2q_f32(even_high, odd_high),
        ])
    }

    #[target_feature(enable = "neon")]
    fn signed_hadamard_neon(
        values: &mut [f32; DIMENSION],
        signs: Option<&[bool; DIMENSION]>,
    ) -> bool {
        let indices = SIGN_LANES.map(|row| {
            // SAFETY: each constant index row contains sixteen readable bytes.
            unsafe { vld1q_u8(row.as_ptr()) }
        });
        // Half-widths 1 through 32 are local to each 64-coordinate tile.
        // Keep four complete 16-point transforms until the next two stages
        // combine their columns. Write only the completed tile to the row.
        let masks = signs.map(|row| row.as_chunks::<16>().0);
        for (block, tile) in values.as_chunks_mut::<64>().0.iter_mut().enumerate() {
            let (rows, _) = tile.as_chunks_mut::<16>();
            let intermediate: [[float32x4_t; 4]; 4] = std::array::from_fn(|row| {
                butterfly_sixteen(
                    &rows[row],
                    masks.map(|mask| &mask[block * 4 + row]),
                    indices,
                )
            });
            for column in 0..4 {
                let outputs = butterfly_four(intermediate.map(|row| row[column]));
                for (row, output) in rows.iter_mut().zip(outputs) {
                    // SAFETY: each of the four columns has four writable f32s.
                    unsafe { vst1q_f32(row[column * 4..].as_mut_ptr(), output) };
                }
            }
        }
        // Each column of four quarters is independent in the last two stages.
        // Feed the half-width-64 sums and differences straight into half-width
        // 128, keeping the original rounding before normalization and storage.
        let normalization = vdupq_n_f32(0.0625);
        // Drop the sign and compare the largest shifted magnitude once.
        // Both infinities and every NaN payload sort at or above 0xff00_0000.
        let mut maximum = vdupq_n_u32(0);
        let (left, right) = values.split_at_mut(DIMENSION / 2);
        let (a, b) = left.split_at_mut(DIMENSION / 4);
        let (c, d) = right.split_at_mut(DIMENSION / 4);
        let load = |chunk: &[f32; 4]| {
            // SAFETY: the array supplies four initialized f32 values for the unaligned load.
            unsafe { vld1q_f32(chunk.as_ptr()) }
        };
        for (((a, b), c), d) in a
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(b.as_chunks_mut::<4>().0)
            .zip(c.as_chunks_mut::<4>().0)
            .zip(d.as_chunks_mut::<4>().0)
        {
            let (va, vb, vc, vd) = (load(a), load(b), load(c), load(d));
            for (low, high, left, right) in [
                (a, c, vaddq_f32(va, vb), vaddq_f32(vc, vd)),
                (b, d, vsubq_f32(va, vb), vsubq_f32(vc, vd)),
            ] {
                let sum = vmulq_f32(vaddq_f32(left, right), normalization);
                let difference = vmulq_f32(vsubq_f32(left, right), normalization);
                let magnitudes = vmaxq_u32(
                    vshlq_n_u32::<1>(vreinterpretq_u32_f32(sum)),
                    vshlq_n_u32::<1>(vreinterpretq_u32_f32(difference)),
                );
                maximum = vmaxq_u32(maximum, magnitudes);
                // SAFETY: low is an exclusive four-value output chunk.
                unsafe { vst1q_f32(low.as_mut_ptr(), sum) };
                // SAFETY: high covers four values in a disjoint quarter.
                unsafe { vst1q_f32(high.as_mut_ptr(), difference) };
            }
        }
        vmaxvq_u32(maximum) < 0xff00_0000
    }

    #[cfg(test)]
    mod tests {
        #[test]
        fn packed_key_fused_dots_match_separate_binary64_accumulation() {
            use super::super::{
                DIMENSION, pack_codes, portable_dot_group, portable_dot_group_pair,
            };

            if !std::arch::is_aarch64_feature_detected!("neon") {
                return;
            }
            let centroids = [
                f32::MAX,
                -f32::MAX,
                -0.0,
                0.0,
                f32::from_bits(1),
                -f32::from_bits(1),
                f32::MIN_POSITIVE,
                -f32::MIN_POSITIVE,
                -1.123_456_7,
                81.625,
                -37.375,
                17.125,
                0.5,
                -0.125,
                2.25,
                -4.5,
            ];
            let queries: [[f32; DIMENSION]; 6] = std::array::from_fn(|head| {
                std::array::from_fn(|index| centroids[(index * 13 + index / 4 + head) % 16])
            });
            let first: [&[f32; DIMENSION]; 6] = std::array::from_fn(|head| &queries[head]);
            let second: [&[f32; DIMENSION]; 6] = std::array::from_fn(|head| &queries[5 - head]);
            for bits in [3_u8, 4] {
                let mask = (1_u8 << bits) - 1;
                let codes = std::array::from_fn(|index: usize| index.to_le_bytes()[0] & mask);
                let mut storage = [0; DIMENSION / 2];
                let packed = &mut storage[..DIMENSION * usize::from(bits) / 8];
                assert!(pack_codes(&codes, bits, packed));

                let expected = portable_dot_group(packed, bits, &centroids, &first);
                let cache = super::prepare_group_scan_cache(bits, &centroids, &first);
                assert_eq!(
                    super::dot_group(packed, bits, &centroids, &first).map(f64::to_bits),
                    expected.map(f64::to_bits),
                );
                assert_eq!(
                    super::dot_group_cached(packed, bits, &cache).map(f64::to_bits),
                    expected.map(f64::to_bits),
                );
                let expected = portable_dot_group_pair(packed, bits, &centroids, &first, &second);
                let cache = super::prepare_pair_scan_cache(bits, &centroids, &first, &second);
                let actual = super::dot_group_pair_cached(packed, bits, &cache);
                assert_eq!(actual.0.map(f64::to_bits), expected.0.map(f64::to_bits));
                assert_eq!(actual.1.map(f64::to_bits), expected.1.map(f64::to_bits));
                assert_eq!(
                    super::dot_group_pair_second_cached(packed, bits, &cache).map(f64::to_bits),
                    expected.1.map(f64::to_bits),
                );
            }
        }

        #[test]
        fn four_bit_strips_fill_both_lookup_halves_in_active_row_order() {
            if !std::arch::is_aarch64_feature_detected!("neon") {
                return;
            }
            let centroids = std::array::from_fn(|i: usize| {
                f32::from_bits(0x3f00_0000 | (u32::from(i.to_le_bytes()[0]) * 0x0001_0101))
            });
            let packed: [u8; 660] = std::array::from_fn(|i| i.to_le_bytes()[0].wrapping_mul(37));
            // Skip inactive records, vary alignment, and end exactly at the final byte.
            let offsets = [1, 134, 399, 532];
            // SAFETY: NEON was detected and the table holds all sixteen centroids.
            let tables = unsafe { super::build_strip_tables::<4>(&centroids) };
            for len in 0..=offsets.len() {
                for strip in 0..32 {
                    let mut visited = 0;
                    let check = |index: usize, tiles: [super::float32x4_t; 2]| {
                        assert_eq!(index, visited);
                        visited += 1;
                        for (tile, values) in tiles.into_iter().enumerate() {
                            let mut result = [0.0; 4];
                            // SAFETY: NEON is present and four writable lanes are available.
                            unsafe { super::vst1q_f32(result.as_mut_ptr(), values) };
                            for (lane, value) in result.iter().enumerate() {
                                let byte = packed[offsets[index] + strip * 4 + tile * 2 + lane / 2];
                                let code = (byte >> (4 * (lane % 2))) & 15;
                                assert_eq!(value.to_bits(), centroids[usize::from(code)].to_bits());
                            }
                        }
                    };
                    // SAFETY: NEON was detected and every offset spans a full V4 record.
                    let ok = unsafe {
                        super::visit_value_strips::<4, 2>(
                            &packed,
                            &offsets[..len],
                            strip,
                            tables,
                            check,
                        )
                    };
                    assert!(ok);
                    assert_eq!(visited, len);
                }
            }
        }

        #[test]
        fn four_bit_scan_planes_preserve_all_byte_pairs_and_strip_widths() {
            if !std::arch::is_aarch64_feature_detected!("neon") {
                return;
            }
            let centroids: [f32; 16] = std::array::from_fn(|index| {
                let code = index.to_le_bytes()[0];
                f32::from_le_bytes([code, code ^ 0xa5, code ^ 0x5a, code ^ 0x90])
            });
            // SAFETY: detected NEON and supplied all sixteen centroids.
            let tables = unsafe { super::four_bit_tables(&centroids) };
            for seed in 0..=u8::MAX {
                let bytes: [u8; 16] = std::array::from_fn(|index| {
                    seed.wrapping_add(index.to_le_bytes()[0].wrapping_mul(37))
                });
                // SAFETY: detected NEON and supplied the full 16-byte chunk.
                let tiles = unsafe { super::lookup_4bit_32(&bytes, tables) };
                for (index, &tile) in tiles.iter().enumerate() {
                    let mut decoded = [0.0_f32; 4];
                    // SAFETY: the destination has room for four f32 lanes.
                    unsafe { super::vst1q_f32(decoded.as_mut_ptr(), tile) };
                    for (lane, value) in decoded.iter().enumerate() {
                        let byte = bytes[index * 2 + lane / 2];
                        let code = (byte >> (4 * (lane % 2))) & 15;
                        assert_eq!(value.to_bits(), centroids[usize::from(code)].to_bits());
                    }
                    let mut strip = [0.0_f32; 4];
                    // SAFETY: each of the four offsets leaves at least four bytes.
                    let narrow = unsafe { super::unpack_4bit_8(&bytes[index / 2 * 4..], tables) };
                    // SAFETY: the destination has room for four f32 lanes.
                    unsafe { super::vst1q_f32(strip.as_mut_ptr(), narrow[index % 2]) };
                    assert_eq!(strip.map(f32::to_bits), decoded.map(f32::to_bits));
                    // SAFETY: each of the two offsets leaves at least eight bytes.
                    let wide = unsafe { super::unpack_4bit_16(&bytes[index / 4 * 8..], tables) };
                    // SAFETY: the destination has room for four f32 lanes.
                    unsafe { super::vst1q_f32(strip.as_mut_ptr(), wide[index % 4]) };
                    assert_eq!(strip.map(f32::to_bits), decoded.map(f32::to_bits));
                }
            }
        }

        #[test]
        fn four_bit_lookup_preserves_every_nibble_lane_and_centroid_bits() {
            if !std::arch::is_aarch64_feature_detected!("neon") {
                return;
            }
            let centroids = [
                -f32::MAX,
                -17.25,
                -1.0,
                -f32::MIN_POSITIVE,
                -f32::from_bits(1),
                -0.0,
                0.0,
                f32::from_bits(1),
                f32::MIN_POSITIVE,
                0.125,
                0.5,
                1.0,
                3.25,
                17.25,
                f32::MAX * 0.5,
                f32::MAX,
            ];
            // SAFETY: NEON was detected above and the array owns all 64 bytes.
            let table = unsafe { super::codebook_bytes(&centroids) };
            for offset in 0_u8..16 {
                let codes: [u8; super::DIMENSION] =
                    std::array::from_fn(|index| index.to_le_bytes()[0].wrapping_add(offset) & 15);
                // Independent bit-at-a-time packing exercises both nibble
                // positions and all four output lanes, including the last tile.
                let mut packed = [0_u8; super::DIMENSION / 2];
                for (index, code) in codes.iter().enumerate() {
                    for bit in 0..4 {
                        let position = index * 4 + bit;
                        packed[position / 8] |= ((code >> bit) & 1) << (position % 8);
                    }
                }
                for (index, codes) in codes.as_chunks::<4>().0.iter().enumerate() {
                    // SAFETY: NEON was detected, packed owns 128 initialized
                    // bytes, and the enumerated tile is within its 64 tiles.
                    let tile = unsafe { super::four_bit_tile(&packed, index, table) };
                    let mut decoded = [0.0; 4];
                    // SAFETY: decoded is a unique initialized four-value array.
                    unsafe { super::vst1q_f32(decoded.as_mut_ptr(), tile) };
                    assert_eq!(
                        decoded.map(f32::to_bits),
                        codes.map(|code| centroids[usize::from(code)].to_bits()),
                    );
                }
            }
        }

        #[test]
        fn three_bit_and_four_bit_vector_unpackers_preserve_every_lane_and_centroid_bits() {
            if !std::arch::is_aarch64_feature_detected!("neon") {
                return;
            }
            let centroids = [
                -f32::MAX,
                -17.25,
                -1.0,
                -f32::MIN_POSITIVE,
                -f32::from_bits(1),
                -0.0,
                0.0,
                f32::MAX,
                f32::MIN_POSITIVE,
                0.125,
                0.5,
                1.0,
                3.25,
                17.25,
                f32::MAX * 0.5,
                -2.0,
            ];
            for offset in 0_u8..8 {
                let codes: [u8; super::DIMENSION] =
                    std::array::from_fn(|index| index.to_le_bytes()[0].wrapping_add(offset) & 7);
                let mut packed = [0_u8; super::DIMENSION * 3 / 8];
                for (index, code) in codes.iter().enumerate() {
                    for bit in 0..3 {
                        let position = index * 3 + bit;
                        packed[position / 8] |= ((code >> bit) & 1) << (position % 8);
                    }
                }
                let mut actual = [0.0_f32; super::DIMENSION];
                // SAFETY: NEON was detected above and packed has 96 initialized bytes.
                unsafe { super::decode_row::<3>(&packed, &centroids, &mut actual) };
                let expected: [u32; super::DIMENSION] =
                    std::array::from_fn(|index| centroids[usize::from(codes[index])].to_bits());
                assert_eq!(actual.map(f32::to_bits), expected);
            }
            for offset in 0_u8..16 {
                let codes: [u8; super::DIMENSION] =
                    std::array::from_fn(|index| index.to_le_bytes()[0].wrapping_add(offset) & 15);
                let mut packed = [0_u8; super::DIMENSION / 2];
                for (index, code) in codes.iter().enumerate() {
                    for bit in 0..4 {
                        let position = index * 4 + bit;
                        packed[position / 8] |= ((code >> bit) & 1) << (position % 8);
                    }
                }
                let mut actual = [0.0_f32; super::DIMENSION];
                // SAFETY: NEON was detected above and packed has 128 initialized bytes.
                unsafe { super::decode_row::<4>(&packed, &centroids, &mut actual) };
                let expected: [u32; super::DIMENSION] =
                    std::array::from_fn(|index| centroids[usize::from(codes[index])].to_bits());
                assert_eq!(actual.map(f32::to_bits), expected);
            }
        }
    }
}

#[cfg(test)]
#[expect(
    clippy::suboptimal_flops,
    reason = "Independent arithmetic oracles preserve the specified separate multiplication and addition rounding."
)]
mod tests {
    use super::{DIMENSION, accumulate, dot, hadamard};

    // Keep this oracle independent of the production butterfly and sign helpers.
    // Match binary32 stage boundaries rather than using a reassociated dense dot.
    fn reference_rotation(
        mut values: [f32; DIMENSION],
        negative_signs: &[[bool; DIMENSION]; 3],
        inverse: bool,
    ) -> Option<[f32; DIMENSION]> {
        if values.iter().any(|value| !value.is_finite()) {
            return None;
        }
        for pass in 0..3 {
            let signs = &negative_signs[if inverse { 2 - pass } else { pass }];
            if !inverse {
                for (value, &negative) in values.iter_mut().zip(signs) {
                    *value *= if negative { -1.0 } else { 1.0 };
                }
            }
            for stage in 0..8 {
                let width = 1 << stage;
                for base in (0..DIMENSION).step_by(2 * width) {
                    for lane in 0..width {
                        let left = values[base + lane];
                        let right = values[base + width + lane];
                        values[base + lane] = left + right;
                        values[base + width + lane] = left - right;
                    }
                }
            }
            for value in &mut values {
                *value *= 0.0625;
            }
            if values.iter().any(|value| !value.is_finite()) {
                return None;
            }
            if inverse {
                for (value, &negative) in values.iter_mut().zip(signs) {
                    *value *= if negative { -1.0 } else { 1.0 };
                }
            }
        }
        Some(values)
    }

    #[test]
    fn x1_rotation_preserves_ordered_passes_signed_zero_and_subnormals() {
        let signs = std::array::from_fn(|pass: usize| {
            std::array::from_fn(|index: usize| (index * (2 * pass + 1) + pass) % 11 < 5)
        });
        let mixed = std::array::from_fn(|index: usize| {
            let value = f32::from(index.to_le_bytes()[0]) - 127.5;
            value / 32.0
        });
        let subnormal =
            std::array::from_fn(|index: usize| f32::from_bits(u32::from(index.to_le_bytes()[0])));
        for input in [mixed, subnormal, [0.0; DIMENSION], [-0.0; DIMENSION]] {
            for inverse in [false, true] {
                let mut actual = input;
                let mut provisional = input;
                assert!(super::rotate(&mut actual, &signs, inverse));
                assert!(super::rotate_provisional(&mut provisional, &signs, inverse));
                assert_eq!(actual.map(f32::to_bits), provisional.map(f32::to_bits));
                assert_eq!(
                    Some(actual.map(f32::to_bits)),
                    reference_rotation(input, &signs, inverse)
                        .map(|values| values.map(f32::to_bits)),
                );
            }
        }
    }

    #[test]
    fn x1_hadamard_fused_stages_match_ordered_arithmetic_and_atomic_failure() {
        for case in 0..32_u32 {
            let mut word = 0x9328_17af_u32.wrapping_add(case);
            let input: [f32; DIMENSION] = std::array::from_fn(|index| {
                word = word.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                match case % 4 {
                    // Both signs of zero and subnormal coordinates.
                    0 => f32::from_bits(word & 0x807f_ffff),
                    // Exclude the all-ones exponent while retaining wide
                    // cancellation, intermediate overflow and rounding cases.
                    1 => f32::from_bits(word & 0xfeff_ffff),
                    2 => (f32::from(index.to_le_bytes()[0]) - 127.5) * 0.03125,
                    _ => {
                        if index.is_multiple_of(2) {
                            f32::MAX * 0.25
                        } else {
                            -f32::MAX * 0.25
                        }
                    }
                }
            });
            // Independent scalar indexing retains every original butterfly
            // stage and the later normalization, with no native tile helper.
            let mut expected = input;
            for stage in 0..8 {
                let width = 1 << stage;
                for base in (0..DIMENSION).step_by(2 * width) {
                    for lane in 0..width {
                        let a = expected[base + lane];
                        let b = expected[base + width + lane];
                        expected[base + lane] = a + b;
                        expected[base + width + lane] = a - b;
                    }
                }
            }
            for value in &mut expected {
                *value *= 0.0625;
            }
            let finite = expected.iter().all(|value| value.is_finite());
            let mut actual = input;
            assert_eq!(hadamard(&mut actual), finite, "case {case}");
            assert_eq!(
                actual.map(f32::to_bits),
                if finite { expected } else { input }.map(f32::to_bits),
                "case {case}",
            );
        }
    }

    #[test]
    fn x1_rotation_rejects_late_pass_overflow_without_publication() {
        let signs = [[false; DIMENSION]; 3];
        let mut late_overflow = [0.0; DIMENSION];
        late_overflow[0] = f32::MAX * 0.5;
        // The impulse's first Hadamard is finite; its second pass over the
        // resulting constant row overflows before normalization.
        let mut first = late_overflow;
        assert!(hadamard(&mut first));
        assert!(!hadamard(&mut first));
        for input in [
            late_overflow,
            [f32::MAX; DIMENSION],
            [f32::NAN; DIMENSION],
            [f32::INFINITY; DIMENSION],
            [f32::NEG_INFINITY; DIMENSION],
        ] {
            for inverse in [false, true] {
                let mut actual = input;
                assert!(!super::rotate(&mut actual, &signs, inverse));
                assert_eq!(actual.map(f32::to_bits), input.map(f32::to_bits));
                assert!(!super::rotate_provisional(&mut actual, &signs, inverse));
                assert!(reference_rotation(input, &signs, inverse).is_none());
            }
        }
        let mut recovery = [0.25; DIMENSION];
        assert!(super::rotate(&mut recovery, &signs, false));
    }

    // Independent bit-at-a-time encoder: no production decode/packing helpers.
    fn packed(codes: &[u8; DIMENSION], bits: u8) -> Vec<u8> {
        let mut bytes = vec![0_u8; DIMENSION * usize::from(bits) / 8];
        for (index, code) in codes.iter().enumerate() {
            for bit in 0..bits {
                let offset = index * usize::from(bits) + usize::from(bit);
                bytes[offset / 8] |= ((code >> bit) & 1) << (offset % 8);
            }
        }
        bytes
    }

    fn codebook() -> [f32; 16] {
        std::array::from_fn(|index| f32::from(index.to_le_bytes()[0]) - 7.5)
    }

    fn codes(bits: u8, offset: u8) -> [u8; DIMENSION] {
        std::array::from_fn(|index: usize| {
            index.to_le_bytes()[0].wrapping_add(offset) & ((1 << bits) - 1)
        })
    }

    #[test]
    fn x1_value_scan_matches_independent_rounding_and_poisoned_failure() -> Result<(), &'static str>
    {
        let centroids = codebook();
        for bits in [3, 4] {
            let mut sum = super::ValueAccumulator::new(bits, &centroids)
                .ok_or("finite accumulator must be accepted")?;
            let mut expected = [0.0_f32; DIMENSION];
            for (offset, scale) in [0.125, -0.25, -0.0, f32::from_bits(1), 0.375]
                .into_iter()
                .enumerate()
            {
                let codes = codes(bits, offset.to_le_bytes()[0]);
                assert!(sum.accumulate(&packed(&codes, bits), scale));
                for (value, code) in expected.iter_mut().zip(codes) {
                    *value += scale * centroids[usize::from(code)];
                }
            }
            assert_eq!(
                sum.finish().map(|values| values.map(f32::to_bits)),
                Some(expected.map(f32::to_bits))
            );
            let bytes = packed(&codes(bits, 0), bits);
            for invalid_scale in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut sum = super::ValueAccumulator::new(bits, &centroids)
                    .ok_or("finite accumulator must be accepted")?;
                assert!(sum.accumulate(&bytes, 0.25));
                assert!(!sum.accumulate(&bytes, invalid_scale));
                assert!(!sum.accumulate(&bytes, 0.25));
                assert!(sum.finish().is_none());
            }
            let mut sum = super::ValueAccumulator::new(bits, &centroids)
                .ok_or("finite accumulator must be accepted")?;
            assert!(sum.accumulate(&bytes, 0.25));
            assert!(!sum.accumulate(&bytes[..bytes.len() - 1], 0.25));
            assert!(sum.finish().is_none());
            let huge = [f32::MAX; 16];
            let mut sum = super::ValueAccumulator::new(bits, &huge)
                .ok_or("finite extreme codebook must be accepted")?;
            assert!(sum.accumulate(&bytes, 0.25));
            assert!(!sum.accumulate(&bytes, 2.0));
            assert!(!sum.accumulate(&bytes, 0.0));
            assert!(sum.finish().is_none());
            let mut last_code = [0; DIMENSION];
            last_code[DIMENSION - 1] = (1 << bits) - 1;
            let mut last_huge = [1.0; 16];
            last_huge[usize::from((1_u8 << bits) - 1)] = f32::MAX;
            let bytes = packed(&last_code, bits);
            let mut sum = super::ValueAccumulator::new(bits, &last_huge)
                .ok_or("finite late-lane codebook must be accepted")?;
            assert!(sum.accumulate(&bytes, 0.25));
            // All earlier lanes update finitely before the final addition overflows.
            assert!(!sum.accumulate(&bytes, 1.0));
            assert!(sum.finish().is_none());
        }
        assert!(super::ValueAccumulator::new(2, &centroids).is_none());
        let mut invalid = centroids;
        invalid[15] = f32::NAN;
        assert!(super::ValueAccumulator::new(4, &invalid).is_none());
        Ok(())
    }

    #[test]
    fn packed_value_finite_checks_cover_each_vector_lane_and_late_overflow()
    -> Result<(), &'static str> {
        for bits in [3, 4] {
            for lane in [0, 1, 2, 3, 124, 125, 126, 127, 252, 253, 254, 255] {
                let mut codes = [0; DIMENSION];
                codes[lane] = 1;
                let bytes = packed(&codes, bits);
                for extreme in [f32::MAX, -f32::MAX] {
                    let mut centroids = [1.0; 16];
                    centroids[1] = extreme;
                    for scale in [1.0, 2.0] {
                        let mut sum = super::ValueAccumulator::new(bits, &centroids)
                            .ok_or("finite codebook must be accepted")?;
                        assert!(sum.accumulate(&bytes, 0.25));
                        // Scale one overflows on addition; scale two overflows
                        // on multiplication. Both failures poison the scan.
                        assert!(!sum.accumulate(&bytes, scale));
                        assert!(!sum.accumulate(&bytes, 0.0));
                        assert!(sum.finish().is_none());

                        let mut output = [0.25; DIMENSION];
                        output[lane] = extreme * 0.25;
                        let before = output.map(f32::to_bits);
                        assert!(!accumulate(&bytes, bits, &centroids, scale, &mut output));
                        assert_eq!(output.map(f32::to_bits), before);
                        assert!(!super::portable_accumulate(
                            &bytes,
                            bits,
                            &centroids,
                            scale,
                            &mut output,
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn x1_prepared_kv_dot_matches_independent_lanes_and_checks_every_row()
    -> Result<(), &'static str> {
        let centroids = codebook();
        let query = std::array::from_fn(|index: usize| {
            let value = f32::from(index.to_le_bytes()[0]) - 127.5;
            value * 0.03125 + (value * 0.17).sin()
        });
        for bits in [3, 4] {
            let prepared = super::PreparedQuery::new(bits, &centroids, &query)
                .ok_or("finite prepared query must be accepted")?;
            // Reuse exactly the same packed allocation with different bytes.
            let mut bytes = packed(&codes(bits, 0), bits);
            for offset in 0..(1 << bits) {
                let codes = codes(bits, offset);
                bytes.copy_from_slice(&packed(&codes, bits));
                let mut lanes = [0.0_f64; 4];
                for (index, (&code, &query)) in codes.iter().zip(&query).enumerate() {
                    lanes[index % 4] += f64::from(centroids[usize::from(code)]) * f64::from(query);
                }
                let expected =
                    super::finite_binary32(((lanes[0] + lanes[1]) + lanes[2]) + lanes[3]);
                assert_eq!(
                    prepared.dot(&bytes).map(f32::to_bits),
                    expected.map(f32::to_bits)
                );
            }
            assert!(prepared.dot(&bytes[..bytes.len() - 1]).is_none());
            bytes.push(0);
            assert!(prepared.dot(&bytes).is_none());
        }
        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut invalid_query = query;
            invalid_query[255] = invalid;
            assert!(super::PreparedQuery::new(4, &centroids, &invalid_query).is_none());
            let mut invalid_book = centroids;
            invalid_book[15] = invalid;
            assert!(super::PreparedQuery::new(4, &invalid_book, &query).is_none());
        }
        assert!(super::PreparedQuery::new(2, &centroids, &query).is_none());
        let huge = [f32::MAX; DIMENSION];
        let book = [f32::MAX; 16];
        assert!(
            super::PreparedQuery::new(4, &book, &huge)
                .and_then(|query| query.dot(&[0; 128]))
                .is_none()
        );
        Ok(())
    }

    #[test]
    fn all_codes_cross_byte_boundaries_and_native_scalar_consumption_agree() {
        let centroids = codebook();
        let query = std::array::from_fn(|index: usize| {
            (f32::from(index.to_le_bytes()[0]) - 128.0) * 0.03125
        });
        for bits in [3, 4] {
            for offset in 0..(1 << bits) {
                let codes = codes(bits, offset);
                let bytes = packed(&codes, bits);
                let expected = codes.iter().zip(query).fold(0.0_f64, |sum, (code, q)| {
                    sum + f64::from(centroids[usize::from(*code)]) * f64::from(q)
                });
                assert_eq!(
                    dot(&bytes, bits, &centroids, &query).map(f32::to_bits),
                    super::finite_binary32(expected).map(f32::to_bits)
                );
                assert_eq!(
                    dot(&bytes, bits, &centroids, &query).map(f32::to_bits),
                    super::finite_binary32(super::portable_dot(&bytes, bits, &centroids, &query))
                        .map(f32::to_bits)
                );
                let initial = [0.25; DIMENSION];
                let mut output = initial;
                assert!(accumulate(&bytes, bits, &centroids, -0.125, &mut output));
                let expected: [f32; DIMENSION] = std::array::from_fn(|index| {
                    initial[index] - 0.125 * centroids[usize::from(codes[index])]
                });
                assert_eq!(output.map(f32::to_bits), expected.map(f32::to_bits));
                let mut scalar = initial;
                assert!(super::portable_accumulate(
                    &bytes,
                    bits,
                    &centroids,
                    -0.125,
                    &mut scalar,
                ));
                assert_eq!(output.map(f32::to_bits), scalar.map(f32::to_bits));
            }
        }
    }

    #[test]
    fn repeated_zero_and_finite_extremes_preserve_failure_atomicity() {
        for bits in [3, 4] {
            let bytes = packed(&[0; DIMENSION], bits);
            assert_eq!(
                dot(&bytes, bits, &[0.0; 16], &[f32::MAX; DIMENSION]).map(f32::to_bits),
                Some(0.0_f32.to_bits())
            );
            let mut output = [1.0; DIMENSION];
            assert!(accumulate(&bytes, bits, &[1.0; 16], 0.25, &mut output));
            assert!(accumulate(&bytes, bits, &[1.0; 16], 0.25, &mut output));
            assert_eq!(output.map(f32::to_bits), [1.5_f32.to_bits(); DIMENSION]);
            let before = output.map(f32::to_bits);
            assert!(!accumulate(&bytes, bits, &[f32::MAX; 16], 2.0, &mut output));
            assert_eq!(output.map(f32::to_bits), before);
            assert_eq!(
                dot(&bytes, bits, &[f32::MAX; 16], &[f32::MAX; DIMENSION]),
                None
            );
        }
    }

    #[test]
    fn invalid_width_lengths_and_nonfinite_inputs_never_mutate() {
        let centroids = codebook();
        for (bits, length) in [
            (0, 0),
            (2, 64),
            (3, 95),
            (3, 97),
            (4, 127),
            (4, 129),
            (8, 256),
        ] {
            let bytes = vec![0; length];
            let mut output = [1.0; DIMENSION];
            assert!(dot(&bytes, bits, &centroids, &output).is_none());
            assert!(!accumulate(&bytes, bits, &centroids, 1.0, &mut output));
            assert_eq!(output.map(f32::to_bits), [1.0_f32.to_bits(); DIMENSION]);
        }
        let bytes = packed(&codes(3, 0), 3);
        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut book = centroids;
            book[15] = invalid;
            let mut output = [1.0; DIMENSION];
            assert!(dot(&bytes, 3, &book, &output).is_none());
            assert!(!accumulate(&bytes, 3, &book, 1.0, &mut output));
            assert!(!accumulate(&bytes, 3, &centroids, invalid, &mut output));
            assert_eq!(output.map(f32::to_bits), [1.0_f32.to_bits(); DIMENSION]);
            output[255] = invalid;
            let before = output.map(f32::to_bits);
            assert!(dot(&bytes, 3, &centroids, &output).is_none());
            assert!(!accumulate(&bytes, 3, &centroids, 1.0, &mut output));
            assert!(!hadamard(&mut output));
            assert_eq!(output.map(f32::to_bits), before);
        }
    }

    #[test]
    fn hadamard_matches_independent_matrix_and_native_scalar_rounding() {
        let original =
            std::array::from_fn(|index: usize| (f32::from(index.to_le_bytes()[0]) - 127.0) * 0.125);
        let expected: [f32; DIMENSION] = std::array::from_fn(|row: usize| {
            original
                .iter()
                .enumerate()
                .fold(0.0, |sum, (column, value)| {
                    if (row & column).count_ones().is_multiple_of(2) {
                        sum + *value
                    } else {
                        sum - *value
                    }
                })
                * 0.0625
        });
        let mut transformed = original;
        assert!(hadamard(&mut transformed));
        assert_eq!(transformed.map(f32::to_bits), expected.map(f32::to_bits));
        let mut scalar = original;
        super::portable_hadamard(&mut scalar);
        assert_eq!(transformed.map(f32::to_bits), scalar.map(f32::to_bits));
        assert!(hadamard(&mut transformed));
        assert_eq!(transformed.map(f32::to_bits), original.map(f32::to_bits));
        let mut overflow = [f32::MAX; DIMENSION];
        assert!(!hadamard(&mut overflow));
        assert_eq!(overflow.map(f32::to_bits), [f32::MAX.to_bits(); DIMENSION]);
    }

    fn verify_group_bit_exact<const G: usize>(bits: u8) -> Result<(), &'static str> {
        use super::{PreparedQuery, PreparedQueryGroup, ValueAccumulator, ValueGroupAccumulator};

        let centroids = codebook();
        let queries: [[f32; DIMENSION]; G] = std::array::from_fn(|head| {
            std::array::from_fn(|idx| {
                let centered = f32::from(idx.wrapping_mul(head + 3).to_le_bytes()[0]) - 127.5;
                if idx % 7 == 0 {
                    -0.0
                } else {
                    centered * 0.03125
                }
            })
        });
        let query_refs: [&[f32; DIMENSION]; G] = std::array::from_fn(|head| &queries[head]);
        let group_query =
            PreparedQueryGroup::new(bits, &centroids, query_refs).ok_or("finite group query")?;
        let mut per_head_queries = Vec::with_capacity(G);
        for &query in &query_refs {
            per_head_queries
                .push(PreparedQuery::new(bits, &centroids, query).ok_or("finite query")?);
        }

        let mut group_values =
            ValueGroupAccumulator::<G>::new(bits, &centroids).ok_or("finite group acc")?;
        let mut per_head_values = Vec::with_capacity(G);
        for _ in 0..G {
            per_head_values.push(ValueAccumulator::new(bits, &centroids).ok_or("finite acc")?);
        }

        for step in 0..8_u8 {
            let bytes = packed(&codes(bits, step), bits);
            let actual_dots = group_query.dot(&bytes);
            for (head, single) in per_head_queries.iter().enumerate() {
                let expected = single.dot(&bytes);
                assert_eq!(
                    actual_dots[head].map(f32::to_bits),
                    expected.map(f32::to_bits)
                );
            }
            let scales: [f32; G] = std::array::from_fn(|head| {
                if (usize::from(step) + head).is_multiple_of(4) {
                    -0.0
                } else {
                    (f32::from(u8::try_from(head + 1).unwrap_or(1)) - 2.5) * 0.125
                }
            });
            let ok_group = group_values.accumulate(&bytes, scales);
            for (head, single) in per_head_values.iter_mut().enumerate() {
                assert_eq!(ok_group[head], single.accumulate(&bytes, scales[head]));
            }
        }
        let actual_out = group_values.finish();
        for (head, single) in per_head_values.into_iter().enumerate() {
            assert_eq!(
                actual_out[head].map(|row| row.map(f32::to_bits)),
                single.finish().map(|row| row.map(f32::to_bits)),
            );
        }

        // Verify per-head isolation when one head in the group receives a nonfinite scale.
        let bytes = packed(&codes(bits, 1), bits);
        let mut isolated =
            ValueGroupAccumulator::<G>::new(bits, &centroids).ok_or("finite iso acc")?;
        let mut ref_single = Vec::with_capacity(G);
        for _ in 0..G {
            ref_single.push(ValueAccumulator::new(bits, &centroids).ok_or("finite single acc")?);
        }
        let mut scales = [0.25_f32; G];
        scales[G - 1] = f32::NAN;
        let ok = isolated.accumulate(&bytes, scales);
        for (head, single) in ref_single.iter_mut().enumerate() {
            assert_eq!(ok[head], single.accumulate(&bytes, scales[head]));
        }
        let actual_isolated = isolated.finish();
        for (head, single) in ref_single.into_iter().enumerate() {
            assert_eq!(
                actual_isolated[head].map(|row| row.map(f32::to_bits)),
                single.finish().map(|row| row.map(f32::to_bits)),
            );
        }
        Ok(())
    }

    #[test]
    fn grouped_query_and_value_match_single_head_bits_exactly() -> Result<(), &'static str> {
        for bits in [3, 4] {
            verify_group_bit_exact::<2>(bits)?;
            verify_group_bit_exact::<3>(bits)?;
            verify_group_bit_exact::<4>(bits)?;
            verify_group_bit_exact::<6>(bits)?;
        }
        Ok(())
    }

    fn make_pair_queries<const G: usize>(
        mul_add: usize,
        zero_mod: usize,
        scale: f32,
    ) -> [[f32; DIMENSION]; G] {
        std::array::from_fn(|head| {
            std::array::from_fn(|idx| {
                let centered = f32::from(idx.wrapping_mul(head + mul_add).to_le_bytes()[0]) - 127.5;
                if idx % zero_mod == 0 {
                    -0.0
                } else {
                    centered * scale
                }
            })
        })
    }

    #[test]
    fn current_key_scanners_preserve_independent_overflow_and_causal_tail()
    -> Result<(), &'static str> {
        use super::{PreparedQueryGroup, PreparedQueryPair};

        let book = [2.0; 16];
        let ordinary = [0.125; DIMENSION];
        let mut overflow = ordinary;
        overflow[DIMENSION - 1] = f32::MAX;
        let mut cancellation = [-0.125; DIMENSION];
        cancellation[DIMENSION - 1] = 0.0;
        let first = [&ordinary, &overflow, &cancellation];
        let second = [&overflow, &cancellation, &ordinary];
        let expected0 = [Some(64.0_f32), None, Some(-63.75)];
        let expected1 = [None, Some(-63.75_f32), Some(64.0)];
        for bits in [3_u8, 4] {
            let bytes = [0xa5; 129];
            let packed = &bytes[1..=DIMENSION * usize::from(bits) / 8];
            let group = PreparedQueryGroup::new(bits, &book, first)
                .ok_or("group")?
                .scanner();
            let pair = PreparedQueryPair::new(bits, &book, first, second)
                .ok_or("pair")?
                .scanner();
            assert_eq!(group.dot(packed), expected0);
            assert_eq!(pair.dot_both(packed), (expected0, expected1));
            assert_eq!(pair.dot_second(packed), expected1);
            assert_eq!(group.dot(&packed[1..]), [None; 3]);
            assert_eq!(pair.dot_both(&packed[1..]), ([None; 3], [None; 3]));
            assert_eq!(pair.dot_second(&packed[1..]), [None; 3]);
        }
        Ok(())
    }

    fn verify_pair_bit_exact<const G: usize>(bits: u8) -> Result<(), &'static str> {
        use super::{
            PreparedQuery, PreparedQueryPair, ValueAccumulator, ValueGroupPairAccumulator,
        };

        let centroids = codebook();
        let queries0: [[f32; DIMENSION]; G] = make_pair_queries(3, 7, 0.03125);
        let queries1: [[f32; DIMENSION]; G] = make_pair_queries(9, 5, 0.0625);
        let refs0: [&[f32; DIMENSION]; G] = std::array::from_fn(|head| &queries0[head]);
        let refs1: [&[f32; DIMENSION]; G] = std::array::from_fn(|head| &queries1[head]);
        let pair_query =
            PreparedQueryPair::new(bits, &centroids, refs0, refs1).ok_or("finite pair query")?;
        let mut single_queries0 = Vec::with_capacity(G);
        let mut single_queries1 = Vec::with_capacity(G);
        for head in 0..G {
            single_queries0
                .push(PreparedQuery::new(bits, &centroids, refs0[head]).ok_or("finite q0")?);
            single_queries1
                .push(PreparedQuery::new(bits, &centroids, refs1[head]).ok_or("finite q1")?);
        }

        let mut pair_acc =
            ValueGroupPairAccumulator::<G>::new(bits, &centroids).ok_or("finite pair acc")?;
        let mut single_acc0 = Vec::with_capacity(G);
        let mut single_acc1 = Vec::with_capacity(G);
        for _ in 0..G {
            single_acc0.push(ValueAccumulator::new(bits, &centroids).ok_or("finite a0")?);
            single_acc1.push(ValueAccumulator::new(bits, &centroids).ok_or("finite a1")?);
        }

        for step in 0..8_u8 {
            let bytes = packed(&codes(bits, step), bits);
            let (dots0, dots1) = pair_query.dot_both(&bytes);
            let dots_sec = pair_query.dot_second(&bytes);
            for head in 0..G {
                assert_eq!(
                    dots0[head].map(f32::to_bits),
                    single_queries0[head].dot(&bytes).map(f32::to_bits)
                );
                assert_eq!(
                    dots1[head].map(f32::to_bits),
                    single_queries1[head].dot(&bytes).map(f32::to_bits)
                );
                assert_eq!(
                    dots_sec[head].map(f32::to_bits),
                    dots1[head].map(f32::to_bits)
                );
            }
            let scales0: [f32; G] = std::array::from_fn(|head| {
                if (usize::from(step) + head).is_multiple_of(4) {
                    -0.0
                } else {
                    (f32::from(u8::try_from(head + 1).unwrap_or(1)) - 2.0) * 0.125
                }
            });
            let scales1: [f32; G] = std::array::from_fn(|head| {
                if (usize::from(step) + head + 1).is_multiple_of(3) {
                    -0.0
                } else {
                    (f32::from(u8::try_from(head + 2).unwrap_or(2)) - 3.0) * 0.0625
                }
            });
            let (ok0, ok1) = pair_acc.accumulate_both(&bytes, scales0, scales1);
            for head in 0..G {
                assert_eq!(
                    ok0[head],
                    single_acc0[head].accumulate(&bytes, scales0[head])
                );
                assert_eq!(
                    ok1[head],
                    single_acc1[head].accumulate(&bytes, scales1[head])
                );
            }
        }
        let extra = packed(&codes(bits, 3), bits);
        let extra_scales1 = [0.25_f32; G];
        let ok_extra = pair_acc.accumulate_second(&extra, extra_scales1);
        for (head, single) in single_acc1.iter_mut().enumerate() {
            assert_eq!(
                ok_extra[head],
                single.accumulate(&extra, extra_scales1[head])
            );
        }
        let [out0, out1] = pair_acc.finish();
        for (head, single) in single_acc0.into_iter().enumerate() {
            assert_eq!(
                out0[head].map(|row| row.map(f32::to_bits)),
                single.finish().map(|row| row.map(f32::to_bits)),
            );
        }
        for (head, single) in single_acc1.into_iter().enumerate() {
            assert_eq!(
                out1[head].map(|row| row.map(f32::to_bits)),
                single.finish().map(|row| row.map(f32::to_bits)),
            );
        }
        Ok(())
    }

    #[test]
    fn pair_group_query_and_value_match_single_head_bits_exactly() -> Result<(), &'static str> {
        for bits in [3, 4] {
            verify_pair_bit_exact::<1>(bits)?;
            verify_pair_bit_exact::<2>(bits)?;
            verify_pair_bit_exact::<3>(bits)?;
            verify_pair_bit_exact::<4>(bits)?;
            verify_pair_bit_exact::<6>(bits)?;
        }
        Ok(())
    }

    fn assert_normalize_matches_f64(value: f32, scale: f32) {
        let mut actual = [0.0; DIMENSION];
        actual[0] = -0.0;
        actual[DIMENSION - 3] = scale;
        actual[DIMENSION - 2] = value;
        actual[DIMENSION - 1] = -value;
        let mut expected = actual;
        assert_eq!(
            super::normalize(&mut actual, scale),
            super::portable_normalize(&mut expected, scale),
            "value={:08x} scale={:08x}",
            value.to_bits(),
            scale.to_bits(),
        );
        assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
    }

    #[test]
    fn native_normalization_division_matches_binary64_oracle_across_exponents() {
        // Exact and near midpoint cases, subnormal operands/results,
        // finite overflow, and late invalid input all use the same path.
        let boundary_bits = [
            0,
            1,
            2,
            3,
            0x007f_fffe,
            0x007f_ffff,
            0x0080_0000,
            0x0080_0001,
            0x3eff_ffff,
            0x3f00_0000,
            0x3f00_0001,
            0x3f7f_ffff,
            0x3f80_0000,
            0x3f80_0001,
            0x4000_0000,
            0x7f7f_fffe,
            0x7f7f_ffff,
        ];
        for bits in boundary_bits.into_iter().skip(1) {
            let scale = f32::from_bits(bits);
            for value_bits in boundary_bits {
                assert_normalize_matches_f64(f32::from_bits(value_bits), scale);
            }
            for invalid in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
                assert_normalize_matches_f64(invalid, scale);
            }
        }
        // Independent raw-bit operand pairs supplement the rounded boundaries.
        let mut word = 0x2e3a_79d8_u32;
        for _ in 0..2048 {
            word = word.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let value = f32::from_bits(word & 0x7f7f_ffff);
            word = word.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let scale = f32::from_bits((word & 0x7f7f_ffff).max(1));
            assert_normalize_matches_f64(value, scale);
        }
    }

    #[test]
    fn normalize_and_quantize_pack_preserve_ties_and_atomicity() {
        let mut values: [f32; DIMENSION] = std::array::from_fn(|index| {
            let signed = f32::from(index.to_le_bytes()[0]) - 127.5;
            if index == 0 {
                -0.0
            } else if index == 1 {
                f32::from_bits(1)
            } else {
                signed * 0.25
            }
        });
        let mut portable_norm = values;
        assert!(super::normalize(&mut values, 1.375));
        assert!(super::portable_normalize(&mut portable_norm, 1.375));
        assert_eq!(values.map(f32::to_bits), portable_norm.map(f32::to_bits));
        let before = values.map(f32::to_bits);
        assert!(!super::normalize(&mut values, 0.0));
        assert!(!super::normalize(&mut values, -0.0));
        assert!(!super::normalize(&mut values, -1.0));
        assert!(!super::normalize(&mut values, f32::NAN));
        assert_eq!(values.map(f32::to_bits), before);
        let mut huge = [f32::MAX; DIMENSION];
        let huge_before = huge.map(f32::to_bits);
        assert!(!super::normalize(&mut huge, 0.5));
        assert_eq!(huge.map(f32::to_bits), huge_before);

        let centroids = codebook();
        let mut edge_cases = Vec::new();
        for pair in centroids.windows(2) {
            let mid = f32::midpoint(pair[0], pair[1]);
            for delta in 0..=4 {
                for candidate in [
                    f32::from_bits(mid.to_bits().wrapping_add(delta)),
                    f32::from_bits(mid.to_bits().wrapping_sub(delta)),
                ] {
                    if candidate.is_finite() {
                        edge_cases.push(candidate);
                    }
                }
            }
        }
        edge_cases.extend([
            0.0,
            -0.0,
            f32::from_bits(1),
            -f32::from_bits(1),
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            1.0e10,
            -1.0e10,
            f32::MAX,
            -f32::MAX,
        ]);
        for bits in [3_u8, 4_u8] {
            let byte_len = DIMENSION * usize::from(bits) / 8;
            for chunk in edge_cases.chunks(DIMENSION) {
                let mut row = [0.0_f32; DIMENSION];
                for (dst, &val) in row.iter_mut().zip(chunk) {
                    *dst = val;
                }
                let mut actual = vec![0xaa_u8; byte_len];
                let mut expected = vec![0x55_u8; byte_len];
                assert!(super::quantize_pack(&row, bits, &centroids, &mut actual));
                assert!(super::portable_quantize_pack(
                    &row,
                    bits,
                    &centroids,
                    &mut expected,
                ));
                assert_eq!(actual, expected);
            }
            let mut bad_row = [0.0_f32; DIMENSION];
            bad_row[DIMENSION - 1] = f32::NAN;
            let mut out = vec![0x5a_u8; byte_len];
            assert!(!super::quantize_pack(&bad_row, bits, &centroids, &mut out));
            assert!(out.iter().all(|&byte| byte == 0x5a));
            assert!(!super::quantize_pack(
                &[0.0; DIMENSION],
                bits,
                &centroids,
                &mut out[..byte_len - 1],
            ));
        }
    }

    #[test]
    fn bounded_ordered_pack_matches_exhaustive_rounded_distances() -> Result<(), &'static str> {
        use super::{BoundedOrderedQuantizer, float_from_ordered_bits, ordered_float_bits};

        let ordinary = codebook();
        // Nonuniform gaps and a central symmetric pair exercise a rounded tie
        // plateau considerably wider than the ULPs adjacent to zero.
        let nonuniform = [
            -2.7, -2.1, -1.6, -1.2, -0.9, -0.7, -0.4, -0.13, 0.13, 0.4, 0.7, 0.9, 1.2, 1.6, 2.1,
            2.7,
        ];
        let near_lower =
            std::array::from_fn(|index| -32.0 + f32::from(index.to_le_bytes()[0]) / 64.0);
        let near_upper =
            std::array::from_fn(|index| 32.0 - f32::from(15 - index.to_le_bytes()[0]) / 64.0);
        for centroids in [ordinary, nonuniform, near_lower, near_upper] {
            for bits in [3, 4] {
                let quantizer =
                    BoundedOrderedQuantizer::new(bits, &centroids).ok_or("well-spaced codebook")?;
                let mut coordinates = vec![-32.0, 32.0, -0.0, 0.0, f32::from_bits(1)];
                for &threshold in &quantizer.thresholds[1..1_usize << bits] {
                    let ordered = ordered_float_bits(threshold);
                    for delta in 0..=16 {
                        coordinates.push(float_from_ordered_bits(ordered - delta));
                        coordinates.push(float_from_ordered_bits(ordered + delta));
                    }
                }
                // Sweep the proved interval independently of the thresholds.
                coordinates.extend((-4096_i16..=4096).map(|value| f32::from(value) / 128.0));
                let byte_len = DIMENSION * usize::from(bits) / 8;
                let mut actual = vec![0xaa_u8; byte_len];
                let mut bounded_portable = actual.clone();
                let mut expected = vec![0x55_u8; byte_len];
                for chunk in coordinates.chunks(DIMENSION) {
                    let mut row = [0.0; DIMENSION];
                    row[..chunk.len()].copy_from_slice(chunk);
                    assert!(quantizer.quantize_pack(&row, &mut actual));
                    assert!(quantizer.quantize_pack_portable(&row, &mut bounded_portable));
                    assert!(super::portable_quantize_pack(
                        &row,
                        bits,
                        &centroids,
                        &mut expected,
                    ));
                    assert_eq!(actual, expected);
                    assert_eq!(bounded_portable, expected);
                }
                let before = actual.clone();
                for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 33.0, -33.0] {
                    let mut row = [0.0; DIMENSION];
                    row[DIMENSION - 1] = bad;
                    assert!(!quantizer.quantize_pack(&row, &mut actual));
                    assert!(!quantizer.quantize_pack_portable(&row, &mut bounded_portable));
                    assert_eq!(actual, before);
                    assert_eq!(bounded_portable, before);
                }
                assert!(!quantizer.quantize_pack(&[0.0; DIMENSION], &mut actual[..byte_len - 1]));
                assert_eq!(actual, before);
            }
        }
        let mut too_close = ordinary;
        too_close[1] = too_close[0];
        assert!(BoundedOrderedQuantizer::new(4, &too_close).is_none());
        let mut unordered = ordinary;
        unordered.swap(0, 1);
        assert!(BoundedOrderedQuantizer::new(4, &unordered).is_none());
        Ok(())
    }

    fn verify_batched_group_and_pair<const G: usize>(bits: u8) -> Result<(), &'static str> {
        use super::{PreparedQueryGroup, PreparedQueryPair};

        let centroids = codebook();
        let row_bytes = DIMENSION * usize::from(bits) / 8;
        let queries0: [[f32; DIMENSION]; G] = make_pair_queries(3, 7, 0.03125);
        let queries1: [[f32; DIMENSION]; G] = make_pair_queries(9, 5, 0.0625);
        let refs0: [&[f32; DIMENSION]; G] = std::array::from_fn(|head| &queries0[head]);
        let refs1: [&[f32; DIMENSION]; G] = std::array::from_fn(|head| &queries1[head]);
        let group_query =
            PreparedQueryGroup::new(bits, &centroids, refs0).ok_or("finite group query")?;
        let pair_query =
            PreparedQueryPair::new(bits, &centroids, refs0, refs1).ok_or("finite pair query")?;

        for len in [0_usize, 1, 2, 3, 7, 16, 63, 64, 65] {
            let mut packed_rows = Vec::with_capacity(len * row_bytes);
            let mut scales0: Vec<[f32; G]> = Vec::with_capacity(len);
            let mut scales1: Vec<[f32; G]> = Vec::with_capacity(len);
            for row_idx in 0..len {
                let offset = u8::try_from((row_idx * 5 + 1) & 0xff).unwrap_or(0);
                packed_rows.extend_from_slice(&packed(&codes(bits, offset), bits));
                scales0.push(std::array::from_fn(|head| {
                    if (row_idx + head).is_multiple_of(11) {
                        -0.0
                    } else {
                        let signed = i16::try_from((row_idx * 3 + head * 7) % 19).unwrap_or(0) - 9;
                        f32::from(signed) * 0.0625
                    }
                }));
                scales1.push(std::array::from_fn(|head| {
                    if (row_idx + head + 2).is_multiple_of(13) {
                        0.0
                    } else {
                        let signed = i16::try_from((row_idx * 5 + head * 3) % 17).unwrap_or(0) - 8;
                        f32::from(signed) * 0.03125
                    }
                }));
            }

            let mut actual_scores = vec![[0.0_f32; G]; len];
            assert!(group_query.score_rows(&packed_rows, &mut actual_scores));
            let mut oracle_scores = vec![[0.0_f32; G]; len];
            assert!(super::portable_score_rows_group(
                &packed_rows,
                bits,
                &centroids,
                &refs0,
                &mut oracle_scores,
            ));
            for (actual, expected) in actual_scores.iter().zip(&oracle_scores) {
                assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
            }

            let mut actual_p0 = vec![[0.0_f32; G]; len];
            let mut actual_p1 = vec![[0.0_f32; G]; len];
            assert!(pair_query.score_rows(&packed_rows, &mut actual_p0, &mut actual_p1));
            let mut oracle_p0 = vec![[0.0_f32; G]; len];
            let mut oracle_p1 = vec![[0.0_f32; G]; len];
            assert!(super::portable_score_rows_pair(
                &packed_rows,
                bits,
                &centroids,
                &refs0,
                &refs1,
                &mut oracle_p0,
                &mut oracle_p1,
            ));
            for ((a0, e0), (a1, e1)) in actual_p0
                .iter()
                .zip(&oracle_p0)
                .zip(actual_p1.iter().zip(&oracle_p1))
            {
                assert_eq!(a0.map(f32::to_bits), e0.map(f32::to_bits));
                assert_eq!(a1.map(f32::to_bits), e1.map(f32::to_bits));
            }

            verify_batched_value_accumulators(bits, &centroids, &packed_rows, &scales0, &scales1)?;
        }

        verify_batched_group_and_pair_errors(bits, &centroids, &group_query, &pair_query)
    }

    fn verify_batched_value_accumulators<const G: usize>(
        bits: u8,
        centroids: &[f32; 16],
        packed_rows: &[u8],
        scales0: &[[f32; G]],
        scales1: &[[f32; G]],
    ) -> Result<(), &'static str> {
        use super::{ValueGroupAccumulator, ValueGroupPairAccumulator};

        let mut group_acc =
            ValueGroupAccumulator::<G>::new(bits, centroids).ok_or("finite group acc")?;
        assert!(group_acc.accumulate_rows(packed_rows, scales0));
        let mut oracle_group_out = [[0.0_f32; DIMENSION]; G];
        assert!(super::portable_accumulate_rows_group(
            packed_rows,
            bits,
            centroids,
            scales0,
            &mut oracle_group_out,
        ));
        let actual_group_out = group_acc.finish();
        for head in 0..G {
            assert_eq!(
                actual_group_out[head].map(|row| row.map(f32::to_bits)),
                Some(oracle_group_out[head].map(f32::to_bits)),
            );
        }

        let mut pair_acc =
            ValueGroupPairAccumulator::<G>::new(bits, centroids).ok_or("finite pair acc")?;
        assert!(pair_acc.accumulate_rows(packed_rows, scales0, scales1));
        let mut oracle_pair_out = [[[0.0_f32; DIMENSION]; G]; 2];
        assert!(super::portable_accumulate_rows_group_pair(
            packed_rows,
            bits,
            centroids,
            scales0,
            scales1,
            &mut oracle_pair_out,
        ));
        let [actual_out0, actual_out1] = pair_acc.finish();
        for head in 0..G {
            assert_eq!(
                actual_out0[head].map(|row| row.map(f32::to_bits)),
                Some(oracle_pair_out[0][head].map(f32::to_bits)),
            );
            assert_eq!(
                actual_out1[head].map(|row| row.map(f32::to_bits)),
                Some(oracle_pair_out[1][head].map(f32::to_bits)),
            );
        }
        Ok(())
    }

    fn verify_batched_group_and_pair_errors<const G: usize>(
        bits: u8,
        centroids: &[f32; 16],
        group_query: &super::PreparedQueryGroup<'_, G>,
        pair_query: &super::PreparedQueryPair<'_, G>,
    ) -> Result<(), &'static str> {
        use super::{
            PreparedQueryGroup, PreparedQueryPair, ValueGroupAccumulator, ValueGroupPairAccumulator,
        };

        let row_bytes = DIMENSION * usize::from(bits) / 8;

        // Mismatching slice lengths.
        let one_row = packed(&codes(bits, 0), bits);
        let mut two_out = vec![[0.0_f32; G]; 2];
        assert!(!group_query.score_rows(&one_row, &mut two_out));
        assert!(!group_query.score_rows(&one_row[..row_bytes - 1], &mut two_out[..1]));
        let mut one_out0 = vec![[0.0_f32; G]; 1];
        assert!(!pair_query.score_rows(&one_row, &mut one_out0, &mut two_out));
        assert!(!pair_query.score_rows(
            &one_row[..row_bytes - 1],
            &mut one_out0,
            &mut two_out[..1]
        ));

        let mut acc_bad =
            ValueGroupAccumulator::<G>::new(bits, centroids).ok_or("finite group acc")?;
        assert!(!acc_bad.accumulate_rows(&one_row, &[[1.0; G]; 2]));
        assert!(acc_bad.finish().iter().all(Option::is_none));

        let mut pair_bad =
            ValueGroupPairAccumulator::<G>::new(bits, centroids).ok_or("finite pair acc")?;
        assert!(!pair_bad.accumulate_rows(&one_row, &[[1.0; G]; 1], &[[1.0; G]; 2]));
        assert!(pair_bad.finish().iter().flatten().all(Option::is_none));

        // Non-finite scales rejected upfront and poison accumulator.
        for bad_scale in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut acc =
                ValueGroupAccumulator::<G>::new(bits, centroids).ok_or("finite group acc")?;
            assert!(acc.accumulate_rows(&one_row, &[[0.25; G]]));
            let mut bad_scales = [0.25; G];
            bad_scales[G - 1] = bad_scale;
            assert!(!acc.accumulate_rows(&one_row, &[bad_scales]));
            assert!(!acc.accumulate_rows(&one_row, &[[0.25; G]]));
            assert!(acc.finish().iter().all(Option::is_none));

            let mut pacc =
                ValueGroupPairAccumulator::<G>::new(bits, centroids).ok_or("finite pair acc")?;
            assert!(pacc.accumulate_rows(&one_row, &[[0.25; G]], &[[0.25; G]]));
            assert!(!pacc.accumulate_rows(&one_row, &[[0.25; G]], &[bad_scales]));
            assert!(!pacc.accumulate_rows(&one_row, &[[0.25; G]], &[[0.25; G]]));
            assert!(pacc.finish().iter().flatten().all(Option::is_none));
        }

        // Overflow to +/-Inf in scoring and accumulation.
        let huge_q = [f32::MAX; DIMENSION];
        let huge_book = [f32::MAX; 16];
        let overflow_group_query =
            PreparedQueryGroup::new(bits, &huge_book, [(&huge_q); G]).ok_or("huge group query")?;
        let overflow_pair_query =
            PreparedQueryPair::new(bits, &huge_book, [(&huge_q); G], [(&huge_q); G])
                .ok_or("huge pair query")?;
        let mut score_overflow = [[0.0_f32; G]; 1];
        assert!(!overflow_group_query.score_rows(&one_row, &mut score_overflow));
        let mut p0_overflow = [[0.0_f32; G]; 1];
        let mut p1_overflow = [[0.0_f32; G]; 1];
        assert!(!overflow_pair_query.score_rows(&one_row, &mut p0_overflow, &mut p1_overflow));

        for extreme in [f32::MAX, -f32::MAX] {
            let mut extreme_book = [1.0_f32; 16];
            extreme_book[0] = extreme;
            let mut zero_codes = [0_u8; DIMENSION];
            zero_codes[DIMENSION - 1] = 0;
            let zero_row = packed(&zero_codes, bits);
            let mut two_rows = Vec::with_capacity(2 * row_bytes);
            two_rows.extend_from_slice(&zero_row);
            two_rows.extend_from_slice(&zero_row);

            let mut acc =
                ValueGroupAccumulator::<G>::new(bits, &extreme_book).ok_or("extreme acc")?;
            assert!(!acc.accumulate_rows(&two_rows, &[[1.0; G], [1.0; G]]));
            assert!(acc.finish().iter().all(Option::is_none));

            let mut pacc =
                ValueGroupPairAccumulator::<G>::new(bits, &extreme_book).ok_or("extreme pacc")?;
            assert!(!pacc.accumulate_rows(&two_rows, &[[0.5; G], [0.5; G]], &[[1.0; G], [1.0; G]]));
            assert!(pacc.finish().iter().flatten().all(Option::is_none));
        }

        Ok(())
    }

    #[test]
    fn batched_group_and_pair_match_scalar_oracle_bit_for_bit() -> Result<(), &'static str> {
        for bits in [3, 4] {
            verify_batched_group_and_pair::<1>(bits)?;
            verify_batched_group_and_pair::<2>(bits)?;
            verify_batched_group_and_pair::<3>(bits)?;
            verify_batched_group_and_pair::<4>(bits)?;
            verify_batched_group_and_pair::<6>(bits)?;
        }
        Ok(())
    }

    fn verify_g6_multichunk_len(bits: u8, len: usize) -> Result<(), &'static str> {
        use super::{PreparedQueryGroup, PreparedQueryPair};

        let centroids = codebook();
        let row_bytes = DIMENSION * usize::from(bits) / 8;
        let queries0: [[f32; DIMENSION]; 6] = make_pair_queries(11, 5, 0.03125);
        let queries1: [[f32; DIMENSION]; 6] = make_pair_queries(17, 7, 0.0625);
        let refs0: [&[f32; DIMENSION]; 6] = std::array::from_fn(|head| &queries0[head]);
        let refs1: [&[f32; DIMENSION]; 6] = std::array::from_fn(|head| &queries1[head]);
        let group_query =
            PreparedQueryGroup::new(bits, &centroids, refs0).ok_or("finite g6 group query")?;
        let pair_query =
            PreparedQueryPair::new(bits, &centroids, refs0, refs1).ok_or("finite g6 pair query")?;

        let mut packed_rows = Vec::with_capacity(len * row_bytes);
        let mut scales0: Vec<[f32; 6]> = Vec::with_capacity(len);
        let mut scales1: Vec<[f32; 6]> = Vec::with_capacity(len);
        for row_idx in 0..len {
            let offset = u8::try_from((row_idx * 7 + 3) & 0xff).unwrap_or(0);
            packed_rows.extend_from_slice(&packed(&codes(bits, offset), bits));
            scales0.push(std::array::from_fn(|head| {
                let signed = i16::try_from((row_idx * 3 + head * 5) % 19).unwrap_or(0) - 9;
                f32::from(signed) * 0.0625
            }));
            scales1.push(std::array::from_fn(|head| {
                let signed = i16::try_from((row_idx * 5 + head * 7) % 17).unwrap_or(0) - 8;
                f32::from(signed) * 0.03125
            }));
        }

        let mut actual_scores = vec![[0.0_f32; 6]; len];
        let mut oracle_scores = vec![[0.0_f32; 6]; len];
        assert!(group_query.score_rows(&packed_rows, &mut actual_scores));
        assert!(super::portable_score_rows_group(
            &packed_rows,
            bits,
            &centroids,
            &refs0,
            &mut oracle_scores,
        ));
        for (actual, expected) in actual_scores.iter().zip(&oracle_scores) {
            assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
        }

        let mut actual_p0 = vec![[0.0_f32; 6]; len];
        let mut actual_p1 = vec![[0.0_f32; 6]; len];
        let mut oracle_p0 = vec![[0.0_f32; 6]; len];
        let mut oracle_p1 = vec![[0.0_f32; 6]; len];
        assert!(pair_query.score_rows(&packed_rows, &mut actual_p0, &mut actual_p1));
        assert!(super::portable_score_rows_pair(
            &packed_rows,
            bits,
            &centroids,
            &refs0,
            &refs1,
            &mut oracle_p0,
            &mut oracle_p1,
        ));
        for ((a0, e0), (a1, e1)) in actual_p0
            .iter()
            .zip(&oracle_p0)
            .zip(actual_p1.iter().zip(&oracle_p1))
        {
            assert_eq!(a0.map(f32::to_bits), e0.map(f32::to_bits));
            assert_eq!(a1.map(f32::to_bits), e1.map(f32::to_bits));
        }

        verify_batched_value_accumulators(bits, &centroids, &packed_rows, &scales0, &scales1)
    }

    #[test]
    fn batched_g6_and_multichunk_match_scalar_oracle_bit_for_bit() -> Result<(), &'static str> {
        for bits in [3_u8, 4_u8] {
            verify_batched_group_and_pair::<5>(bits)?;
            verify_batched_group_and_pair::<8>(bits)?;
            for len in [4_usize, 5, 127, 128, 129] {
                verify_g6_multichunk_len(bits, len)?;
            }
        }
        Ok(())
    }

    struct StridedFixture {
        row_stride: usize,
        scale_offset: usize,
        code_offset: usize,
        code_bytes: usize,
        page_lens: [usize; 5],
        page_bufs: Vec<Vec<u8>>,
        all_row_scales: Vec<f32>,
    }

    fn build_strided_fixture(bits: u8) -> StridedFixture {
        let code_bytes = DIMENSION * usize::from(bits) / 8;
        let record_bytes = 4 + code_bytes;
        let kv_heads = 3_usize;
        let target_kv = 1_usize;
        let row_stride = kv_heads * record_bytes + 13;
        let scale_offset = target_kv * record_bytes + 5;
        let code_offset = scale_offset + 4;
        // Cover a full 64-row block and a span split across blocks, with 293 rows total.
        let page_lens = [64_usize, 64, 64, 70, 31];
        let total_rows: usize = page_lens.iter().sum();
        let mut page_bufs = Vec::with_capacity(page_lens.len());
        let mut all_row_scales = Vec::with_capacity(total_rows);
        let mut global_row = 0_usize;
        for &rows in &page_lens {
            let mut buf = vec![0xa5_u8; rows * row_stride];
            for r in 0..rows {
                let row_scale = if global_row.is_multiple_of(19) {
                    0.0_f32
                } else if global_row % 23 == 0 {
                    -0.0_f32
                } else {
                    let mag = u8::try_from((global_row * 7 + 3) % 15 + 1).unwrap_or(1);
                    f32::from(mag) * 0.0625
                };
                all_row_scales.push(row_scale);
                let row_slice = &mut buf[r * row_stride..(r + 1) * row_stride];
                row_slice[scale_offset..scale_offset + 4].copy_from_slice(&row_scale.to_le_bytes());
                let offset = u8::try_from((global_row * 9 + 1) & 0xff).unwrap_or(0);
                let row_codes = if row_scale == 0.0 {
                    vec![0_u8; code_bytes]
                } else {
                    packed(&codes(bits, offset), bits)
                };
                row_slice[code_offset..code_offset + code_bytes].copy_from_slice(&row_codes);
                global_row += 1;
            }
            page_bufs.push(buf);
        }
        StridedFixture {
            row_stride,
            scale_offset,
            code_offset,
            code_bytes,
            page_lens,
            page_bufs,
            all_row_scales,
        }
    }

    fn assert_head_rows_bits_eq(actual: &[Vec<f32>], oracle: &[Vec<f32>]) {
        for (act, exp) in actual.iter().zip(oracle) {
            assert_eq!(
                act.iter().copied().map(f32::to_bits).collect::<Vec<_>>(),
                exp.iter().copied().map(f32::to_bits).collect::<Vec<_>>(),
            );
        }
    }

    fn fill_head_slices<const G: usize>(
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

    fn verify_strided_scoring_parity<const G: usize>(
        bits: u8,
        centroids: &[f32; 16],
        fixture: &StridedFixture,
    ) -> Result<(), &'static str> {
        use super::{PreparedQueryGroup, PreparedQueryPair, StridedRecordSpan};

        let queries0: [[f32; DIMENSION]; G] = make_pair_queries(5, 7, 0.03125);
        let queries1: [[f32; DIMENSION]; G] = make_pair_queries(11, 5, 0.0625);
        let refs0: [&[f32; DIMENSION]; G] = std::array::from_fn(|head| &queries0[head]);
        let refs1: [&[f32; DIMENSION]; G] = std::array::from_fn(|head| &queries1[head]);
        let group_query =
            PreparedQueryGroup::new(bits, centroids, refs0).ok_or("finite group query")?;
        let pair_query =
            PreparedQueryPair::new(bits, centroids, refs0, refs1).ok_or("finite pair query")?;
        let group_scanner = group_query.scanner();
        let pair_scanner = pair_query.scanner();

        let total_rows: usize = fixture.page_lens.iter().sum();
        let attn_scales = [0.0625_f32, -0.125_f32];
        let mut actual_g = vec![vec![0.0_f32; total_rows]; G];
        let mut oracle_g = vec![vec![0.0_f32; total_rows]; G];
        let mut actual_p0 = vec![vec![0.0_f32; total_rows]; G];
        let mut actual_p1 = vec![vec![0.0_f32; total_rows]; G];
        let mut oracle_p0 = vec![vec![0.0_f32; total_rows]; G];
        let mut oracle_p1 = vec![vec![0.0_f32; total_rows]; G];

        let mut token_base = 0_usize;
        for (buf, &rows) in fixture.page_bufs.iter().zip(&fixture.page_lens) {
            let span = StridedRecordSpan {
                packed_rows: buf,
                row_stride: fixture.row_stride,
                scale_offset: fixture.scale_offset,
                code_offset: fixture.code_offset,
                rows,
            };
            let scales = &fixture.all_row_scales[token_base..token_base + rows];
            let mut ag = fill_head_slices::<G>(&mut actual_g, token_base, rows);
            assert!(group_scanner.score_strided_records(span, attn_scales[0], &mut ag));
            let mut og = fill_head_slices::<G>(&mut oracle_g, token_base, rows);
            assert!(super::portable_score_strided_rows_group(
                buf,
                fixture.row_stride,
                fixture.code_offset,
                scales,
                attn_scales[0],
                bits,
                centroids,
                &refs0,
                &mut og,
            ));
            let mut ap0 = fill_head_slices::<G>(&mut actual_p0, token_base, rows);
            let mut ap1 = fill_head_slices::<G>(&mut actual_p1, token_base, rows);
            assert!(pair_scanner.score_strided_records(span, attn_scales, &mut ap0, &mut ap1));
            let mut op0 = fill_head_slices::<G>(&mut oracle_p0, token_base, rows);
            let mut op1 = fill_head_slices::<G>(&mut oracle_p1, token_base, rows);
            assert!(super::portable_score_strided_rows_pair(
                buf,
                fixture.row_stride,
                fixture.code_offset,
                scales,
                attn_scales,
                bits,
                centroids,
                &[refs0, refs1],
                &mut op0,
                &mut op1,
            ));
            token_base += rows;
        }
        assert_head_rows_bits_eq(&actual_g, &oracle_g);
        assert_head_rows_bits_eq(&actual_p0, &oracle_p0);
        assert_head_rows_bits_eq(&actual_p1, &oracle_p1);

        let one_row =
            &fixture.page_bufs[0][fixture.code_offset..fixture.code_offset + fixture.code_bytes];
        let g_dot = group_scanner.dot(one_row);
        let g_ref = group_query.dot(one_row);
        let (p_dot0, p_dot1) = pair_scanner.dot_both(one_row);
        let p_sec = pair_scanner.dot_second(one_row);
        let (p_ref0, p_ref1) = pair_query.dot_both(one_row);
        for head in 0..G {
            assert_eq!(g_dot[head].map(f32::to_bits), g_ref[head].map(f32::to_bits));
            assert_eq!(
                p_dot0[head].map(f32::to_bits),
                p_ref0[head].map(f32::to_bits)
            );
            assert_eq!(
                p_dot1[head].map(f32::to_bits),
                p_ref1[head].map(f32::to_bits)
            );
            assert_eq!(
                p_sec[head].map(f32::to_bits),
                p_ref1[head].map(f32::to_bits)
            );
        }
        Ok(())
    }

    fn verify_strided_zero_scale_overflow_guard<const G: usize>(
        bits: u8,
        fixture: &StridedFixture,
    ) -> Result<(), &'static str> {
        use super::{PreparedQueryGroup, PreparedQueryPair};

        let huge_q = [f32::MAX; DIMENSION];
        let huge_book = [f32::MAX; 16];
        let huge_group = PreparedQueryGroup::new(bits, &huge_book, [&huge_q; G])
            .ok_or("huge group")?
            .scanner();
        let huge_pair = PreparedQueryPair::new(bits, &huge_book, [&huge_q; G], [&huge_q; G])
            .ok_or("huge pair")?
            .scanner();
        let mut zero_out = vec![vec![9.0_f32; 2]; G];
        let mut zero_refs = fill_head_slices::<G>(&mut zero_out, 0, 2);
        assert!(huge_group.score_strided_rows(
            &fixture.page_bufs[0][..2 * fixture.row_stride],
            fixture.row_stride,
            fixture.code_offset,
            &[0.0_f32, -0.0_f32],
            -0.5_f32,
            &mut zero_refs,
        ));
        for row in &zero_out {
            assert_eq!(
                row.iter().copied().map(f32::to_bits).collect::<Vec<_>>(),
                vec![(0.0_f32 * -0.5_f32).to_bits(); 2]
            );
        }
        let mut zp0 = vec![vec![9.0_f32; 2]; G];
        let mut zp1 = vec![vec![9.0_f32; 2]; G];
        let mut zp0_refs = fill_head_slices::<G>(&mut zp0, 0, 2);
        let mut zp1_refs = fill_head_slices::<G>(&mut zp1, 0, 2);
        assert!(huge_pair.score_strided_rows(
            &fixture.page_bufs[0][..2 * fixture.row_stride],
            fixture.row_stride,
            fixture.code_offset,
            &[0.0_f32, -0.0_f32],
            [0.25_f32, -0.25_f32],
            &mut zp0_refs,
            &mut zp1_refs,
        ));
        Ok(())
    }

    fn build_weight_rows(
        heads: usize,
        total_rows: usize,
        zero_mod: usize,
        scale: f32,
        salt: usize,
    ) -> Vec<Vec<f32>> {
        (0..heads)
            .map(|head| {
                (0..total_rows)
                    .map(|r| {
                        if (r + head + salt).is_multiple_of(zero_mod) {
                            if salt == 0 { -0.0 } else { 0.0 }
                        } else {
                            let s =
                                i16::try_from((r * (3 + salt) + head * 5) % 19).unwrap_or(0) - 9;
                            f32::from(s) * scale
                        }
                    })
                    .collect()
            })
            .collect()
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Keep the native and portable weighted-window, page-tail and zero-product controls together."
    )]
    fn verify_strided_value_accumulation_parity<const G: usize>(
        bits: u8,
        centroids: &[f32; 16],
        fixture: &StridedFixture,
    ) -> Result<(), &'static str> {
        use super::{StridedRecordSpan, ValueGroupAccumulator, ValueGroupPairAccumulator};

        let total_rows: usize = fixture.page_lens.iter().sum();
        let mut weights0 = build_weight_rows(G, total_rows, 13, 0.03125, 0);
        let mut weights1 = build_weight_rows(G, total_rows, 11, 0.0625, 2);
        // Entire all-zero windows, scattered zero rows, and nonzero weights
        // whose scale products underflow must preserve the exhaustive sums.
        // Also retain rows active for only one member of a causal pair.
        for (row0, row1) in weights0.iter_mut().zip(&mut weights1) {
            for (token, (w0, w1)) in row0.iter_mut().zip(row1).enumerate() {
                if (64..128).contains(&token) || token.is_multiple_of(5) {
                    *w0 = -0.0;
                    *w1 = 0.0;
                } else if token.is_multiple_of(7) {
                    *w0 = f32::from_bits(1);
                    *w1 = -f32::from_bits(1);
                } else if token.is_multiple_of(3) {
                    *w0 = 0.0;
                }
            }
        }
        let w0_refs: [&[f32]; G] = std::array::from_fn(|head| weights0[head].as_slice());
        let w1_refs: [&[f32]; G] = std::array::from_fn(|head| weights1[head].as_slice());
        let spans: Vec<StridedRecordSpan<'_>> = fixture
            .page_bufs
            .iter()
            .zip(&fixture.page_lens)
            .map(|(buf, &rows)| StridedRecordSpan {
                packed_rows: buf,
                row_stride: fixture.row_stride,
                scale_offset: fixture.scale_offset,
                code_offset: fixture.code_offset,
                rows,
            })
            .collect();

        let mut g_acc =
            ValueGroupAccumulator::<G>::new(bits, centroids).ok_or("finite group acc")?;
        assert!(g_acc.accumulate_strided_record_spans(&spans, w0_refs));
        let mut g_oracle = [[0.0_f32; DIMENSION]; G];
        assert!(super::portable_accumulate_strided_record_spans_group(
            &spans,
            w0_refs,
            bits,
            centroids,
            &mut g_oracle,
        ));
        let g_actual = g_acc.finish();
        for head in 0..G {
            assert_eq!(
                g_actual[head].map(|row| row.map(f32::to_bits)),
                Some(g_oracle[head].map(f32::to_bits)),
            );
        }

        let span0_w0: [&[f32]; G] =
            std::array::from_fn(|head| &weights0[head][..fixture.page_lens[0]]);
        let mut s_acc =
            ValueGroupAccumulator::<G>::new(bits, centroids).ok_or("finite slice acc")?;
        assert!(s_acc.accumulate_strided_rows(
            &fixture.page_bufs[0],
            fixture.row_stride,
            fixture.code_offset,
            &fixture.all_row_scales[..fixture.page_lens[0]],
            span0_w0,
        ));
        let mut s_oracle = [[0.0_f32; DIMENSION]; G];
        assert!(super::portable_accumulate_strided_rows_group(
            &fixture.page_bufs[0],
            fixture.row_stride,
            fixture.code_offset,
            &fixture.all_row_scales[..fixture.page_lens[0]],
            span0_w0,
            bits,
            centroids,
            &mut s_oracle,
        ));
        let s_actual = s_acc.finish();
        for head in 0..G {
            assert_eq!(
                s_actual[head].map(|row| row.map(f32::to_bits)),
                Some(s_oracle[head].map(f32::to_bits)),
            );
        }

        let mut p_acc =
            ValueGroupPairAccumulator::<G>::new(bits, centroids).ok_or("finite pair acc")?;
        assert!(p_acc.accumulate_strided_record_spans(&spans, w0_refs, w1_refs));
        let mut p_oracle = [[[0.0_f32; DIMENSION]; G]; 2];
        assert!(super::portable_accumulate_strided_record_spans_pair(
            &spans,
            w0_refs,
            w1_refs,
            bits,
            centroids,
            &mut p_oracle,
        ));
        let [p_act0, p_act1] = p_acc.finish();
        for head in 0..G {
            assert_eq!(
                p_act0[head].map(|row| row.map(f32::to_bits)),
                Some(p_oracle[0][head].map(f32::to_bits)),
            );
            assert_eq!(
                p_act1[head].map(|row| row.map(f32::to_bits)),
                Some(p_oracle[1][head].map(f32::to_bits)),
            );
        }
        Ok(())
    }

    fn verify_late_strided_rejection<const G: usize>(bits: u8) -> Result<(), &'static str> {
        use super::{StridedRecordSpan, ValueGroupAccumulator, ValueGroupPairAccumulator};

        const ROWS: usize = 65;
        const CODE_OFFSET: usize = size_of::<f32>();
        let code_bytes = DIMENSION * usize::from(bits) / 8;
        let row_stride = CODE_OFFSET + code_bytes;
        let centroids = codebook();
        for (scale, weight) in [
            (f32::NAN, 0.25),
            (-0.0, f32::INFINITY),
            (2.0, f32::MAX),
            (f32::MAX, 1.0),
        ] {
            let mut records = vec![0_u8; ROWS * row_stride];
            for row in records.chunks_exact_mut(row_stride) {
                row[..CODE_OFFSET].copy_from_slice(&1.0_f32.to_le_bytes());
            }
            let last_offset = (ROWS - 1) * row_stride;
            records[last_offset..last_offset + CODE_OFFSET].copy_from_slice(&scale.to_le_bytes());
            let span = StridedRecordSpan {
                packed_rows: &records,
                row_stride,
                scale_offset: 0,
                code_offset: CODE_OFFSET,
                rows: ROWS,
            };
            let zero_span = StridedRecordSpan {
                packed_rows: &[],
                row_stride,
                scale_offset: 0,
                code_offset: CODE_OFFSET,
                rows: 0,
            };
            let weights = [0.25_f32; ROWS];
            let mut bad_weights = weights;
            bad_weights[ROWS - 1] = weight;
            let mut score_rows = [weights.as_slice(); G];
            score_rows[G - 1] = &bad_weights;
            let mut acc =
                ValueGroupAccumulator::<G>::new(bits, &centroids).ok_or("finite codebook")?;
            assert!(
                !acc.accumulate_strided_record_spans(&[zero_span, span, zero_span], score_rows)
            );
            assert!(!acc.accumulate_strided_record_spans(&[], [&[]; G]));
            assert!(acc.finish().iter().all(Option::is_none));

            let mut pair_acc =
                ValueGroupPairAccumulator::<G>::new(bits, &centroids).ok_or("finite codebook")?;
            assert!(!pair_acc.accumulate_strided_record_spans(
                &[zero_span, span, zero_span],
                [weights.as_slice(); G],
                score_rows,
            ));
            assert!(!pair_acc.accumulate_strided_record_spans(&[], [&[]; G], [&[]; G]));
            assert!(pair_acc.finish().iter().flatten().all(Option::is_none));
        }
        Ok(())
    }

    #[test]
    fn strided_v4_group_rejects_late_malformed_scales_without_publishing()
    -> Result<(), &'static str> {
        for bits in [3_u8, 4_u8] {
            verify_late_strided_rejection::<1>(bits)?;
            verify_late_strided_rejection::<2>(bits)?;
            verify_late_strided_rejection::<3>(bits)?;
            verify_late_strided_rejection::<4>(bits)?;
            verify_late_strided_rejection::<6>(bits)?;
        }
        Ok(())
    }

    fn verify_strided_non_finite_rejection<const G: usize>(
        bits: u8,
        centroids: &[f32; 16],
        fixture: &StridedFixture,
    ) -> Result<(), &'static str> {
        use super::{ValueGroupAccumulator, ValueGroupPairAccumulator};

        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let ok_one = [0.25_f32];
            let bad_one = [bad];
            let mut bad_g =
                ValueGroupAccumulator::<G>::new(bits, centroids).ok_or("finite bad g")?;
            assert!(!bad_g.accumulate_strided_rows(
                &fixture.page_bufs[0][..fixture.row_stride],
                fixture.row_stride,
                fixture.code_offset,
                &bad_one,
                [ok_one.as_slice(); G],
            ));
            assert!(bad_g.finish().iter().all(Option::is_none));

            let mut bad_p =
                ValueGroupPairAccumulator::<G>::new(bits, centroids).ok_or("finite bad p")?;
            let w1_bad: [&[f32]; G] = std::array::from_fn(|h| {
                if h == G - 1 {
                    bad_one.as_slice()
                } else {
                    ok_one.as_slice()
                }
            });
            assert!(!bad_p.accumulate_strided_rows(
                &fixture.page_bufs[0][..fixture.row_stride],
                fixture.row_stride,
                fixture.code_offset,
                &[1.0_f32],
                [ok_one.as_slice(); G],
                w1_bad,
            ));
            assert!(bad_p.finish().iter().flatten().all(Option::is_none));
        }
        Ok(())
    }

    fn verify_strided_multipage_parity<const G: usize>(bits: u8) -> Result<(), &'static str> {
        let centroids = codebook();
        let fixture = build_strided_fixture(bits);
        verify_strided_scoring_parity::<G>(bits, &centroids, &fixture)?;
        verify_strided_zero_scale_overflow_guard::<G>(bits, &fixture)?;
        verify_strided_value_accumulation_parity::<G>(bits, &centroids, &fixture)?;
        verify_strided_non_finite_rejection::<G>(bits, &centroids, &fixture)?;
        Ok(())
    }

    #[test]
    fn k4_interleaved_keys_match_independent_dots_with_gaps_and_tails() -> Result<(), &'static str>
    {
        let centroids = std::array::from_fn(|i: usize| {
            let magnitude =
                f32::from_bits(0x3e80_0001 + u32::from(i.to_le_bytes()[0]) * 0x0005_4321);
            if i.is_multiple_of(2) {
                magnitude
            } else {
                -magnitude
            }
        });
        let queries: [[f32; DIMENSION]; 3] =
            std::array::from_fn(|h| std::array::from_fn(|i| centroids[(i * 7 + i / 8 + h) % 16]));
        let group = super::PreparedQueryGroup::new(4, &centroids, queries.each_ref())
            .ok_or("finite three-head query")?;
        let scanner = group.scanner();
        let scales = [0.125_f32, -0.0, 0.75, -0.375, 0.0, 0.0625, 1.0];
        let bytes: [u8; 131 * 7] =
            std::array::from_fn(|i| i.to_le_bytes()[0].wrapping_mul(37).wrapping_add(11));
        let mut scores = [[f32::NAN; 7]; 3];
        assert!(scanner.score_strided_rows(
            &bytes,
            131,
            3,
            &scales,
            -0.25,
            &mut scores.each_mut().map(<[f32; 7]>::as_mut_slice),
        ));
        for (idx, (row, scale)) in bytes.as_chunks::<131>().0.iter().zip(scales).enumerate() {
            for (query, actual) in queries.iter().zip(&scores) {
                let unscaled =
                    super::finite_binary32(super::portable_dot(&row[3..], 4, &centroids, query))
                        .ok_or("finite reference dot")?;
                let expected = if scale == 0.0 {
                    -0.0
                } else {
                    unscaled * scale * -0.25
                };
                assert_eq!(actual[idx].to_bits(), expected.to_bits());
            }
        }
        Ok(())
    }

    #[test]
    fn strided_scanners_and_accumulators_match_portable_0_ulp_across_pages()
    -> Result<(), &'static str> {
        for bits in [3_u8, 4_u8] {
            verify_strided_multipage_parity::<1>(bits)?;
            verify_strided_multipage_parity::<2>(bits)?;
            verify_strided_multipage_parity::<3>(bits)?;
            verify_strided_multipage_parity::<4>(bits)?;
            verify_strided_multipage_parity::<5>(bits)?;
            verify_strided_multipage_parity::<6>(bits)?;
        }
        Ok(())
    }

    fn build_quantize_edge_cases(centroids: &[f32; 16]) -> Vec<f32> {
        let mut cases = Vec::new();
        for pair in centroids.windows(2) {
            let mid = f32::midpoint(pair[0], pair[1]);
            for delta in 0_u32..=3 {
                for val in [
                    f32::from_bits(mid.to_bits().wrapping_add(delta)),
                    f32::from_bits(mid.to_bits().wrapping_sub(delta)),
                ] {
                    if val.is_finite() {
                        cases.push(val);
                    }
                }
            }
        }
        for &c in centroids {
            for delta in 0_u32..=2 {
                for val in [
                    f32::from_bits(c.to_bits().wrapping_add(delta)),
                    f32::from_bits(c.to_bits().wrapping_sub(delta)),
                ] {
                    if val.is_finite() {
                        cases.push(val);
                    }
                }
            }
        }
        cases.extend([
            0.0,
            -0.0,
            f32::from_bits(1),
            -f32::from_bits(1),
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            1.0e7,
            -1.0e7,
            1.0e12,
            -1.0e12,
            f32::MAX * 0.5,
            -f32::MAX * 0.5,
            f32::MAX,
            -f32::MAX,
        ]);
        cases
    }

    #[test]
    fn quantize_pack_midpoint_ties_plateaus_and_unsorted_centroids_match_scalar_0_ulp() {
        let gaussian4 = [
            -2.732_589_f32,
            -2.069_017_2,
            -1.618_046_4,
            -1.256_231_2,
            -0.942_340_25,
            -0.656_758_96,
            -0.388_048_3,
            -0.128_395_04,
            0.128_395_04,
            0.388_048_3,
            0.656_758_96,
            0.942_340_25,
            1.256_231_2,
            1.618_046_4,
            2.069_017_2,
            2.732_589,
        ];
        let asymmetric_subnormal: [f32; 16] = [
            -100.0,
            -10.0,
            -1.0,
            -f32::MIN_POSITIVE,
            -f32::from_bits(1),
            0.0,
            f32::from_bits(1),
            f32::MIN_POSITIVE,
            0.001,
            0.002,
            0.5,
            1.5,
            2.5,
            3.5,
            100.0,
            1000.0,
        ];
        let unsorted: [f32; 16] = [
            0.0, -0.0, 1.0, -1.0, 2.0, -2.0, 3.0, -3.0, 4.0, -4.0, 5.0, -5.0, 6.0, -6.0, 7.0, -7.0,
        ];

        for centroids in [gaussian4, asymmetric_subnormal, unsorted] {
            let cases = build_quantize_edge_cases(&centroids);
            for bits in [3_u8, 4_u8] {
                let byte_len = DIMENSION * usize::from(bits) / 8;
                for chunk in cases.chunks(DIMENSION) {
                    let mut row = [0.0_f32; DIMENSION];
                    for (dst, &val) in row.iter_mut().zip(chunk) {
                        *dst = val;
                    }
                    let mut actual = vec![0xaa_u8; byte_len];
                    let mut expected = vec![0x55_u8; byte_len];
                    assert!(super::quantize_pack(&row, bits, &centroids, &mut actual));
                    assert!(super::portable_quantize_pack(
                        &row,
                        bits,
                        &centroids,
                        &mut expected,
                    ));
                    assert_eq!(actual, expected, "bits={bits}");
                }
            }
        }
    }

    fn build_g6_strided_test_buf(
        bits: u8,
        rows: usize,
        scale_offset: usize,
        code_offset: usize,
        row_stride: usize,
    ) -> (Vec<u8>, Vec<f32>) {
        let code_bytes = DIMENSION * usize::from(bits) / 8;
        let mut buf = vec![0x5a_u8; rows * row_stride];
        let mut scales = Vec::with_capacity(rows);
        for r in 0..rows {
            let row_scale = if r == 0 || r % 7 == 3 {
                0.0_f32
            } else if r % 11 == 5 {
                -0.0_f32
            } else {
                let mag = u8::try_from((r * 5 + 1) % 13 + 1).unwrap_or(1);
                f32::from(mag) * 0.0625
            };
            scales.push(row_scale);
            let row = &mut buf[r * row_stride..(r + 1) * row_stride];
            row[scale_offset..scale_offset + 4].copy_from_slice(&row_scale.to_le_bytes());
            let offset = u8::try_from((r * 17 + 3) & 0xff).unwrap_or(0);
            let row_codes = packed(&codes(bits, offset), bits);
            row[code_offset..code_offset + code_bytes].copy_from_slice(&row_codes);
        }
        (buf, scales)
    }

    fn verify_g6_strip_decode_case(
        bits: u8,
        centroids: &[f32; 16],
        refs0: [&[f32; DIMENSION]; 6],
        span: super::StridedRecordSpan<'_>,
        scales: &[f32],
    ) -> Result<(), &'static str> {
        use super::PreparedQueryGroup;

        let rows = span.rows;
        let attn_scale = 0.0625_f32;
        let scanner = PreparedQueryGroup::new(bits, centroids, refs0)
            .ok_or("finite g6 group")?
            .scanner();
        let mut oracle = vec![vec![0.0_f32; rows]; 6];
        let mut og = fill_head_slices::<6>(&mut oracle, 0, rows);
        assert!(super::portable_score_strided_rows_group(
            span.packed_rows,
            span.row_stride,
            span.code_offset,
            scales,
            attn_scale,
            bits,
            centroids,
            &refs0,
            &mut og,
        ));
        let mut actual_rows = vec![vec![0.0_f32; rows]; 6];
        let mut ag_rows = fill_head_slices::<6>(&mut actual_rows, 0, rows);
        assert!(scanner.score_strided_rows(
            span.packed_rows,
            span.row_stride,
            span.code_offset,
            scales,
            attn_scale,
            &mut ag_rows,
        ));
        assert_head_rows_bits_eq(&actual_rows, &oracle);

        let mut actual_recs = vec![vec![0.0_f32; rows]; 6];
        let mut ag_recs = fill_head_slices::<6>(&mut actual_recs, 0, rows);
        assert!(scanner.score_strided_records(span, attn_scale, &mut ag_recs));
        assert_head_rows_bits_eq(&actual_recs, &oracle);
        Ok(())
    }

    fn verify_g6_strip_pair_case(
        bits: u8,
        centroids: &[f32; 16],
        refs0: [&[f32; DIMENSION]; 6],
        refs1: [&[f32; DIMENSION]; 6],
        span: super::StridedRecordSpan<'_>,
        scales: &[f32],
    ) -> Result<(), &'static str> {
        use super::PreparedQueryPair;

        let rows = span.rows;
        let attn_scales = [0.0625_f32, -0.125_f32];
        let scanner = PreparedQueryPair::new(bits, centroids, refs0, refs1)
            .ok_or("finite g6 pair")?
            .scanner();
        let mut oracle0 = vec![vec![0.0_f32; rows]; 6];
        let mut oracle1 = vec![vec![0.0_f32; rows]; 6];
        let mut op0 = fill_head_slices::<6>(&mut oracle0, 0, rows);
        let mut op1 = fill_head_slices::<6>(&mut oracle1, 0, rows);
        assert!(super::portable_score_strided_rows_pair(
            span.packed_rows,
            span.row_stride,
            span.code_offset,
            scales,
            attn_scales,
            bits,
            centroids,
            &[refs0, refs1],
            &mut op0,
            &mut op1,
        ));
        let mut actual0_rows = vec![vec![0.0_f32; rows]; 6];
        let mut actual1_rows = vec![vec![0.0_f32; rows]; 6];
        let mut ap0_rows = fill_head_slices::<6>(&mut actual0_rows, 0, rows);
        let mut ap1_rows = fill_head_slices::<6>(&mut actual1_rows, 0, rows);
        assert!(scanner.score_strided_rows(
            span.packed_rows,
            span.row_stride,
            span.code_offset,
            scales,
            attn_scales,
            &mut ap0_rows,
            &mut ap1_rows,
        ));
        assert_head_rows_bits_eq(&actual0_rows, &oracle0);
        assert_head_rows_bits_eq(&actual1_rows, &oracle1);

        let mut actual0_recs = vec![vec![0.0_f32; rows]; 6];
        let mut actual1_recs = vec![vec![0.0_f32; rows]; 6];
        let mut ap0_recs = fill_head_slices::<6>(&mut actual0_recs, 0, rows);
        let mut ap1_recs = fill_head_slices::<6>(&mut actual1_recs, 0, rows);
        assert!(scanner.score_strided_records(span, attn_scales, &mut ap0_recs, &mut ap1_recs));
        assert_head_rows_bits_eq(&actual0_recs, &oracle0);
        assert_head_rows_bits_eq(&actual1_recs, &oracle1);
        Ok(())
    }

    #[test]
    fn g6_strip_blocked_strided_decode_and_pair_match_scalar_0_ulp() -> Result<(), &'static str> {
        let centroids = codebook();
        let queries0: [[f32; DIMENSION]; 6] = make_pair_queries(13, 5, 0.03125);
        let queries1: [[f32; DIMENSION]; 6] = make_pair_queries(29, 7, 0.0625);
        let refs0: [&[f32; DIMENSION]; 6] = std::array::from_fn(|h| &queries0[h]);
        let refs1: [&[f32; DIMENSION]; 6] = std::array::from_fn(|h| &queries1[h]);
        for bits in [3_u8, 4_u8] {
            let code_bytes = DIMENSION * usize::from(bits) / 8;
            let scale_offset = 4_usize;
            let code_offset = 12_usize;
            let row_stride = code_offset + code_bytes + 7;
            for rows in [1_usize, 2, 3, 4, 5, 64, 67] {
                let (buf, scales) =
                    build_g6_strided_test_buf(bits, rows, scale_offset, code_offset, row_stride);
                let span = super::StridedRecordSpan {
                    packed_rows: &buf,
                    row_stride,
                    scale_offset,
                    code_offset,
                    rows,
                };
                verify_g6_strip_decode_case(bits, &centroids, refs0, span, &scales)?;
                verify_g6_strip_pair_case(bits, &centroids, refs0, refs1, span, &scales)?;
            }
        }
        Ok(())
    }

    fn verify_g6_overflow_rejection(bits: u8, rows: usize) -> Result<(), &'static str> {
        use super::{PreparedQueryGroup, PreparedQueryPair, StridedRecordSpan};

        let small_q = [0.25_f32; DIMENSION];
        let huge_q = [f32::MAX; DIMENSION];
        let huge_book = [2.0; 16];
        let mut q_late_overflow: [&[f32; DIMENSION]; 6] = [&small_q; 6];
        q_late_overflow[5] = &huge_q;
        let q_all_small: [&[f32; DIMENSION]; 6] = [&small_q; 6];
        let row_stride = 4 + DIMENSION * usize::from(bits) / 8;
        let group_overflow = PreparedQueryGroup::new(bits, &huge_book, q_late_overflow)
            .ok_or("finite late overflow group")?
            .scanner();
        let pair_overflow = PreparedQueryPair::new(bits, &huge_book, q_all_small, q_late_overflow)
            .ok_or("finite late overflow pair")?
            .scanner();

        let mut buf = vec![0_u8; rows * row_stride];
        for r in 0..rows {
            let row = &mut buf[r * row_stride..(r + 1) * row_stride];
            row[..4].copy_from_slice(&1.0_f32.to_le_bytes());
        }
        let span = StridedRecordSpan {
            packed_rows: &buf,
            row_stride,
            scale_offset: 0,
            code_offset: 4,
            rows,
        };
        let sentinel = 42.5_f32;
        let mut g_out = vec![vec![sentinel; rows]; 6];
        let mut g_refs = fill_head_slices::<6>(&mut g_out, 0, rows);
        assert!(!group_overflow.score_strided_records(span, 0.5, &mut g_refs));
        assert!(
            g_out
                .iter()
                .all(|head| head.iter().all(|&v| v.to_bits() == sentinel.to_bits()))
        );

        let mut p0_out = vec![vec![sentinel; rows]; 6];
        let mut p1_out = vec![vec![sentinel; rows]; 6];
        let mut p0_refs = fill_head_slices::<6>(&mut p0_out, 0, rows);
        let mut p1_refs = fill_head_slices::<6>(&mut p1_out, 0, rows);
        assert!(!pair_overflow.score_strided_records(span, [0.5, 0.5], &mut p0_refs, &mut p1_refs));
        assert!(
            p0_out
                .iter()
                .chain(p1_out.iter())
                .all(|head| head.iter().all(|&v| v.to_bits() == sentinel.to_bits()))
        );
        Ok(())
    }

    fn verify_g6_bad_scale_rejection(bits: u8, rows: usize) -> Result<(), &'static str> {
        use super::{PreparedQueryGroup, PreparedQueryPair, StridedRecordSpan};

        let small_q = [0.25_f32; DIMENSION];
        let ok_book = codebook();
        let q_all_small: [&[f32; DIMENSION]; 6] = [&small_q; 6];
        let row_stride = 4 + DIMENSION * usize::from(bits) / 8;
        let group_ok = PreparedQueryGroup::new(bits, &ok_book, q_all_small)
            .ok_or("finite group ok")?
            .scanner();
        let pair_ok = PreparedQueryPair::new(bits, &ok_book, q_all_small, q_all_small)
            .ok_or("finite pair ok")?
            .scanner();

        let mut buf = vec![0_u8; rows * row_stride];
        for r in 0..rows {
            let row = &mut buf[r * row_stride..(r + 1) * row_stride];
            row[..4].copy_from_slice(&1.0_f32.to_le_bytes());
        }
        let sentinel = 42.5_f32;
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut bad_scales = vec![1.0_f32; rows];
            if rows > 1 {
                bad_scales[rows - 2] = -0.0;
            }
            bad_scales[rows - 1] = bad;
            let mut bad_buf = buf.clone();
            for (row, scale) in bad_buf.chunks_exact_mut(row_stride).zip(&bad_scales) {
                row[..4].copy_from_slice(&scale.to_le_bytes());
            }
            let bad_span = StridedRecordSpan {
                packed_rows: &bad_buf,
                row_stride,
                scale_offset: 0,
                code_offset: 4,
                rows,
            };

            let mut g_bad_out = vec![vec![sentinel; rows]; 6];
            let mut g_bad_refs = fill_head_slices::<6>(&mut g_bad_out, 0, rows);
            assert!(!group_ok.score_strided_rows(
                &buf,
                row_stride,
                4,
                &bad_scales,
                0.5,
                &mut g_bad_refs,
            ));
            assert!(
                g_bad_out
                    .iter()
                    .all(|head| head.iter().all(|&v| v.to_bits() == sentinel.to_bits()))
            );

            let mut p0_bad = vec![vec![sentinel; rows]; 6];
            let mut p1_bad = vec![vec![sentinel; rows]; 6];
            let mut p0_bad_refs = fill_head_slices::<6>(&mut p0_bad, 0, rows);
            let mut p1_bad_refs = fill_head_slices::<6>(&mut p1_bad, 0, rows);
            assert!(!pair_ok.score_strided_records(
                bad_span,
                [0.5, 0.5],
                &mut p0_bad_refs,
                &mut p1_bad_refs,
            ));
            assert!(
                p0_bad
                    .iter()
                    .chain(p1_bad.iter())
                    .all(|head| head.iter().all(|&v| v.to_bits() == sentinel.to_bits()))
            );
        }
        Ok(())
    }

    #[test]
    fn g6_strip_blocked_rejects_nonfinite_without_partial_publication() -> Result<(), &'static str>
    {
        for bits in [3_u8, 4_u8] {
            for rows in [1_usize, 2, 3, 4] {
                verify_g6_overflow_rejection(bits, rows)?;
                verify_g6_bad_scale_rejection(bits, rows)?;
            }
        }
        Ok(())
    }

    fn verify_fitted_scale_helpers_for_bits(
        bits: u8,
        centroids: &[f32; 16],
        actual_targets: &[f64; DIMENSION],
        expected_targets: &[f64; DIMENSION],
    ) {
        let mut unpacked_expected = codes(bits, 5);
        let packed_buf = packed(&unpacked_expected, bits);
        let mut unpacked_actual = [0xff_u8; DIMENSION];
        assert!(super::unpack_codes(&packed_buf, bits, &mut unpacked_actual));
        assert_eq!(unpacked_actual, unpacked_expected);

        let mut repacked = vec![0xaa_u8; packed_buf.len()];
        assert!(super::pack_codes(&unpacked_actual, bits, &mut repacked));
        assert_eq!(repacked, packed_buf);

        unpacked_expected[17] = 1_u8 << bits;
        let sentinel_packed = vec![0x55_u8; packed_buf.len()];
        let mut rejected_packed = sentinel_packed.clone();
        assert!(!super::pack_codes(
            &unpacked_expected,
            bits,
            &mut rejected_packed
        ));
        assert_eq!(rejected_packed, sentinel_packed);

        let mut actual_lookup = [0.0_f32; DIMENSION];
        assert!(super::lookup_centroids_f32(
            &unpacked_actual,
            centroids,
            &mut actual_lookup
        ));
        let expected_lookup: [f32; DIMENSION] =
            std::array::from_fn(|i| centroids[usize::from(unpacked_actual[i])]);
        assert_eq!(
            actual_lookup.map(f32::to_bits),
            expected_lookup.map(f32::to_bits)
        );

        let mut actual_deltas = [0.0_f64; DIMENSION];
        let mut expected_deltas = [0.0_f64; DIMENSION];
        assert!(super::reconstruction_deltas(
            actual_targets,
            &unpacked_actual,
            centroids,
            0.8125,
            &mut actual_deltas,
        ));
        assert!(super::portable_reconstruction_deltas(
            expected_targets,
            &unpacked_actual,
            centroids,
            0.8125,
            &mut expected_deltas,
        ));
        assert_eq!(
            actual_deltas.map(f64::to_bits),
            expected_deltas.map(f64::to_bits)
        );
        let expected_error = expected_deltas
            .into_iter()
            .fold(0.0, |error, delta| delta.mul_add(delta, error));
        assert_eq!(
            super::ordered_reconstruction_error(
                actual_targets,
                &unpacked_actual,
                centroids,
                0.8125
            )
            .map(f64::to_bits),
            Some(expected_error.to_bits())
        );
        assert_eq!(
            super::portable_ordered_reconstruction_error(
                actual_targets,
                &unpacked_actual,
                &centroids.map(|centroid| 0.8125 * centroid),
            )
            .map(f64::to_bits),
            Some(expected_error.to_bits())
        );

        let mut overflow_deltas = [9.0_f64; DIMENSION];
        assert!(!super::reconstruction_deltas(
            actual_targets,
            &unpacked_actual,
            &[f32::MAX; 16],
            2.0,
            &mut overflow_deltas,
        ));
        assert_eq!(
            overflow_deltas.map(f64::to_bits),
            [9.0_f64.to_bits(); DIMENSION]
        );
    }

    fn verify_rescale_and_quantize_for_bits(
        bits: u8,
        centroids: &[f32; 16],
        actual_targets: &[f64; DIMENSION],
        expected_targets: &[f64; DIMENSION],
    ) {
        let mut actual_codes = [0_u8; DIMENSION];
        let mut expected_codes = [0_u8; DIMENSION];
        assert!(super::rescale_and_quantize_ordered(
            actual_targets,
            0.625,
            bits,
            centroids,
            &mut actual_codes,
        ));
        assert!(super::portable_rescale_and_quantize_ordered(
            expected_targets,
            0.625,
            bits,
            centroids,
            &mut expected_codes,
        ));
        assert_eq!(actual_codes, expected_codes);

        let mut bad_targets = *actual_targets;
        bad_targets[13] = f64::MAX;
        let sentinel_codes = [0x33_u8; DIMENSION];
        let mut untouched_codes = sentinel_codes;
        assert!(!super::rescale_and_quantize_ordered(
            &bad_targets,
            0.25,
            bits,
            centroids,
            &mut untouched_codes,
        ));
        assert_eq!(untouched_codes, sentinel_codes);
    }

    #[test]
    fn ordered_reconstruction_error_checks_selected_products_and_late_failures() {
        let mut targets = [0.0_f64; DIMENSION];
        let mut codes = [0_u8; DIMENSION];
        let mut centroids = [1.0_f32; 16];
        centroids[15] = f32::MAX;
        let error = |targets: &[f64; DIMENSION],
                     codes: &[u8; DIMENSION],
                     centroids: &[f32; 16],
                     scale: f32| {
            super::ordered_reconstruction_error(targets, codes, centroids, scale).map(f64::to_bits)
        };
        // An unused overflow in the table does not invalidate the selected products.
        assert_eq!(
            error(&targets, &codes, &centroids, 2.0),
            Some(1024.0_f64.to_bits())
        );
        codes[DIMENSION - 1] = 15;
        assert_eq!(error(&targets, &codes, &centroids, 2.0), None);
        codes[DIMENSION - 1] = 16;
        assert_eq!(error(&targets, &codes, &centroids, 2.0), None);
        codes[DIMENSION - 1] = 0;
        targets[DIMENSION - 1] = f64::NAN;
        assert_eq!(error(&targets, &codes, &centroids, 2.0), None);
        targets[DIMENSION - 1] = f64::MAX;
        assert_eq!(error(&targets, &codes, &centroids, 2.0), None);
        targets[DIMENSION - 1] = 0.0;
        assert_eq!(error(&targets, &codes, &centroids, 0.0), None);
        centroids[15] = f32::NAN;
        assert_eq!(error(&targets, &codes, &centroids, 2.0), None);
    }

    #[test]
    fn ordered_reconstruction_errors_match_independent_scales() {
        let mut targets = std::array::from_fn(|index| {
            let offset = u16::try_from(index).unwrap_or(0);
            f64::from(offset) * (f64::from(offset) - 128.5) / 73.0
        });
        let mut codes =
            std::array::from_fn(|index| u8::try_from(index.wrapping_mul(5) % 15).unwrap_or(0));
        let mut centroids = codebook();
        centroids[15] = f32::MAX;
        let check = |targets: &[f64; DIMENSION], codes: &[u8; DIMENSION], scales: [f32; 2]| {
            let expected = scales.map(|scale| {
                super::ordered_reconstruction_error(targets, codes, &centroids, scale)
                    .map(f64::to_bits)
            });
            let actual = super::ordered_reconstruction_errors(targets, codes, &centroids, scales)
                .map(|error| error.map(f64::to_bits));
            assert_eq!(actual, expected);
            actual.map(|error| error.is_some())
        };
        assert_eq!(check(&targets, &codes, [2.0, 0.5]), [true, true]);
        // A finite baseline still survives overflow of the other selected product.
        codes[DIMENSION - 1] = 15;
        assert_eq!(check(&targets, &codes, [2.0, 0.5]), [false, true]);
        assert_eq!(check(&targets, &codes, [0.5, 2.0]), [true, false]);
        assert_eq!(check(&targets, &codes, [0.0, 0.5]), [false, true]);
        codes[DIMENSION - 1] = 16;
        assert_eq!(check(&targets, &codes, [2.0, 0.5]), [false, false]);
        codes[DIMENSION - 1] = 0;
        targets[DIMENSION - 1] = f64::NAN;
        assert_eq!(check(&targets, &codes, [2.0, 0.5]), [false, false]);
        targets[DIMENSION - 1] = f64::MAX;
        assert_eq!(check(&targets, &codes, [2.0, 0.5]), [false, false]);
    }

    #[test]
    fn fitted_scale_neon_helpers_match_portable_0_ulp_and_reject_invalid() {
        let centroids = codebook();
        let row: [f32; DIMENSION] = std::array::from_fn(|i| {
            let signed = i16::try_from((i * 19 + 7) % 256).unwrap_or(0) - 128;
            if i == 0 {
                -0.0
            } else {
                f32::from(signed) * 0.03125
            }
        });
        let norm_scale = 0.75_f32;
        let mut actual_targets = [0.0_f64; DIMENSION];
        super::precompute_targets(&row, norm_scale, &mut actual_targets);
        let expected_targets: [f64; DIMENSION] =
            std::array::from_fn(|i| f64::from(row[i]) * f64::from(norm_scale));
        assert_eq!(
            actual_targets.map(f64::to_bits),
            expected_targets.map(f64::to_bits)
        );

        for bits in [3_u8, 4_u8] {
            verify_fitted_scale_helpers_for_bits(
                bits,
                &centroids,
                &actual_targets,
                &expected_targets,
            );
            verify_rescale_and_quantize_for_bits(
                bits,
                &centroids,
                &actual_targets,
                &expected_targets,
            );
        }
    }

    fn build_k4_v4_prefetch_span(rows: usize) -> (Vec<u8>, usize, usize, usize) {
        let bits = 4_u8;
        let code_bytes = DIMENSION * usize::from(bits) / 8;
        let scale_offset = 60_usize;
        let code_offset = 64_usize;
        let row_stride = 264_usize;
        let mut buf = vec![0x5a_u8; rows * row_stride];
        for r in 0..rows {
            let row_scale = if r.is_multiple_of(11) {
                0.0_f32
            } else {
                f32::from(u8::try_from((r * 5 + 3) % 15 + 1).unwrap_or(1)) * 0.0625
            };
            let row_slice = &mut buf[r * row_stride..(r + 1) * row_stride];
            row_slice[scale_offset..scale_offset + 4].copy_from_slice(&row_scale.to_le_bytes());
            let row_codes = packed(
                &codes(bits, u8::try_from((r * 7 + 1) & 0xff).unwrap_or(0)),
                bits,
            );
            row_slice[code_offset..code_offset + code_bytes].copy_from_slice(&row_codes);
        }
        (buf, row_stride, scale_offset, code_offset)
    }

    fn verify_k4_prefetch_score_parity<const G: usize>(
        centroids: &[f32; 16],
        span: super::StridedRecordSpan<'_>,
    ) -> Result<(), &'static str> {
        use super::{PreparedQueryGroup, PreparedQueryPair};

        let bits = 4_u8;
        let rows = span.rows;
        let queries0: [[f32; DIMENSION]; G] = make_pair_queries(17, 3, 0.03125);
        let queries1: [[f32; DIMENSION]; G] = make_pair_queries(31, 5, 0.0625);
        let refs0: [&[f32; DIMENSION]; G] = std::array::from_fn(|head| &queries0[head]);
        let refs1: [&[f32; DIMENSION]; G] = std::array::from_fn(|head| &queries1[head]);
        let group_scanner = PreparedQueryGroup::new(bits, centroids, refs0)
            .ok_or("finite prefetch group query")?
            .scanner();
        let pair_scanner = PreparedQueryPair::new(bits, centroids, refs0, refs1)
            .ok_or("finite prefetch pair query")?
            .scanner();

        let attn_scales = [0.0625_f32, -0.125_f32];
        let mut actual_g = vec![vec![0.0_f32; rows]; G];
        let mut oracle_g = vec![vec![0.0_f32; rows]; G];
        let mut ag = fill_head_slices::<G>(&mut actual_g, 0, rows);
        let mut og = fill_head_slices::<G>(&mut oracle_g, 0, rows);
        assert!(group_scanner.score_strided_records(span, attn_scales[0], &mut ag));
        assert!(super::portable_score_strided_records_group(
            span,
            attn_scales[0],
            bits,
            centroids,
            &refs0,
            &mut og,
        ));
        assert_head_rows_bits_eq(&actual_g, &oracle_g);

        let mut actual_p0 = vec![vec![0.0_f32; rows]; G];
        let mut actual_p1 = vec![vec![0.0_f32; rows]; G];
        let mut oracle_p0 = vec![vec![0.0_f32; rows]; G];
        let mut oracle_p1 = vec![vec![0.0_f32; rows]; G];
        let mut ap0 = fill_head_slices::<G>(&mut actual_p0, 0, rows);
        let mut ap1 = fill_head_slices::<G>(&mut actual_p1, 0, rows);
        let mut op0 = fill_head_slices::<G>(&mut oracle_p0, 0, rows);
        let mut op1 = fill_head_slices::<G>(&mut oracle_p1, 0, rows);
        assert!(pair_scanner.score_strided_records(span, attn_scales, &mut ap0, &mut ap1));
        assert!(super::portable_score_strided_records_pair(
            span,
            attn_scales,
            bits,
            centroids,
            &[refs0, refs1],
            &mut op0,
            &mut op1,
        ));
        assert_head_rows_bits_eq(&actual_p0, &oracle_p0);
        assert_head_rows_bits_eq(&actual_p1, &oracle_p1);
        Ok(())
    }

    fn verify_v4_prefetch_accum_parity<const G: usize>(
        centroids: &[f32; 16],
        span: super::StridedRecordSpan<'_>,
    ) -> Result<(), &'static str> {
        use super::{ValueGroupAccumulator, ValueGroupPairAccumulator};

        let bits = 4_u8;
        let rows = span.rows;
        let w0 = build_weight_rows(G, rows, 5, 0.03125, 1);
        let w1 = build_weight_rows(G, rows, 7, 0.0625, 3);
        let w0_refs: [&[f32]; G] = std::array::from_fn(|head| w0[head].as_slice());
        let w1_refs: [&[f32]; G] = std::array::from_fn(|head| w1[head].as_slice());
        let spans = [span];

        let mut g_acc = ValueGroupAccumulator::<G>::new(bits, centroids)
            .ok_or("finite prefetch group value acc")?;
        assert!(g_acc.accumulate_strided_record_spans(&spans, w0_refs));
        let mut g_val_oracle = [[0.0_f32; DIMENSION]; G];
        assert!(super::portable_accumulate_strided_record_spans_group(
            &spans,
            w0_refs,
            bits,
            centroids,
            &mut g_val_oracle,
        ));
        let g_val_actual = g_acc.finish();
        for (actual_head, oracle_head) in g_val_actual.iter().zip(&g_val_oracle) {
            assert_eq!(
                actual_head.map(|row| row.map(f32::to_bits)),
                Some(oracle_head.map(f32::to_bits)),
            );
        }

        let mut p_acc = ValueGroupPairAccumulator::<G>::new(bits, centroids)
            .ok_or("finite prefetch pair value acc")?;
        assert!(p_acc.accumulate_strided_record_spans(&spans, w0_refs, w1_refs));
        let mut p_val_oracle = [[[0.0_f32; DIMENSION]; G]; 2];
        assert!(super::portable_accumulate_strided_record_spans_pair(
            &spans,
            w0_refs,
            w1_refs,
            bits,
            centroids,
            &mut p_val_oracle,
        ));
        let p_val_actual = p_acc.finish();
        for (actual_tok, oracle_tok) in p_val_actual.iter().zip(&p_val_oracle) {
            for (actual_head, oracle_head) in actual_tok.iter().zip(oracle_tok) {
                assert_eq!(
                    actual_head.map(|row| row.map(f32::to_bits)),
                    Some(oracle_head.map(f32::to_bits)),
                );
            }
        }
        Ok(())
    }

    fn verify_k4_v4_prefetch_parity<const G: usize>(
        centroids: &[f32; 16],
        rows: usize,
    ) -> Result<(), &'static str> {
        let (buf, row_stride, scale_offset, code_offset) = build_k4_v4_prefetch_span(rows);
        let span = super::StridedRecordSpan {
            packed_rows: &buf,
            row_stride,
            scale_offset,
            code_offset,
            rows,
        };
        verify_k4_prefetch_score_parity::<G>(centroids, span)?;
        verify_v4_prefetch_accum_parity::<G>(centroids, span)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Verifies truncated, mid-span, and row-0 corrupt span rejection across group/pair scanners and value accumulators."
    )]
    fn verify_k4_v4_prefetch_corrupt_rejection<const G: usize>(
        centroids: &[f32; 16],
    ) -> Result<(), &'static str> {
        use super::{
            PreparedQueryGroup, PreparedQueryPair, StridedRecordSpan, ValueGroupAccumulator,
            ValueGroupPairAccumulator,
        };

        let bits = 4_u8;
        let rows = 7_usize;
        let row_stride = 264_usize;
        let scale_offset = 60_usize;
        let code_offset = 64_usize;
        let mut buf = vec![0_u8; rows * row_stride];
        for r in 0..rows {
            buf[r * row_stride + scale_offset..r * row_stride + scale_offset + 4]
                .copy_from_slice(&1.0_f32.to_le_bytes());
        }
        let queries0: [[f32; DIMENSION]; G] = make_pair_queries(19, 3, 0.03125);
        let refs0: [&[f32; DIMENSION]; G] = std::array::from_fn(|head| &queries0[head]);
        let group_scanner = PreparedQueryGroup::new(bits, centroids, refs0)
            .ok_or("finite corrupt group query")?
            .scanner();
        let pair_scanner = PreparedQueryPair::new(bits, centroids, refs0, refs0)
            .ok_or("finite corrupt pair query")?
            .scanner();

        let sentinel = 77.25_f32;
        let truncated_span = StridedRecordSpan {
            packed_rows: &buf[..buf.len() - 1],
            row_stride,
            scale_offset,
            code_offset,
            rows,
        };
        let mut g_out = vec![vec![sentinel; rows]; G];
        let mut g_refs = fill_head_slices::<G>(&mut g_out, 0, rows);
        assert!(!group_scanner.score_strided_records(truncated_span, 0.5, &mut g_refs));
        assert!(
            g_out
                .iter()
                .all(|head| head.iter().all(|&v| v.to_bits() == sentinel.to_bits()))
        );

        let mut bad_buf = buf.clone();
        bad_buf[5 * row_stride + scale_offset..5 * row_stride + scale_offset + 4]
            .copy_from_slice(&f32::NAN.to_le_bytes());
        let bad_span = StridedRecordSpan {
            packed_rows: &bad_buf,
            row_stride,
            scale_offset,
            code_offset,
            rows,
        };
        let mut g_bad_out = vec![vec![sentinel; rows]; G];
        let mut g_bad_refs = fill_head_slices::<G>(&mut g_bad_out, 0, rows);
        assert!(!group_scanner.score_strided_records(bad_span, 0.5, &mut g_bad_refs));
        assert!(
            g_bad_out
                .iter()
                .all(|head| head[5..].iter().all(|&v| v.to_bits() == sentinel.to_bits()))
        );

        let mut p0_out = vec![vec![sentinel; rows]; G];
        let mut p1_out = vec![vec![sentinel; rows]; G];
        let mut p0_refs = fill_head_slices::<G>(&mut p0_out, 0, rows);
        let mut p1_refs = fill_head_slices::<G>(&mut p1_out, 0, rows);
        assert!(!pair_scanner.score_strided_records(
            bad_span,
            [0.5, 0.5],
            &mut p0_refs,
            &mut p1_refs,
        ));
        assert!(
            p0_out
                .iter()
                .chain(p1_out.iter())
                .all(|head| head[5..].iter().all(|&v| v.to_bits() == sentinel.to_bits()))
        );

        let mut bad_row0_buf = buf;
        bad_row0_buf[scale_offset..scale_offset + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        let bad_row0_span = StridedRecordSpan {
            packed_rows: &bad_row0_buf,
            row_stride,
            scale_offset,
            code_offset,
            rows,
        };
        let mut g_row0_out = vec![vec![sentinel; rows]; G];
        let mut g_row0_refs = fill_head_slices::<G>(&mut g_row0_out, 0, rows);
        assert!(!group_scanner.score_strided_records(bad_row0_span, 0.5, &mut g_row0_refs));
        assert!(
            g_row0_out
                .iter()
                .all(|head| head.iter().all(|&v| v.to_bits() == sentinel.to_bits()))
        );

        let w0 = build_weight_rows(G, rows, 9, 0.0625, 1);
        let w0_refs: [&[f32]; G] = std::array::from_fn(|head| w0[head].as_slice());
        let mut g_acc =
            ValueGroupAccumulator::<G>::new(bits, centroids).ok_or("corrupt group val acc")?;
        assert!(!g_acc.accumulate_strided_record_spans(&[bad_span], w0_refs));
        assert!(g_acc.finish().iter().all(Option::is_none));

        let mut p_acc =
            ValueGroupPairAccumulator::<G>::new(bits, centroids).ok_or("corrupt pair val acc")?;
        assert!(!p_acc.accumulate_strided_record_spans(&[bad_span], w0_refs, w0_refs));
        let finished = p_acc.finish();
        assert!(finished.iter().flatten().all(Option::is_none));
        Ok(())
    }

    #[test]
    fn kv_quant_strided_prefetch_matches_portable_0_ulp_and_rejects_corrupt()
    -> Result<(), &'static str> {
        let centroids = codebook();
        for rows in [1_usize, 2, 3, 4, 5, 7, 65, 130] {
            verify_k4_v4_prefetch_parity::<2>(&centroids, rows)?;
            verify_k4_v4_prefetch_parity::<4>(&centroids, rows)?;
            verify_k4_v4_prefetch_parity::<6>(&centroids, rows)?;
        }
        verify_k4_v4_prefetch_corrupt_rejection::<2>(&centroids)?;
        verify_k4_v4_prefetch_corrupt_rejection::<4>(&centroids)?;
        verify_k4_v4_prefetch_corrupt_rejection::<6>(&centroids)?;
        Ok(())
    }

    fn verify_v4_quad_unrolled_group<const G: usize>(
        centroids: &[f32; 16],
        rows: usize,
    ) -> Result<(), &'static str> {
        let (buf, row_stride, scale_offset, code_offset) = build_k4_v4_prefetch_span(rows);
        let span = super::StridedRecordSpan {
            packed_rows: &buf,
            row_stride,
            scale_offset,
            code_offset,
            rows,
        };
        // Mix exact zeros, negatives, and nonzeros to exercise active-row compaction across quad boundaries.
        let mut weights = build_weight_rows(G, rows, 31, 0.0625, 1);
        for (h, head_w) in weights.iter_mut().enumerate() {
            for (t, w) in head_w.iter_mut().enumerate() {
                if (t + h) % 5 == 0 {
                    *w = 0.0;
                } else if t % 3 == 0 {
                    *w = -*w;
                }
            }
        }
        let w_refs: [&[f32]; G] = std::array::from_fn(|head| weights[head].as_slice());
        let mut acc =
            super::ValueGroupAccumulator::<G>::new(4, centroids).ok_or("v4 quad acc init")?;
        assert!(acc.accumulate_strided_record_spans(&[span], w_refs));
        let mut oracle = [[0.0_f32; DIMENSION]; G];
        assert!(super::portable_accumulate_strided_record_spans_group(
            &[span],
            w_refs,
            4,
            centroids,
            &mut oracle,
        ));
        let actual = acc.finish();
        for (actual_head, oracle_head) in actual.iter().zip(&oracle) {
            assert_eq!(
                actual_head.map(|row| row.map(f32::to_bits)),
                Some(oracle_head.map(f32::to_bits)),
            );
        }
        Ok(())
    }

    fn verify_v4_quad_corrupt_poisoning<const G: usize>(
        centroids: &[f32; 16],
    ) -> Result<(), &'static str> {
        let rows = 9_usize;
        let (good_buf, row_stride, scale_offset, code_offset) = build_k4_v4_prefetch_span(rows);
        let weights = build_weight_rows(G, rows, 17, 0.0625, 1);
        let w_refs: [&[f32]; G] = std::array::from_fn(|head| weights[head].as_slice());

        // Case 1: NaN inline scale in quad row 3.
        let mut bad_nan = good_buf.clone();
        bad_nan[3 * row_stride + scale_offset..3 * row_stride + scale_offset + 4]
            .copy_from_slice(&f32::NAN.to_le_bytes());
        let span_nan = super::StridedRecordSpan {
            packed_rows: &bad_nan,
            row_stride,
            scale_offset,
            code_offset,
            rows,
        };
        let mut acc_nan =
            super::ValueGroupAccumulator::<G>::new(4, centroids).ok_or("v4 nan acc")?;
        assert!(!acc_nan.accumulate_strided_record_spans(&[span_nan], w_refs));
        assert!(acc_nan.finish().iter().all(Option::is_none));

        // Case 2: +Inf inline scale in tail row 8.
        let mut bad_inf = good_buf;
        bad_inf[8 * row_stride + scale_offset..8 * row_stride + scale_offset + 4]
            .copy_from_slice(&f32::INFINITY.to_le_bytes());
        let span_inf = super::StridedRecordSpan {
            packed_rows: &bad_inf,
            row_stride,
            scale_offset,
            code_offset,
            rows,
        };
        let mut acc_inf =
            super::ValueGroupAccumulator::<G>::new(4, centroids).ok_or("v4 inf acc")?;
        assert!(!acc_inf.accumulate_strided_record_spans(&[span_inf], w_refs));
        assert!(acc_inf.finish().iter().all(Option::is_none));

        // Case 3: finite scale and score whose product overflows f32.
        let mut max_buf = vec![0_u8; rows * row_stride];
        for r in 0..rows {
            let s = if r == 7 { f32::MAX } else { 1.0 };
            max_buf[r * row_stride + scale_offset..r * row_stride + scale_offset + 4]
                .copy_from_slice(&s.to_le_bytes());
        }
        let overflow_w = vec![vec![2.0_f32; rows]; G];
        let ov_refs: [&[f32]; G] = std::array::from_fn(|head| overflow_w[head].as_slice());
        let span_ov = super::StridedRecordSpan {
            packed_rows: &max_buf,
            row_stride,
            scale_offset,
            code_offset,
            rows,
        };
        let mut acc_ov =
            super::ValueGroupAccumulator::<G>::new(4, centroids).ok_or("v4 overflow acc")?;
        assert!(!acc_ov.accumulate_strided_record_spans(&[span_ov], ov_refs));
        assert!(acc_ov.finish().iter().all(Option::is_none));
        Ok(())
    }

    #[test]
    fn kv_quant_v4_four_row_unrolled_grouped_matches_portable_zero_ulp_and_poisons_corrupt()
    -> Result<(), &'static str> {
        let centroids = codebook();
        for rows in [1_usize, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 16, 17, 63, 64, 65] {
            verify_v4_quad_unrolled_group::<1>(&centroids, rows)?;
            verify_v4_quad_unrolled_group::<2>(&centroids, rows)?;
            verify_v4_quad_unrolled_group::<4>(&centroids, rows)?;
            verify_v4_quad_unrolled_group::<6>(&centroids, rows)?;
            verify_v4_quad_unrolled_group::<8>(&centroids, rows)?;
        }
        verify_v4_quad_corrupt_poisoning::<1>(&centroids)?;
        verify_v4_quad_corrupt_poisoning::<4>(&centroids)?;
        verify_v4_quad_corrupt_poisoning::<6>(&centroids)?;
        verify_v4_quad_corrupt_poisoning::<8>(&centroids)?;
        Ok(())
    }
}
