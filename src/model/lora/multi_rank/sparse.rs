//! Coefficient-sparse `A` storage and binary64 reduction for [`MultiRankAdapter`].

use bonsai_ternary::half_to_float;

use super::hash_f32_le_chunks;
use super::hash_u16_le_chunks;
use crate::{
    Result, invalid,
    kernels::{
        RowParallelism, lora_multi_b_scale_and_finish_f16, lora_multi_b_scale_and_finish_f32,
        lora_multi_b_scale_and_finish_tokens_f16, lora_multi_b_scale_and_finish_tokens_f32,
    },
};

const COMPACTED_GROUP_WIDTH: usize = 1024;
const COMPACTED_GROUPS: usize = 17;

/// Maximum `in_features` addressable by `u16` sparse coordinates (`0..=65_535`).
pub(super) const MAX_SPARSE_A_IN_FEATURES: usize = 65_536;

/// One rank row of zero-pruned `A` coefficients in strictly ascending coordinate order.
#[derive(Clone)]
pub(super) struct SparseARow {
    pub(super) indices: Box<[u16]>,
    pub(super) values: Box<[f32]>,
}

impl SparseARow {
    pub(super) const fn retained_bytes(&self) -> usize {
        self.indices.len() * size_of::<u16>() + self.values.len() * size_of::<f32>()
    }
}

/// Dense `B` factor payload paired with [`SparseARow`] `A` storage.
#[derive(Clone)]
pub(super) enum DenseBStorage {
    F16(Box<[u16]>),
    F32(Box<[f32]>),
}

impl DenseBStorage {
    pub(super) const fn kind_tag(&self) -> u8 {
        match self {
            Self::F16(_) => 3,
            Self::F32(_) => 2,
        }
    }

    pub(super) const fn retained_bytes(&self) -> usize {
        match self {
            Self::F16(values) => values.len() * size_of::<u16>(),
            Self::F32(values) => values.len() * size_of::<f32>(),
        }
    }

    pub(super) const fn elem_bytes(&self) -> usize {
        match self {
            Self::F16(_) => size_of::<u16>(),
            Self::F32(_) => size_of::<f32>(),
        }
    }

    pub(super) fn hash_into(&self, hasher: &mut bonsai_native_hash::Hasher) -> Result<()> {
        match self {
            Self::F16(values) => {
                hasher.update(&u64::try_from(values.len())?.to_le_bytes())?;
                hash_u16_le_chunks(hasher, values)
            }
            Self::F32(values) => {
                hasher.update(&u64::try_from(values.len())?.to_le_bytes())?;
                hash_f32_le_chunks(hasher, values)
            }
        }
    }

    pub(super) fn finish_single(
        &self,
        ranks: &[f32],
        effective_scale: f32,
        output: &mut [f32],
        correction: &mut Vec<f32>,
        parallelism: &RowParallelism,
    ) -> Result<()> {
        match self {
            Self::F16(b) => lora_multi_b_scale_and_finish_f16(
                b,
                ranks,
                effective_scale,
                output,
                correction,
                parallelism,
            ),
            Self::F32(b) => lora_multi_b_scale_and_finish_f32(
                b,
                ranks,
                effective_scale,
                output,
                correction,
                parallelism,
            ),
        }
    }

    pub(super) fn finish_tokens(
        &self,
        ranks: &[f32],
        rank: usize,
        effective_scale: f32,
        outputs: &mut [Vec<f32>],
        correction: &mut Vec<f32>,
        parallelism: &RowParallelism,
    ) -> Result<()> {
        match self {
            Self::F16(b) => lora_multi_b_scale_and_finish_tokens_f16(
                b,
                ranks,
                rank,
                effective_scale,
                outputs,
                correction,
                parallelism,
            ),
            Self::F32(b) => lora_multi_b_scale_and_finish_tokens_f32(
                b,
                ranks,
                rank,
                effective_scale,
                outputs,
                correction,
                parallelism,
            ),
        }
    }
}

fn try_build_sparse_a<T: Copy>(
    a_elems: &[T],
    elem_bytes: usize,
    in_features: usize,
    rank: usize,
    to_f32: impl Fn(T) -> f32,
) -> Result<Option<Box<[SparseARow]>>> {
    if in_features > MAX_SPARSE_A_IN_FEATURES {
        return Ok(None);
    }
    let dense_bytes = a_elems
        .len()
        .checked_mul(elem_bytes)
        .ok_or_else(|| invalid("multi-rank LoRA A byte size overflow"))?;
    let total_nnz = a_elems.iter().filter(|&&elem| to_f32(elem) != 0.0).count();
    let sparse_bytes = total_nnz
        .checked_mul(size_of::<u16>() + size_of::<f32>())
        .ok_or_else(|| invalid("sparse multi-rank LoRA A byte size overflow"))?;
    if sparse_bytes >= dense_bytes {
        return Ok(None);
    }
    let mut rows = Vec::new();
    rows.try_reserve_exact(rank)?;
    for row_slice in a_elems.chunks_exact(in_features) {
        let row_nnz = row_slice
            .iter()
            .filter(|&&elem| to_f32(elem) != 0.0)
            .count();
        let mut indices = Vec::new();
        let mut values = Vec::new();
        indices.try_reserve_exact(row_nnz)?;
        values.try_reserve_exact(row_nnz)?;
        for (col, &elem) in row_slice.iter().enumerate() {
            let value = to_f32(elem);
            if value != 0.0 {
                indices.push(u16::try_from(col)?);
                values.push(value);
            }
        }
        rows.push(SparseARow {
            indices: indices.into_boxed_slice(),
            values: values.into_boxed_slice(),
        });
    }
    Ok(Some(rows.into_boxed_slice()))
}

pub(super) fn try_build_sparse_a_f16(
    a_bits: &[u16],
    in_features: usize,
    rank: usize,
) -> Result<Option<Box<[SparseARow]>>> {
    try_build_sparse_a(a_bits, size_of::<u16>(), in_features, rank, half_to_float)
}

pub(super) fn try_build_sparse_a_f32(
    a_vals: &[f32],
    in_features: usize,
    rank: usize,
) -> Result<Option<Box<[SparseARow]>>> {
    try_build_sparse_a(a_vals, size_of::<f32>(), in_features, rank, |v| v)
}

#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "Sparse A binary64 reduction explicitly rounds each rank scalar to binary32 before finiteness check."
)]
fn narrow_f64_to_f32(value: f64) -> Result<f32> {
    let out = value as f32;
    if !out.is_finite() {
        return Err(invalid("non-finite sparse multi-rank LoRA A activation"));
    }
    Ok(out)
}

#[expect(
    clippy::suboptimal_flops,
    reason = "Contract specifies accumulating selected products f64::from(value) * f64::from(input[index]) in strict ascending index order."
)]
fn sparse_dot_f64_to_f32(indices: &[u16], values: &[f32], input: &[f32]) -> Result<f32> {
    if indices.len() != values.len() {
        return Err(invalid(
            "sparse multi-rank LoRA A index/value length mismatch",
        ));
    }
    let mut acc = 0.0_f64;
    let (idx_chunks, idx_rem) = indices.as_chunks::<4>();
    let (val_chunks, val_rem) = values.as_chunks::<4>();
    for (&[i0, i1, i2, i3], &[v0, v1, v2, v3]) in idx_chunks.iter().zip(val_chunks.iter()) {
        let x0 = input[usize::from(i0)];
        let x1 = input[usize::from(i1)];
        let x2 = input[usize::from(i2)];
        let x3 = input[usize::from(i3)];
        acc += f64::from(v0) * f64::from(x0);
        acc += f64::from(v1) * f64::from(x1);
        acc += f64::from(v2) * f64::from(x2);
        acc += f64::from(v3) * f64::from(x3);
    }
    for (&index, &value) in idx_rem.iter().zip(val_rem.iter()) {
        acc += f64::from(value) * f64::from(input[usize::from(index)]);
    }
    narrow_f64_to_f32(acc)
}

#[expect(
    clippy::suboptimal_flops,
    reason = "Contract specifies accumulating selected products f64::from(value) * f64::from(input[index]) in strict ascending index order."
)]
fn sparse_dot_f64_to_f32_four_tokens(
    indices: &[u16],
    values: &[f32],
    inputs: [&[f32]; 4],
) -> Result<[f32; 4]> {
    if indices.len() != values.len() {
        return Err(invalid(
            "sparse multi-rank LoRA A index/value length mismatch",
        ));
    }
    let mut acc = [0.0_f64; 4];
    let (idx_chunks, idx_rem) = indices.as_chunks::<4>();
    let (val_chunks, val_rem) = values.as_chunks::<4>();
    for (&[i0, i1, i2, i3], &[v0, v1, v2, v3]) in idx_chunks.iter().zip(val_chunks.iter()) {
        let u0 = usize::from(i0);
        let u1 = usize::from(i1);
        let u2 = usize::from(i2);
        let u3 = usize::from(i3);
        let w0 = f64::from(v0);
        let w1 = f64::from(v1);
        let w2 = f64::from(v2);
        let w3 = f64::from(v3);
        for (slot, input) in acc.iter_mut().zip(inputs) {
            *slot += w0 * f64::from(input[u0]);
            *slot += w1 * f64::from(input[u1]);
            *slot += w2 * f64::from(input[u2]);
            *slot += w3 * f64::from(input[u3]);
        }
    }
    for (&index, &value) in idx_rem.iter().zip(val_rem.iter()) {
        let u = usize::from(index);
        let w = f64::from(value);
        for (slot, input) in acc.iter_mut().zip(inputs) {
            *slot += w * f64::from(input[u]);
        }
    }
    Ok([
        narrow_f64_to_f32(acc[0])?,
        narrow_f64_to_f32(acc[1])?,
        narrow_f64_to_f32(acc[2])?,
        narrow_f64_to_f32(acc[3])?,
    ])
}

fn total_sparse_nnz(a_rows: &[SparseARow]) -> usize {
    a_rows.iter().map(|row| row.indices.len()).sum()
}

pub(super) fn eval_sparse_a_single(
    a_rows: &[SparseARow],
    input: &[f32],
    ranks_out: &mut Vec<f32>,
) -> Result<()> {
    ranks_out.clear();
    ranks_out.try_reserve(a_rows.len())?;
    for row in a_rows {
        match sparse_dot_f64_to_f32(&row.indices, &row.values, input) {
            Ok(dot) => ranks_out.push(dot),
            Err(err) => {
                ranks_out.clear();
                return Err(err);
            }
        }
    }
    Ok(())
}

#[allow(
    dead_code,
    reason = "Parallel single-token sparse LoRA A evaluation is ready for MultiRankAdapter wiring and tested directly."
)]
pub(super) fn eval_sparse_a_single_parallel(
    a_rows: &[SparseARow],
    input: &[f32],
    ranks_out: &mut Vec<f32>,
    parallelism: &RowParallelism,
) -> Result<()> {
    if a_rows.len() < 8 || parallelism.workers() <= 1 || total_sparse_nnz(a_rows) < 4096 {
        return eval_sparse_a_single(a_rows, input, ranks_out);
    }
    ranks_out.clear();
    ranks_out.try_reserve(a_rows.len())?;
    ranks_out.resize(a_rows.len(), 0.0);
    let result = parallelism.update_rows(ranks_out, |base_row, chunk| {
        for (offset, dst) in chunk.iter_mut().enumerate() {
            let row = &a_rows[base_row + offset];
            *dst = sparse_dot_f64_to_f32(&row.indices, &row.values, input)?;
        }
        Ok(())
    });
    if result.is_err() {
        ranks_out.clear();
    }
    result
}

fn eval_sparse_a_tokens_into_slice(
    a_rows: &[SparseARow],
    rank: usize,
    inputs: &[&[f32]],
    ranks_out: &mut [f32],
) -> Result<()> {
    if a_rows.len() != rank {
        return Err(invalid("sparse multi-rank LoRA A rank mismatch"));
    }
    if inputs.is_empty() || rank == 0 {
        return Ok(());
    }
    let mut input_quads = inputs.chunks_exact(4);
    let mut out_quads = ranks_out.chunks_exact_mut(4 * rank);
    for (in_quad, out_quad) in input_quads.by_ref().zip(out_quads.by_ref()) {
        let [t0, t1, t2, t3] = in_quad else {
            continue;
        };
        for (row_idx, row) in a_rows.iter().enumerate() {
            let dots =
                sparse_dot_f64_to_f32_four_tokens(&row.indices, &row.values, [t0, t1, t2, t3])?;
            out_quad[row_idx] = dots[0];
            out_quad[rank + row_idx] = dots[1];
            out_quad[2 * rank + row_idx] = dots[2];
            out_quad[3 * rank + row_idx] = dots[3];
        }
    }
    for (&input, out_tok) in input_quads
        .remainder()
        .iter()
        .zip(out_quads.into_remainder().chunks_exact_mut(rank))
    {
        for (dst, row) in out_tok.iter_mut().zip(a_rows.iter()) {
            *dst = sparse_dot_f64_to_f32(&row.indices, &row.values, input)?;
        }
    }
    Ok(())
}

pub(super) fn eval_sparse_a_tokens(
    a_rows: &[SparseARow],
    rank: usize,
    inputs: &[&[f32]],
    ranks_out: &mut Vec<f32>,
) -> Result<()> {
    let needed = inputs
        .len()
        .checked_mul(rank)
        .ok_or_else(|| invalid("multi-rank LoRA rank buffer overflow"))?;
    ranks_out.clear();
    ranks_out.try_reserve(needed)?;
    ranks_out.resize(needed, 0.0);
    let result = eval_sparse_a_tokens_into_slice(a_rows, rank, inputs, ranks_out);
    if result.is_err() {
        ranks_out.clear();
    }
    result
}

#[allow(
    dead_code,
    reason = "Parallel batched sparse LoRA A evaluation is ready for MultiRankAdapter wiring and tested directly."
)]
pub(super) fn eval_sparse_a_tokens_parallel(
    a_rows: &[SparseARow],
    rank: usize,
    inputs: &[&[f32]],
    ranks_out: &mut Vec<f32>,
    parallelism: &RowParallelism,
) -> Result<()> {
    if a_rows.len() != rank {
        ranks_out.clear();
        return Err(invalid("sparse multi-rank LoRA A rank mismatch"));
    }
    if inputs.is_empty() || rank == 0 {
        ranks_out.clear();
        return Ok(());
    }
    if inputs.len() == 1 {
        return eval_sparse_a_single_parallel(a_rows, inputs[0], ranks_out, parallelism);
    }
    if rank < 8 || parallelism.workers() <= 1 || total_sparse_nnz(a_rows) < 4096 {
        return eval_sparse_a_tokens(a_rows, rank, inputs, ranks_out);
    }
    let needed = inputs
        .len()
        .checked_mul(rank)
        .ok_or_else(|| invalid("multi-rank LoRA rank buffer overflow"))?;
    ranks_out.clear();
    ranks_out.try_reserve(needed)?;
    ranks_out.resize(needed, 0.0);
    let result = parallelism.update_chunks(ranks_out, rank, |base_token, chunk| {
        let chunk_tokens = chunk.len() / rank;
        eval_sparse_a_tokens_into_slice(
            a_rows,
            rank,
            &inputs[base_token..base_token + chunk_tokens],
            chunk,
        )
    });
    if result.is_err() {
        ranks_out.clear();
    }
    result
}

pub(super) fn compact_sparse_a_rows(
    old_rows: &[SparseARow],
    omitted_groups: &[usize],
) -> Result<Box<[SparseARow]>> {
    let mut group_remap = [None; COMPACTED_GROUPS];
    let mut new_group = 0_usize;
    for (old_group, slot) in group_remap.iter_mut().enumerate() {
        if !omitted_groups.contains(&old_group) {
            *slot = Some(u16::try_from(new_group * COMPACTED_GROUP_WIDTH)?);
            new_group += 1;
        }
    }
    let group_width_u16 = u16::try_from(COMPACTED_GROUP_WIDTH)?;
    let mut compacted = Vec::new();
    compacted.try_reserve_exact(old_rows.len())?;
    for old_row in old_rows {
        let mut indices = Vec::new();
        let mut values = Vec::new();
        for (&idx, &val) in old_row.indices.iter().zip(old_row.values.iter()) {
            let old_group = usize::from(idx) / COMPACTED_GROUP_WIDTH;
            let offset = idx % group_width_u16;
            if let Some(new_base) = group_remap[old_group] {
                indices.push(new_base + offset);
                values.push(val);
            }
        }
        compacted.push(SparseARow {
            indices: indices.into_boxed_slice(),
            values: values.into_boxed_slice(),
        });
    }
    Ok(compacted.into_boxed_slice())
}

#[cfg(test)]
mod tests {
    use super::{
        SparseARow, eval_sparse_a_single_parallel, eval_sparse_a_tokens,
        eval_sparse_a_tokens_parallel, sparse_dot_f64_to_f32, sparse_dot_f64_to_f32_four_tokens,
    };
    use crate::{Result, kernels::RowParallelism};

    #[expect(
        clippy::suboptimal_flops,
        reason = "Reference scalar binary64 dot accumulates in strict ascending index order."
    )]
    fn scalar_reference_dot(indices: &[u16], values: &[f32], input: &[f32]) -> f32 {
        let mut acc = 0.0_f64;
        for (&index, &value) in indices.iter().zip(values.iter()) {
            acc += f64::from(value) * f64::from(input[usize::from(index)]);
        }
        #[expect(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            reason = "Reference rounding matches sparse_dot_f64_to_f32."
        )]
        let out = acc as f32;
        out
    }

    #[test]
    fn sparse_dot_unrolled_is_bit_exact_with_scalar_across_lengths_and_cancellation() -> Result<()>
    {
        let input: Vec<f32> = (0..64_u8)
            .map(|i| match i {
                0 | 5 | 9 => 1.0,
                1 => -0.333_333_34,
                2 => 0.125_781_25,
                _ => f32::mul_add(f32::from(i), 0.173_1, -3.5),
            })
            .collect();

        for len in 0..=21_usize {
            let mut values = Vec::with_capacity(len);
            for k in 0..len {
                let val = match k % 5 {
                    0 => 100_000_000.0_f32,
                    1 => 0.000_000_125,
                    2 => -100_000_000.0_f32,
                    3 => 1.375,
                    _ => -0.625,
                };
                values.push(val);
            }
            let ascending_indices: Vec<u16> = (0..len)
                .map(|k| u16::try_from(k * 2))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            let actual = sparse_dot_f64_to_f32(&ascending_indices, &values, &input)?;
            let expected = scalar_reference_dot(&ascending_indices, &values, &input);
            assert_eq!(actual.to_bits(), expected.to_bits(), "len={len}");
        }
        Ok(())
    }

    fn build_sparse_rows(
        rank: usize,
        nnz_per_row: usize,
        in_features: usize,
    ) -> Result<Vec<SparseARow>> {
        let mut rows = Vec::with_capacity(rank);
        for row_idx in 0..rank {
            let mut indices = Vec::with_capacity(nnz_per_row);
            let mut values = Vec::with_capacity(nnz_per_row);
            for k in 0..nnz_per_row {
                let idx = if k == 0 {
                    row_idx % 3
                } else {
                    let prev = usize::from(indices[k - 1]);
                    (prev + 1 + ((k + row_idx) % 2)).min(in_features - (nnz_per_row - k))
                };
                indices.push(u16::try_from(idx)?);
                let val = match (k + row_idx) % 5 {
                    0 => 100_000_000.0_f32,
                    1 => 0.000_000_125,
                    2 => -100_000_000.0_f32,
                    3 => 1.375,
                    _ => -0.625,
                };
                values.push(val);
            }
            rows.push(SparseARow {
                indices: indices.into_boxed_slice(),
                values: values.into_boxed_slice(),
            });
        }
        Ok(rows)
    }

    fn verify_sparse_a_case(
        rows: &[SparseARow],
        rank: usize,
        input_refs: &[&[f32]],
        policies: &[RowParallelism],
    ) -> Result<()> {
        let mut expected = Vec::with_capacity(input_refs.len() * rank);
        for &input in input_refs {
            for row in rows {
                expected.push(scalar_reference_dot(&row.indices, &row.values, input));
            }
        }
        let expected_bits: Vec<u32> = expected.iter().map(|v| v.to_bits()).collect();

        let mut batched = Vec::new();
        eval_sparse_a_tokens(rows, rank, input_refs, &mut batched)?;
        assert_eq!(
            batched.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected_bits,
            "batched rank={rank} n_tokens={}",
            input_refs.len()
        );

        for policy in policies {
            let mut par_tok = Vec::new();
            eval_sparse_a_tokens_parallel(rows, rank, input_refs, &mut par_tok, policy)?;
            assert_eq!(
                par_tok.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                expected_bits,
                "parallel tokens rank={rank} n_tokens={} workers={}",
                input_refs.len(),
                policy.workers()
            );
            if input_refs.len() == 1 {
                let mut par_single = Vec::new();
                eval_sparse_a_single_parallel(rows, input_refs[0], &mut par_single, policy)?;
                assert_eq!(
                    par_single.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    expected_bits,
                    "parallel single rank={rank} workers={}",
                    policy.workers()
                );
            }
        }
        Ok(())
    }

    #[test]
    fn sparse_lora_a_batched_and_parallel_matches_scalar_zero_ulp() -> Result<()> {
        let in_features = 2048_usize;
        let inputs_storage: Vec<Vec<f32>> = (0..13_usize)
            .map(|tok| {
                (0..in_features)
                    .map(|col| match (tok + col) % 7 {
                        0 => 1.0,
                        1 => -0.333_333_34,
                        2 => 0.125_781_25,
                        3 => -0.0,
                        4 => 2.5,
                        5 => -1.75,
                        _ => 0.0625,
                    })
                    .collect()
            })
            .collect();

        let sample_rows = build_sparse_rows(1, 23, in_features)?;
        let quad = sparse_dot_f64_to_f32_four_tokens(
            &sample_rows[0].indices,
            &sample_rows[0].values,
            [
                &inputs_storage[0],
                &inputs_storage[1],
                &inputs_storage[2],
                &inputs_storage[3],
            ],
        )?;
        for tok in 0..4 {
            let expected = scalar_reference_dot(
                &sample_rows[0].indices,
                &sample_rows[0].values,
                &inputs_storage[tok],
            );
            assert_eq!(quad[tok].to_bits(), expected.to_bits(), "quad tok={tok}");
        }

        let policies: Vec<RowParallelism> = {
            #[cfg(feature = "parallel-rows")]
            {
                vec![RowParallelism::default(), RowParallelism::new(4)?]
            }
            #[cfg(not(feature = "parallel-rows"))]
            {
                vec![RowParallelism::default()]
            }
        };

        for (rank, nnz_per_row) in [(4_usize, 37_usize), (8, 520), (16, 300)] {
            let rows = build_sparse_rows(rank, nnz_per_row, in_features)?;
            for &n_tokens in &[0_usize, 1, 3, 4, 5, 8, 9, 13] {
                let input_refs: Vec<&[f32]> = inputs_storage[..n_tokens]
                    .iter()
                    .map(Vec::as_slice)
                    .collect();
                verify_sparse_a_case(&rows, rank, &input_refs, &policies)?;
            }
        }

        let large_rows = build_sparse_rows(8, 520, in_features)?;
        let mut bad_input = inputs_storage[0].clone();
        bad_input[usize::from(large_rows[7].indices[0])] = f32::INFINITY;
        let bad_refs = [
            inputs_storage[0].as_slice(),
            inputs_storage[1].as_slice(),
            inputs_storage[2].as_slice(),
            bad_input.as_slice(),
            inputs_storage[4].as_slice(),
        ];
        for policy in &policies {
            let mut out = vec![42.0_f32; 8];
            assert!(
                eval_sparse_a_tokens_parallel(&large_rows, 8, &bad_refs, &mut out, policy).is_err()
            );
            assert!(out.is_empty());
            out = vec![42.0_f32; 8];
            assert!(
                eval_sparse_a_single_parallel(&large_rows, &bad_input, &mut out, policy).is_err()
            );
            assert!(out.is_empty());
        }
        Ok(())
    }
}
