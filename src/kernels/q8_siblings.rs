//! Joined Q8_0-backed siblings using the existing exact packed row kernels.

use super::super::{ActivationContract, PQ2, PTQ1, PreparedMatvec, dimensions};
use crate::{Result, invalid, model::Tensor};

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
fn fill_ptq1_siblings_experimental_neon<const PINNED: bool>(
    scratch: &mut super::super::MatvecScratch,
    data: &[&[u8]],
    row_bytes: usize,
    outputs: &mut [&mut Vec<f32>],
) -> Result<()> {
    scratch.prepare_ptq1_consumption()?;
    if let Some(prepared) = super::super::MatvecScratch::ptq1_compact_prepared(
        &scratch.ptq1_compact_consumption,
        row_bytes,
    ) {
        return scratch
            .row_parallelism
            .fill_siblings(data, row_bytes, outputs, |bytes, output| {
                super::super::parallel_rows::fill_sixteen_batched_chunk(
                    output,
                    bytes,
                    row_bytes,
                    &|rows| {
                        prepared
                            .dot_scaled_rows::<16, PINNED>(rows)
                            .ok_or_else(|| invalid("nonfinite tensor or activation value"))
                    },
                    &|rows| {
                        prepared
                            .dot_scaled_rows::<8, PINNED>(rows)
                            .ok_or_else(|| invalid("nonfinite tensor or activation value"))
                    },
                    &|rows| {
                        prepared
                            .dot_scaled_rows::<4, PINNED>(rows)
                            .ok_or_else(|| invalid("nonfinite tensor or activation value"))
                    },
                    &|bytes| {
                        prepared
                            .dot_scaled_rows::<1, PINNED>([bytes])
                            .map(|[v]| v)
                            .ok_or_else(|| invalid("nonfinite tensor or activation value"))
                    },
                )
            });
    }
    let consumer = super::super::neon::Ptq1Consumer::<PINNED>::new(
        &scratch.q8,
        &scratch.ptq1_consumption,
        row_bytes,
    );
    scratch
        .row_parallelism
        .fill_siblings(data, row_bytes, outputs, |bytes, output| {
            super::super::parallel_rows::fill_sixteen_batched_chunk(
                output,
                bytes,
                row_bytes,
                &|rows| consumer.dot_sixteen_rows(rows),
                &|rows| consumer.dot_eight_rows(rows),
                &|rows| consumer.dot_four_rows(rows),
                &|bytes| consumer.dot_row(bytes),
            )
        })
}

impl PreparedMatvec<'_> {
    /// Join same-format PTQ1 or odd-group PQ2 rows without changing arithmetic.
    pub(crate) fn matvec_q8_siblings_into(
        &mut self,
        tensors: &[&Tensor],
        outputs: &mut [&mut Vec<f32>],
    ) -> Result<()> {
        self.scratch.reset_diagnostics();
        let result = self.multiply_q8_siblings(tensors, outputs);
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

    #[expect(
        clippy::too_many_lines,
        reason = "Keep complete group admission and exact native/portable row dispatch together."
    )]
    fn multiply_q8_siblings(
        &mut self,
        tensors: &[&Tensor],
        outputs: &mut [&mut Vec<f32>],
    ) -> Result<()> {
        if !(2..=4).contains(&tensors.len())
            || outputs.len() != tensors.len()
            || !self.quantized
            || !matches!(
                self.contract,
                ActivationContract::Q8 | ActivationContract::PinnedPtq1Q8
            )
        {
            return Err(invalid("incompatible prepared Q8 sibling group"));
        }
        let kind = tensors[0].kind;
        let mut row_bytes = 0;
        // Admit every extent and allocation before dispatch. Require one exact
        // format, including the pinned PTQ1-specific activation quantizer.
        for (tensor, output) in tensors.iter().zip(outputs.iter_mut()) {
            let (columns, rows, bytes) = dimensions(tensor)?;
            if tensor.kind != kind
                || !matches!(kind, PQ2 | PTQ1)
                || columns != self.input.len()
                || kind == PQ2 && columns.is_multiple_of(256)
                || ActivationContract::for_tensor(tensor, columns, self.scratch.pinned_accumulation)
                    != self.contract
            {
                return Err(invalid("incompatible prepared Q8 sibling tensor"));
            }
            row_bytes = bytes;
            if output.len() != rows {
                output.clear();
                output.try_reserve_exact(rows)?;
                output.resize(rows, 0.0);
            }
        }
        let scratch = &mut *self.scratch;
        let backend = scratch.record_selected_dispatch();
        if scratch.row_parallelism.workers() > 1 {
            scratch.statistics.grouped_row_dispatches =
                scratch.statistics.grouped_row_dispatches.saturating_add(1);
            for _ in tensors {
                scratch.statistics.parallel_row_operations =
                    scratch.statistics.parallel_row_operations.saturating_add(1);
            }
        }
        let mut data = [&[][..]; 4];
        for (data, tensor) in data.iter_mut().zip(tensors) {
            *data = &tensor.data;
        }
        #[cfg(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc",
            target_feature = "neon"
        ))]
        if kind == PTQ1 && matches!(backend, super::super::MatvecBackend::ExperimentalNeon) {
            return if scratch.pinned_accumulation {
                fill_ptq1_siblings_experimental_neon::<true>(
                    scratch,
                    &data[..tensors.len()],
                    row_bytes,
                    outputs,
                )
            } else {
                fill_ptq1_siblings_experimental_neon::<false>(
                    scratch,
                    &data[..tensors.len()],
                    row_bytes,
                    outputs,
                )
            };
        }
        #[cfg(all(
            feature = "experimental-neon",
            target_arch = "aarch64",
            target_os = "windows",
            target_env = "msvc",
            target_feature = "neon"
        ))]
        if matches!(backend, super::super::MatvecBackend::ExperimentalNeon) {
            return if scratch.pinned_accumulation {
                fill_q8_siblings_with(
                    scratch,
                    kind,
                    &data[..tensors.len()],
                    row_bytes,
                    outputs,
                    super::super::dot_q8_groups_pinned::<true>,
                )
            } else {
                fill_q8_siblings_with(
                    scratch,
                    kind,
                    &data[..tensors.len()],
                    row_bytes,
                    outputs,
                    super::super::dot_q8_groups_neon,
                )
            };
        }
        let _ = backend;
        if scratch.pinned_accumulation {
            fill_q8_siblings_with(
                scratch,
                kind,
                &data[..tensors.len()],
                row_bytes,
                outputs,
                super::super::dot_q8_groups_pinned::<false>,
            )
        } else {
            fill_q8_siblings_with(
                scratch,
                kind,
                &data[..tensors.len()],
                row_bytes,
                outputs,
                super::super::dot_q8_groups,
            )
        }
    }
}

fn fill_q8_siblings_with(
    scratch: &super::super::MatvecScratch,
    kind: u32,
    data: &[&[u8]],
    row_bytes: usize,
    outputs: &mut [&mut Vec<f32>],
    dot: impl Fn(u32, &[u8], &[super::super::Q8Block]) -> Result<f32> + Sync,
) -> Result<()> {
    scratch
        .row_parallelism
        .fill_siblings(data, row_bytes, outputs, |bytes, output| {
            for (row, value) in bytes.chunks_exact(row_bytes).zip(output) {
                *value = dot(kind, row, &scratch.q8)?;
            }
            Ok(())
        })
}
