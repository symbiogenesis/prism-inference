//! Keep the hot eight-row result and the row task table proportional to
//! the active token tile. Tail and error replay retain the original kernels.

use bonsai_neon_dot::{Pq2Prefill, Ptq1Prefill};

use super::{MAX_TILE_TOKENS, Result, RowParallelism, Tensor, invalid};
use crate::kernels::Q8Block;

pub(super) enum Prepared<'a, 'b> {
    Pq2(&'a Pq2Prefill<'b>),
    Ptq1(&'a Ptq1Prefill<'b, Q8Block>),
}

pub(super) struct Rows<'a, 'b> {
    pub(super) prepared: Prepared<'a, 'b>,
    pub(super) parallelism: &'a RowParallelism,
    pub(super) tensors: &'a [&'a Tensor],
    pub(super) row_bytes: usize,
    pub(super) blocks: usize,
    pub(super) pinned: bool,
}

impl Rows<'_, '_> {
    pub(super) fn fill<const TOKENS: usize>(
        &self,
        outputs: &mut [&mut [Vec<f32>]],
        decoded: &mut u64,
        check: &dyn Fn() -> Result<()>,
        four: &(impl Fn([&[u8]; 4], &mut u64) -> Result<[[f32; MAX_TILE_TOKENS]; 4]> + Sync),
        one: &(impl Fn(&[u8], &mut u64) -> Result<[f32; MAX_TILE_TOKENS]> + Sync),
    ) -> Result<()> {
        let blocks = u64::try_from(self.blocks)?.saturating_mul(8);
        let dot_eight = |rows: [&[u8]; 8], count: &mut u64| {
            let sums = match (&self.prepared, self.pinned) {
                (Prepared::Pq2(tile), true) => tile.dot_rows::<TOKENS, true>(rows),
                (Prepared::Pq2(tile), false) => tile.dot_rows::<TOKENS, false>(rows),
                (Prepared::Ptq1(tile), true) => tile.dot_rows::<TOKENS, true>(rows),
                (Prepared::Ptq1(tile), false) => tile.dot_rows::<TOKENS, false>(rows),
            }
            .ok_or_else(|| invalid("nonfinite tensor or activation value"))?;
            *count = count.saturating_add(blocks);
            Ok(sums)
        };
        let prefix = |values: [f32; MAX_TILE_TOKENS]| -> [f32; TOKENS] {
            std::array::from_fn(|i| values[i])
        };
        let dot_four = |rows: [&[u8]; 4], count: &mut u64| Ok(four(rows, count)?.map(prefix));
        let dot_one = |row: &[u8], count: &mut u64| one(row, count).map(prefix);
        if self.tensors.len() == 1 {
            return self.parallelism.fill_tile_four_rows(
                &self.tensors[0].data,
                self.row_bytes,
                outputs[0],
                decoded,
                check,
                dot_eight,
                dot_four,
                dot_one,
            );
        }
        let mut data = [&[][..]; 3];
        for (slot, tensor) in data.iter_mut().zip(self.tensors) {
            *slot = &tensor.data;
        }
        self.parallelism.fill_tile_siblings_four_rows(
            &data[..self.tensors.len()],
            self.row_bytes,
            outputs,
            decoded,
            check,
            dot_eight,
            dot_four,
            dot_one,
        )
    }
}
