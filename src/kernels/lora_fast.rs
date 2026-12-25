//! Fast register-pinned 4-row decode and token-parallel in-place prefill `LoRA` B kernels.
//!
//! Preserves strict `0 ULP` bit-exact parity with the 8-element FMA reduction tree
//! in [`super::dot_multi_scalar`] and [`super::neon`], eliminating single-row
//! rank reloads in decode and the serial transpose + `scratch.correction` copy in
//! multi-token prefill.

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
use fearless_simd::{Neon, f32x4, prelude::*};

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
pub(super) trait FastLoraWeight: Copy {
    fn load_x8(neon: Neon, slice: &[Self; 8]) -> (f32x4<Neon>, f32x4<Neon>);
    fn load_x4(neon: Neon, slice: &[Self; 4]) -> f32x4<Neon>;
    fn to_f32(self) -> f32;
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
impl FastLoraWeight for u16 {
    #[inline]
    fn load_x8(neon: Neon, slice: &[Self; 8]) -> (f32x4<Neon>, f32x4<Neon>) {
        super::neon::f16_bits_to_f32_x8(neon, slice)
    }

    #[inline]
    fn load_x4(neon: Neon, slice: &[Self; 4]) -> f32x4<Neon> {
        super::neon::f16_bits_to_f32_x4(neon, *slice)
    }

    #[inline]
    fn to_f32(self) -> f32 {
        super::half_to_float(self)
    }
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
impl FastLoraWeight for f32 {
    #[inline]
    fn load_x8(neon: Neon, slice: &[Self; 8]) -> (f32x4<Neon>, f32x4<Neon>) {
        (
            f32x4::from_slice(neon, &slice[..4]),
            f32x4::from_slice(neon, &slice[4..]),
        )
    }

    #[inline]
    fn load_x4(neon: Neon, slice: &[Self; 4]) -> f32x4<Neon> {
        f32x4::from_slice(neon, slice)
    }

    #[inline]
    fn to_f32(self) -> f32 {
        self
    }
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
#[inline]
fn reduce_acc_pair(acc0: f32x4<Neon>, acc1: f32x4<Neon>) -> f32 {
    let mut lanes = [0.0_f32; 4];
    (acc0 + acc1).store_slice(&mut lanes);
    (lanes[0] + lanes[1]) + (lanes[2] + lanes[3])
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
#[inline]
fn load_rank32(neon: Neon, ranks: &[f32]) -> [f32x4<Neon>; 8] {
    std::array::from_fn(|i| f32x4::from_slice(neon, &ranks[i * 4..(i + 1) * 4]))
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
#[inline]
fn dot_row_pinned_rank4<W: FastLoraWeight>(neon: Neon, b_row: &[W], r0: f32x4<Neon>) -> f32 {
    let zero = f32x4::splat(neon, 0.0);
    let (chunks, _) = b_row.as_chunks::<4>();
    let w0 = W::load_x4(neon, &chunks[0]);
    let acc0 = w0.mul_add_precise(r0, zero);
    reduce_acc_pair(acc0, zero)
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
#[inline]
fn dot_row_pinned_rank8<W: FastLoraWeight>(
    neon: Neon,
    b_row: &[W],
    r0: f32x4<Neon>,
    r1: f32x4<Neon>,
) -> f32 {
    let zero = f32x4::splat(neon, 0.0);
    let (chunks, _) = b_row.as_chunks::<8>();
    let (w0, w1) = W::load_x8(neon, &chunks[0]);
    let acc0 = w0.mul_add_precise(r0, zero);
    let acc1 = w1.mul_add_precise(r1, zero);
    reduce_acc_pair(acc0, acc1)
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
#[inline]
fn dot_row_pinned_rank16<W: FastLoraWeight>(
    neon: Neon,
    b_row: &[W],
    r0: f32x4<Neon>,
    r1: f32x4<Neon>,
    r2: f32x4<Neon>,
    r3: f32x4<Neon>,
) -> f32 {
    let zero = f32x4::splat(neon, 0.0);
    let (chunks, _) = b_row.as_chunks::<8>();
    let (w0, w1) = W::load_x8(neon, &chunks[0]);
    let (w2, w3) = W::load_x8(neon, &chunks[1]);
    let acc0 = w2.mul_add_precise(r2, w0.mul_add_precise(r0, zero));
    let acc1 = w3.mul_add_precise(r3, w1.mul_add_precise(r1, zero));
    reduce_acc_pair(acc0, acc1)
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
#[inline]
fn dot_row_pinned_rank32<W: FastLoraWeight>(neon: Neon, b_row: &[W], r: [f32x4<Neon>; 8]) -> f32 {
    let zero = f32x4::splat(neon, 0.0);
    let (chunks, _) = b_row.as_chunks::<8>();
    let (w0, w1) = W::load_x8(neon, &chunks[0]);
    let mut acc0 = w0.mul_add_precise(r[0], zero);
    let mut acc1 = w1.mul_add_precise(r[1], zero);
    let (w2, w3) = W::load_x8(neon, &chunks[1]);
    acc0 = w2.mul_add_precise(r[2], acc0);
    acc1 = w3.mul_add_precise(r[3], acc1);
    let (w4, w5) = W::load_x8(neon, &chunks[2]);
    acc0 = w4.mul_add_precise(r[4], acc0);
    acc1 = w5.mul_add_precise(r[5], acc1);
    let (w6, w7) = W::load_x8(neon, &chunks[3]);
    acc0 = w6.mul_add_precise(r[6], acc0);
    acc1 = w7.mul_add_precise(r[7], acc1);
    reduce_acc_pair(acc0, acc1)
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
#[inline]
fn dot_row_general<W: FastLoraWeight>(neon: Neon, b_row: &[W], ranks: &[f32]) -> f32 {
    let mut acc0 = f32x4::splat(neon, 0.0);
    let mut acc1 = f32x4::splat(neon, 0.0);
    let (w_chunks8, w_rem8) = b_row.as_chunks::<8>();
    let (x_chunks8, x_rem8) = ranks.as_chunks::<8>();
    for (w8, x8) in w_chunks8.iter().zip(x_chunks8) {
        let (w_lo, w_hi) = W::load_x8(neon, w8);
        let x_lo = f32x4::from_slice(neon, &x8[..4]);
        let x_hi = f32x4::from_slice(neon, &x8[4..]);
        acc0 = w_lo.mul_add_precise(x_lo, acc0);
        acc1 = w_hi.mul_add_precise(x_hi, acc1);
    }
    let (w_chunks4, w_tail) = w_rem8.as_chunks::<4>();
    let (x_chunks4, x_tail) = x_rem8.as_chunks::<4>();
    if let (Some(w4), Some(x4)) = (w_chunks4.first(), x_chunks4.first()) {
        let w = W::load_x4(neon, w4);
        let x = f32x4::from_slice(neon, x4);
        acc0 = w.mul_add_precise(x, acc0);
    }
    let mut sum = reduce_acc_pair(acc0, acc1);
    for (&w, &x) in w_tail.iter().zip(x_tail) {
        sum = w.to_f32().mul_add(x, sum);
    }
    sum
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
#[inline]
fn dot_four_rows_general<W: FastLoraWeight>(
    neon: Neon,
    rows: [&[W]; 4],
    ranks: &[f32],
) -> [f32; 4] {
    let (x_chunks8, x_rem8) = ranks.as_chunks::<8>();
    let (x_chunks4, x_tail) = x_rem8.as_chunks::<4>();
    let r_chunks8 = rows.map(|r| r.as_chunks::<8>().0);
    let r_rem8 = rows.map(|r| r.as_chunks::<8>().1);
    let mut acc0 = [f32x4::splat(neon, 0.0); 4];
    let mut acc1 = [f32x4::splat(neon, 0.0); 4];
    for (idx, x8) in x_chunks8.iter().enumerate() {
        let x_lo = f32x4::from_slice(neon, &x8[..4]);
        let x_hi = f32x4::from_slice(neon, &x8[4..]);
        for (rc, (a0, a1)) in r_chunks8.iter().zip(acc0.iter_mut().zip(acc1.iter_mut())) {
            let (w_lo, w_hi) = W::load_x8(neon, &rc[idx]);
            *a0 = w_lo.mul_add_precise(x_lo, *a0);
            *a1 = w_hi.mul_add_precise(x_hi, *a1);
        }
    }
    let r_chunks4 = r_rem8.map(|r| r.as_chunks::<4>().0);
    let r_tails = r_rem8.map(|r| r.as_chunks::<4>().1);
    if let Some(x4) = x_chunks4.first() {
        let x = f32x4::from_slice(neon, x4);
        for (rc4, a0) in r_chunks4.iter().zip(acc0.iter_mut()) {
            let w = W::load_x4(neon, &rc4[0]);
            *a0 = w.mul_add_precise(x, *a0);
        }
    }
    let mut sums = [
        reduce_acc_pair(acc0[0], acc1[0]),
        reduce_acc_pair(acc0[1], acc1[1]),
        reduce_acc_pair(acc0[2], acc1[2]),
        reduce_acc_pair(acc0[3], acc1[3]),
    ];
    for (i, &x) in x_tail.iter().enumerate() {
        for (sum, tail) in sums.iter_mut().zip(r_tails) {
            *sum = tail[i].to_f32().mul_add(x, *sum);
        }
    }
    sums
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
#[inline]
fn lora_multi_b_pinned<W: FastLoraWeight, const R: usize>(
    neon: Neon,
    b_weights: &[W],
    scale: f32,
    base_output: &[f32],
    correction: &mut [f32],
    mut dot_row: impl FnMut(&[W]) -> f32,
) -> bool {
    let scale4 = f32x4::splat(neon, scale);
    let (rows, _) = b_weights.as_chunks::<R>();
    let (quads, row_tail) = rows.as_chunks::<4>();
    let (base_quads, base_tail) = base_output.as_chunks::<4>();
    let (corr_quads, corr_tail) = correction.as_chunks_mut::<4>();
    for ((rows4, base4), corr4) in quads.iter().zip(base_quads).zip(corr_quads) {
        // Preserve each row's pinned dot reduction, but finish four independent
        // row corrections with one FMA, finite check and store. The correction
        // slice is provisional; the caller publishes only on complete success.
        let dots = rows4.each_ref().map(|row| dot_row(row));
        let updated =
            f32x4::from_slice(neon, &dots).mul_add_precise(scale4, f32x4::from_slice(neon, base4));
        if !updated.is_finite().all_true() {
            return false;
        }
        updated.store_slice(corr4);
    }
    for (b_row, (&base, dst)) in row_tail.iter().zip(base_tail.iter().zip(corr_tail)) {
        let dot = dot_row(b_row);
        let updated = dot.mul_add(scale, base);
        if !updated.is_finite() {
            return false;
        }
        *dst = updated;
    }
    true
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
fn lora_multi_b_generic<W: FastLoraWeight>(
    b_weights: &[W],
    ranks: &[f32],
    scale: f32,
    base_output: &[f32],
    correction: &mut [f32],
) -> Option<bool> {
    let neon = fearless_simd::Level::baseline().as_neon()?;
    let rank = ranks.len();
    if rank == 0
        || b_weights.len() != base_output.len().saturating_mul(rank)
        || correction.len() != base_output.len()
    {
        return Some(false);
    }

    match rank {
        4 => {
            let r0 = f32x4::from_slice(neon, ranks);
            return Some(lora_multi_b_pinned::<_, 4>(
                neon,
                b_weights,
                scale,
                base_output,
                correction,
                |b_row| dot_row_pinned_rank4(neon, b_row, r0),
            ));
        }
        8 => {
            let r0 = f32x4::from_slice(neon, &ranks[0..4]);
            let r1 = f32x4::from_slice(neon, &ranks[4..8]);
            return Some(lora_multi_b_pinned::<_, 8>(
                neon,
                b_weights,
                scale,
                base_output,
                correction,
                |b_row| dot_row_pinned_rank8(neon, b_row, r0, r1),
            ));
        }
        16 => {
            let r0 = f32x4::from_slice(neon, &ranks[0..4]);
            let r1 = f32x4::from_slice(neon, &ranks[4..8]);
            let r2 = f32x4::from_slice(neon, &ranks[8..12]);
            let r3 = f32x4::from_slice(neon, &ranks[12..16]);
            return Some(lora_multi_b_pinned::<_, 16>(
                neon,
                b_weights,
                scale,
                base_output,
                correction,
                |b_row| dot_row_pinned_rank16(neon, b_row, r0, r1, r2, r3),
            ));
        }
        32 => {
            let r = load_rank32(neon, ranks);
            return Some(lora_multi_b_pinned::<_, 32>(
                neon,
                b_weights,
                scale,
                base_output,
                correction,
                |b_row| dot_row_pinned_rank32(neon, b_row, r),
            ));
        }
        _ => {}
    }

    let (base_quads, base_tail) = base_output.as_chunks::<4>();
    let (corr_quads, corr_tail) = correction.as_chunks_mut::<4>();
    let quad_weights_len = base_quads.len() * 4 * rank;
    let (b_quads, b_tail) = b_weights.split_at(quad_weights_len);

    for ((b_quad, base4), corr4) in b_quads
        .chunks_exact(4 * rank)
        .zip(base_quads)
        .zip(corr_quads.iter_mut())
    {
        let (r0, rest) = b_quad.split_at(rank);
        let (r1, rest) = rest.split_at(rank);
        let (r2, r3) = rest.split_at(rank);
        let dots = dot_four_rows_general(neon, [r0, r1, r2, r3], ranks);
        let updated = f32x4::from_slice(neon, &dots)
            .mul_add_precise(f32x4::splat(neon, scale), f32x4::from_slice(neon, base4));
        if !updated.is_finite().all_true() {
            return Some(false);
        }
        updated.store_slice(corr4);
    }
    for (b_row, (&base, dst)) in b_tail
        .chunks_exact(rank)
        .zip(base_tail.iter().zip(corr_tail.iter_mut()))
    {
        let dot = dot_row_general(neon, b_row, ranks);
        let updated = dot.mul_add(scale, base);
        if !updated.is_finite() {
            return Some(false);
        }
        *dst = updated;
    }
    Some(true)
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
#[inline]
fn lora_multi_b_inplace_one_pinned<W: FastLoraWeight, const R: usize>(
    neon: Neon,
    b_weights: &[W],
    scale: f32,
    output: &mut [f32],
    mut dot_row: impl FnMut(&[W]) -> f32,
) -> bool {
    let (rows4, row_tail) = b_weights.as_chunks::<R>().0.as_chunks::<4>();
    let (out4, out_tail) = output.as_chunks_mut::<4>();
    for (rows, slots) in rows4.iter().zip(out4) {
        let dots = rows.each_ref().map(|row| dot_row(row));
        if !finish_inplace_quad(neon, dots, scale, slots) {
            return false;
        }
    }
    for (b_row, slot) in row_tail.iter().zip(out_tail) {
        let updated = dot_row(b_row).mul_add(scale, *slot);
        if !updated.is_finite() {
            return false;
        }
        *slot = updated;
    }
    true
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
#[inline]
fn finish_inplace_quad(neon: Neon, dots: [f32; 4], scale: f32, slots: &mut [f32; 4]) -> bool {
    let updated = f32x4::from_slice(neon, &dots)
        .mul_add_precise(f32x4::splat(neon, scale), f32x4::from_slice(neon, slots));
    if updated.is_finite().all_true() {
        updated.store_slice(slots);
        return true;
    }
    // Retain the old row-prefix mutation boundary on rejection, even for
    // callers using the low-level provisional in-place kernel directly.
    for (dot, slot) in dots.into_iter().zip(slots) {
        let updated = dot.mul_add(scale, *slot);
        if !updated.is_finite() {
            return false;
        }
        *slot = updated;
    }
    true
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
fn lora_multi_b_inplace_one<W: FastLoraWeight>(
    neon: Neon,
    b_weights: &[W],
    ranks: &[f32],
    scale: f32,
    output: &mut [f32],
) -> bool {
    let rank = ranks.len();
    match rank {
        4 => {
            let r0 = f32x4::from_slice(neon, ranks);
            return lora_multi_b_inplace_one_pinned::<_, 4>(
                neon,
                b_weights,
                scale,
                output,
                |b_row| dot_row_pinned_rank4(neon, b_row, r0),
            );
        }
        8 => {
            let r0 = f32x4::from_slice(neon, &ranks[0..4]);
            let r1 = f32x4::from_slice(neon, &ranks[4..8]);
            return lora_multi_b_inplace_one_pinned::<_, 8>(
                neon,
                b_weights,
                scale,
                output,
                |b_row| dot_row_pinned_rank8(neon, b_row, r0, r1),
            );
        }
        16 => {
            let r0 = f32x4::from_slice(neon, &ranks[0..4]);
            let r1 = f32x4::from_slice(neon, &ranks[4..8]);
            let r2 = f32x4::from_slice(neon, &ranks[8..12]);
            let r3 = f32x4::from_slice(neon, &ranks[12..16]);
            return lora_multi_b_inplace_one_pinned::<_, 16>(
                neon,
                b_weights,
                scale,
                output,
                |b_row| dot_row_pinned_rank16(neon, b_row, r0, r1, r2, r3),
            );
        }
        32 => {
            let r = load_rank32(neon, ranks);
            return lora_multi_b_inplace_one_pinned::<_, 32>(
                neon,
                b_weights,
                scale,
                output,
                |b_row| dot_row_pinned_rank32(neon, b_row, r),
            );
        }
        _ => {}
    }

    let (out_quads, out_tail) = output.as_chunks_mut::<4>();
    let quad_weights_len = out_quads.len() * 4 * rank;
    let (b_quads, b_tail) = b_weights.split_at(quad_weights_len);

    for (b_quad, out4) in b_quads.chunks_exact(4 * rank).zip(out_quads.iter_mut()) {
        let (r0, rest) = b_quad.split_at(rank);
        let (r1, rest) = rest.split_at(rank);
        let (r2, r3) = rest.split_at(rank);
        let dots = dot_four_rows_general(neon, [r0, r1, r2, r3], ranks);
        if !finish_inplace_quad(neon, dots, scale, out4) {
            return false;
        }
    }
    for (b_row, slot) in b_tail.chunks_exact(rank).zip(out_tail.iter_mut()) {
        let dot = dot_row_general(neon, b_row, ranks);
        let updated = dot.mul_add(scale, *slot);
        if !updated.is_finite() {
            return false;
        }
        *slot = updated;
    }
    true
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
#[inline]
fn lora_multi_b_inplace_two_pinned<W: FastLoraWeight, const R: usize>(
    neon: Neon,
    b_weights: &[W],
    scale: f32,
    out0: &mut [f32],
    out1: &mut [f32],
    mut dot_pair: impl FnMut(&[W; R]) -> (f32, f32),
) -> bool {
    let (rows4, row_tail) = b_weights.as_chunks::<R>().0.as_chunks::<4>();
    let (out0_quads, out0_tail) = out0.as_chunks_mut::<4>();
    let (out1_quads, out1_tail) = out1.as_chunks_mut::<4>();
    let scale4 = f32x4::splat(neon, scale);
    for ((rows, slots0), slots1) in rows4.iter().zip(out0_quads).zip(out1_quads) {
        let dots = rows.each_ref().map(&mut dot_pair);
        let dots0 = dots.map(|(a, _)| a);
        let dots1 = dots.map(|(_, b)| b);
        let u0 = f32x4::from_slice(neon, &dots0)
            .mul_add_precise(scale4, f32x4::from_slice(neon, slots0));
        let u1 = f32x4::from_slice(neon, &dots1)
            .mul_add_precise(scale4, f32x4::from_slice(neon, slots1));
        if (u0.is_finite() & u1.is_finite()).all_true() {
            u0.store_slice(slots0);
            u1.store_slice(slots1);
        } else {
            // On the rare invalid block, preserve paired row-order stores.
            for ((dot0, dot1), (slot0, slot1)) in
                dots.into_iter().zip(slots0.iter_mut().zip(slots1))
            {
                let u0 = dot0.mul_add(scale, *slot0);
                let u1 = dot1.mul_add(scale, *slot1);
                if !u0.is_finite() || !u1.is_finite() {
                    return false;
                }
                *slot0 = u0;
                *slot1 = u1;
            }
        }
    }
    for (b_row, (slot0, slot1)) in row_tail.iter().zip(out0_tail.iter_mut().zip(out1_tail)) {
        let (dot0, dot1) = dot_pair(b_row);
        let u0 = dot0.mul_add(scale, *slot0);
        let u1 = dot1.mul_add(scale, *slot1);
        if !u0.is_finite() || !u1.is_finite() {
            return false;
        }
        *slot0 = u0;
        *slot1 = u1;
    }
    true
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
fn lora_multi_b_inplace_two_rank4<W: FastLoraWeight>(
    neon: Neon,
    b_weights: &[W],
    ranks0: &[f32],
    ranks1: &[f32],
    scale: f32,
    out0: &mut [f32],
    out1: &mut [f32],
) -> bool {
    let r0 = f32x4::from_slice(neon, ranks0);
    let r1 = f32x4::from_slice(neon, ranks1);
    let zero = f32x4::splat(neon, 0.0);
    lora_multi_b_inplace_two_pinned::<_, 4>(neon, b_weights, scale, out0, out1, |b_row| {
        let w = W::load_x4(neon, b_row);
        let acc0 = w.mul_add_precise(r0, zero);
        let acc1 = w.mul_add_precise(r1, zero);
        (reduce_acc_pair(acc0, zero), reduce_acc_pair(acc1, zero))
    })
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
fn lora_multi_b_inplace_two_rank8<W: FastLoraWeight>(
    neon: Neon,
    b_weights: &[W],
    ranks0: &[f32],
    ranks1: &[f32],
    scale: f32,
    out0: &mut [f32],
    out1: &mut [f32],
) -> bool {
    let r00 = f32x4::from_slice(neon, &ranks0[0..4]);
    let r01 = f32x4::from_slice(neon, &ranks0[4..8]);
    let r10 = f32x4::from_slice(neon, &ranks1[0..4]);
    let r11 = f32x4::from_slice(neon, &ranks1[4..8]);
    let zero = f32x4::splat(neon, 0.0);
    lora_multi_b_inplace_two_pinned::<_, 8>(neon, b_weights, scale, out0, out1, |b_row| {
        let (w0, w1) = W::load_x8(neon, b_row);
        let acc00 = w0.mul_add_precise(r00, zero);
        let acc01 = w1.mul_add_precise(r01, zero);
        let acc10 = w0.mul_add_precise(r10, zero);
        let acc11 = w1.mul_add_precise(r11, zero);
        (reduce_acc_pair(acc00, acc01), reduce_acc_pair(acc10, acc11))
    })
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
fn lora_multi_b_inplace_two_rank16<W: FastLoraWeight>(
    neon: Neon,
    b_weights: &[W],
    ranks0: &[f32],
    ranks1: &[f32],
    scale: f32,
    out0: &mut [f32],
    out1: &mut [f32],
) -> bool {
    let r00 = f32x4::from_slice(neon, &ranks0[0..4]);
    let r01 = f32x4::from_slice(neon, &ranks0[4..8]);
    let r02 = f32x4::from_slice(neon, &ranks0[8..12]);
    let r03 = f32x4::from_slice(neon, &ranks0[12..16]);
    let r10 = f32x4::from_slice(neon, &ranks1[0..4]);
    let r11 = f32x4::from_slice(neon, &ranks1[4..8]);
    let r12 = f32x4::from_slice(neon, &ranks1[8..12]);
    let r13 = f32x4::from_slice(neon, &ranks1[12..16]);
    let zero = f32x4::splat(neon, 0.0);

    lora_multi_b_inplace_two_pinned::<_, 16>(neon, b_weights, scale, out0, out1, |b_row| {
        let chunks = b_row.as_chunks::<8>().0;
        let (w0, w1) = W::load_x8(neon, &chunks[0]);
        let (w2, w3) = W::load_x8(neon, &chunks[1]);
        let acc00 = w2.mul_add_precise(r02, w0.mul_add_precise(r00, zero));
        let acc01 = w3.mul_add_precise(r03, w1.mul_add_precise(r01, zero));
        let acc10 = w2.mul_add_precise(r12, w0.mul_add_precise(r10, zero));
        let acc11 = w3.mul_add_precise(r13, w1.mul_add_precise(r11, zero));
        (reduce_acc_pair(acc00, acc01), reduce_acc_pair(acc10, acc11))
    })
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
fn lora_multi_b_inplace_two_rank32<W: FastLoraWeight>(
    neon: Neon,
    b_weights: &[W],
    ranks0: &[f32],
    ranks1: &[f32],
    scale: f32,
    out0: &mut [f32],
    out1: &mut [f32],
) -> bool {
    let r0 = load_rank32(neon, ranks0);
    let r1 = load_rank32(neon, ranks1);
    let zero = f32x4::splat(neon, 0.0);

    lora_multi_b_inplace_two_pinned::<_, 32>(neon, b_weights, scale, out0, out1, |b_row| {
        let chunks = b_row.as_chunks::<8>().0;
        let (w0, w1) = W::load_x8(neon, &chunks[0]);
        let mut acc00 = w0.mul_add_precise(r0[0], zero);
        let mut acc01 = w1.mul_add_precise(r0[1], zero);
        let mut acc10 = w0.mul_add_precise(r1[0], zero);
        let mut acc11 = w1.mul_add_precise(r1[1], zero);

        let (w2, w3) = W::load_x8(neon, &chunks[1]);
        acc00 = w2.mul_add_precise(r0[2], acc00);
        acc01 = w3.mul_add_precise(r0[3], acc01);
        acc10 = w2.mul_add_precise(r1[2], acc10);
        acc11 = w3.mul_add_precise(r1[3], acc11);

        let (w4, w5) = W::load_x8(neon, &chunks[2]);
        acc00 = w4.mul_add_precise(r0[4], acc00);
        acc01 = w5.mul_add_precise(r0[5], acc01);
        acc10 = w4.mul_add_precise(r1[4], acc10);
        acc11 = w5.mul_add_precise(r1[5], acc11);

        let (w6, w7) = W::load_x8(neon, &chunks[3]);
        acc00 = w6.mul_add_precise(r0[6], acc00);
        acc01 = w7.mul_add_precise(r0[7], acc01);
        acc10 = w6.mul_add_precise(r1[6], acc10);
        acc11 = w7.mul_add_precise(r1[7], acc11);

        (reduce_acc_pair(acc00, acc01), reduce_acc_pair(acc10, acc11))
    })
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
fn lora_multi_b_inplace_two_general<W: FastLoraWeight>(
    neon: Neon,
    b_weights: &[W],
    ranks0: &[f32],
    ranks1: &[f32],
    scale: f32,
    out0: &mut [f32],
    out1: &mut [f32],
) -> bool {
    let rank = ranks0.len();
    let (x0_chunks8, x0_rem8) = ranks0.as_chunks::<8>();
    let (x1_chunks8, x1_rem8) = ranks1.as_chunks::<8>();
    let (x0_chunks4, x0_tail) = x0_rem8.as_chunks::<4>();
    let (x1_chunks4, x1_tail) = x1_rem8.as_chunks::<4>();
    for (b_row, (slot0, slot1)) in b_weights
        .chunks_exact(rank)
        .zip(out0.iter_mut().zip(out1.iter_mut()))
    {
        let (w_chunks8, w_rem8) = b_row.as_chunks::<8>();
        let mut acc00 = f32x4::splat(neon, 0.0);
        let mut acc01 = f32x4::splat(neon, 0.0);
        let mut acc10 = f32x4::splat(neon, 0.0);
        let mut acc11 = f32x4::splat(neon, 0.0);
        for ((w8, x0_8), x1_8) in w_chunks8.iter().zip(x0_chunks8).zip(x1_chunks8) {
            let (w_lo, w_hi) = W::load_x8(neon, w8);
            acc00 = w_lo.mul_add_precise(f32x4::from_slice(neon, &x0_8[..4]), acc00);
            acc01 = w_hi.mul_add_precise(f32x4::from_slice(neon, &x0_8[4..]), acc01);
            acc10 = w_lo.mul_add_precise(f32x4::from_slice(neon, &x1_8[..4]), acc10);
            acc11 = w_hi.mul_add_precise(f32x4::from_slice(neon, &x1_8[4..]), acc11);
        }
        let (w_chunks4, w_tail) = w_rem8.as_chunks::<4>();
        if let (Some(w4), Some(x0_4), Some(x1_4)) =
            (w_chunks4.first(), x0_chunks4.first(), x1_chunks4.first())
        {
            let w = W::load_x4(neon, w4);
            acc00 = w.mul_add_precise(f32x4::from_slice(neon, x0_4), acc00);
            acc10 = w.mul_add_precise(f32x4::from_slice(neon, x1_4), acc10);
        }
        let mut d0 = reduce_acc_pair(acc00, acc01);
        let mut d1 = reduce_acc_pair(acc10, acc11);
        for ((&w, &x0), &x1) in w_tail.iter().zip(x0_tail).zip(x1_tail) {
            let wf = w.to_f32();
            d0 = wf.mul_add(x0, d0);
            d1 = wf.mul_add(x1, d1);
        }
        let u0 = d0.mul_add(scale, *slot0);
        let u1 = d1.mul_add(scale, *slot1);
        if !u0.is_finite() || !u1.is_finite() {
            return false;
        }
        *slot0 = u0;
        *slot1 = u1;
    }
    true
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
#[inline]
fn finish_inplace_four_quad(
    neon: Neon,
    dots: &[[f32; 4]; 4],
    scale: f32,
    slots: [&mut [f32; 4]; 4],
) -> bool {
    let [s0, s1, s2, s3] = slots;
    let scale4 = f32x4::splat(neon, scale);
    let d0 = [dots[0][0], dots[1][0], dots[2][0], dots[3][0]];
    let d1 = [dots[0][1], dots[1][1], dots[2][1], dots[3][1]];
    let d2 = [dots[0][2], dots[1][2], dots[2][2], dots[3][2]];
    let d3 = [dots[0][3], dots[1][3], dots[2][3], dots[3][3]];
    let u0 = f32x4::from_slice(neon, &d0).mul_add_precise(scale4, f32x4::from_slice(neon, s0));
    let u1 = f32x4::from_slice(neon, &d1).mul_add_precise(scale4, f32x4::from_slice(neon, s1));
    let u2 = f32x4::from_slice(neon, &d2).mul_add_precise(scale4, f32x4::from_slice(neon, s2));
    let u3 = f32x4::from_slice(neon, &d3).mul_add_precise(scale4, f32x4::from_slice(neon, s3));
    if (u0.is_finite() & u1.is_finite() & u2.is_finite() & u3.is_finite()).all_true() {
        u0.store_slice(s0);
        u1.store_slice(s1);
        u2.store_slice(s2);
        u3.store_slice(s3);
        return true;
    }
    for r in 0..4 {
        let row_u = [
            dots[r][0].mul_add(scale, s0[r]),
            dots[r][1].mul_add(scale, s1[r]),
            dots[r][2].mul_add(scale, s2[r]),
            dots[r][3].mul_add(scale, s3[r]),
        ];
        if !row_u.iter().all(|v| v.is_finite()) {
            return false;
        }
        s0[r] = row_u[0];
        s1[r] = row_u[1];
        s2[r] = row_u[2];
        s3[r] = row_u[3];
    }
    true
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
#[inline]
fn lora_multi_b_inplace_four_pinned<W: FastLoraWeight, const R: usize>(
    neon: Neon,
    b_weights: &[W],
    scale: f32,
    out_quad: &mut [Vec<f32>; 4],
    mut dot_quad: impl FnMut(&[W; R]) -> [f32; 4],
) -> bool {
    let (rows4, row_tail) = b_weights.as_chunks::<R>().0.as_chunks::<4>();
    let [out0, out1, out2, out3] = out_quad;
    let (out0_quads, out0_tail) = out0.as_chunks_mut::<4>();
    let (out1_quads, out1_tail) = out1.as_chunks_mut::<4>();
    let (out2_quads, out2_tail) = out2.as_chunks_mut::<4>();
    let (out3_quads, out3_tail) = out3.as_chunks_mut::<4>();
    for (rows, (((s0, s1), s2), s3)) in rows4.iter().zip(
        out0_quads
            .iter_mut()
            .zip(out1_quads.iter_mut())
            .zip(out2_quads.iter_mut())
            .zip(out3_quads.iter_mut()),
    ) {
        let dots = rows.each_ref().map(&mut dot_quad);
        if !finish_inplace_four_quad(neon, &dots, scale, [s0, s1, s2, s3]) {
            return false;
        }
    }
    for (b_row, (((s0, s1), s2), s3)) in row_tail.iter().zip(
        out0_tail
            .iter_mut()
            .zip(out1_tail.iter_mut())
            .zip(out2_tail.iter_mut())
            .zip(out3_tail.iter_mut()),
    ) {
        let dots = dot_quad(b_row);
        let row_u = [
            dots[0].mul_add(scale, *s0),
            dots[1].mul_add(scale, *s1),
            dots[2].mul_add(scale, *s2),
            dots[3].mul_add(scale, *s3),
        ];
        if !row_u.iter().all(|v| v.is_finite()) {
            return false;
        }
        *s0 = row_u[0];
        *s1 = row_u[1];
        *s2 = row_u[2];
        *s3 = row_u[3];
    }
    true
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
fn lora_multi_b_inplace_four_rank4<W: FastLoraWeight>(
    neon: Neon,
    b_weights: &[W],
    ranks4: [&[f32]; 4],
    scale: f32,
    out_quad: &mut [Vec<f32>; 4],
) -> bool {
    let r = ranks4.map(|rk| f32x4::from_slice(neon, rk));
    let zero = f32x4::splat(neon, 0.0);
    lora_multi_b_inplace_four_pinned::<_, 4>(neon, b_weights, scale, out_quad, |b_row| {
        let w = W::load_x4(neon, b_row);
        r.map(|rt| reduce_acc_pair(w.mul_add_precise(rt, zero), zero))
    })
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
fn lora_multi_b_inplace_four_rank8<W: FastLoraWeight>(
    neon: Neon,
    b_weights: &[W],
    ranks4: [&[f32]; 4],
    scale: f32,
    out_quad: &mut [Vec<f32>; 4],
) -> bool {
    let r_lo = ranks4.map(|rk| f32x4::from_slice(neon, &rk[0..4]));
    let r_hi = ranks4.map(|rk| f32x4::from_slice(neon, &rk[4..8]));
    let zero = f32x4::splat(neon, 0.0);
    lora_multi_b_inplace_four_pinned::<_, 8>(neon, b_weights, scale, out_quad, |b_row| {
        let (w0, w1) = W::load_x8(neon, b_row);
        std::array::from_fn(|t| {
            reduce_acc_pair(
                w0.mul_add_precise(r_lo[t], zero),
                w1.mul_add_precise(r_hi[t], zero),
            )
        })
    })
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
fn lora_multi_b_inplace_four_rank16<W: FastLoraWeight>(
    neon: Neon,
    b_weights: &[W],
    ranks4: [&[f32]; 4],
    scale: f32,
    out_quad: &mut [Vec<f32>; 4],
) -> bool {
    let r = ranks4.map(|rk| {
        [
            f32x4::from_slice(neon, &rk[0..4]),
            f32x4::from_slice(neon, &rk[4..8]),
            f32x4::from_slice(neon, &rk[8..12]),
            f32x4::from_slice(neon, &rk[12..16]),
        ]
    });
    let zero = f32x4::splat(neon, 0.0);
    lora_multi_b_inplace_four_pinned::<_, 16>(neon, b_weights, scale, out_quad, |b_row| {
        let chunks = b_row.as_chunks::<8>().0;
        let (w0, w1) = W::load_x8(neon, &chunks[0]);
        let (w2, w3) = W::load_x8(neon, &chunks[1]);
        std::array::from_fn(|t| {
            let acc0 = w2.mul_add_precise(r[t][2], w0.mul_add_precise(r[t][0], zero));
            let acc1 = w3.mul_add_precise(r[t][3], w1.mul_add_precise(r[t][1], zero));
            reduce_acc_pair(acc0, acc1)
        })
    })
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
fn lora_multi_b_inplace_four_rank32<W: FastLoraWeight>(
    neon: Neon,
    b_weights: &[W],
    ranks4: [&[f32]; 4],
    scale: f32,
    out_quad: &mut [Vec<f32>; 4],
) -> bool {
    let rank_chunks = ranks4.map(|rk| rk.as_chunks::<8>().0);
    let zero = f32x4::splat(neon, 0.0);
    lora_multi_b_inplace_four_pinned::<_, 32>(neon, b_weights, scale, out_quad, |b_row| {
        let chunks = b_row.as_chunks::<8>().0;
        let mut acc0 = [zero; 4];
        let mut acc1 = [zero; 4];
        for (c_idx, w_chunk) in chunks.iter().enumerate() {
            let (w_lo, w_hi) = W::load_x8(neon, w_chunk);
            for t in 0..4 {
                let x = &rank_chunks[t][c_idx];
                acc0[t] = w_lo.mul_add_precise(f32x4::from_slice(neon, &x[..4]), acc0[t]);
                acc1[t] = w_hi.mul_add_precise(f32x4::from_slice(neon, &x[4..]), acc1[t]);
            }
        }
        std::array::from_fn(|t| reduce_acc_pair(acc0[t], acc1[t]))
    })
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
#[inline]
fn dot_row_four_tokens_general<W: FastLoraWeight>(
    neon: Neon,
    b_row: &[W],
    ranks4: [&[f32]; 4],
) -> [f32; 4] {
    let (w_chunks8, w_rem8) = b_row.as_chunks::<8>();
    let x_chunks8 = ranks4.map(|rk| rk.as_chunks::<8>().0);
    let x_rem8 = ranks4.map(|rk| rk.as_chunks::<8>().1);
    let zero = f32x4::splat(neon, 0.0);
    let mut acc0 = [zero; 4];
    let mut acc1 = [zero; 4];
    for (idx, w8) in w_chunks8.iter().enumerate() {
        let (w_lo, w_hi) = W::load_x8(neon, w8);
        for t in 0..4 {
            let x8 = &x_chunks8[t][idx];
            acc0[t] = w_lo.mul_add_precise(f32x4::from_slice(neon, &x8[..4]), acc0[t]);
            acc1[t] = w_hi.mul_add_precise(f32x4::from_slice(neon, &x8[4..]), acc1[t]);
        }
    }
    let (w_chunks4, w_tail) = w_rem8.as_chunks::<4>();
    let x_chunks4 = x_rem8.map(|rem| rem.as_chunks::<4>().0);
    let x_tails = x_rem8.map(|rem| rem.as_chunks::<4>().1);
    if let Some(w4) = w_chunks4.first() {
        let w = W::load_x4(neon, w4);
        for t in 0..4 {
            acc0[t] = w.mul_add_precise(f32x4::from_slice(neon, &x_chunks4[t][0]), acc0[t]);
        }
    }
    let mut sums = std::array::from_fn(|t| reduce_acc_pair(acc0[t], acc1[t]));
    for (i, &w) in w_tail.iter().enumerate() {
        let wf = w.to_f32();
        for t in 0..4 {
            sums[t] = wf.mul_add(x_tails[t][i], sums[t]);
        }
    }
    sums
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
fn lora_multi_b_inplace_four_general<W: FastLoraWeight>(
    neon: Neon,
    b_weights: &[W],
    ranks4: [&[f32]; 4],
    scale: f32,
    out_quad: &mut [Vec<f32>; 4],
) -> bool {
    let rank = ranks4[0].len();
    let [out0, out1, out2, out3] = out_quad;
    let (out0_quads, out0_tail) = out0.as_chunks_mut::<4>();
    let (out1_quads, out1_tail) = out1.as_chunks_mut::<4>();
    let (out2_quads, out2_tail) = out2.as_chunks_mut::<4>();
    let (out3_quads, out3_tail) = out3.as_chunks_mut::<4>();
    let quad_weights_len = out0_quads.len() * 4 * rank;
    let (b_quads, b_tail) = b_weights.split_at(quad_weights_len);
    for (b_quad, (((s0, s1), s2), s3)) in b_quads.chunks_exact(4 * rank).zip(
        out0_quads
            .iter_mut()
            .zip(out1_quads.iter_mut())
            .zip(out2_quads.iter_mut())
            .zip(out3_quads.iter_mut()),
    ) {
        let (r0, rest) = b_quad.split_at(rank);
        let (r1, rest) = rest.split_at(rank);
        let (r2, r3) = rest.split_at(rank);
        let dots = [
            dot_row_four_tokens_general(neon, r0, ranks4),
            dot_row_four_tokens_general(neon, r1, ranks4),
            dot_row_four_tokens_general(neon, r2, ranks4),
            dot_row_four_tokens_general(neon, r3, ranks4),
        ];
        if !finish_inplace_four_quad(neon, &dots, scale, [s0, s1, s2, s3]) {
            return false;
        }
    }
    for (b_row, (((s0, s1), s2), s3)) in b_tail.chunks_exact(rank).zip(
        out0_tail
            .iter_mut()
            .zip(out1_tail.iter_mut())
            .zip(out2_tail.iter_mut())
            .zip(out3_tail.iter_mut()),
    ) {
        let dots = dot_row_four_tokens_general(neon, b_row, ranks4);
        let row_u = [
            dots[0].mul_add(scale, *s0),
            dots[1].mul_add(scale, *s1),
            dots[2].mul_add(scale, *s2),
            dots[3].mul_add(scale, *s3),
        ];
        if !row_u.iter().all(|v| v.is_finite()) {
            return false;
        }
        *s0 = row_u[0];
        *s1 = row_u[1];
        *s2 = row_u[2];
        *s3 = row_u[3];
    }
    true
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
#[inline]
fn finish_inplace_eight_quad(
    neon: Neon,
    dots: &[[f32; 8]; 4],
    scale: f32,
    slots: [&mut [f32; 4]; 8],
) -> bool {
    let scale4 = f32x4::splat(neon, scale);
    let updated: [f32x4<Neon>; 8] = std::array::from_fn(|t| {
        let dt = [dots[0][t], dots[1][t], dots[2][t], dots[3][t]];
        f32x4::from_slice(neon, &dt).mul_add_precise(scale4, f32x4::from_slice(neon, &slots[t][..]))
    });
    let mut all_finite = updated[0].is_finite();
    for vec in &updated[1..] {
        all_finite &= vec.is_finite();
    }
    if all_finite.all_true() {
        for (vec, slot) in updated.iter().zip(&mut slots) {
            vec.store_slice(*slot);
        }
        return true;
    }
    let [s0, s1, s2, s3, s4, s5, s6, s7] = slots;
    for (r, dot_row) in dots.iter().enumerate() {
        let row_u = [
            dot_row[0].mul_add(scale, s0[r]),
            dot_row[1].mul_add(scale, s1[r]),
            dot_row[2].mul_add(scale, s2[r]),
            dot_row[3].mul_add(scale, s3[r]),
            dot_row[4].mul_add(scale, s4[r]),
            dot_row[5].mul_add(scale, s5[r]),
            dot_row[6].mul_add(scale, s6[r]),
            dot_row[7].mul_add(scale, s7[r]),
        ];
        if !row_u.iter().all(|v| v.is_finite()) {
            return false;
        }
        s0[r] = row_u[0];
        s1[r] = row_u[1];
        s2[r] = row_u[2];
        s3[r] = row_u[3];
        s4[r] = row_u[4];
        s5[r] = row_u[5];
        s6[r] = row_u[6];
        s7[r] = row_u[7];
    }
    true
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
#[inline]
fn dot_row_eight_tokens_general<W: FastLoraWeight>(
    neon: Neon,
    b_row: &[W],
    ranks8: [&[f32]; 8],
) -> [f32; 8] {
    let (w_chunks8, w_rem8) = b_row.as_chunks::<8>();
    let x_chunks8 = ranks8.map(|rk| rk.as_chunks::<8>().0);
    let x_rem8 = ranks8.map(|rk| rk.as_chunks::<8>().1);
    let zero = f32x4::splat(neon, 0.0);
    let mut acc0 = [zero; 8];
    let mut acc1 = [zero; 8];
    for (idx, w8) in w_chunks8.iter().enumerate() {
        let (w_lo, w_hi) = W::load_x8(neon, w8);
        for t in 0..8 {
            let x8 = &x_chunks8[t][idx];
            acc0[t] = w_lo.mul_add_precise(f32x4::from_slice(neon, &x8[..4]), acc0[t]);
            acc1[t] = w_hi.mul_add_precise(f32x4::from_slice(neon, &x8[4..]), acc1[t]);
        }
    }
    let (w_chunks4, w_tail) = w_rem8.as_chunks::<4>();
    let x_chunks4 = x_rem8.map(|rem| rem.as_chunks::<4>().0);
    let x_tails = x_rem8.map(|rem| rem.as_chunks::<4>().1);
    if let Some(w4) = w_chunks4.first() {
        let w = W::load_x4(neon, w4);
        for t in 0..8 {
            acc0[t] = w.mul_add_precise(f32x4::from_slice(neon, &x_chunks4[t][0]), acc0[t]);
        }
    }
    let mut sums = std::array::from_fn(|t| reduce_acc_pair(acc0[t], acc1[t]));
    for (i, &w) in w_tail.iter().enumerate() {
        let wf = w.to_f32();
        for t in 0..8 {
            sums[t] = wf.mul_add(x_tails[t][i], sums[t]);
        }
    }
    sums
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
#[inline]
fn lora_multi_b_inplace_eight_pinned<W: FastLoraWeight, const R: usize>(
    neon: Neon,
    b_weights: &[W],
    scale: f32,
    out_oct: &mut [Vec<f32>; 8],
    mut dot_oct: impl FnMut(&[W; R]) -> [f32; 8],
) -> bool {
    let (rows4, row_tail) = b_weights.as_chunks::<R>().0.as_chunks::<4>();
    let [out0, out1, out2, out3, out4, out5, out6, out7] = out_oct;
    let (q0, t0) = out0.as_chunks_mut::<4>();
    let (q1, t1) = out1.as_chunks_mut::<4>();
    let (q2, t2) = out2.as_chunks_mut::<4>();
    let (q3, t3) = out3.as_chunks_mut::<4>();
    let (q4, t4) = out4.as_chunks_mut::<4>();
    let (q5, t5) = out5.as_chunks_mut::<4>();
    let (q6, t6) = out6.as_chunks_mut::<4>();
    let (q7, t7) = out7.as_chunks_mut::<4>();
    for (rows, (((((((s0, s1), s2), s3), s4), s5), s6), s7)) in rows4.iter().zip(
        q0.iter_mut()
            .zip(q1.iter_mut())
            .zip(q2.iter_mut())
            .zip(q3.iter_mut())
            .zip(q4.iter_mut())
            .zip(q5.iter_mut())
            .zip(q6.iter_mut())
            .zip(q7.iter_mut()),
    ) {
        let dots = rows.each_ref().map(&mut dot_oct);
        if !finish_inplace_eight_quad(neon, &dots, scale, [s0, s1, s2, s3, s4, s5, s6, s7]) {
            return false;
        }
    }
    for (b_row, (((((((s0, s1), s2), s3), s4), s5), s6), s7)) in row_tail.iter().zip(
        t0.iter_mut()
            .zip(t1.iter_mut())
            .zip(t2.iter_mut())
            .zip(t3.iter_mut())
            .zip(t4.iter_mut())
            .zip(t5.iter_mut())
            .zip(t6.iter_mut())
            .zip(t7.iter_mut()),
    ) {
        let dots = dot_oct(b_row);
        let slots = [s0, s1, s2, s3, s4, s5, s6, s7];
        let mut row_u = [0.0_f32; 8];
        for ((out_val, &dot), slot) in row_u.iter_mut().zip(&dots).zip(&slots) {
            let val = dot.mul_add(scale, **slot);
            if !val.is_finite() {
                return false;
            }
            *out_val = val;
        }
        for (slot, val) in slots.into_iter().zip(row_u) {
            *slot = val;
        }
    }
    true
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
fn lora_multi_b_inplace_eight_rank4<W: FastLoraWeight>(
    neon: Neon,
    b_weights: &[W],
    ranks8: [&[f32]; 8],
    scale: f32,
    out_oct: &mut [Vec<f32>; 8],
) -> bool {
    let r = ranks8.map(|rk| f32x4::from_slice(neon, rk));
    let zero = f32x4::splat(neon, 0.0);
    lora_multi_b_inplace_eight_pinned::<_, 4>(neon, b_weights, scale, out_oct, |b_row| {
        let w = W::load_x4(neon, b_row);
        r.map(|rt| reduce_acc_pair(w.mul_add_precise(rt, zero), zero))
    })
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
fn lora_multi_b_inplace_eight_rank8<W: FastLoraWeight>(
    neon: Neon,
    b_weights: &[W],
    ranks8: [&[f32]; 8],
    scale: f32,
    out_oct: &mut [Vec<f32>; 8],
) -> bool {
    let r_lo = ranks8.map(|rk| f32x4::from_slice(neon, &rk[0..4]));
    let r_hi = ranks8.map(|rk| f32x4::from_slice(neon, &rk[4..8]));
    let zero = f32x4::splat(neon, 0.0);
    lora_multi_b_inplace_eight_pinned::<_, 8>(neon, b_weights, scale, out_oct, |b_row| {
        let (w0, w1) = W::load_x8(neon, b_row);
        std::array::from_fn(|t| {
            reduce_acc_pair(
                w0.mul_add_precise(r_lo[t], zero),
                w1.mul_add_precise(r_hi[t], zero),
            )
        })
    })
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
fn lora_multi_b_inplace_eight_rank16<W: FastLoraWeight>(
    neon: Neon,
    b_weights: &[W],
    ranks8: [&[f32]; 8],
    scale: f32,
    out_oct: &mut [Vec<f32>; 8],
) -> bool {
    let zero = f32x4::splat(neon, 0.0);
    lora_multi_b_inplace_eight_pinned::<_, 16>(neon, b_weights, scale, out_oct, |b_row| {
        let chunks = b_row.as_chunks::<8>().0;
        let (w0, w1) = W::load_x8(neon, &chunks[0]);
        let (w2, w3) = W::load_x8(neon, &chunks[1]);
        std::array::from_fn(|t| {
            let rk = ranks8[t];
            let acc0 = w2.mul_add_precise(
                f32x4::from_slice(neon, &rk[8..12]),
                w0.mul_add_precise(f32x4::from_slice(neon, &rk[0..4]), zero),
            );
            let acc1 = w3.mul_add_precise(
                f32x4::from_slice(neon, &rk[12..16]),
                w1.mul_add_precise(f32x4::from_slice(neon, &rk[4..8]), zero),
            );
            reduce_acc_pair(acc0, acc1)
        })
    })
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
fn lora_multi_b_inplace_eight_rank32<W: FastLoraWeight>(
    neon: Neon,
    b_weights: &[W],
    ranks8: [&[f32]; 8],
    scale: f32,
    out_oct: &mut [Vec<f32>; 8],
) -> bool {
    let rank_chunks = ranks8.map(|rk| rk.as_chunks::<8>().0);
    let zero = f32x4::splat(neon, 0.0);
    lora_multi_b_inplace_eight_pinned::<_, 32>(neon, b_weights, scale, out_oct, |b_row| {
        let chunks = b_row.as_chunks::<8>().0;
        let mut acc0 = [zero; 8];
        let mut acc1 = [zero; 8];
        for (c_idx, w_chunk) in chunks.iter().enumerate() {
            let (w_lo, w_hi) = W::load_x8(neon, w_chunk);
            for t in 0..8 {
                let x = &rank_chunks[t][c_idx];
                acc0[t] = w_lo.mul_add_precise(f32x4::from_slice(neon, &x[..4]), acc0[t]);
                acc1[t] = w_hi.mul_add_precise(f32x4::from_slice(neon, &x[4..]), acc1[t]);
            }
        }
        std::array::from_fn(|t| reduce_acc_pair(acc0[t], acc1[t]))
    })
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
fn lora_multi_b_inplace_eight_general<W: FastLoraWeight>(
    neon: Neon,
    b_weights: &[W],
    ranks8: [&[f32]; 8],
    scale: f32,
    out_oct: &mut [Vec<f32>; 8],
) -> bool {
    let rank = ranks8[0].len();
    let [out0, out1, out2, out3, out4, out5, out6, out7] = out_oct;
    let (q0, t0) = out0.as_chunks_mut::<4>();
    let (q1, t1) = out1.as_chunks_mut::<4>();
    let (q2, t2) = out2.as_chunks_mut::<4>();
    let (q3, t3) = out3.as_chunks_mut::<4>();
    let (q4, t4) = out4.as_chunks_mut::<4>();
    let (q5, t5) = out5.as_chunks_mut::<4>();
    let (q6, t6) = out6.as_chunks_mut::<4>();
    let (q7, t7) = out7.as_chunks_mut::<4>();
    let quad_weights_len = q0.len() * 4 * rank;
    let (b_quads, b_tail) = b_weights.split_at(quad_weights_len);
    for (b_quad, (((((((s0, s1), s2), s3), s4), s5), s6), s7)) in b_quads.chunks_exact(4 * rank).zip(
        q0.iter_mut()
            .zip(q1.iter_mut())
            .zip(q2.iter_mut())
            .zip(q3.iter_mut())
            .zip(q4.iter_mut())
            .zip(q5.iter_mut())
            .zip(q6.iter_mut())
            .zip(q7.iter_mut()),
    ) {
        let (r0, rest) = b_quad.split_at(rank);
        let (r1, rest) = rest.split_at(rank);
        let (r2, r3) = rest.split_at(rank);
        let dots = [
            dot_row_eight_tokens_general(neon, r0, ranks8),
            dot_row_eight_tokens_general(neon, r1, ranks8),
            dot_row_eight_tokens_general(neon, r2, ranks8),
            dot_row_eight_tokens_general(neon, r3, ranks8),
        ];
        if !finish_inplace_eight_quad(neon, &dots, scale, [s0, s1, s2, s3, s4, s5, s6, s7]) {
            return false;
        }
    }
    for (b_row, (((((((s0, s1), s2), s3), s4), s5), s6), s7)) in b_tail.chunks_exact(rank).zip(
        t0.iter_mut()
            .zip(t1.iter_mut())
            .zip(t2.iter_mut())
            .zip(t3.iter_mut())
            .zip(t4.iter_mut())
            .zip(t5.iter_mut())
            .zip(t6.iter_mut())
            .zip(t7.iter_mut()),
    ) {
        let dots = dot_row_eight_tokens_general(neon, b_row, ranks8);
        let slots = [s0, s1, s2, s3, s4, s5, s6, s7];
        let mut row_u = [0.0_f32; 8];
        for ((out_val, &dot), slot) in row_u.iter_mut().zip(&dots).zip(&slots) {
            let val = dot.mul_add(scale, **slot);
            if !val.is_finite() {
                return false;
            }
            *out_val = val;
        }
        for (slot, val) in slots.into_iter().zip(row_u) {
            *slot = val;
        }
    }
    true
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
fn lora_multi_b_tokens_in_place_generic<W: FastLoraWeight>(
    b_weights: &[W],
    ranks: &[f32],
    rank: usize,
    scale: f32,
    outputs: &mut [Vec<f32>],
) -> Option<bool> {
    let neon = fearless_simd::Level::baseline().as_neon()?;
    let n_tokens = outputs.len();
    if rank == 0 || n_tokens == 0 || ranks.len() != n_tokens.saturating_mul(rank) {
        return Some(false);
    }
    let out_features = outputs[0].len();
    if b_weights.len() != out_features.saturating_mul(rank)
        || outputs.iter().any(|out| out.len() != out_features)
    {
        return Some(false);
    }
    let (tok_octs, tok_rem8) = outputs.as_chunks_mut::<8>();
    for (oct_idx, out_oct) in tok_octs.iter_mut().enumerate() {
        let base_t = oct_idx * 8;
        let ranks8: [&[f32]; 8] =
            std::array::from_fn(|t| &ranks[(base_t + t) * rank..(base_t + t + 1) * rank]);
        let ok = match rank {
            4 => lora_multi_b_inplace_eight_rank4(neon, b_weights, ranks8, scale, out_oct),
            8 => lora_multi_b_inplace_eight_rank8(neon, b_weights, ranks8, scale, out_oct),
            16 => lora_multi_b_inplace_eight_rank16(neon, b_weights, ranks8, scale, out_oct),
            32 => lora_multi_b_inplace_eight_rank32(neon, b_weights, ranks8, scale, out_oct),
            _ => lora_multi_b_inplace_eight_general(neon, b_weights, ranks8, scale, out_oct),
        };
        if !ok {
            return Some(false);
        }
    }
    let oct_base = tok_octs.len() * 8;
    let (tok_quads, tok_rem4) = tok_rem8.as_chunks_mut::<4>();
    for (quad_idx, out_quad) in tok_quads.iter_mut().enumerate() {
        let base_t = oct_base + quad_idx * 4;
        let ranks4 = [
            &ranks[base_t * rank..(base_t + 1) * rank],
            &ranks[(base_t + 1) * rank..(base_t + 2) * rank],
            &ranks[(base_t + 2) * rank..(base_t + 3) * rank],
            &ranks[(base_t + 3) * rank..(base_t + 4) * rank],
        ];
        let ok = match rank {
            4 => lora_multi_b_inplace_four_rank4(neon, b_weights, ranks4, scale, out_quad),
            8 => lora_multi_b_inplace_four_rank8(neon, b_weights, ranks4, scale, out_quad),
            16 => lora_multi_b_inplace_four_rank16(neon, b_weights, ranks4, scale, out_quad),
            32 => lora_multi_b_inplace_four_rank32(neon, b_weights, ranks4, scale, out_quad),
            _ => lora_multi_b_inplace_four_general(neon, b_weights, ranks4, scale, out_quad),
        };
        if !ok {
            return Some(false);
        }
    }
    let rem_base = oct_base + tok_quads.len() * 4;
    let (tok_pairs, tok_rem) = tok_rem4.as_chunks_mut::<2>();
    for (pair_idx, [out0, out1]) in tok_pairs.iter_mut().enumerate() {
        let base_t = rem_base + pair_idx * 2;
        let ranks0 = &ranks[base_t * rank..(base_t + 1) * rank];
        let ranks1 = &ranks[(base_t + 1) * rank..(base_t + 2) * rank];
        let ok = match rank {
            4 => lora_multi_b_inplace_two_rank4(neon, b_weights, ranks0, ranks1, scale, out0, out1),
            8 => lora_multi_b_inplace_two_rank8(neon, b_weights, ranks0, ranks1, scale, out0, out1),
            16 => {
                lora_multi_b_inplace_two_rank16(neon, b_weights, ranks0, ranks1, scale, out0, out1)
            }
            32 => {
                lora_multi_b_inplace_two_rank32(neon, b_weights, ranks0, ranks1, scale, out0, out1)
            }
            _ => {
                lora_multi_b_inplace_two_general(neon, b_weights, ranks0, ranks1, scale, out0, out1)
            }
        };
        if !ok {
            return Some(false);
        }
    }
    if let [last_out] = tok_rem {
        let last_ranks = &ranks[(rem_base + tok_pairs.len() * 2) * rank..];
        if !lora_multi_b_inplace_one(neon, b_weights, last_ranks, scale, last_out) {
            return Some(false);
        }
    }
    Some(true)
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
pub(super) fn lora_multi_b_f16(
    b_weights: &[u16],
    ranks: &[f32],
    scale: f32,
    base_output: &[f32],
    correction: &mut [f32],
) -> Option<bool> {
    lora_multi_b_generic(b_weights, ranks, scale, base_output, correction)
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
pub(super) fn lora_multi_b_f32(
    b_weights: &[f32],
    ranks: &[f32],
    scale: f32,
    base_output: &[f32],
    correction: &mut [f32],
) -> Option<bool> {
    lora_multi_b_generic(b_weights, ranks, scale, base_output, correction)
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
pub(super) fn lora_multi_b_tokens_in_place_f16(
    b_weights: &[u16],
    ranks: &[f32],
    rank: usize,
    scale: f32,
    outputs: &mut [Vec<f32>],
) -> Option<bool> {
    lora_multi_b_tokens_in_place_generic(b_weights, ranks, rank, scale, outputs)
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
pub(super) fn lora_multi_b_tokens_in_place_f32(
    b_weights: &[f32],
    ranks: &[f32],
    rank: usize,
    scale: f32,
    outputs: &mut [Vec<f32>],
) -> Option<bool> {
    lora_multi_b_tokens_in_place_generic(b_weights, ranks, rank, scale, outputs)
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
fn lora_multi_a_tokens_batch_generic<W: FastLoraWeight>(
    a_weights: &[W],
    in_features: usize,
    rank: usize,
    inputs: &[&[f32]],
    ranks_out: &mut [f32],
) -> Option<bool> {
    let neon = fearless_simd::Level::baseline().as_neon()?;
    let n_tokens = inputs.len();
    if in_features == 0
        || rank == 0
        || n_tokens == 0
        || a_weights.len() != rank.saturating_mul(in_features)
        || ranks_out.len() != n_tokens.saturating_mul(rank)
        || inputs.iter().any(|row| row.len() != in_features)
    {
        return Some(false);
    }
    let (in_octs, in_rem8) = inputs.as_chunks::<8>();
    for (oct_idx, inp8) in in_octs.iter().enumerate() {
        let base_t = oct_idx * 8;
        for (r, a_row) in a_weights.chunks_exact(in_features).enumerate() {
            let dots = dot_row_eight_tokens_general(neon, a_row, *inp8);
            for (t, val) in dots.into_iter().enumerate() {
                if !val.is_finite() {
                    return Some(false);
                }
                ranks_out[(base_t + t) * rank + r] = val;
            }
        }
    }
    let oct_base = in_octs.len() * 8;
    let (in_quads, in_rem4) = in_rem8.as_chunks::<4>();
    for (quad_idx, inp4) in in_quads.iter().enumerate() {
        let base_t = oct_base + quad_idx * 4;
        for (r, a_row) in a_weights.chunks_exact(in_features).enumerate() {
            let dots = dot_row_four_tokens_general(neon, a_row, *inp4);
            for (t, val) in dots.into_iter().enumerate() {
                if !val.is_finite() {
                    return Some(false);
                }
                ranks_out[(base_t + t) * rank + r] = val;
            }
        }
    }
    let rem_base = oct_base + in_quads.len() * 4;
    let (in_pairs, in_rem1) = in_rem4.as_chunks::<2>();
    for (pair_idx, &[inp0, inp1]) in in_pairs.iter().enumerate() {
        let base_t = rem_base + pair_idx * 2;
        for (r, a_row) in a_weights.chunks_exact(in_features).enumerate() {
            let d0 = dot_row_general(neon, a_row, inp0);
            let d1 = dot_row_general(neon, a_row, inp1);
            if !d0.is_finite() || !d1.is_finite() {
                return Some(false);
            }
            ranks_out[base_t * rank + r] = d0;
            ranks_out[(base_t + 1) * rank + r] = d1;
        }
    }
    if let [last_inp] = in_rem1 {
        let last_t = rem_base + in_pairs.len() * 2;
        for (r, a_row) in a_weights.chunks_exact(in_features).enumerate() {
            let val = dot_row_general(neon, a_row, last_inp);
            if !val.is_finite() {
                return Some(false);
            }
            ranks_out[last_t * rank + r] = val;
        }
    }
    Some(true)
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
fn lora_multi_b_sparse_tokens_neon<W: FastLoraWeight>(
    neon: Neon,
    b_weights: &[W],
    ranks: &[f32],
    rank: usize,
    scale: f32,
    row_indices: &[usize],
    outputs: &mut [Vec<f32>],
) -> bool {
    let out_features = outputs[0].len();
    if row_indices.iter().any(|&row| row >= out_features) {
        return false;
    }
    let (tok_octs, tok_rem8) = outputs.as_chunks_mut::<8>();
    for (oct_idx, out_oct) in tok_octs.iter_mut().enumerate() {
        let base_t = oct_idx * 8;
        let ranks8: [&[f32]; 8] =
            std::array::from_fn(|t| &ranks[(base_t + t) * rank..(base_t + t + 1) * rank]);
        for &row in row_indices {
            let b_row = &b_weights[row * rank..(row + 1) * rank];
            let dots = dot_row_eight_tokens_general(neon, b_row, ranks8);
            let mut row_u = [0.0_f32; 8];
            for ((out_val, &dot), token_out) in row_u.iter_mut().zip(&dots).zip(out_oct.iter()) {
                let val = dot.mul_add(scale, token_out[row]);
                if !val.is_finite() {
                    return false;
                }
                *out_val = val;
            }
            for (token_out, val) in out_oct.iter_mut().zip(row_u) {
                token_out[row] = val;
            }
        }
    }
    let oct_base = tok_octs.len() * 8;
    let (tok_quads, tok_rem4) = tok_rem8.as_chunks_mut::<4>();
    for (quad_idx, out_quad) in tok_quads.iter_mut().enumerate() {
        let base_t = oct_base + quad_idx * 4;
        let ranks4: [&[f32]; 4] =
            std::array::from_fn(|t| &ranks[(base_t + t) * rank..(base_t + t + 1) * rank]);
        for &row in row_indices {
            let b_row = &b_weights[row * rank..(row + 1) * rank];
            let dots = dot_row_four_tokens_general(neon, b_row, ranks4);
            let mut row_u = [0.0_f32; 4];
            for ((out_val, &dot), token_out) in row_u.iter_mut().zip(&dots).zip(out_quad.iter()) {
                let val = dot.mul_add(scale, token_out[row]);
                if !val.is_finite() {
                    return false;
                }
                *out_val = val;
            }
            for (token_out, val) in out_quad.iter_mut().zip(row_u) {
                token_out[row] = val;
            }
        }
    }
    let rem_base = oct_base + tok_quads.len() * 4;
    for (offset, token_out) in tok_rem4.iter_mut().enumerate() {
        let t = rem_base + offset;
        let rk = &ranks[t * rank..(t + 1) * rank];
        for &row in row_indices {
            let b_row = &b_weights[row * rank..(row + 1) * rank];
            let val = dot_row_general(neon, b_row, rk).mul_add(scale, token_out[row]);
            if !val.is_finite() {
                return false;
            }
            token_out[row] = val;
        }
    }
    true
}

#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "Scalar fallback for multi-token batched LoRA pending kernels.rs wiring; exercised by unit tests."
    )
)]
#[expect(
    clippy::too_many_arguments,
    reason = "Explicit slices for A, B, dimensions, scale, optional sparse rows, scratch, and outputs."
)]
fn apply_multi_rank_tokens_scalar<W: super::MultiLoraScalarWeight>(
    a_weights: &[W],
    b_weights: &[W],
    in_features: usize,
    rank: usize,
    scale: f32,
    inputs: &[&[f32]],
    row_indices: Option<&[usize]>,
    ranks_scratch: &mut [f32],
    outputs: &mut [Vec<f32>],
) -> bool {
    let n_tokens = inputs.len();
    if in_features == 0
        || rank == 0
        || n_tokens == 0
        || outputs.len() != n_tokens
        || !scale.is_finite()
        || a_weights.len() != rank.saturating_mul(in_features)
        || ranks_scratch.len() != n_tokens.saturating_mul(rank)
        || inputs.iter().any(|row| row.len() != in_features)
    {
        return false;
    }
    let out_features = outputs[0].len();
    if b_weights.len() != out_features.saturating_mul(rank)
        || outputs.iter().any(|out| out.len() != out_features)
    {
        return false;
    }
    if let Some(indices) = row_indices
        && indices.iter().any(|&row| row >= out_features)
    {
        return false;
    }
    for (t, inp) in inputs.iter().enumerate() {
        let rk_slice = &mut ranks_scratch[t * rank..(t + 1) * rank];
        for (r, slot) in rk_slice.iter_mut().enumerate() {
            let val =
                super::dot_multi_scalar(&a_weights[r * in_features..(r + 1) * in_features], inp);
            if !val.is_finite() {
                return false;
            }
            *slot = val;
        }
    }
    for (t, out) in outputs.iter_mut().enumerate() {
        let rk = &ranks_scratch[t * rank..(t + 1) * rank];
        match row_indices {
            Some(indices) => {
                for &row in indices {
                    let dot = super::dot_multi_scalar(&b_weights[row * rank..(row + 1) * rank], rk);
                    let updated = dot.mul_add(scale, out[row]);
                    if !updated.is_finite() {
                        return false;
                    }
                    out[row] = updated;
                }
            }
            None => {
                for (row, slot) in out.iter_mut().enumerate() {
                    let dot = super::dot_multi_scalar(&b_weights[row * rank..(row + 1) * rank], rk);
                    let updated = dot.mul_add(scale, *slot);
                    if !updated.is_finite() {
                        return false;
                    }
                    *slot = updated;
                }
            }
        }
    }
    true
}

/// Applies batched multi-token `A` and `B` F16 `LoRA` projections (8-token and
/// 4-token NEON batches streaming weight rows once, with exact 0-ULP scalar fallback).
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "Multi-token batched F16 LoRA entrypoint pending kernels.rs wiring; exercised by unit tests."
    )
)]
#[expect(
    clippy::too_many_arguments,
    reason = "Explicit slices for A, B, dimensions, scale, optional sparse rows, scratch, and outputs."
)]
pub(super) fn apply_multi_rank_tokens_f16(
    a_weights: &[u16],
    b_weights: &[u16],
    in_features: usize,
    rank: usize,
    scale: f32,
    inputs: &[&[f32]],
    row_indices: Option<&[usize]>,
    ranks_scratch: &mut [f32],
    outputs: &mut [Vec<f32>],
) -> bool {
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if scale.is_finite()
        && outputs.len() == inputs.len()
        && !inputs.is_empty()
        && let Some(neon) = fearless_simd::Level::baseline().as_neon()
        && let Some(a_ok) =
            lora_multi_a_tokens_batch_generic(a_weights, in_features, rank, inputs, ranks_scratch)
    {
        if !a_ok {
            return false;
        }
        return match row_indices {
            Some(indices) => lora_multi_b_sparse_tokens_neon(
                neon,
                b_weights,
                ranks_scratch,
                rank,
                scale,
                indices,
                outputs,
            ),
            None => lora_multi_b_tokens_in_place_generic(
                b_weights,
                ranks_scratch,
                rank,
                scale,
                outputs,
            )
            .unwrap_or(false),
        };
    }
    apply_multi_rank_tokens_scalar(
        a_weights,
        b_weights,
        in_features,
        rank,
        scale,
        inputs,
        row_indices,
        ranks_scratch,
        outputs,
    )
}

/// Applies batched multi-token `A` and `B` F32 `LoRA` projections (8-token and
/// 4-token NEON batches streaming weight rows once, with exact 0-ULP scalar fallback).
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "Multi-token batched F32 LoRA entrypoint pending kernels.rs wiring; exercised by unit tests."
    )
)]
#[expect(
    clippy::too_many_arguments,
    reason = "Explicit slices for A, B, dimensions, scale, optional sparse rows, scratch, and outputs."
)]
pub(super) fn apply_multi_rank_tokens_f32(
    a_weights: &[f32],
    b_weights: &[f32],
    in_features: usize,
    rank: usize,
    scale: f32,
    inputs: &[&[f32]],
    row_indices: Option<&[usize]>,
    ranks_scratch: &mut [f32],
    outputs: &mut [Vec<f32>],
) -> bool {
    #[cfg(all(
        feature = "experimental-neon",
        target_arch = "aarch64",
        target_os = "windows",
        target_env = "msvc",
        target_feature = "neon"
    ))]
    if scale.is_finite()
        && outputs.len() == inputs.len()
        && !inputs.is_empty()
        && let Some(neon) = fearless_simd::Level::baseline().as_neon()
        && let Some(a_ok) =
            lora_multi_a_tokens_batch_generic(a_weights, in_features, rank, inputs, ranks_scratch)
    {
        if !a_ok {
            return false;
        }
        return match row_indices {
            Some(indices) => lora_multi_b_sparse_tokens_neon(
                neon,
                b_weights,
                ranks_scratch,
                rank,
                scale,
                indices,
                outputs,
            ),
            None => lora_multi_b_tokens_in_place_generic(
                b_weights,
                ranks_scratch,
                rank,
                scale,
                outputs,
            )
            .unwrap_or(false),
        };
    }
    apply_multi_rank_tokens_scalar(
        a_weights,
        b_weights,
        in_features,
        rank,
        scale,
        inputs,
        row_indices,
        ranks_scratch,
        outputs,
    )
}

#[cfg(all(
    test,
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
mod tests {
    use super::*;

    fn next_u32(state: &mut u64) -> u32 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        u32::try_from(*state >> 32).unwrap_or(0)
    }

    fn sample_f32(state: &mut u64) -> f32 {
        let bits = next_u32(state);
        if bits.trailing_zeros() >= 5 {
            return if bits & 0x20 == 0 { 0.0 } else { -0.0 };
        }
        let low = u16::try_from(bits & 0xffff).unwrap_or(0);
        let signed = i16::from_ne_bytes(low.to_ne_bytes());
        f32::from(signed) / 4096.0
    }

    fn sample_f16_bits(state: &mut u64) -> u16 {
        let bits = next_u32(state);
        let sign = u16::try_from((bits >> 31) << 15).unwrap_or(0);
        let exp = u16::try_from(10 + (bits & 0x7)).unwrap_or(15);
        let mant = u16::try_from((bits >> 8) & 0x03ff).unwrap_or(0);
        match bits % 64 {
            0 => 0x0000,
            1 => 0x8000,
            2 => 0x0001,
            3 => 0x8001,
            _ => sign | (exp << 10) | mant,
        }
    }

    const TEST_RANKS: [usize; 9] = [1, 3, 4, 7, 8, 12, 16, 24, 32];
    const TEST_OUT_FEATURES: [usize; 5] = [1, 3, 4, 7, 13];
    const TEST_SCALES: [f32; 3] = [0.75_f32, -0.375_f32, 0.0_f32];

    #[test]
    fn lora_multi_b_decode_pinned_ranks_match_scalar_bit_exact() {
        let mut rng = 0x243f_6a88_85a3_08d3_u64;

        for &rank in &TEST_RANKS {
            for &out_features in &TEST_OUT_FEATURES {
                let b_f16: Vec<u16> = (0..out_features * rank)
                    .map(|_| sample_f16_bits(&mut rng))
                    .collect();
                let b_f32: Vec<f32> = (0..out_features * rank)
                    .map(|_| sample_f32(&mut rng))
                    .collect();

                for &scale in &TEST_SCALES {
                    let ranks_single: Vec<f32> = (0..rank).map(|_| sample_f32(&mut rng)).collect();
                    let base: Vec<f32> = (0..out_features).map(|_| sample_f32(&mut rng)).collect();

                    let mut expected_f16 = vec![0.0_f32; out_features];
                    let mut expected_f32 = vec![0.0_f32; out_features];
                    for row in 0..out_features {
                        let d16 = super::super::dot_multi_scalar(
                            &b_f16[row * rank..(row + 1) * rank],
                            &ranks_single,
                        );
                        expected_f16[row] = d16.mul_add(scale, base[row]);
                        let d32 = super::super::dot_multi_scalar(
                            &b_f32[row * rank..(row + 1) * rank],
                            &ranks_single,
                        );
                        expected_f32[row] = d32.mul_add(scale, base[row]);
                    }

                    let mut actual_f16 = vec![0.0_f32; out_features];
                    assert_eq!(
                        lora_multi_b_f16(&b_f16, &ranks_single, scale, &base, &mut actual_f16),
                        Some(true)
                    );
                    assert_eq!(
                        actual_f16.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        expected_f16.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "single-token f16 mismatch rank={rank} out_features={out_features} scale={scale}"
                    );

                    let mut actual_f32 = vec![0.0_f32; out_features];
                    assert_eq!(
                        lora_multi_b_f32(&b_f32, &ranks_single, scale, &base, &mut actual_f32),
                        Some(true)
                    );
                    assert_eq!(
                        actual_f32.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        expected_f32.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "single-token f32 mismatch rank={rank} out_features={out_features} scale={scale}"
                    );
                }
            }
        }
    }

    #[test]
    fn lora_multi_b_decode_quad_finish_preserves_zero_bits_and_late_rejection() {
        for rank in [4, 8, 13, 16, 32] {
            let weights = vec![0.0_f32; rank * 9];
            let weights_half = vec![0_u16; rank * 9];
            let input = vec![-0.0_f32; rank];
            let mut base = [0.0_f32, -0.0, 1.0, -1.0, -0.0, 0.0, 2.0, -2.0, -0.0];
            let mut actual = [f32::NAN; 9];
            for scale in [0.0_f32, -0.0, -1.0, 1.0] {
                let expected = base.map(|value| 0.0_f32.mul_add(scale, value).to_bits());
                assert_eq!(
                    lora_multi_b_f32(&weights, &input, scale, &base, &mut actual),
                    Some(true)
                );
                assert_eq!(actual.map(f32::to_bits), expected);
                assert_eq!(
                    lora_multi_b_f16(&weights_half, &input, scale, &base, &mut actual),
                    Some(true)
                );
                assert_eq!(actual.map(f32::to_bits), expected);
            }
            for row in [3, 7, 8] {
                let original = base[row];
                base[row] = f32::INFINITY;
                assert_eq!(
                    lora_multi_b_f32(&weights, &input, 1.0, &base, &mut actual),
                    Some(false)
                );
                assert_eq!(
                    lora_multi_b_f16(&weights_half, &input, 1.0, &base, &mut actual),
                    Some(false)
                );
                base[row] = original;
            }
        }
    }

    #[test]
    fn lora_multi_b_prefill_quad_finishing_preserves_invalid_row_prefix() {
        for rank in [4, 8, 16, 32] {
            for tokens in [1, 2, 3, 4, 5] {
                let mut weights = vec![1.0; 11 * rank];
                let ranks = vec![1.0; tokens * rank];
                // A late failure inside the second quad must publish neither
                // token's failing row, and no subsequent rows.
                weights[6 * rank + 1] = f32::INFINITY;
                let mut outputs = vec![vec![-0.0; 11]; tokens];
                assert_eq!(
                    lora_multi_b_tokens_in_place_f32(&weights, &ranks, rank, 1.0, &mut outputs),
                    Some(false)
                );
                let batch_limit = if tokens >= 4 { 4 } else { tokens.min(2) };
                for output in outputs.iter().take(batch_limit) {
                    for (index, value) in output.iter().enumerate() {
                        let expected = if index < 6 {
                            f32::from(u8::try_from(rank).unwrap_or(0))
                        } else {
                            -0.0
                        };
                        assert_eq!(value.to_bits(), expected.to_bits());
                    }
                }
                for untouched in outputs.iter().skip(batch_limit) {
                    assert!(
                        untouched
                            .iter()
                            .all(|x| x.to_bits() == (-0.0_f32).to_bits())
                    );
                }
            }
        }
    }

    #[test]
    fn lora_multi_b_prefill_pinned_ranks_match_scalar_bit_exact() {
        const TOKEN_COUNTS: [usize; 7] = [1, 2, 3, 4, 5, 8, 9];
        let mut rng = 0x9e37_79b9_7f4a_7c15_u64;

        for &rank in &TEST_RANKS {
            for &out_features in &TEST_OUT_FEATURES {
                let b_f16: Vec<u16> = (0..out_features * rank)
                    .map(|_| sample_f16_bits(&mut rng))
                    .collect();
                let b_f32: Vec<f32> = (0..out_features * rank)
                    .map(|_| sample_f32(&mut rng))
                    .collect();

                for &scale in &TEST_SCALES {
                    for &n_tokens in &TOKEN_COUNTS {
                        let ranks_tok: Vec<f32> =
                            (0..n_tokens * rank).map(|_| sample_f32(&mut rng)).collect();
                        let initial_outputs: Vec<Vec<f32>> = (0..n_tokens)
                            .map(|_| (0..out_features).map(|_| sample_f32(&mut rng)).collect())
                            .collect();

                        let mut exp_tok_f16 = initial_outputs.clone();
                        let mut exp_tok_f32 = initial_outputs.clone();
                        for (t, (out16, out32)) in exp_tok_f16
                            .iter_mut()
                            .zip(exp_tok_f32.iter_mut())
                            .enumerate()
                        {
                            let r_slice = &ranks_tok[t * rank..(t + 1) * rank];
                            for row in 0..out_features {
                                let d16 = super::super::dot_multi_scalar(
                                    &b_f16[row * rank..(row + 1) * rank],
                                    r_slice,
                                );
                                out16[row] = d16.mul_add(scale, out16[row]);
                                let d32 = super::super::dot_multi_scalar(
                                    &b_f32[row * rank..(row + 1) * rank],
                                    r_slice,
                                );
                                out32[row] = d32.mul_add(scale, out32[row]);
                            }
                        }

                        let mut act_tok_f16 = initial_outputs.clone();
                        assert_eq!(
                            lora_multi_b_tokens_in_place_f16(
                                &b_f16,
                                &ranks_tok,
                                rank,
                                scale,
                                &mut act_tok_f16,
                            ),
                            Some(true)
                        );
                        for t in 0..n_tokens {
                            assert_eq!(
                                act_tok_f16[t]
                                    .iter()
                                    .map(|v| v.to_bits())
                                    .collect::<Vec<_>>(),
                                exp_tok_f16[t]
                                    .iter()
                                    .map(|v| v.to_bits())
                                    .collect::<Vec<_>>(),
                                "multi-token f16 mismatch rank={rank} out_features={out_features} n_tokens={n_tokens} tok={t}"
                            );
                        }

                        let mut act_tok_f32 = initial_outputs;
                        assert_eq!(
                            lora_multi_b_tokens_in_place_f32(
                                &b_f32,
                                &ranks_tok,
                                rank,
                                scale,
                                &mut act_tok_f32,
                            ),
                            Some(true)
                        );
                        for t in 0..n_tokens {
                            assert_eq!(
                                act_tok_f32[t]
                                    .iter()
                                    .map(|v| v.to_bits())
                                    .collect::<Vec<_>>(),
                                exp_tok_f32[t]
                                    .iter()
                                    .map(|v| v.to_bits())
                                    .collect::<Vec<_>>(),
                                "multi-token f32 mismatch rank={rank} out_features={out_features} n_tokens={n_tokens} tok={t}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn lora_multi_b_eight_token_batch_rejects_nonfinite_with_row_prefix() {
        for rank in [4, 8, 13, 16, 32, 64] {
            for tokens in [8, 16] {
                let mut weights = vec![1.0_f32; 11 * rank];
                let ranks = vec![1.0_f32; tokens * rank];
                weights[6 * rank + 1] = f32::INFINITY;
                let mut outputs = vec![vec![-0.0_f32; 11]; tokens];
                assert_eq!(
                    lora_multi_b_tokens_in_place_f32(&weights, &ranks, rank, 1.0, &mut outputs),
                    Some(false)
                );
                let expected_prefix = f32::from(u8::try_from(rank).unwrap_or(0));
                for output in outputs.iter().take(8) {
                    for (index, value) in output.iter().enumerate() {
                        let expected = if index < 6 { expected_prefix } else { -0.0 };
                        assert_eq!(value.to_bits(), expected.to_bits());
                    }
                }
                for untouched in outputs.iter().skip(8) {
                    assert!(
                        untouched
                            .iter()
                            .all(|x| x.to_bits() == (-0.0_f32).to_bits())
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod batched_multi_rank_tests {
    use super::{
        apply_multi_rank_tokens_f16, apply_multi_rank_tokens_f32, apply_multi_rank_tokens_scalar,
    };

    fn next_u32(state: &mut u64) -> u32 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        u32::try_from(*state >> 32).unwrap_or(0)
    }

    fn sample_f32(state: &mut u64) -> f32 {
        let bits = next_u32(state);
        if bits.trailing_zeros() >= 5 {
            return if bits & 0x20 == 0 { 0.0 } else { -0.0 };
        }
        let low = u16::try_from(bits & 0xffff).unwrap_or(0);
        let signed = i16::from_ne_bytes(low.to_ne_bytes());
        f32::from(signed) / 4096.0
    }

    fn sample_f16_bits(state: &mut u64) -> u16 {
        let bits = next_u32(state);
        let sign = u16::try_from((bits >> 31) << 15).unwrap_or(0);
        let exp = u16::try_from(10 + (bits & 0x7)).unwrap_or(15);
        let mant = u16::try_from((bits >> 8) & 0x03ff).unwrap_or(0);
        match bits % 64 {
            0 => 0x0000,
            1 => 0x8000,
            2 => 0x0001,
            3 => 0x8001,
            _ => sign | (exp << 10) | mant,
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Exhaustive 0-ULP parity test across ranks 1..=64, token counts 1..=16, F16/F32, and dense/sparse."
    )]
    fn apply_multi_rank_tokens_matches_single_token_zero_ulp_all_ranks_and_shapes() {
        const TOKEN_COUNTS: [usize; 6] = [1, 2, 4, 7, 8, 16];
        const IN_FEATURES: usize = 19;
        const OUT_FEATURES: usize = 11;
        const SPARSE_ROWS: [usize; 5] = [0, 2, 5, 8, 10];
        let mut rng = 0xd1b5_4a32_d192_ed03_u64;

        for rank in 1..=64 {
            let a_f16: Vec<u16> = (0..rank * IN_FEATURES)
                .map(|_| sample_f16_bits(&mut rng))
                .collect();
            let b_f16: Vec<u16> = (0..OUT_FEATURES * rank)
                .map(|_| sample_f16_bits(&mut rng))
                .collect();
            let a_f32: Vec<f32> = (0..rank * IN_FEATURES)
                .map(|_| sample_f32(&mut rng))
                .collect();
            let b_f32: Vec<f32> = (0..OUT_FEATURES * rank)
                .map(|_| sample_f32(&mut rng))
                .collect();
            let scale = 0.625_f32;
            for &n_tokens in &TOKEN_COUNTS {
                let input_bufs: Vec<Vec<f32>> = (0..n_tokens)
                    .map(|_| (0..IN_FEATURES).map(|_| sample_f32(&mut rng)).collect())
                    .collect();
                let input_refs: Vec<&[f32]> = input_bufs.iter().map(Vec::as_slice).collect();
                let initial_out: Vec<Vec<f32>> = (0..n_tokens)
                    .map(|_| (0..OUT_FEATURES).map(|_| sample_f32(&mut rng)).collect())
                    .collect();
                for sparse in [false, true] {
                    let row_indices = sparse.then_some(SPARSE_ROWS.as_slice());

                    let mut exp_f16 = initial_out.clone();
                    let mut exp_ranks_f16 = vec![0.0_f32; n_tokens * rank];
                    assert!(apply_multi_rank_tokens_scalar(
                        &a_f16,
                        &b_f16,
                        IN_FEATURES,
                        rank,
                        scale,
                        &input_refs,
                        row_indices,
                        &mut exp_ranks_f16,
                        &mut exp_f16,
                    ));
                    let mut act_f16 = initial_out.clone();
                    let mut act_ranks_f16 = vec![0.0_f32; n_tokens * rank];
                    assert!(apply_multi_rank_tokens_f16(
                        &a_f16,
                        &b_f16,
                        IN_FEATURES,
                        rank,
                        scale,
                        &input_refs,
                        row_indices,
                        &mut act_ranks_f16,
                        &mut act_f16,
                    ));
                    assert_eq!(
                        act_f16
                            .iter()
                            .flatten()
                            .map(|v| v.to_bits())
                            .collect::<Vec<_>>(),
                        exp_f16
                            .iter()
                            .flatten()
                            .map(|v| v.to_bits())
                            .collect::<Vec<_>>(),
                        "f16 mismatch rank={rank} n_tokens={n_tokens} sparse={sparse}"
                    );

                    let mut exp_f32 = initial_out.clone();
                    let mut exp_ranks_f32 = vec![0.0_f32; n_tokens * rank];
                    assert!(apply_multi_rank_tokens_scalar(
                        &a_f32,
                        &b_f32,
                        IN_FEATURES,
                        rank,
                        scale,
                        &input_refs,
                        row_indices,
                        &mut exp_ranks_f32,
                        &mut exp_f32,
                    ));
                    let mut act_f32 = initial_out.clone();
                    let mut act_ranks_f32 = vec![0.0_f32; n_tokens * rank];
                    assert!(apply_multi_rank_tokens_f32(
                        &a_f32,
                        &b_f32,
                        IN_FEATURES,
                        rank,
                        scale,
                        &input_refs,
                        row_indices,
                        &mut act_ranks_f32,
                        &mut act_f32,
                    ));
                    assert_eq!(
                        act_f32
                            .iter()
                            .flatten()
                            .map(|v| v.to_bits())
                            .collect::<Vec<_>>(),
                        exp_f32
                            .iter()
                            .flatten()
                            .map(|v| v.to_bits())
                            .collect::<Vec<_>>(),
                        "f32 mismatch rank={rank} n_tokens={n_tokens} sparse={sparse}"
                    );
                }
            }
        }
    }
}
