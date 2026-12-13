use super::*;

fn tensor(columns: usize, rows: usize, symbol: u8) -> Tensor {
    let mut block = [symbol; 34];
    block[..2].copy_from_slice(&0x3555_u16.to_le_bytes());
    Tensor {
        name: format!("sibling-{rows}"),
        dimensions: vec![columns, rows],
        kind: PQ2,
        data: Arc::<[u8]>::from(block.repeat(columns / 128 * rows)).into(),
    }
}

fn q8_tensor(kind: u32, columns: usize, rows: usize, symbol: u8) -> Result<Tensor> {
    let mut tensor = tensor(columns, rows, symbol);
    if kind == PTQ1 {
        let mut data = Vec::new();
        for block in tensor.data.as_chunks::<34>().0 {
            data.extend_from_slice(&bonsai_ternary::pack_ptq(block)?);
        }
        tensor.kind = PTQ1;
        tensor.data = Arc::<[u8]>::from(data).into();
    }
    Ok(tensor)
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

#[cfg(all(
    feature = "experimental-neon",
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc",
    target_feature = "neon"
))]
#[test]
fn short_first_pq2_sibling_keeps_later_neon_tiles_eligible() -> Result<()> {
    let short = tensor(256, 3, 0x19);
    let inputs = vec![vec![1.0; 256]; 9];
    for rows in [3, 4, 8, 13] {
        let sibling = tensor(256, rows, 0xe4);
        for reuse in [false, true] {
            let mut tile = ProjectionTile::with_backend(MatvecBackend::Auto);
            #[cfg(feature = "parallel-rows")]
            tile.set_row_parallelism(RowParallelism::new(4)?);
            let mut a = vec![Vec::new(); inputs.len()];
            let mut b = a.clone();
            if reuse {
                tile.project(&short, &inputs, &mut a, true, &|| Ok(()))?;
            }
            tile.project_siblings_with_previous(
                reuse.then_some(&short),
                &[&short, &sibling],
                &inputs,
                &mut [&mut a, &mut b],
                true,
                &|| Ok(()),
            )?;
            for scratch in &tile.preparations {
                assert_eq!(scratch.preparation_count(), 1);
                assert_eq!(scratch.pq2_consumption.len(), if rows >= 4 { 2 } else { 0 });
            }
            assert_eq!(
                tile.pq2_panels_valid,
                rows >= 8
                    && bonsai_neon_dot::Pq2Dotprod::detect()
                        .is_some_and(bonsai_neon_dot::Pq2Dotprod::has_i8mm)
            );
            let mut scalar = MatvecScratch::with_pinned_backend(MatvecBackend::Scalar);
            let mut expected = Vec::new();
            matvec_into(&sibling, &inputs[0], &mut expected, &mut scalar)?;
            for output in b {
                assert_eq!(bits(&output), bits(&expected));
            }
        }
    }
    Ok(())
}

fn bf16_tensor(columns: usize, rows: usize) -> Tensor {
    let data: Vec<u8> = [0x3f80_u16, 0xc000, 0x8000, 0x0080, 0x3eaa, 0x4000, 0x0001]
        .into_iter()
        .cycle()
        .take(columns * rows)
        .flat_map(u16::to_le_bytes)
        .collect();
    Tensor {
        name: format!("bf16-sibling-{rows}"),
        dimensions: vec![columns, rows],
        kind: BF16,
        data: Arc::<[u8]>::from(data).into(),
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Keep the independent scalar oracle, scoped reuse, late failure and recovery controls together."
)]
fn tiled_bf16_siblings_match_scalar_reuse_and_clear_late_failure() -> Result<()> {
    let workers = if cfg!(feature = "parallel-rows") {
        4
    } else {
        1
    };
    for columns in [20, 256] {
        let tensors = [
            bf16_tensor(columns, 17),
            bf16_tensor(columns, 9),
            bf16_tensor(columns, 3),
        ];
        let inputs: Vec<Vec<f32>> = (0..9)
            .map(|token| {
                (0..columns)
                    .map(|index| [1.5, -128.0, 0.0, -0.0, 63.5, -3.25][(index + token) % 6])
                    .collect()
            })
            .collect();
        for backend in [MatvecBackend::Scalar, MatvecBackend::Auto] {
            for pinned in [false, true] {
                let mut tile = ProjectionTile::with_backend(backend);
                tile.set_row_parallelism(RowParallelism::new(workers)?);
                let mut outputs: [Vec<Vec<f32>>; 3] =
                    std::array::from_fn(|_| vec![Vec::new(); inputs.len()]);
                for previous in [None, Some(&tensors[2])] {
                    let [a, b, c] = &mut outputs;
                    tile.project_siblings_with_previous(
                        previous,
                        &tensors.each_ref(),
                        &inputs,
                        &mut [a, b, c],
                        pinned,
                        &|| Ok(()),
                    )?;
                    for (tensor, group) in tensors.iter().zip(&outputs) {
                        for (input, output) in inputs.iter().zip(group) {
                            let mut scratch = MatvecScratch::with_backend(MatvecBackend::Scalar);
                            let mut expected = Vec::new();
                            matvec_into(tensor, input, &mut expected, &mut scratch)?;
                            assert_eq!(bits(output), bits(&expected));
                        }
                    }
                }
                assert!(
                    tile.preparations
                        .iter()
                        .all(|scratch| scratch.preparation_count() == 1)
                );
                assert_eq!(tile.packed_projections, 0);
                assert_eq!(tile.decoded_blocks, 0);
                let expected: Vec<Vec<Vec<u32>>> = outputs
                    .iter()
                    .map(|group| group.iter().map(|row| bits(row)).collect())
                    .collect();
                let mut failing = bf16_tensor(columns, 3);
                let mut data = failing.data.to_vec();
                let end = data.len();
                data[end - 2..].copy_from_slice(&0x7f80_u16.to_le_bytes());
                failing.data = Arc::<[u8]>::from(data).into();
                let [a, b, c] = &mut outputs;
                assert!(
                    tile.project_siblings_with_previous(
                        None,
                        &[&tensors[0], &tensors[1], &failing],
                        &inputs,
                        &mut [a, b, c],
                        pinned,
                        &|| Ok(()),
                    )
                    .is_err()
                );
                assert!(outputs.iter().flatten().all(Vec::is_empty));
                let [a, b, c] = &mut outputs;
                tile.project_siblings_with_previous(
                    None,
                    &tensors.each_ref(),
                    &inputs,
                    &mut [a, b, c],
                    pinned,
                    &|| Ok(()),
                )?;
                let recovered: Vec<Vec<Vec<u32>>> = outputs
                    .iter()
                    .map(|group| group.iter().map(|row| bits(row)).collect())
                    .collect();
                assert_eq!(recovered, expected);
                let [a, b, c] = &mut outputs;
                assert!(
                    tile.project_siblings_with_previous(
                        None,
                        &tensors.each_ref(),
                        &inputs,
                        &mut [a, b, c],
                        pinned,
                        &|| Err(invalid("cancel BF16 siblings")),
                    )
                    .is_err()
                );
                assert!(outputs.iter().flatten().all(Vec::is_empty));
            }
        }
        let wrong_width = bf16_tensor(columns + 1, 5);
        let packed = tensor(256, 5, 0xe4);
        assert!(!ProjectionTile::supports_siblings(&[
            &tensors[0],
            &wrong_width
        ]));
        assert!(!ProjectionTile::supports_siblings(&[&tensors[0], &packed]));
    }
    Ok(())
}

#[test]
fn x1_tiled_cpu_siblings_match_independent_matvec_and_clear_late_failure() -> Result<()> {
    let workers = if cfg!(feature = "parallel-rows") {
        4
    } else {
        1
    };
    for columns in [256, 512] {
        let tensors = [
            tensor(columns, 13, 0xe4),
            tensor(columns, 9, 0x1b),
            tensor(columns, 5, 0x72),
        ];
        let inputs: Vec<Vec<f32>> = (0..9)
            .map(|token| {
                (0..columns)
                    .map(|index| [1.5, -128.0, 0.0, -0.0, 63.5, -3.25][(index + token) % 6])
                    .collect()
            })
            .collect();
        for backend in [MatvecBackend::Scalar, MatvecBackend::Auto] {
            for pinned in [false, true] {
                let mut tile = ProjectionTile::with_backend(backend);
                tile.set_row_parallelism(RowParallelism::new(workers)?);
                // Exercise growing, same-sized and shrinking reused outputs.
                let mut outputs: [Vec<Vec<f32>>; 3] =
                    [1, 9, 13].map(|rows| vec![vec![f32::NAN; rows]; inputs.len()]);
                let [a, b, c] = &mut outputs;
                tile.project_siblings_with_previous(
                    None,
                    &tensors.each_ref(),
                    &inputs,
                    &mut [a, b, c],
                    pinned,
                    &|| Ok(()),
                )?;
                assert_eq!(tile.packed_projections, 3);
                assert_eq!(tile.decoded_blocks, u64::try_from(columns / 128 * 27)?);
                for (tensor, group) in tensors.iter().zip(&outputs) {
                    for (input, output) in inputs.iter().zip(group) {
                        let mut scratch = if pinned {
                            MatvecScratch::with_pinned_backend(MatvecBackend::Scalar)
                        } else {
                            MatvecScratch::with_backend(MatvecBackend::Scalar)
                        };
                        let mut expected = Vec::new();
                        matvec_into(tensor, input, &mut expected, &mut scratch)?;
                        assert_eq!(bits(output), bits(&expected));
                    }
                }
                let mut failing = tensor(columns, 5, 0x72);
                let mut data = failing.data.to_vec();
                let last_scale = data.len() - 34;
                data[last_scale..last_scale + 2].copy_from_slice(&0x7c00_u16.to_le_bytes());
                failing.data = Arc::<[u8]>::from(data).into();
                let [a, b, c] = &mut outputs;
                assert!(
                    tile.project_siblings_with_previous(
                        None,
                        &[&tensors[0], &tensors[1], &failing],
                        &inputs,
                        &mut [a, b, c],
                        pinned,
                        &|| Ok(()),
                    )
                    .is_err()
                );
                assert!(outputs.iter().flatten().all(Vec::is_empty));
                let [a, b, c] = &mut outputs;
                assert!(
                    tile.project_siblings_with_previous(
                        None,
                        &tensors.each_ref(),
                        &inputs,
                        &mut [a, b, c],
                        pinned,
                        &|| Err(invalid("cancel siblings")),
                    )
                    .is_err()
                );
                assert!(outputs.iter().flatten().all(Vec::is_empty));
            }
        }
        let odd = tensor(384, 5, 0x72);
        assert!(!ProjectionTile::supports_siblings(&[&tensors[0], &odd]));
        let mut tile = ProjectionTile::default();
        let mut a = vec![vec![1.0]; inputs.len()];
        let mut b = a.clone();
        assert!(
            tile.project_siblings_with_previous(
                None,
                &[&tensors[0], &odd],
                &inputs,
                &mut [&mut a, &mut b],
                true,
                &|| Ok(()),
            )
            .is_err()
        );
        assert!(a.iter().chain(&b).all(Vec::is_empty));
    }
    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Keep Q8_0 sibling scalar parity, scoped preparation, late failure and recovery in one control."
)]
fn tiled_q8_siblings_preserve_pinned_lanes_reuse_and_failure_atomicity() -> Result<()> {
    let workers = if cfg!(feature = "parallel-rows") {
        4
    } else {
        1
    };
    for (kind, columns) in [
        (PQ2, 128),
        (PQ2, 256),
        (PQ2, 384),
        (PQ2, 512),
        (PTQ1, 256),
        (PTQ1, 384),
    ] {
        let tensors = [
            q8_tensor(kind, columns, 3, 0x66)?,
            q8_tensor(kind, columns, 9, 0x19)?,
            q8_tensor(kind, columns, 13, 0x44)?,
        ];
        assert!(ProjectionTile::supports_siblings(&tensors.each_ref()));
        for count in [1, 8, 9, 16, 17, 32] {
            let inputs: Vec<Vec<f32>> = (0..count)
                .map(|token| {
                    (0..columns)
                        .map(|index| [1.5, -128.0, 0.0, -0.0, 63.5, -3.25][(index + token) % 6])
                        .collect()
                })
                .collect();
            for backend in [MatvecBackend::Scalar, MatvecBackend::Auto] {
                for pinned in [false, true] {
                    let mut tile = ProjectionTile::with_backend(backend);
                    tile.set_row_parallelism(RowParallelism::new(workers)?);
                    let mut outputs: [Vec<Vec<f32>>; 3] =
                        std::array::from_fn(|_| vec![Vec::new(); count]);
                    for previous in [None, Some(&tensors[2])] {
                        let [a, b, c] = &mut outputs;
                        tile.project_siblings_with_previous(
                            previous,
                            &tensors.each_ref(),
                            &inputs,
                            &mut [a, b, c],
                            pinned,
                            &|| Ok(()),
                        )?;
                        for (tensor, group) in tensors.iter().zip(&outputs) {
                            for (input, output) in inputs.iter().zip(group) {
                                let mut scratch = if pinned {
                                    MatvecScratch::with_pinned_backend(MatvecBackend::Scalar)
                                } else {
                                    MatvecScratch::with_backend(MatvecBackend::Scalar)
                                };
                                let mut expected = Vec::new();
                                matvec_into(tensor, input, &mut expected, &mut scratch)?;
                                assert_eq!(bits(output), bits(&expected));
                            }
                        }
                    }
                    assert!(
                        tile.preparations
                            .iter()
                            .all(|scratch| scratch.preparation_count() == 1)
                    );
                    let expected: Vec<Vec<Vec<u32>>> = outputs
                        .iter()
                        .map(|group| group.iter().map(|row| bits(row)).collect())
                        .collect();
                    let mut failing = tensors[2].clone();
                    let mut data = failing.data.to_vec();
                    let scale = if kind == PTQ1 {
                        data.len() - 2
                    } else {
                        data.len() - 34
                    };
                    data[scale..scale + 2].copy_from_slice(&0x7c00_u16.to_le_bytes());
                    failing.data = Arc::<[u8]>::from(data).into();
                    let [a, b, c] = &mut outputs;
                    assert!(
                        tile.project_siblings_with_previous(
                            None,
                            &[&tensors[0], &tensors[1], &failing],
                            &inputs,
                            &mut [a, b, c],
                            pinned,
                            &|| Ok(()),
                        )
                        .is_err()
                    );
                    assert!(outputs.iter().flatten().all(Vec::is_empty));
                    let [a, b, c] = &mut outputs;
                    tile.project_siblings_with_previous(
                        None,
                        &tensors.each_ref(),
                        &inputs,
                        &mut [a, b, c],
                        pinned,
                        &|| Ok(()),
                    )?;
                    let recovered: Vec<Vec<Vec<u32>>> = outputs
                        .iter()
                        .map(|group| group.iter().map(|row| bits(row)).collect())
                        .collect();
                    assert_eq!(recovered, expected);
                    let [a, b, c] = &mut outputs;
                    assert!(
                        tile.project_siblings_with_previous(
                            None,
                            &tensors.each_ref(),
                            &inputs,
                            &mut [a, b, c],
                            pinned,
                            &|| Err(invalid("cancel Q8_0 siblings")),
                        )
                        .is_err()
                    );
                    assert!(outputs.iter().flatten().all(Vec::is_empty));
                }
            }
        }
    }
    Ok(())
}
