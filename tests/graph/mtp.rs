use super::*;

fn row_bits(row: &[f32]) -> Vec<u32> {
    row.iter().map(|value| value.to_bits()).collect()
}

#[test]
fn mtp_pre_head_capture_matches_normalized_identity_head_and_committed_state() -> Result<()> {
    let mut target = Qwen35::new(hybrid_fixture(), 16)?;
    let mut plain = Qwen35::new(hybrid_fixture(), 16)?;
    target.set_last_layer_prefill_narrowing(true);
    let mut hidden = Vec::new();
    let mut logits = Vec::new();
    for (position, token) in [0, 1, 1, 0].into_iter().enumerate() {
        // The fixture's embedding width and vocabulary coincide and its
        // output head is an identity matrix, so the independent ordinary
        // evaluation exposes the normalized row without reading scratch.
        let expected = row_bits(&plain.evaluate(token)?);
        let output = position.is_multiple_of(2).then_some(&mut logits);
        target.evaluate_with_pre_head_into(token, &mut hidden, output)?;
        assert_eq!(row_bits(&hidden), expected);
        if position.is_multiple_of(2) {
            assert_eq!(row_bits(&logits), expected);
        }
        assert_eq!(target.state_memory()?.position, position + 1);
        assert_eq!(graph_bits(&target)?, graph_bits(&plain)?);
    }
    let saved = target.checkpoint()?;
    target.evaluate_with_pre_head_into(0, &mut hidden, None)?;
    let expected = row_bits(&hidden);
    let expected_state = graph_bits(&target)?;
    target.restore(&saved)?;
    target.evaluate_with_pre_head_into(0, &mut hidden, None)?;
    assert_eq!(row_bits(&hidden), expected);
    assert_eq!(graph_bits(&target)?, expected_state);
    Ok(())
}

#[test]
fn mtp_pre_head_does_not_publish_rows_for_failed_evaluations() -> Result<()> {
    let mut model = hybrid_fixture();
    model.tensors.insert(
        "output.weight".to_owned(),
        weight("output.weight", &[2, 2], &[f32::MAX; 4]),
    );
    let mut target = Qwen35::new(model, 1)?;
    let mut hidden = vec![42.0];
    let mut logits = vec![42.0];
    let initial = graph_bits(&target)?;
    assert!(
        target
            .evaluate_with_pre_head_into(0, &mut hidden, Some(&mut logits))
            .is_err()
    );
    assert!(hidden.is_empty() && logits.is_empty());
    assert_eq!(target.state_memory()?.position, 0);
    assert_eq!(graph_bits(&target)?, initial);
    // With output projection disabled the same finite target hidden row can
    // be produced and committed; the broken LM head is deliberately not run.
    target.evaluate_with_pre_head_into(0, &mut hidden, None)?;
    assert_eq!(hidden.len(), 2);
    assert!(hidden.iter().all(|value| value.is_finite()));
    let committed = graph_bits(&target)?;
    logits.push(42.0);
    // Exhausted context, even for a valid token, cannot return a stale row.
    assert!(
        target
            .evaluate_with_pre_head_into(1, &mut hidden, Some(&mut logits))
            .is_err()
    );
    assert!(hidden.is_empty() && logits.is_empty());
    assert_eq!(target.state_memory()?.position, 1);
    assert_eq!(graph_bits(&target)?, committed);
    Ok(())
}
