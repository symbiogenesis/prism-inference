//! Clean-room safe Rust GGML operation reference for PQ2 matmul and PTQ1 decode.
//!
//! Independently implements IEEE-754 binary16 scale decoding, per-32 `Q8_0`
//! activation quantization, `PQ2_0` 2-bit ternary block matmul, and `PTQ1_0`
//! base-3 trit decoding without importing `bonsai_prism_runtime`,
//! `bonsai_ternary`, `bonsai_gguf`, or invoking any external native bridge.

use serde_json::{Value, json};

use super::engine::{Output, Pq2Input, Request};
use super::{PQ2_ID, PTQ1_ID, Result, invalid};

pub(super) const IDS: [&str; 2] = [PQ2_ID, PTQ1_ID];

const PQ2_SOURCE_SHA256: &str = "5f8a346808b1cf6a77defc022d210023bad0d0dbb00f3a5c4f2ac9ec1c70db92";
const PTQ1_SOURCE_SHA256: &str = "3147d23eb3177a57dcd4c40ef87351f572c512a3bac4a5c15405ad611750f17d";

const BLOCK_ELEMENTS: usize = 128;
const PQ2_BLOCK_BYTES: usize = 34;
const Q8_SUBBLOCK_SIZE: usize = 32;
const Q8_SUBBLOCKS: usize = BLOCK_ELEMENTS / Q8_SUBBLOCK_SIZE;

fn decode_f16(bytes: [u8; 2]) -> Result<f32> {
    let bits = u16::from_le_bytes(bytes);
    let exponent = i32::from((bits >> 10) & 31);
    if exponent == 31 {
        return Err(invalid("nonfinite binary16 scale"));
    }
    let fraction = f32::from(bits & 1023);
    let magnitude = if exponent == 0 {
        fraction * 2.0_f32.powi(-24)
    } else {
        (1.0 + fraction / 1024.0) * 2.0_f32.powi(exponent - 15)
    };
    Ok(if bits & 0x8000 == 0 {
        magnitude
    } else {
        -magnitude
    })
}

#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "Q8_0 activation quantization rounds scaled f32 values to signed 8-bit integers."
)]
fn quantize_q8_column(column: &[f32]) -> Vec<(f32, [i8; Q8_SUBBLOCK_SIZE])> {
    let chunks = column.as_chunks::<Q8_SUBBLOCK_SIZE>().0;
    let mut blocks = Vec::with_capacity(chunks.len());
    for slice in chunks {
        let max_abs = slice.iter().fold(0.0_f32, |acc, &x| acc.max(x.abs()));
        let scale = max_abs / 127.0_f32;
        let inv_scale = if max_abs == 0.0 {
            0.0
        } else {
            127.0_f32 / max_abs
        };
        let mut quantized = [0_i8; Q8_SUBBLOCK_SIZE];
        for (dst, &src) in quantized.iter_mut().zip(slice) {
            *dst = (src * inv_scale).round_ties_even().clamp(-127.0, 127.0) as i8;
        }
        blocks.push((scale, quantized));
    }
    blocks
}

#[expect(
    clippy::as_conversions,
    clippy::cast_precision_loss,
    reason = "Integer sub-block dot products fit in 16 bits and convert exactly to f32."
)]
#[expect(
    clippy::suboptimal_flops,
    reason = "Preserve separate scale multiplication and accumulation matching ggml vec_dot."
)]
fn execute_pq2(input: &Pq2Input) -> Result<Output> {
    if input.k == 0 || !input.k.is_multiple_of(BLOCK_ELEMENTS) || input.m == 0 || input.n == 0 {
        return Err(invalid("invalid PQ2 matrix dimensions"));
    }
    let blocks_per_row = input.k / BLOCK_ELEMENTS;
    let expected_packed = blocks_per_row
        .checked_mul(input.m)
        .and_then(|count| count.checked_mul(PQ2_BLOCK_BYTES))
        .ok_or_else(|| invalid("PQ2 packed byte count overflow"))?;
    let expected_activations = input
        .k
        .checked_mul(input.n)
        .ok_or_else(|| invalid("PQ2 activation count overflow"))?;
    if input.packed.len() != expected_packed || input.activations.len() != expected_activations {
        return Err(invalid("PQ2 input buffer length mismatch"));
    }
    if input.activations.iter().any(|value| !value.is_finite()) {
        return Err(invalid("nonfinite PQ2 activation value"));
    }
    let q8_columns: Vec<Vec<(f32, [i8; Q8_SUBBLOCK_SIZE])>> = input
        .activations
        .chunks_exact(input.k)
        .map(quantize_q8_column)
        .collect();
    let mut output = Vec::with_capacity(input.m * input.n);
    for q8_column in &q8_columns {
        for row in 0..input.m {
            let mut sum = 0.0_f32;
            for block_idx in 0..blocks_per_row {
                let offset = (row * blocks_per_row + block_idx) * PQ2_BLOCK_BYTES;
                let block = &input.packed[offset..offset + PQ2_BLOCK_BYTES];
                let d_w = decode_f16([block[0], block[1]])?;
                let mut trits = [0_i32; BLOCK_ELEMENTS];
                for (index, slot) in trits.iter_mut().enumerate() {
                    let symbol = (block[2 + index / 4] >> (2 * (index % 4))) & 3;
                    if symbol == 3 {
                        return Err(invalid("reserved PQ2 symbol"));
                    }
                    *slot = i32::from(symbol) - 1;
                }
                for sub in 0..Q8_SUBBLOCKS {
                    let (d_a, act_q) = &q8_column[block_idx * Q8_SUBBLOCKS + sub];
                    let int_sum: i32 = trits[sub * Q8_SUBBLOCK_SIZE..(sub + 1) * Q8_SUBBLOCK_SIZE]
                        .iter()
                        .zip(act_q)
                        .map(|(&w, &a)| w * i32::from(a))
                        .sum();
                    sum += d_w * *d_a * (int_sum as f32);
                }
            }
            if !sum.is_finite() {
                return Err(invalid("nonfinite PQ2 output"));
            }
            output.push(sum);
        }
    }
    Ok(Output::Pq2(Ok(output)))
}

fn decode_ptq1_block(block: &[u8; 28]) -> Result<Vec<f32>> {
    let scale = decode_f16([block[26], block[27]])?;
    let powers = [1_u8, 3, 9, 27, 81];
    let mut out = vec![0.0_f32; BLOCK_ELEMENTS];
    for m in 0..16 {
        for (digit, &power) in powers.iter().enumerate() {
            let q = block[m].wrapping_mul(power);
            let trit = i8::try_from((u16::from(q) * 3) >> 8)? - 1;
            out[digit * 16 + m] = f32::from(trit) * scale;
        }
    }
    for m in 0..8 {
        for (digit, &power) in powers.iter().enumerate() {
            let q = block[16 + m].wrapping_mul(power);
            let trit = i8::try_from((u16::from(q) * 3) >> 8)? - 1;
            out[80 + digit * 8 + m] = f32::from(trit) * scale;
        }
    }
    for h in 0..2 {
        for (digit, &power) in powers[..4].iter().enumerate() {
            let q = block[24 + h].wrapping_mul(power);
            let trit = i8::try_from((u16::from(q) * 3) >> 8)? - 1;
            out[120 + digit * 2 + h] = f32::from(trit) * scale;
        }
    }
    Ok(out)
}

pub(super) fn execute(requests: &[Request]) -> Result<Vec<Output>> {
    let mut outputs = Vec::with_capacity(requests.len());
    for request in requests {
        match request {
            Request::Pq2(input) => outputs.push(execute_pq2(input)?),
            Request::Ptq1(blocks) => {
                let decoded = blocks
                    .iter()
                    .map(|block| decode_ptq1_block(block).map_err(|error| error.to_string()))
                    .collect();
                outputs.push(Output::Ptq1(decoded));
            }
        }
    }
    Ok(outputs)
}

pub(super) fn identity() -> Value {
    json!({
        "Kind": "independent-rust-ggml-reference",
        "SupportedSourceIds": IDS,
        "UpstreamCommit": super::UPSTREAM,
        "AssertionSources": [
            {"Path": PQ2_ID, "Sha256": PQ2_SOURCE_SHA256},
            {"Path": PTQ1_ID, "Sha256": PTQ1_SOURCE_SHA256},
        ],
        "Arithmetic": "independent-q8-pq2-matvec-and-ptq1-trit-decode-v1",
        "NativeReferenceReplay": false,
        "ProductionRuntimeCalled": false,
        "CompleteSourceGate": false,
        "NativeRetirementQualified": false
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{Engine, Target};

    #[test]
    fn independent_ggml_provider_passes_all_15_pq2_shapes_and_all_20000_ptq1_blocks() -> Result<()>
    {
        for target in [Target::RustReference, Target::Cpp] {
            let engine = Engine::new(target, None, None, None)?;
            let pq2_report = crate::pq2::run(&engine)?;
            assert_eq!(pq2_report["Id"], PQ2_ID);
            assert_eq!(pq2_report["Status"], "pass", "{pq2_report}");

            let ptq1_report = crate::ptq1::run(&engine)?;
            assert_eq!(ptq1_report["Id"], PTQ1_ID);
            assert_eq!(ptq1_report["Status"], "pass", "{ptq1_report}");
            let detail = ptq1_report["Detail"].as_str().unwrap_or_default();
            assert!(detail.contains("mismatches=0;"), "{detail}");
            assert!(detail.contains("rejected_blocks=0;"), "{detail}");
        }
        let provider = identity();
        assert_eq!(provider["NativeReferenceReplay"], false);
        assert_eq!(provider["ProductionRuntimeCalled"], false);
        assert_eq!(provider["CompleteSourceGate"], false);
        assert_eq!(provider["NativeRetirementQualified"], false);
        Ok(())
    }

    #[test]
    fn independent_ggml_provider_rejects_reserved_symbols_nonfinite_scales_and_bad_shapes() {
        assert!(decode_f16(0x7c00_u16.to_le_bytes()).is_err());
        assert!(decode_f16(0x7e00_u16.to_le_bytes()).is_err());

        let mut reserved_block = [0_u8; PQ2_BLOCK_BYTES];
        reserved_block[..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
        reserved_block[2] = 0x03;
        let reserved = Request::Pq2(Pq2Input {
            k: 128,
            m: 1,
            n: 1,
            packed: reserved_block.to_vec(),
            activations: vec![1.0; 128],
        });
        assert!(execute(&[reserved]).is_err());

        let bad_k = Request::Pq2(Pq2Input {
            k: 96,
            m: 1,
            n: 1,
            packed: vec![0; 34],
            activations: vec![1.0; 96],
        });
        assert!(execute(&[bad_k]).is_err());

        let bad_packed_len = Request::Pq2(Pq2Input {
            k: 128,
            m: 1,
            n: 1,
            packed: vec![0; 33],
            activations: vec![1.0; 128],
        });
        assert!(execute(&[bad_packed_len]).is_err());

        let mut bad_ptq1_scale = [0_u8; 28];
        bad_ptq1_scale[26..].copy_from_slice(&0x7c00_u16.to_le_bytes());
        assert!(decode_ptq1_block(&bad_ptq1_scale).is_err());
    }
}
