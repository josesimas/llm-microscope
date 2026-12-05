//! Turning stored bytes into `f32` weights.

pub mod ggml_quant;
mod iq_tables;

use crate::source::DType;
use anyhow::{Result, bail};
use std::cell::RefCell;

/// What to produce for quantized tensors.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum DecodeKind {
    /// The reconstructed weight values.
    Values,
    /// The raw integer quantization codes, before scale and offset are applied.
    /// Identical to `Values` for types that are not block-quantized.
    Codes,
}

thread_local! {
    static SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

/// Decodes weights `start .. start + out.len()` (flattened, row-major order) of a tensor whose
/// stored bytes are `bytes`.
pub fn decode_range(bytes: &[u8], dtype: DType, kind: DecodeKind, start: u64, out: &mut [f32]) -> Result<()> {
    let Some((block_weights, block_bytes)) = dtype.block() else {
        bail!("{} cannot be decoded", dtype.name());
    };
    if out.is_empty() {
        return Ok(());
    }
    let n = out.len() as u64;
    let first_block = start / block_weights;
    let last_block = (start + n).div_ceil(block_weights);
    let byte_start = first_block * block_bytes;
    let byte_end = last_block * block_bytes;
    if byte_end > bytes.len() as u64 {
        bail!("weights {start}..{} are outside the tensor", start + n);
    }
    let src = &bytes[byte_start as usize..byte_end as usize];

    if block_weights == 1 {
        decode_plain(src, dtype, out);
        return Ok(());
    }

    let run = |src: &[u8], dst: &mut [f32]| match kind {
        DecodeKind::Values => ggml_quant::dequantize_blocks(dtype, src, dst),
        DecodeKind::Codes => ggml_quant::codes_blocks(dtype, src, dst),
    };
    let skip = (start - first_block * block_weights) as usize;
    let decoded_len = ((last_block - first_block) * block_weights) as usize;
    if skip == 0 && decoded_len == out.len() {
        run(src, out);
    } else {
        SCRATCH.with(|s| {
            let mut scratch = s.borrow_mut();
            scratch.resize(decoded_len, 0.0);
            run(src, &mut scratch);
            out.copy_from_slice(&scratch[skip..skip + out.len()]);
        });
    }
    Ok(())
}

fn decode_plain(src: &[u8], dtype: DType, out: &mut [f32]) {
    macro_rules! convert {
        ($size:literal, $f:expr) => {
            for (o, c) in out.iter_mut().zip(src.chunks_exact($size)) {
                let a: [u8; $size] = c.try_into().unwrap();
                *o = $f(a);
            }
        };
    }
    match dtype {
        DType::F64 => convert!(8, |a| f64::from_le_bytes(a) as f32),
        DType::F32 => convert!(4, f32::from_le_bytes),
        DType::F16 => convert!(2, |a| half::f16::from_le_bytes(a).to_f32()),
        DType::BF16 => convert!(2, |a| half::bf16::from_le_bytes(a).to_f32()),
        DType::I64 => convert!(8, |a| i64::from_le_bytes(a) as f32),
        DType::I32 => convert!(4, |a| i32::from_le_bytes(a) as f32),
        DType::I16 => convert!(2, |a| i16::from_le_bytes(a) as f32),
        DType::I8 => convert!(1, |a| i8::from_le_bytes(a) as f32),
        DType::U64 => convert!(8, |a| u64::from_le_bytes(a) as f32),
        DType::U32 => convert!(4, |a| u32::from_le_bytes(a) as f32),
        DType::U16 => convert!(2, |a| u16::from_le_bytes(a) as f32),
        DType::U8 => convert!(1, |a: [u8; 1]| a[0] as f32),
        DType::Bool => convert!(1, |a: [u8; 1]| (a[0] != 0) as u8 as f32),
        _ => unreachable!("decode_plain called with a block type"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_types() {
        let mut out = [0f32; 2];
        let bytes: Vec<u8> = [1.5f32, -2.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        decode_range(&bytes, DType::F32, DecodeKind::Values, 0, &mut out).unwrap();
        assert_eq!(out, [1.5, -2.0]);

        let bytes: Vec<u8> = [half::f16::from_f32(0.25), half::f16::from_f32(-8.0), half::f16::from_f32(3.0)]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        decode_range(&bytes, DType::F16, DecodeKind::Values, 1, &mut out).unwrap();
        assert_eq!(out, [-8.0, 3.0]);

        let bytes: Vec<u8> =
            [half::bf16::from_f32(0.5), half::bf16::from_f32(-1.0)].iter().flat_map(|v| v.to_le_bytes()).collect();
        decode_range(&bytes, DType::BF16, DecodeKind::Values, 0, &mut out).unwrap();
        assert_eq!(out, [0.5, -1.0]);

        decode_range(&[0xFF, 0x02], DType::I8, DecodeKind::Values, 0, &mut out).unwrap();
        assert_eq!(out, [-1.0, 2.0]);
        decode_range(&[0x00, 0x07], DType::Bool, DecodeKind::Values, 0, &mut out).unwrap();
        assert_eq!(out, [0.0, 1.0]);
    }

    #[test]
    fn out_of_range_is_an_error() {
        let mut out = [0f32; 2];
        assert!(decode_range(&[0u8; 4], DType::F32, DecodeKind::Values, 0, &mut out).is_err());
        assert!(decode_range(&[0u8; 8], DType::Unsupported(99), DecodeKind::Values, 0, &mut out).is_err());
    }

    #[test]
    fn nan_survives_f16() {
        let bytes = half::f16::NAN.to_le_bytes();
        let mut out = [0f32; 1];
        decode_range(&bytes, DType::F16, DecodeKind::Values, 0, &mut out).unwrap();
        assert!(out[0].is_nan());
    }
}
