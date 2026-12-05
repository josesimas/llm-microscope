//! Golden tests for the GGML dequantizers. Fixtures come from `tools/make_quant_fixtures.py`
//! (reference values from gguf-py, which mirrors ggml-quants.c).

use llm_microscope::decode::ggml_quant::{codes_blocks, dequantize_blocks};
use llm_microscope::source::DType;
use std::collections::BTreeSet;

macro_rules! fixture {
    ($name:literal) => {
        (
            &include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/", $name, ".bin"))[..],
            &include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/", $name, ".f32"))[..],
        )
    };
}

fn floats(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
}

fn check(dtype: DType, (raw, expected): (&[u8], &[u8])) {
    let expected = floats(expected);
    let (bw, bb) = dtype.block().unwrap();
    assert_eq!(raw.len() as u64 % bb, 0);
    assert_eq!(raw.len() as u64 / bb * bw, expected.len() as u64);
    assert!(raw.len() as u64 / bb >= 2);

    let mut out = vec![f32::NAN; expected.len()];
    dequantize_blocks(dtype, raw, &mut out);
    let mismatches: Vec<_> =
        out.iter().zip(&expected).enumerate().filter(|(_, (a, b))| a.to_bits() != b.to_bits()).take(5).collect();
    assert!(mismatches.is_empty(), "{dtype:?}: (index, (got, expected)) {mismatches:?}");

    // Block by block gives the same result as all at once.
    let mut one = vec![0f32; bw as usize];
    for (i, block) in raw.chunks_exact(bb as usize).enumerate() {
        dequantize_blocks(dtype, block, &mut one);
        assert_eq!(one, out[i * bw as usize..][..bw as usize], "{dtype:?} block {i}");
    }

    // Codes are integers from the type's set of possible codes.
    let allowed = possible_codes(dtype);
    let mut codes = vec![f32::NAN; expected.len()];
    codes_blocks(dtype, raw, &mut codes);
    for c in &codes {
        assert!(c.fract() == 0.0 && allowed.contains(&(*c as i32)), "{dtype:?} code {c}");
    }
    // The random-byte blocks in every fixture exercise a good part of the code range.
    let distinct: BTreeSet<i32> = codes.iter().map(|&c| c as i32).collect();
    assert!(distinct.len() >= (allowed.len() * 3 / 4).min(64), "{dtype:?} code coverage {}", distinct.len());
}

/// Every code `codes_blocks` can produce for `dtype`.
fn possible_codes(dtype: DType) -> BTreeSet<i32> {
    // Grid magnitudes of the i-quants, with both signs.
    let signed = |mags: &[i32]| mags.iter().flat_map(|&m| [m, -m]).collect();
    match dtype {
        DType::Q4_0 | DType::Q4_1 | DType::Q4_K | DType::IQ4_NL | DType::IQ4_XS => (0..=15).collect(),
        DType::Q5_0 | DType::Q5_1 | DType::Q5_K => (0..=31).collect(),
        DType::Q2_K | DType::TQ2_0 => (0..=3).collect(),
        DType::Q3_K => (0..=7).collect(),
        DType::Q6_K => (0..=63).collect(),
        DType::Q8_0 | DType::Q8_K => (-128..=127).collect(),
        DType::TQ1_0 => (0..=2).collect(),
        DType::IQ1_S | DType::IQ1_M => (-1..=1).collect(),
        DType::IQ2_XXS | DType::IQ2_XS | DType::IQ2_S => signed(&[0x08, 0x19, 0x2b]),
        DType::IQ3_XXS => signed(&[0x04, 0x0c, 0x14, 0x1c, 0x24, 0x2c, 0x34, 0x3e]),
        DType::IQ3_S => signed(&[1, 3, 5, 7, 9, 11, 13, 15]),
        _ => unreachable!(),
    }
}

#[test]
fn q4_0() {
    check(DType::Q4_0, fixture!("q4_0"));
}
#[test]
fn q4_1() {
    check(DType::Q4_1, fixture!("q4_1"));
}
#[test]
fn q5_0() {
    check(DType::Q5_0, fixture!("q5_0"));
}
#[test]
fn q5_1() {
    check(DType::Q5_1, fixture!("q5_1"));
}
#[test]
fn q8_0() {
    check(DType::Q8_0, fixture!("q8_0"));
}
#[test]
fn q2_k() {
    check(DType::Q2_K, fixture!("q2_k"));
}
#[test]
fn q3_k() {
    check(DType::Q3_K, fixture!("q3_k"));
}
#[test]
fn q4_k() {
    check(DType::Q4_K, fixture!("q4_k"));
}
#[test]
fn q5_k() {
    check(DType::Q5_K, fixture!("q5_k"));
}
#[test]
fn q6_k() {
    check(DType::Q6_K, fixture!("q6_k"));
}
#[test]
fn q8_k() {
    check(DType::Q8_K, fixture!("q8_k"));
}

fn f16_at(b: &[u8], at: usize) -> f32 {
    half::f16::from_le_bytes([b[at], b[at + 1]]).to_f32()
}

/// value == scale × (code − offset), exactly, for every weight.
fn codes_relate(dtype: DType, raw: &[u8], block_bytes: usize, offset: f32) {
    let n = raw.len() / block_bytes * 32;
    let mut values = vec![0f32; n];
    let mut codes = vec![0f32; n];
    dequantize_blocks(dtype, raw, &mut values);
    codes_blocks(dtype, raw, &mut codes);
    for (i, block) in raw.chunks_exact(block_bytes).enumerate() {
        let d = f16_at(block, 0);
        for j in 0..32 {
            let k = i * 32 + j;
            let expected = (codes[k] - offset) * d;
            assert_eq!(values[k].to_bits(), expected.to_bits(), "{dtype:?} weight {k}");
        }
    }
}

#[test]
fn codes_relate_to_values_q4_0() {
    codes_relate(DType::Q4_0, fixture!("q4_0").0, 18, 8.0);
}

#[test]
fn codes_relate_to_values_q8_0() {
    codes_relate(DType::Q8_0, fixture!("q8_0").0, 34, 0.0);
}

#[test]
fn codes_relate_to_values_k_types() {
    // Q4_K: value == d*sc * code - dmin*m; check codes reconstruct values with the unpacked
    // scales for the first sub-block (j < 4 uses the simple 6-bit layout).
    let (raw, _) = fixture!("q4_k");
    let mut values = vec![0f32; raw.len() / 144 * 256];
    let mut codes = values.clone();
    dequantize_blocks(DType::Q4_K, raw, &mut values);
    codes_blocks(DType::Q4_K, raw, &mut codes);
    for (i, b) in raw.as_chunks::<144>().0.iter().enumerate() {
        let d = f16_at(b, 0);
        let dmin = f16_at(b, 2);
        let sc = (b[4] & 63) as f32;
        let m = (b[8] & 63) as f32;
        for l in 0..32 {
            let k = i * 256 + l;
            assert_eq!(values[k].to_bits(), ((d * sc) * codes[k] - dmin * m).to_bits());
        }
    }
    // Q3_K: value == d * (scale - 32) * (code - 4).
    let (raw, _) = fixture!("q3_k");
    let mut values = vec![0f32; raw.len() / 110 * 256];
    let mut codes = values.clone();
    dequantize_blocks(DType::Q3_K, raw, &mut values);
    codes_blocks(DType::Q3_K, raw, &mut codes);
    for (i, b) in raw.as_chunks::<110>().0.iter().enumerate() {
        let d = f16_at(b, 108);
        // Scale 0: low nibble of byte 0, high bits from bits 0..2 of byte 8.
        let s0 = ((b[96] & 0xF) | ((b[104] & 3) << 4)) as i32 - 32;
        for l in 0..16 {
            let k = i * 256 + l;
            assert_eq!(values[k].to_bits(), ((d * s0 as f32) * (codes[k] - 4.0)).to_bits(), "weight {k}");
        }
    }
}

#[test]
fn iq4_nl() {
    check(DType::IQ4_NL, fixture!("iq4_nl"));
}
#[test]
fn iq4_xs() {
    check(DType::IQ4_XS, fixture!("iq4_xs"));
}
#[test]
fn tq1_0() {
    check(DType::TQ1_0, fixture!("tq1_0"));
}
#[test]
fn tq2_0() {
    check(DType::TQ2_0, fixture!("tq2_0"));
}
#[test]
fn iq3_xxs() {
    check(DType::IQ3_XXS, fixture!("iq3_xxs"));
}
#[test]
fn iq3_s() {
    check(DType::IQ3_S, fixture!("iq3_s"));
}
#[test]
fn iq2_xxs() {
    check(DType::IQ2_XXS, fixture!("iq2_xxs"));
}
#[test]
fn iq2_xs() {
    check(DType::IQ2_XS, fixture!("iq2_xs"));
}
#[test]
fn iq2_s() {
    check(DType::IQ2_S, fixture!("iq2_s"));
}
#[test]
fn iq1_s() {
    check(DType::IQ1_S, fixture!("iq1_s"));
}
#[test]
fn iq1_m() {
    check(DType::IQ1_M, fixture!("iq1_m"));
}

/// Values and codes of every weight of a fixture.
fn values_and_codes(dtype: DType, raw: &[u8]) -> (Vec<f32>, Vec<f32>) {
    let (bw, bb) = dtype.block().unwrap();
    let n = (raw.len() as u64 / bb * bw) as usize;
    let mut values = vec![0f32; n];
    let mut codes = vec![0f32; n];
    dequantize_blocks(dtype, raw, &mut values);
    codes_blocks(dtype, raw, &mut codes);
    (values, codes)
}

/// `kvalues_iq4nl` from ggml-common.h, typed independently of `src/decode/iq_tables.rs`.
const KVALUES_IQ4NL: [f32; 16] =
    [-127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0];

#[test]
fn codes_relate_to_values_iq4_and_ternary() {
    // IQ4_NL: value == d * kvalues[code].
    let (raw, _) = fixture!("iq4_nl");
    let (values, codes) = values_and_codes(DType::IQ4_NL, raw);
    for (k, (v, c)) in values.iter().zip(&codes).enumerate() {
        let d = f16_at(raw, k / 32 * 18);
        assert_eq!(v.to_bits(), (d * KVALUES_IQ4NL[*c as usize]).to_bits(), "IQ4_NL weight {k}");
    }

    // IQ4_XS, first 32-weight sub-block: value == d * (ls - 32) * kvalues[code].
    let (raw, _) = fixture!("iq4_xs");
    let (values, codes) = values_and_codes(DType::IQ4_XS, raw);
    for (i, b) in raw.as_chunks::<136>().0.iter().enumerate() {
        let ls = (b[4] & 0xF) as i32 | ((b[2] & 3) as i32) << 4;
        let dl = f16_at(b, 0) * (ls - 32) as f32;
        for k in i * 256..i * 256 + 32 {
            assert_eq!(values[k].to_bits(), (dl * KVALUES_IQ4NL[codes[k] as usize]).to_bits(), "IQ4_XS weight {k}");
        }
    }

    // TQ1_0 / TQ2_0: value == (code - 1) * d.
    for (dtype, raw, d_at) in [(DType::TQ1_0, fixture!("tq1_0").0, 52), (DType::TQ2_0, fixture!("tq2_0").0, 64)] {
        let bb = dtype.block().unwrap().1 as usize;
        let (values, codes) = values_and_codes(dtype, raw);
        for (k, (v, c)) in values.iter().zip(&codes).enumerate() {
            let d = f16_at(raw, k / 256 * bb + d_at);
            assert_eq!(v.to_bits(), ((c - 1.0) * d).to_bits(), "{dtype:?} weight {k}");
        }
    }
}

#[test]
fn codes_relate_to_values_grid_types() {
    // IQ2_XXS, first sub-block: value == d * (0.5 + s) * 0.25 * code, s = top 4 bits of the
    // second u32.
    let (raw, _) = fixture!("iq2_xxs");
    let (values, codes) = values_and_codes(DType::IQ2_XXS, raw);
    for (i, b) in raw.as_chunks::<66>().0.iter().enumerate() {
        let s = (b[9] >> 4) as f32;
        let db = f16_at(b, 0) * (0.5 + s) * 0.25;
        for k in i * 256..i * 256 + 32 {
            assert_eq!(values[k].to_bits(), (db * codes[k]).to_bits(), "IQ2_XXS weight {k}");
        }
    }

    // IQ3_S, first sub-block: value == d * (1 + 2 * (scales[0] & 15)) * code.
    let (raw, _) = fixture!("iq3_s");
    let (values, codes) = values_and_codes(DType::IQ3_S, raw);
    for (i, b) in raw.as_chunks::<110>().0.iter().enumerate() {
        let db = f16_at(b, 0) * (1 + 2 * (b[106] & 0xF) as i32) as f32;
        for k in i * 256..i * 256 + 32 {
            assert_eq!(values[k].to_bits(), (db * codes[k]).to_bits(), "IQ3_S weight {k}");
        }
    }

    // IQ1_S, first sub-block: value == dl * (code ± 1/8), from qh[0].
    let (raw, _) = fixture!("iq1_s");
    let (values, codes) = values_and_codes(DType::IQ1_S, raw);
    for (i, b) in raw.as_chunks::<50>().0.iter().enumerate() {
        let qh = u16::from_le_bytes([b[34], b[35]]);
        let dl = f16_at(b, 0) * (2 * ((qh >> 12) & 7) + 1) as f32;
        let delta = if qh & 0x8000 != 0 { -0.125 } else { 0.125 };
        for k in i * 256..i * 256 + 32 {
            assert_eq!(values[k].to_bits(), (dl * (codes[k] + delta)).to_bits(), "IQ1_S weight {k}");
        }
    }
}
