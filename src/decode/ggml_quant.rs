//! GGML block dequantizers, ported from the reference `dequantize_row_*` functions in
//! llama.cpp's `ggml/src/ggml-quants.c` (block layouts from `ggml/src/ggml-common.h`).
//!
//! Every value is computed with the same float operations in the same order as the C source,
//! so results match it bit for bit (Rust never contracts `a * b + c` into a fused multiply-add).
//! All multi-byte fields are little-endian.

use super::iq_tables::{
    IQ1S_DELTA, IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS,
    KVALUES_IQ4NL,
};
use crate::source::DType;
use half::f16;

const QK_K: usize = 256;

#[inline(always)]
fn f16_le(lo: u8, hi: u8) -> f32 {
    f16::from_bits(u16::from_le_bytes([lo, hi])).to_f32()
}

/// Checks the caller's contract in debug builds. In release builds a violation is harmless:
/// the decoders zip whole source blocks with whole destination blocks and stop at the shorter.
fn check_lengths(dtype: DType, src: &[u8], dst: &[f32]) {
    if let Some((bw, bb)) = dtype.block() {
        debug_assert!(bw > 1, "{dtype:?} is not a block type");
        debug_assert_eq!(src.len() as u64 % bb, 0, "{dtype:?}: partial block");
        debug_assert_eq!(src.len() as u64 / bb * bw, dst.len() as u64, "{dtype:?}: length mismatch");
    } else {
        debug_assert!(false, "{dtype:?} cannot be decoded");
    }
}

/// Decodes whole blocks. `src.len()` is a multiple of the block byte size and
/// `dst.len()` is the matching number of weights.
pub fn dequantize_blocks(dtype: DType, src: &[u8], dst: &mut [f32]) {
    check_lengths(dtype, src, dst);
    match dtype {
        DType::Q4_0 => deq_q4_0(src, dst),
        DType::Q4_1 => deq_q4_1(src, dst),
        DType::Q5_0 => deq_q5_0(src, dst),
        DType::Q5_1 => deq_q5_1(src, dst),
        DType::Q8_0 => deq_q8_0(src, dst),
        DType::Q2_K => deq_q2_k(src, dst),
        DType::Q3_K => deq_q3_k(src, dst),
        DType::Q4_K => deq_q4_k(src, dst),
        DType::Q5_K => deq_q5_k(src, dst),
        DType::Q6_K => deq_q6_k(src, dst),
        DType::Q8_K => deq_q8_k(src, dst),
        DType::IQ4_NL => iq4_nl(src, dst, |d, q| d * KVALUES_IQ4NL[q as usize] as f32),
        DType::MXFP4 => mxfp4(src, dst, |d, q| KVALUES_MXFP4[q as usize] as f32 * d),
        DType::NVFP4 => nvfp4(src, dst, |d, q| KVALUES_MXFP4[q as usize] as f32 * d),
        DType::IQ4_XS => iq4_xs(src, dst, |dl, q| dl * KVALUES_IQ4NL[q as usize] as f32),
        DType::TQ1_0 => tq1_0(src, dst, |d, q| (q as i16 - 1) as f32 * d),
        DType::TQ2_0 => tq2_0(src, dst, |d, q| (q as i8 - 1) as f32 * d),
        DType::Q1_0 => q1_0(src, dst, |d, bit| if bit { d } else { -d }),
        DType::IQ2_XXS => iq2_xxs(src, dst, signed_grid_value),
        DType::IQ2_XS => iq2_xs(src, dst, signed_grid_value),
        DType::IQ2_S => iq2_s(src, dst, signed_grid_value),
        DType::IQ3_XXS => iq3_xxs(src, dst, signed_grid_value),
        DType::IQ3_S => iq3_s(src, dst, signed_grid_value),
        DType::IQ1_S => iq1_s(src, dst, |dl, g, delta| dl * (g as f32 + delta)),
        DType::IQ1_M => iq1_m(src, dst, |dl, g, delta| dl * (g as f32 + delta)),
        _ => dst.fill(f32::NAN),
    }
}

/// Like [`dequantize_blocks`] but yields the raw integer codes: the stored integer of each
/// weight before any scale, sign offset or minimum is applied. See the `codes_*` functions, and
/// the walkers `iq4_nl` .. `iq1_m`, for the code of each type and how it relates to the
/// reconstructed value.
///
/// IQ4_NL / IQ4_XS codes are the stored 4-bit indices (0..=15) into the non-linear value table;
/// TQ1_0 / TQ2_0 codes are the stored ternary / 2-bit digits, and the Q1_0 code is the stored
/// bit. The grid i-quants (`IQ2_*`,
/// `IQ3_*`, `IQ1_*`) store no integer per weight: each group of 4 or 8 weights shares one index
/// into a table of grid points. For those the code is the weight's grid value with its sign
/// applied, before any block scale (and, for `IQ1_*`, before the ±1/8 grid shift).
pub fn codes_blocks(dtype: DType, src: &[u8], dst: &mut [f32]) {
    check_lengths(dtype, src, dst);
    match dtype {
        DType::Q4_0 => codes_q4_0(src, dst),
        DType::Q4_1 => codes_q4_1(src, dst),
        DType::Q5_0 => codes_q5_0(src, dst),
        DType::Q5_1 => codes_q5_1(src, dst),
        DType::Q8_0 => codes_q8_0(src, dst),
        DType::Q2_K => codes_q2_k(src, dst),
        DType::Q3_K => codes_q3_k(src, dst),
        DType::Q4_K => codes_q4_k(src, dst),
        DType::Q5_K => codes_q5_k(src, dst),
        DType::Q6_K => codes_q6_k(src, dst),
        DType::Q8_K => codes_q8_k(src, dst),
        DType::IQ4_NL => iq4_nl(src, dst, |_, q| q as f32),
        DType::MXFP4 => mxfp4(src, dst, |_, q| q as f32),
        DType::NVFP4 => nvfp4(src, dst, |_, q| q as f32),
        DType::IQ4_XS => iq4_xs(src, dst, |_, q| q as f32),
        DType::TQ1_0 => tq1_0(src, dst, |_, q| q as f32),
        DType::TQ2_0 => tq2_0(src, dst, |_, q| q as f32),
        DType::Q1_0 => q1_0(src, dst, |_, bit| bit as u8 as f32),
        DType::IQ2_XXS => iq2_xxs(src, dst, signed_grid_code),
        DType::IQ2_XS => iq2_xs(src, dst, signed_grid_code),
        DType::IQ2_S => iq2_s(src, dst, signed_grid_code),
        DType::IQ3_XXS => iq3_xxs(src, dst, signed_grid_code),
        DType::IQ3_S => iq3_s(src, dst, signed_grid_code),
        DType::IQ1_S => iq1_s(src, dst, |_, g, _| g as f32),
        DType::IQ1_M => iq1_m(src, dst, |_, g, _| g as f32),
        _ => dst.fill(f32::NAN),
    }
}

// ---------------------------------------------------------------------------------------------
// Legacy 32-weight blocks.
// ---------------------------------------------------------------------------------------------

/// Iterates whole blocks of `B` bytes paired with whole outputs of `N` weights.
macro_rules! blocks {
    ($src:expr, $dst:expr, $b:literal, $n:literal) => {
        $src.as_chunks::<$b>().0.iter().zip($dst.as_chunks_mut::<$n>().0.iter_mut())
    };
}

/// The sixteen values an MXFP4 or NVFP4 weight can take, doubled: a sign bit over 0, ½, 1, 1½, 2, 3, 4, 6.
const KVALUES_MXFP4: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// Half of the power of two an MXFP4 block is scaled by: `2^(e - 128)`.
fn mxfp4_scale(e: u8) -> f32 {
    f32::from_bits(if e < 2 { 0x0020_0000 << e } else { (e as u32 - 1) << 23 })
}

/// `block_mxfp4 { u8 e; u8 qs[16]; }`: one shared exponent and a 4-bit code per weight, the
/// index into [`KVALUES_MXFP4`]. `each(scale, code)` gives what is stored for a weight.
fn mxfp4(src: &[u8], dst: &mut [f32], each: impl Fn(f32, u8) -> f32) {
    for (b, y) in blocks!(src, dst, 17, 32) {
        let d = mxfp4_scale(b[0]);
        for j in 0..16 {
            let q = b[1 + j];
            y[j] = each(d, q & 0x0F);
            y[j + 16] = each(d, q >> 4);
        }
    }
}

/// Half of an NVFP4 scale: an unsigned float of 4 exponent bits (bias 7) and 3 mantissa bits.
/// The top bit is ignored, and 0 and 0x7F (not a number) both give zero, as in llama.cpp.
fn nvfp4_scale(x: u8) -> f32 {
    if x == 0 || x == 0x7F {
        return 0.0;
    }
    let (exp, man) = (((x >> 3) & 0xF) as i32, (x & 7) as f32);
    let raw = if exp == 0 { man * 2f32.powi(-9) } else { (1.0 + man / 8.0) * 2f32.powi(exp - 7) };
    raw * 0.5
}

/// `block_nvfp4 { u8 d[4]; u8 qs[32]; }`: four groups of 16 weights, each with its own scale
/// and a 4-bit code per weight, the index into [`KVALUES_MXFP4`]. `each(scale, code)` gives
/// what is stored for a weight.
fn nvfp4(src: &[u8], dst: &mut [f32], each: impl Fn(f32, u8) -> f32) {
    for (b, y) in blocks!(src, dst, 36, 64) {
        for s in 0..4 {
            let d = nvfp4_scale(b[s]);
            for j in 0..8 {
                let q = b[4 + s * 8 + j];
                y[s * 16 + j] = each(d, q & 0x0F);
                y[s * 16 + j + 8] = each(d, q >> 4);
            }
        }
    }
}

/// `block_q4_0 { f16 d; u8 qs[16]; }`
fn deq_q4_0(src: &[u8], dst: &mut [f32]) {
    for (b, y) in blocks!(src, dst, 18, 32) {
        let d = f16_le(b[0], b[1]);
        for j in 0..16 {
            let q = b[2 + j];
            let x0 = (q & 0x0F) as i32 - 8;
            let x1 = (q >> 4) as i32 - 8;
            y[j] = x0 as f32 * d;
            y[j + 16] = x1 as f32 * d;
        }
    }
}

/// Q4_0 code: the stored nibble, 0..=15. `value = d * (code - 8)`.
fn codes_q4_0(src: &[u8], dst: &mut [f32]) {
    for (b, y) in blocks!(src, dst, 18, 32) {
        for j in 0..16 {
            let q = b[2 + j];
            y[j] = (q & 0x0F) as f32;
            y[j + 16] = (q >> 4) as f32;
        }
    }
}

/// `block_q4_1 { f16 d; f16 m; u8 qs[16]; }`
fn deq_q4_1(src: &[u8], dst: &mut [f32]) {
    for (b, y) in blocks!(src, dst, 20, 32) {
        let d = f16_le(b[0], b[1]);
        let m = f16_le(b[2], b[3]);
        for j in 0..16 {
            let q = b[4 + j];
            y[j] = (q & 0x0F) as f32 * d + m;
            y[j + 16] = (q >> 4) as f32 * d + m;
        }
    }
}

/// Q4_1 code: the stored nibble, 0..=15. `value = d * code + m`.
fn codes_q4_1(src: &[u8], dst: &mut [f32]) {
    for (b, y) in blocks!(src, dst, 20, 32) {
        for j in 0..16 {
            let q = b[4 + j];
            y[j] = (q & 0x0F) as f32;
            y[j + 16] = (q >> 4) as f32;
        }
    }
}

/// The 5-bit values of a Q5 block: low nibbles from `qs`, fifth bits from the u32 `qh`.
#[inline(always)]
fn q5_values(qh: u32, qs: &[u8; 16], j: usize) -> (u8, u8) {
    let xh_0 = (((qh >> j) << 4) & 0x10) as u8;
    let xh_1 = ((qh >> (j + 12)) & 0x10) as u8;
    ((qs[j] & 0x0F) | xh_0, (qs[j] >> 4) | xh_1)
}

fn split_q5(b: &[u8], qh_at: usize) -> (u32, &[u8; 16]) {
    let qh = u32::from_le_bytes([b[qh_at], b[qh_at + 1], b[qh_at + 2], b[qh_at + 3]]);
    let qs = b[qh_at + 4..qh_at + 20].as_array::<16>().expect("block layout");
    (qh, qs)
}

/// `block_q5_0 { f16 d; u8 qh[4]; u8 qs[16]; }`
fn deq_q5_0(src: &[u8], dst: &mut [f32]) {
    for (b, y) in blocks!(src, dst, 22, 32) {
        let d = f16_le(b[0], b[1]);
        let (qh, qs) = split_q5(b, 2);
        for j in 0..16 {
            let (v0, v1) = q5_values(qh, qs, j);
            y[j] = (v0 as i32 - 16) as f32 * d;
            y[j + 16] = (v1 as i32 - 16) as f32 * d;
        }
    }
}

/// Q5_0 code: the 5-bit value, 0..=31. `value = d * (code - 16)`.
fn codes_q5_0(src: &[u8], dst: &mut [f32]) {
    for (b, y) in blocks!(src, dst, 22, 32) {
        let (qh, qs) = split_q5(b, 2);
        for j in 0..16 {
            let (v0, v1) = q5_values(qh, qs, j);
            y[j] = v0 as f32;
            y[j + 16] = v1 as f32;
        }
    }
}

/// `block_q5_1 { f16 d; f16 m; u8 qh[4]; u8 qs[16]; }`
fn deq_q5_1(src: &[u8], dst: &mut [f32]) {
    for (b, y) in blocks!(src, dst, 24, 32) {
        let d = f16_le(b[0], b[1]);
        let m = f16_le(b[2], b[3]);
        let (qh, qs) = split_q5(b, 4);
        for j in 0..16 {
            let (v0, v1) = q5_values(qh, qs, j);
            y[j] = v0 as f32 * d + m;
            y[j + 16] = v1 as f32 * d + m;
        }
    }
}

/// Q5_1 code: the 5-bit value, 0..=31. `value = d * code + m`.
fn codes_q5_1(src: &[u8], dst: &mut [f32]) {
    for (b, y) in blocks!(src, dst, 24, 32) {
        let (qh, qs) = split_q5(b, 4);
        for j in 0..16 {
            let (v0, v1) = q5_values(qh, qs, j);
            y[j] = v0 as f32;
            y[j + 16] = v1 as f32;
        }
    }
}

/// `block_q8_0 { f16 d; i8 qs[32]; }`
fn deq_q8_0(src: &[u8], dst: &mut [f32]) {
    for (b, y) in blocks!(src, dst, 34, 32) {
        let d = f16_le(b[0], b[1]);
        for j in 0..32 {
            y[j] = b[2 + j] as i8 as f32 * d;
        }
    }
}

/// Q8_0 code: the stored signed byte, -128..=127. `value = d * code`.
fn codes_q8_0(src: &[u8], dst: &mut [f32]) {
    for (b, y) in blocks!(src, dst, 34, 32) {
        for j in 0..32 {
            y[j] = b[2 + j] as i8 as f32;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// K-quants: 256-weight superblocks.
// ---------------------------------------------------------------------------------------------

/// `block_q2_K { u8 scales[16]; u8 qs[64]; f16 d; f16 dmin; }`
fn deq_q2_k(src: &[u8], dst: &mut [f32]) {
    for (b, y) in blocks!(src, dst, 84, 256) {
        let d = f16_le(b[80], b[81]);
        let min = f16_le(b[82], b[83]);
        let scales = &b[0..16];
        let mut is = 0;
        for n in 0..2 {
            let q = &b[16 + 32 * n..16 + 32 * n + 32];
            for j in 0..4 {
                let shift = 2 * j;
                let base = 128 * n + 32 * j;
                for half in 0..2 {
                    let sc = scales[is];
                    is += 1;
                    let dl = d * (sc & 0xF) as f32;
                    let ml = min * (sc >> 4) as f32;
                    for l in 0..16 {
                        let v = (q[l + 16 * half] >> shift) & 3;
                        y[base + 16 * half + l] = dl * v as f32 - ml;
                    }
                }
            }
        }
    }
}

/// Q2_K code: the 2-bit value, 0..=3. `value = d * (sc & 15) * code - dmin * (sc >> 4)`.
fn codes_q2_k(src: &[u8], dst: &mut [f32]) {
    for (b, y) in blocks!(src, dst, 84, 256) {
        for n in 0..2 {
            let q = &b[16 + 32 * n..16 + 32 * n + 32];
            for j in 0..4 {
                let shift = 2 * j;
                for l in 0..32 {
                    y[128 * n + 32 * j + l] = ((q[l] >> shift) & 3) as f32;
                }
            }
        }
    }
}

/// Unpacks the sixteen 6-bit Q3_K scales, as stored (0..=63, before subtracting 32).
fn q3_k_scales(s: &[u8]) -> [u8; 16] {
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0f0f_0f0f;
    let w = |i: usize| u32::from_le_bytes([s[4 * i], s[4 * i + 1], s[4 * i + 2], s[4 * i + 3]]);
    let (a0, a1, tmp) = (w(0), w(1), w(2));
    let aux = [
        (a0 & KMASK2) | ((tmp & KMASK1) << 4),
        (a1 & KMASK2) | (((tmp >> 2) & KMASK1) << 4),
        ((a0 >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4),
        ((a1 >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4),
    ];
    let mut out = [0u8; 16];
    for (o, a) in out.as_chunks_mut::<4>().0.iter_mut().zip(aux) {
        *o = a.to_le_bytes();
    }
    out
}

/// `block_q3_K { u8 hmask[32]; u8 qs[64]; u8 scales[12]; f16 d; }`
fn deq_q3_k(src: &[u8], dst: &mut [f32]) {
    for (b, y) in blocks!(src, dst, 110, 256) {
        let d_all = f16_le(b[108], b[109]);
        let hm = &b[0..32];
        let scales = q3_k_scales(&b[96..108]);
        let mut is = 0;
        let mut m: u8 = 1;
        for n in 0..2 {
            let q = &b[32 + 32 * n..32 + 32 * n + 32];
            for j in 0..4 {
                let shift = 2 * j;
                let base = 128 * n + 32 * j;
                for half in 0..2 {
                    // `scales` in C is int8_t; the unpacked values are 0..=63 so the cast is exact.
                    let dl = d_all * (scales[is] as i8 as i32 - 32) as f32;
                    is += 1;
                    for l in 0..16 {
                        let i = l + 16 * half;
                        let low = ((q[i] >> shift) & 3) as i32;
                        let sub = if hm[i] & m != 0 { 0 } else { 4 };
                        y[base + i] = dl * (low - sub) as f32;
                    }
                }
                m = m.wrapping_shl(1);
            }
        }
    }
}

/// Q3_K code: the 3-bit value `low2 | hmask_bit << 2`, 0..=7. The C decoder subtracts 4 when
/// the hmask bit is clear, which equals `code - 4`, so
/// `value = d * (scale6 - 32) * (code - 4)`.
fn codes_q3_k(src: &[u8], dst: &mut [f32]) {
    for (b, y) in blocks!(src, dst, 110, 256) {
        let hm = &b[0..32];
        for n in 0..2 {
            let q = &b[32 + 32 * n..32 + 32 * n + 32];
            for j in 0..4 {
                let shift = 2 * j;
                let bit = 4 * n + j;
                for l in 0..32 {
                    let low = (q[l] >> shift) & 3;
                    let high = (hm[l] >> bit) & 1;
                    y[128 * n + 32 * j + l] = (low | (high << 2)) as f32;
                }
            }
        }
    }
}

/// `get_scale_min_k4` from ggml-quants.c: 6-bit scale and min `j` (0..8) of a Q4_K/Q5_K block.
#[inline(always)]
fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    }
}

/// `block_q4_K { f16 d; f16 dmin; u8 scales[12]; u8 qs[128]; }`
fn deq_q4_k(src: &[u8], dst: &mut [f32]) {
    for (b, y) in blocks!(src, dst, 144, 256) {
        let d = f16_le(b[0], b[1]);
        let min = f16_le(b[2], b[3]);
        let scales = &b[4..16];
        for j in 0..4 {
            let q = &b[16 + 32 * j..16 + 32 * j + 32];
            let (sc, m) = scale_min_k4(2 * j, scales);
            let d1 = d * sc as f32;
            let m1 = min * m as f32;
            let (sc, m) = scale_min_k4(2 * j + 1, scales);
            let d2 = d * sc as f32;
            let m2 = min * m as f32;
            let out = &mut y[64 * j..64 * j + 64];
            for l in 0..32 {
                out[l] = d1 * (q[l] & 0xF) as f32 - m1;
                out[l + 32] = d2 * (q[l] >> 4) as f32 - m2;
            }
        }
    }
}

/// Q4_K code: the 4-bit value, 0..=15. `value = d * sc6 * code - dmin * m6`.
fn codes_q4_k(src: &[u8], dst: &mut [f32]) {
    for (b, y) in blocks!(src, dst, 144, 256) {
        for j in 0..4 {
            let q = &b[16 + 32 * j..16 + 32 * j + 32];
            for l in 0..32 {
                y[64 * j + l] = (q[l] & 0xF) as f32;
                y[64 * j + 32 + l] = (q[l] >> 4) as f32;
            }
        }
    }
}

/// `block_q5_K { f16 d; f16 dmin; u8 scales[12]; u8 qh[32]; u8 qs[128]; }`
fn deq_q5_k(src: &[u8], dst: &mut [f32]) {
    for (b, y) in blocks!(src, dst, 176, 256) {
        let d = f16_le(b[0], b[1]);
        let min = f16_le(b[2], b[3]);
        let scales = &b[4..16];
        let qh = &b[16..48];
        for j in 0..4 {
            let ql = &b[48 + 32 * j..48 + 32 * j + 32];
            let (sc, m) = scale_min_k4(2 * j, scales);
            let d1 = d * sc as f32;
            let m1 = min * m as f32;
            let (sc, m) = scale_min_k4(2 * j + 1, scales);
            let d2 = d * sc as f32;
            let m2 = min * m as f32;
            let u1 = 1u8 << (2 * j);
            let u2 = 2u8 << (2 * j);
            let out = &mut y[64 * j..64 * j + 64];
            for l in 0..32 {
                let h1 = if qh[l] & u1 != 0 { 16 } else { 0 };
                let h2 = if qh[l] & u2 != 0 { 16 } else { 0 };
                out[l] = d1 * ((ql[l] & 0xF) + h1) as f32 - m1;
                out[l + 32] = d2 * ((ql[l] >> 4) + h2) as f32 - m2;
            }
        }
    }
}

/// Q5_K code: the 5-bit value, 0..=31. `value = d * sc6 * code - dmin * m6`.
fn codes_q5_k(src: &[u8], dst: &mut [f32]) {
    for (b, y) in blocks!(src, dst, 176, 256) {
        let qh = &b[16..48];
        for j in 0..4 {
            let ql = &b[48 + 32 * j..48 + 32 * j + 32];
            for l in 0..32 {
                let h1 = ((qh[l] >> (2 * j)) & 1) << 4;
                let h2 = ((qh[l] >> (2 * j + 1)) & 1) << 4;
                y[64 * j + l] = ((ql[l] & 0xF) | h1) as f32;
                y[64 * j + 32 + l] = ((ql[l] >> 4) | h2) as f32;
            }
        }
    }
}

/// The four 6-bit Q6_K values at position `l` of a 128-weight half, unsigned (0..=63).
#[inline(always)]
fn q6_values(ql: &[u8], qh: &[u8], l: usize) -> [u8; 4] {
    let h = qh[l];
    [
        (ql[l] & 0xF) | ((h & 3) << 4),
        (ql[l + 32] & 0xF) | (((h >> 2) & 3) << 4),
        (ql[l] >> 4) | (((h >> 4) & 3) << 4),
        (ql[l + 32] >> 4) | (((h >> 6) & 3) << 4),
    ]
}

/// `block_q6_K { u8 ql[128]; u8 qh[64]; i8 scales[16]; f16 d; }`
fn deq_q6_k(src: &[u8], dst: &mut [f32]) {
    for (b, y) in blocks!(src, dst, 210, 256) {
        let d = f16_le(b[208], b[209]);
        for n in 0..2 {
            let ql = &b[64 * n..64 * n + 64];
            let qh = &b[128 + 32 * n..128 + 32 * n + 32];
            let sc = &b[192 + 8 * n..192 + 8 * n + 8];
            let out = &mut y[128 * n..128 * n + 128];
            for l in 0..32 {
                let is = l / 16;
                let q = q6_values(ql, qh, l);
                for (k, &v) in q.iter().enumerate() {
                    // C: d * sc[is + 2k] * q, evaluated left to right.
                    out[l + 32 * k] = d * sc[is + 2 * k] as i8 as f32 * (v as i32 - 32) as f32;
                }
            }
        }
    }
}

/// Q6_K code: the 6-bit value, 0..=63. `value = d * sc8 * (code - 32)`.
fn codes_q6_k(src: &[u8], dst: &mut [f32]) {
    for (b, y) in blocks!(src, dst, 210, 256) {
        for n in 0..2 {
            let ql = &b[64 * n..64 * n + 64];
            let qh = &b[128 + 32 * n..128 + 32 * n + 32];
            for l in 0..32 {
                for (k, v) in q6_values(ql, qh, l).into_iter().enumerate() {
                    y[128 * n + l + 32 * k] = v as f32;
                }
            }
        }
    }
}

/// `block_q8_K { f32 d; i8 qs[256]; i16 bsums[16]; }`
fn deq_q8_k(src: &[u8], dst: &mut [f32]) {
    for (b, y) in blocks!(src, dst, 292, 256) {
        let d = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        for j in 0..QK_K {
            y[j] = d * b[4 + j] as i8 as f32;
        }
    }
}

/// Q8_K code: the stored signed byte, -128..=127. `value = d * code` (`d` is an f32).
fn codes_q8_k(src: &[u8], dst: &mut [f32]) {
    for (b, y) in blocks!(src, dst, 292, 256) {
        for j in 0..QK_K {
            y[j] = b[4 + j] as i8 as f32;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// IQ4 (non-linear 4-bit), TQ (ternary) and the grid i-quants.
//
// Each type has one walker that unpacks a block exactly as `dequantize_row_*` does and calls
// `emit` once per weight, in output order, with the scale and the weight's stored data. The
// value decoder passes a closure doing the C float arithmetic; the code decoder one that
// returns the code. Both closures are inlined, so the walkers cost nothing over direct loops.
// ---------------------------------------------------------------------------------------------

#[inline(always)]
fn u16_at(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

#[inline(always)]
fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

/// C: `db * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f)`, evaluated left to right.
#[inline(always)]
fn signed_grid_value(db: f32, grid: u8, negative: bool) -> f32 {
    db * grid as f32 * if negative { -1.0 } else { 1.0 }
}

/// The signed grid value. Since negation is exact, `value = db * code` bit for bit.
#[inline(always)]
fn signed_grid_code(_db: f32, grid: u8, negative: bool) -> f32 {
    if negative { -(grid as f32) } else { grid as f32 }
}

/// Whether sign bit `j` (0..8) of a sign byte is set.
#[inline(always)]
fn sign_bit(signs: u8, j: usize) -> bool {
    signs & KMASK_IQ2XS[j] != 0
}

/// `block_iq4_nl { f16 d; u8 qs[16]; }`. `emit(d, nibble)`.
///
/// IQ4_NL code: the stored nibble, 0..=15, an index into the ascending table `kvalues_iq4nl`
/// (-127..=113). `value = d * kvalues_iq4nl[code]`.
#[inline(always)]
fn iq4_nl(src: &[u8], dst: &mut [f32], emit: impl Fn(f32, u8) -> f32) {
    for (b, y) in blocks!(src, dst, 18, 32) {
        let d = f16_le(b[0], b[1]);
        for j in 0..16 {
            let q = b[2 + j];
            y[j] = emit(d, q & 0xF);
            y[j + 16] = emit(d, q >> 4);
        }
    }
}

/// `block_iq4_xs { f16 d; u16 scales_h; u8 scales_l[4]; u8 qs[128]; }`. `emit(dl, nibble)`
/// with `dl = d * (ls - 32)` for the 6-bit scale `ls` of each 32-weight sub-block.
///
/// IQ4_XS code: the stored nibble, 0..=15, as for IQ4_NL.
/// `value = d * (ls - 32) * kvalues_iq4nl[code]`.
#[inline(always)]
fn iq4_xs(src: &[u8], dst: &mut [f32], emit: impl Fn(f32, u8) -> f32) {
    for (b, y) in blocks!(src, dst, 136, 256) {
        let d = f16_le(b[0], b[1]);
        let scales_h = u16_at(b, 2);
        for ib in 0..8 {
            let ls = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xF) as i32 | ((((scales_h >> (2 * ib)) & 3) as i32) << 4);
            let dl = d * (ls - 32) as f32;
            let qs = &b[8 + 16 * ib..8 + 16 * ib + 16];
            let out = &mut y[32 * ib..32 * ib + 32];
            for j in 0..16 {
                out[j] = emit(dl, qs[j] & 0xF);
                out[j + 16] = emit(dl, qs[j] >> 4);
            }
        }
    }
}

/// `block_tq1_0 { u8 qs[48]; u8 qh[4]; f16 d; }`. `emit(d, trit)`.
///
/// Each byte packs 5 (`qs`) or 4 (`qh`) base-3 digits as a fixed-point fraction; digit `n` is
/// recovered as `((u8)(byte * 3^n) * 3) >> 8`. Output order: the 5 digits of `qs[0..32]`
/// (digit-major), then of `qs[32..48]`, then the 4 digits of `qh`.
///
/// TQ1_0 code: the ternary digit, 0..=2. `value = (code - 1) * d`.
#[inline(always)]
fn tq1_0(src: &[u8], dst: &mut [f32], emit: impl Fn(f32, u8) -> f32) {
    const POW3: [u8; 5] = [1, 3, 9, 27, 81];
    for (b, y) in blocks!(src, dst, 54, 256) {
        let d = f16_le(b[52], b[53]);
        let mut k = 0;
        for (bytes, digits) in [(&b[0..32], 5), (&b[32..48], 5), (&b[48..52], 4)] {
            for &p in &POW3[..digits] {
                for &byte in bytes {
                    let q = byte.wrapping_mul(p);
                    let xi = ((q as u16 * 3) >> 8) as u8;
                    y[k] = emit(d, xi);
                    k += 1;
                }
            }
        }
    }
}

/// `block_tq2_0 { u8 qs[64]; f16 d; }`. `emit(d, q)` with the 2-bit value `q`.
///
/// TQ2_0 code: the 2-bit value, 0..=3 (3 is never produced by the quantizer but decodes as
/// `2 * d`). `value = (code - 1) * d`.
#[inline(always)]
fn tq2_0(src: &[u8], dst: &mut [f32], emit: impl Fn(f32, u8) -> f32) {
    for (b, y) in blocks!(src, dst, 66, 256) {
        let d = f16_le(b[64], b[65]);
        for half in 0..2 {
            let qs = &b[32 * half..32 * half + 32];
            for l in 0..4 {
                for m in 0..32 {
                    y[128 * half + 32 * l + m] = emit(d, (qs[m] >> (2 * l)) & 3);
                }
            }
        }
    }
}

/// `block_q1_0 { f16 d; u8 qs[16]; }`: one bit per weight, lowest bit of each byte first.
/// `emit(d, bit)`.
///
/// Q1_0 code: the stored bit, 0 or 1. `value = d` when it is set and `-d` when it is clear, so
/// a weight is never zero; `d` is the mean magnitude of the block's 128 weights.
#[inline(always)]
fn q1_0(src: &[u8], dst: &mut [f32], emit: impl Fn(f32, bool) -> f32) {
    for (b, y) in blocks!(src, dst, 18, 128) {
        let d = f16_le(b[0], b[1]);
        for (j, out) in y.iter_mut().enumerate() {
            *out = emit(d, (b[2 + j / 8] >> (j % 8)) & 1 == 1);
        }
    }
}

/// `block_iq2_xxs { f16 d; u16 qs[32]; }`. Each 32-weight sub-block is two u32: four 8-bit
/// indices into `iq2xxs_grid` (8 weights each), then four 7-bit `ksigns_iq2xs` indices and a
/// 4-bit scale. `emit(db, grid byte, negative)` with `db = d * (0.5 + scale) * 0.25`.
///
/// IQ2_XXS code: the grid value with its sign, one of ±8, ±25, ±43. `value = db * code`.
#[inline(always)]
fn iq2_xxs(src: &[u8], dst: &mut [f32], emit: impl Fn(f32, u8, bool) -> f32) {
    for (b, y) in blocks!(src, dst, 66, 256) {
        let d = f16_le(b[0], b[1]);
        for ib32 in 0..8 {
            let aux8 = &b[2 + 8 * ib32..2 + 8 * ib32 + 4];
            let aux1 = u32_at(b, 2 + 8 * ib32 + 4);
            let db = d * (0.5 + (aux1 >> 28) as f32) * 0.25;
            for l in 0..4 {
                let grid = IQ2XXS_GRID[aux8[l] as usize].to_le_bytes();
                let signs = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
                for j in 0..8 {
                    y[32 * ib32 + 8 * l + j] = emit(db, grid[j], sign_bit(signs, j));
                }
            }
        }
    }
}

/// `block_iq2_xs { f16 d; u16 qs[32]; u8 scales[8]; }`. Each u16 is a 9-bit index into
/// `iq2xs_grid` and a 7-bit `ksigns_iq2xs` index; each scale byte holds two 4-bit scales, one
/// per 16 weights. `emit(db, grid byte, negative)` with `db = d * (0.5 + scale) * 0.25`.
///
/// IQ2_XS code: the grid value with its sign, one of ±8, ±25, ±43. `value = db * code`.
#[inline(always)]
fn iq2_xs(src: &[u8], dst: &mut [f32], emit: impl Fn(f32, u8, bool) -> f32) {
    for (b, y) in blocks!(src, dst, 74, 256) {
        let d = f16_le(b[0], b[1]);
        for ib32 in 0..8 {
            let sc = b[66 + ib32];
            let db = [d * (0.5 + (sc & 0xF) as f32) * 0.25, d * (0.5 + (sc >> 4) as f32) * 0.25];
            for l in 0..4 {
                let q = u16_at(b, 2 + 2 * (4 * ib32 + l));
                let grid = IQ2XS_GRID[(q & 511) as usize].to_le_bytes();
                let signs = KSIGNS_IQ2XS[(q >> 9) as usize];
                for j in 0..8 {
                    y[32 * ib32 + 8 * l + j] = emit(db[l / 2], grid[j], sign_bit(signs, j));
                }
            }
        }
    }
}

/// `block_iq2_s { f16 d; u8 qs[64]; u8 qh[8]; u8 scales[8]; }`. `qs[0..32]` are the low 8 bits
/// of 10-bit `iq2s_grid` indices (high bits in `qh`), `qs[32..64]` explicit sign bytes.
/// `emit(db, grid byte, negative)` with `db = d * (0.5 + scale) * 0.25`.
///
/// IQ2_S code: the grid value with its sign, one of ±8, ±25, ±43. `value = db * code`.
#[inline(always)]
fn iq2_s(src: &[u8], dst: &mut [f32], emit: impl Fn(f32, u8, bool) -> f32) {
    for (b, y) in blocks!(src, dst, 82, 256) {
        let d = f16_le(b[0], b[1]);
        for ib32 in 0..8 {
            let sc = b[74 + ib32];
            let db = [d * (0.5 + (sc & 0xF) as f32) * 0.25, d * (0.5 + (sc >> 4) as f32) * 0.25];
            let qh = b[66 + ib32] as usize;
            for l in 0..4 {
                let idx = b[2 + 4 * ib32 + l] as usize | ((qh << (8 - 2 * l)) & 0x300);
                let grid = IQ2S_GRID[idx].to_le_bytes();
                let signs = b[2 + 32 + 4 * ib32 + l];
                for j in 0..8 {
                    y[32 * ib32 + 8 * l + j] = emit(db[l / 2], grid[j], sign_bit(signs, j));
                }
            }
        }
    }
}

/// `block_iq3_xxs { f16 d; u8 qs[96]; }`. `qs[0..64]` index `iq3xxs_grid` (4 weights each);
/// `qs[64..96]` are eight u32 of four 7-bit `ksigns_iq2xs` indices and a 4-bit scale.
/// `emit(db, grid byte, negative)` with `db = d * (0.5 + scale) * 0.5`.
///
/// IQ3_XXS code: the grid value with its sign, ±{4, 12, 20, 28, 36, 44, 52, 62}.
/// `value = db * code`.
#[inline(always)]
fn iq3_xxs(src: &[u8], dst: &mut [f32], emit: impl Fn(f32, u8, bool) -> f32) {
    for (b, y) in blocks!(src, dst, 98, 256) {
        let d = f16_le(b[0], b[1]);
        for ib32 in 0..8 {
            let qs = &b[2 + 8 * ib32..2 + 8 * ib32 + 8];
            let aux = u32_at(b, 2 + 64 + 4 * ib32);
            let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
            for l in 0..4 {
                let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
                let grid1 = IQ3XXS_GRID[qs[2 * l] as usize].to_le_bytes();
                let grid2 = IQ3XXS_GRID[qs[2 * l + 1] as usize].to_le_bytes();
                let out = &mut y[32 * ib32 + 8 * l..32 * ib32 + 8 * l + 8];
                for j in 0..4 {
                    out[j] = emit(db, grid1[j], sign_bit(signs, j));
                    out[j + 4] = emit(db, grid2[j], sign_bit(signs, j + 4));
                }
            }
        }
    }
}

/// `block_iq3_s { f16 d; u8 qs[64]; u8 qh[8]; u8 signs[32]; u8 scales[4]; }`. 9-bit
/// `iq3s_grid` indices (low bits in `qs`, high bits in `qh`), explicit sign bytes, and a 4-bit
/// scale per 32 weights. `emit(db, grid byte, negative)` with `db = d * (1 + 2 * scale)`.
///
/// IQ3_S code: the grid value with its sign, ±{1, 3, 5, ..., 15}. `value = db * code`.
#[inline(always)]
fn iq3_s(src: &[u8], dst: &mut [f32], emit: impl Fn(f32, u8, bool) -> f32) {
    for (b, y) in blocks!(src, dst, 110, 256) {
        let d = f16_le(b[0], b[1]);
        for ib32 in (0..8).step_by(2) {
            let sc = b[106 + ib32 / 2];
            let db = [d * (1 + 2 * (sc & 0xF) as i32) as f32, d * (1 + 2 * (sc >> 4) as i32) as f32];
            for (h, &db) in db.iter().enumerate() {
                let s = ib32 + h; // 32-weight sub-block
                let qs = &b[2 + 8 * s..2 + 8 * s + 8];
                let qh = b[66 + s] as usize;
                let signs = &b[74 + 4 * s..74 + 4 * s + 4];
                for l in 0..4 {
                    let grid1 = IQ3S_GRID[qs[2 * l] as usize | ((qh << (8 - 2 * l)) & 256)].to_le_bytes();
                    let grid2 = IQ3S_GRID[qs[2 * l + 1] as usize | ((qh << (7 - 2 * l)) & 256)].to_le_bytes();
                    let out = &mut y[32 * s + 8 * l..32 * s + 8 * l + 8];
                    for j in 0..4 {
                        out[j] = emit(db, grid1[j], sign_bit(signs[l], j));
                        out[j + 4] = emit(db, grid2[j], sign_bit(signs[l], j + 4));
                    }
                }
            }
        }
    }
}

/// `block_iq1_s { f16 d; u8 qs[32]; u16 qh[8]; }`. 11-bit `iq1s_grid` indices (low bits in
/// `qs`, 3 high bits per group in `qh`), a 3-bit scale and a shift sign per 32 weights.
/// `emit(dl, grid value, delta)` with `dl = d * (2 * scale + 1)` and `delta = ±IQ1S_DELTA`.
///
/// IQ1_S code: the grid value, -1, 0 or 1 (the grid holds signed values; there is no separate
/// sign). `value = dl * (code + delta)`.
#[inline(always)]
fn iq1_s(src: &[u8], dst: &mut [f32], emit: impl Fn(f32, i8, f32) -> f32) {
    for (b, y) in blocks!(src, dst, 50, 256) {
        let d = f16_le(b[0], b[1]);
        for ib in 0..8 {
            let qh = u16_at(b, 34 + 2 * ib);
            let dl = d * (2 * ((qh >> 12) & 7) as i32 + 1) as f32;
            let delta = if qh & 0x8000 != 0 { -IQ1S_DELTA } else { IQ1S_DELTA };
            for l in 0..4 {
                let idx = b[2 + 4 * ib + l] as usize | ((((qh >> (3 * l)) & 7) as usize) << 8);
                let grid = IQ1S_GRID[idx].to_le_bytes();
                for j in 0..8 {
                    y[32 * ib + 8 * l + j] = emit(dl, grid[j] as i8, delta);
                }
            }
        }
    }
}

/// `block_iq1_m { u8 qs[32]; u8 qh[16]; u8 scales[8]; }`. The f16 super-block scale is split
/// over the top nibbles of the four u16 `scales`; their low 12 bits are 3-bit scales, one per
/// 16 weights. Each `qh` byte holds two 3-bit index extensions and two shift signs.
/// `emit(dl, grid value, delta)` with `dl = d * (2 * scale + 1)` and `delta = ±IQ1S_DELTA`.
///
/// IQ1_M code: the grid value, -1, 0 or 1. `value = dl * (code + delta)`.
#[inline(always)]
fn iq1_m(src: &[u8], dst: &mut [f32], emit: impl Fn(f32, i8, f32) -> f32) {
    for (b, y) in blocks!(src, dst, 56, 256) {
        let sc = [u16_at(b, 48), u16_at(b, 50), u16_at(b, 52), u16_at(b, 54)];
        let d_bits = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
        let d = f16::from_bits(d_bits).to_f32();
        for ib in 0..8 {
            let s = sc[ib / 2];
            let dl1 = d * (2 * ((s >> (6 * (ib % 2))) & 7) as i32 + 1) as f32;
            let dl2 = d * (2 * ((s >> (6 * (ib % 2) + 3)) & 7) as i32 + 1) as f32;
            let qs = &b[4 * ib..4 * ib + 4];
            let qh = [b[32 + 2 * ib] as usize, b[32 + 2 * ib + 1] as usize];
            let idx = [
                qs[0] as usize | ((qh[0] << 8) & 0x700),
                qs[1] as usize | ((qh[0] << 4) & 0x700),
                qs[2] as usize | ((qh[1] << 8) & 0x700),
                qs[3] as usize | ((qh[1] << 4) & 0x700),
            ];
            let shift = |bit: bool| if bit { -IQ1S_DELTA } else { IQ1S_DELTA };
            let delta = [
                shift(qh[0] & 0x08 != 0),
                shift(qh[0] & 0x80 != 0),
                shift(qh[1] & 0x08 != 0),
                shift(qh[1] & 0x80 != 0),
            ];
            for l in 0..4 {
                let dl = if l < 2 { dl1 } else { dl2 };
                let grid = IQ1S_GRID[idx[l]].to_le_bytes();
                for j in 0..8 {
                    y[32 * ib + 8 * l + j] = emit(dl, grid[j] as i8, delta[l]);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q4_0_by_hand() {
        let mut b = vec![0u8; 18];
        b[0..2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
        b[2] = 0xF0; // weight 0: nibble 0 -> -8; weight 16: nibble 15 -> 7
        let mut y = [0f32; 32];
        dequantize_blocks(DType::Q4_0, &b, &mut y);
        assert_eq!(y[0], -4.0);
        assert_eq!(y[16], 3.5);
        assert_eq!(y[1], -4.0);
        codes_blocks(DType::Q4_0, &b, &mut y);
        assert_eq!((y[0], y[16], y[1]), (0.0, 15.0, 0.0));
    }

    #[test]
    fn mxfp4_by_hand() {
        let mut b = vec![0u8; 17];
        b[0] = 127; // scale 2^-1
        b[1] = 0xF7; // weight 0: code 7 -> 12; weight 16: code 15 -> -12
        b[2] = 0x91; // weight 1: code 1 -> 1; weight 17: code 9 -> -1
        let mut y = [0f32; 32];
        dequantize_blocks(DType::MXFP4, &b, &mut y);
        assert_eq!((y[0], y[16], y[1], y[17], y[2]), (6.0, -6.0, 0.5, -0.5, 0.0));
        codes_blocks(DType::MXFP4, &b, &mut y);
        assert_eq!((y[0], y[16], y[1], y[17]), (7.0, 15.0, 1.0, 9.0));
        assert_eq!((mxfp4_scale(128), mxfp4_scale(2), mxfp4_scale(1)), (1.0, 2f32.powi(-126), 2f32.powi(-127)));
        assert_eq!(mxfp4_scale(0), 2f32.powi(-128));
    }

    #[test]
    fn nvfp4_by_hand() {
        let mut b = vec![0u8; 36];
        b[0] = 0x38; // group 0: 1 × 2^0, halved
        b[1] = 0x44; // group 1: 1.5 × 2^1, halved
        b[3] = 0x03; // group 3: 3 × 2^-9, halved
        b[4] = 0xF7; // weight 0: code 7 -> 12; weight 8: code 15 -> -12
        b[4 + 8] = 0x21; // weight 16: code 1 -> 1; weight 24: code 2 -> 2
        b[4 + 24 + 7] = 0x90; // weight 55: code 0; weight 63: code 9 -> -1
        let mut y = [0f32; 64];
        dequantize_blocks(DType::NVFP4, &b, &mut y);
        assert_eq!((y[0], y[8], y[1]), (6.0, -6.0, 0.0));
        assert_eq!((y[16], y[24]), (1.5, 3.0));
        assert_eq!((y[55], y[63]), (0.0, -1.5 / 512.0));
        codes_blocks(DType::NVFP4, &b, &mut y);
        assert_eq!((y[0], y[8], y[16], y[24], y[63]), (7.0, 15.0, 1.0, 2.0, 9.0));
        // Zero and not-a-number scales give zero; the largest is 1.75 × 2^8, halved.
        assert_eq!((nvfp4_scale(0), nvfp4_scale(0x7F), nvfp4_scale(0x7E)), (0.0, 0.0, 224.0));
    }

    #[test]
    fn q3_k_scale_unpack_matches_layout() {
        // Low nibbles 1..=8 in bytes 0..8 (scales 0..8), high nibbles (scales 8..16) zero,
        // top bits from bytes 8..12 all 0b01 -> +16.
        let mut s = [0u8; 12];
        for (i, v) in s.iter_mut().take(8).enumerate() {
            *v = i as u8 + 1;
        }
        s[8..12].fill(0b0101_0101);
        let out = q3_k_scales(&s);
        for (i, o) in out[..8].iter().enumerate() {
            assert_eq!(*o, i as u8 + 1 + 16);
        }
        for o in &out[8..] {
            assert_eq!(*o, 16);
        }
    }

    #[test]
    fn short_destination_does_not_panic_in_release_shape() {
        // Only meaningful without debug assertions; with them the contract check fires.
        if cfg!(debug_assertions) {
            return;
        }
        let src = vec![0u8; 34 * 3];
        let mut dst = vec![1f32; 40];
        dequantize_blocks(DType::Q8_0, &src, &mut dst);
        assert!(dst[..32].iter().all(|&v| v == 0.0));

        // Every block type, with a ragged source and destination in both directions.
        use DType::*;
        for dtype in [Q1_0, IQ4_NL, IQ4_XS, TQ1_0, TQ2_0, IQ3_XXS, IQ3_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S, IQ1_M] {
            let (bw, bb) = dtype.block().unwrap();
            let (bw, bb) = (bw as usize, bb as usize);
            for (src_len, dst_len) in [(bb * 2 + 3, bw + 5), (bb - 1, bw), (bb, bw * 3 - 1), (0, bw)] {
                let src = vec![0xA5u8; src_len];
                let mut dst = vec![0f32; dst_len];
                dequantize_blocks(dtype, &src, &mut dst);
                codes_blocks(dtype, &src, &mut dst);
            }
        }
    }

    #[test]
    fn iq4_nl_and_tq1_0_by_hand() {
        let mut b = vec![0u8; 18];
        b[0..2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
        b[2] = 0xF0; // weight 0: kvalues[0] = -127; weight 16: kvalues[15] = 113
        b[3] = 0x78; // weight 1: kvalues[8] = 1; weight 17: kvalues[7] = -10
        let mut y = [0f32; 32];
        dequantize_blocks(DType::IQ4_NL, &b, &mut y);
        assert_eq!((y[0], y[16], y[1], y[17]), (-63.5, 56.5, 0.5, -5.0));
        codes_blocks(DType::IQ4_NL, &b, &mut y);
        assert_eq!((y[0], y[16], y[1], y[17]), (0.0, 15.0, 8.0, 7.0));

        // TQ1_0 packs 5 trits t0..t4 as ceil((t0*81 + t1*27 + t2*9 + t3*3 + t4) * 256 / 243).
        // Trits 2,0,1,2,1 -> 162 + 9 + 6 + 1 = 178 -> ceil(178 * 256 / 243) = 188.
        let mut b = vec![0u8; 54];
        b[0] = 188;
        b[52..54].copy_from_slice(&f16::from_f32(2.0).to_le_bytes());
        let mut y = [0f32; 256];
        codes_blocks(DType::TQ1_0, &b, &mut y);
        assert_eq!([y[0], y[32], y[64], y[96], y[128]], [2.0, 0.0, 1.0, 2.0, 1.0]);
        dequantize_blocks(DType::TQ1_0, &b, &mut y);
        assert_eq!([y[0], y[32], y[64], y[96], y[128]], [2.0, -2.0, 0.0, 2.0, 0.0]);
        // A zero byte is all-zero trits, i.e. -d.
        assert_eq!(y[1], -2.0);
    }

    #[test]
    fn q1_0_by_hand() {
        // Two blocks. The first has scale 0.75 and bits 0, 3 and 127 set; the second has scale
        // 2 and only bit 8 (the lowest bit of its second byte) set.
        let mut b = vec![0u8; 36];
        b[0..2].copy_from_slice(&f16::from_f32(0.75).to_le_bytes());
        b[2] = 0b0000_1001;
        b[17] = 0x80;
        b[18..20].copy_from_slice(&f16::from_f32(2.0).to_le_bytes());
        b[21] = 1;
        let mut y = [0f32; 256];
        dequantize_blocks(DType::Q1_0, &b, &mut y);
        assert_eq!([y[0], y[1], y[2], y[3], y[4]], [0.75, -0.75, -0.75, 0.75, -0.75]);
        assert_eq!((y[126], y[127]), (-0.75, 0.75));
        assert_eq!((y[128 + 7], y[128 + 8], y[128 + 9]), (-2.0, 2.0, -2.0));
        assert_eq!(y.iter().filter(|&&v| v > 0.0).count(), 4);
        codes_blocks(DType::Q1_0, &b, &mut y);
        assert_eq!((y[0], y[1], y[3], y[127], y[136]), (1.0, 0.0, 1.0, 1.0, 1.0));
        assert_eq!(y.iter().sum::<f32>(), 4.0);
    }
}
