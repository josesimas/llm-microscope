"""Generates golden fixtures for the GGML dequantizers in src/decode/ggml_quant.rs.

For every supported block type this writes two files to tests/fixtures/:

    <type>.bin   raw quantized block bytes
    <type>.f32   reference dequantized values, little-endian f32

The reference values come from gguf-py (`gguf.quants.dequantize`), which mirrors
`dequantize_row_*` in llama.cpp's ggml-quants.c operation for operation.

* Q4_0, Q4_1, Q5_0, Q5_1, Q8_0: a deterministic pseudo-random array (with outliers, an
  all-zero block and a one-signed block) is quantized with `gguf.quants.quantize`. Two more
  blocks of random bytes with chosen finite scales are appended so every code value occurs.
* Q2_K .. Q6_K: gguf-py has no quantizer for the K types, so superblocks are built from
  random bytes (every bit pattern of the quant and scale fields is valid) with the f16 scale
  fields overwritten by chosen finite values, plus an all-zero superblock.
* Q8_K: gguf-py has neither a quantizer nor a dequantizer. Blocks are built the same way and
  the reference is computed here as `float32(d) * float32(q)`, which is exactly what
  `dequantize_row_q8_K` does (one IEEE single multiply, so numpy and C agree).
* TQ1_0, TQ2_0: pseudo-random data quantized with gguf-py, plus two random-byte blocks.
* IQ4_NL, IQ4_XS, IQ3_XXS, IQ3_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S, IQ1_M: gguf-py can only
  dequantize these, so blocks are random bytes with finite f16 scales (for IQ1_M the scale is
  spread over the top nibbles of its four u16 sub-scales), plus an all-zero block. gguf-py's
  grids are an independent re-encoding of the ggml-common.h tables, so these fixtures also
  check src/decode/iq_tables.rs.

Usage (needs numpy and gguf):  python tools/make_quant_fixtures.py
"""

from __future__ import annotations

import pathlib
import struct

import numpy as np
from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType as T
from gguf import quants

OUT = pathlib.Path(__file__).resolve().parent.parent / "tests" / "fixtures"
rng = np.random.default_rng(20241205)


def f16_bytes(v: float) -> bytes:
    return np.array([v], dtype=np.float16).tobytes()


def source_values(n_blocks: int, block: int) -> np.ndarray:
    """Pseudo-random weights with outliers, an all-zero block and a one-signed block."""
    x = rng.normal(0.0, 0.05, size=(n_blocks, block)).astype(np.float32)
    x[1, 3] = 2.5  # positive outlier
    x[1, 17] = -1.75  # negative outlier
    x[2, :] = 0.0  # all-zero block
    x[3, :] = -np.abs(x[3, :]) - 0.01  # all negative
    return x.reshape(-1)


def random_blocks(qtype: T, n: int, scale_fields: list[tuple[int, list[float]]]) -> bytes:
    """`n` blocks of random bytes. `scale_fields` lists (byte offset, values per block) of f16
    fields to overwrite so the scales are finite."""
    _, size = GGML_QUANT_SIZES[qtype]
    out = bytearray()
    for i in range(n):
        b = bytearray(rng.integers(0, 256, size=size, dtype=np.uint8).tobytes())
        for off, values in scale_fields:
            b[off:off + 2] = f16_bytes(values[i])
        out += b
    return bytes(out)


def write(name: str, raw: bytes, values: np.ndarray) -> None:
    values = np.asarray(values, dtype=np.float32).reshape(-1)
    bw, bb = GGML_QUANT_SIZES[T[name]]
    assert len(raw) % bb == 0 and len(raw) // bb * bw == values.size, name
    (OUT / f"{name.lower()}.bin").write_bytes(raw)
    (OUT / f"{name.lower()}.f32").write_bytes(values.astype("<f4").tobytes())
    print(f"{name}: {len(raw) // bb} blocks, {values.size} weights")


def dequant(raw: bytes, qtype: T) -> np.ndarray:
    return quants.dequantize(np.frombuffer(raw, dtype=np.uint8), qtype)


def legacy_types() -> None:
    # Byte offsets of the f16 fields (d, and m where present) within each block.
    fields = {
        T.Q4_0: [0],
        T.Q4_1: [0, 2],
        T.Q5_0: [0],
        T.Q5_1: [0, 2],
        T.Q8_0: [0],
    }
    scale_values = [[0.0123, -0.5], [-0.003, 1.0e-6]]  # second set: m, includes a subnormal
    for qtype, offs in fields.items():
        bw, _ = GGML_QUANT_SIZES[qtype]
        x = source_values(4, bw)
        q = quants.quantize(x, qtype).tobytes()
        q += random_blocks(qtype, 2, [(off, scale_values[k]) for k, off in enumerate(offs)])
        write(qtype.name, q, dequant(q, qtype))


def k_types() -> None:
    # (type, offsets of the f16 d and dmin fields)
    layouts = {
        T.Q2_K: [80, 82],
        T.Q3_K: [108],
        T.Q4_K: [0, 2],
        T.Q5_K: [0, 2],
        T.Q6_K: [208],
    }
    d_values = [0.0123, -1.5, 3.0e-7]  # the last is an f16 subnormal
    m_values = [0.0031, 0.25, -0.001]
    for qtype, offs in layouts.items():
        _, size = GGML_QUANT_SIZES[qtype]
        sets = [d_values, m_values]
        raw = random_blocks(qtype, 3, [(off, sets[k]) for k, off in enumerate(offs)])
        raw += bytes(size)  # an all-zero superblock
        write(qtype.name, raw, dequant(raw, qtype))


def q8_k() -> None:
    blocks = []
    values = []
    for d in [0.0123, -2.75, 1.0e-30, 0.0]:
        qs = rng.integers(-128, 128, size=256, dtype=np.int8)
        bsums = qs.reshape(16, 16).astype(np.int16).sum(axis=1).astype("<i2")
        blocks.append(struct.pack("<f", d) + qs.tobytes() + bsums.tobytes())
        values.append(np.float32(d) * qs.astype(np.float32))
    write("Q8_K", b"".join(blocks), np.concatenate(values))


def ternary_types() -> None:
    # gguf-py quantizes TQ1_0 / TQ2_0; random blocks are appended so every digit occurs
    # (TQ2_0 digit 3, never produced by the quantizer, decodes as 2 * d).
    for qtype, d_off in [(T.TQ1_0, 52), (T.TQ2_0, 64)]:
        x = source_values(4, 256)
        q = quants.quantize(x, qtype).tobytes()
        q += random_blocks(qtype, 2, [(d_off, [0.0123, -3.0e-7])])
        write(qtype.name, q, dequant(q, qtype))


def iq_types() -> None:
    # gguf-py has no quantizer for the i-quants. Every bit pattern of their index, sign and
    # scale fields is valid, so blocks are random bytes with the f16 `d` (at offset 0)
    # overwritten, plus an all-zero block.
    d_values = [0.0123, -1.5, 3.0e-7]
    for qtype in [T.IQ4_NL, T.IQ4_XS, T.IQ3_XXS, T.IQ3_S, T.IQ2_XXS, T.IQ2_XS, T.IQ2_S, T.IQ1_S]:
        _, size = GGML_QUANT_SIZES[qtype]
        raw = random_blocks(qtype, 3, [(0, d_values)]) + bytes(size)
        write(qtype.name, raw, dequant(raw, qtype))

    # IQ1_M keeps its f16 `d` in the top nibbles of the four u16 scales (bytes 48..56).
    _, size = GGML_QUANT_SIZES[T.IQ1_M]
    raw = bytearray(random_blocks(T.IQ1_M, 3, []))
    for i, d in enumerate(d_values):
        bits = int(np.array([d], dtype=np.float16).view(np.uint16)[0])
        for k in range(4):
            at = i * size + 48 + 2 * k
            sc = int.from_bytes(raw[at:at + 2], "little")
            sc = (sc & 0x0FFF) | (((bits >> (4 * k)) & 0xF) << 12)
            raw[at:at + 2] = sc.to_bytes(2, "little")
    raw = bytes(raw) + bytes(size)
    write("IQ1_M", raw, dequant(raw, T.IQ1_M))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    # Order matters: all fixtures share one seeded generator, so new types go last to keep
    # the bytes of existing fixtures unchanged.
    legacy_types()
    k_types()
    q8_k()
    ternary_types()
    iq_types()
