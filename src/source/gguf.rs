//! GGUF header parser (versions 1, 2 and 3, little-endian) and a small writer for tests.
//!
//! Layout (v2/v3; v1 uses u32 for every count and string length):
//!
//! ```text
//! "GGUF" u32 version, u64 tensor_count, u64 kv_count
//! kv_count × { string key, u32 value_type, value }
//! tensor_count × { string name, u32 n_dims, u64 dims[n_dims] (innermost first), u32 ggml_type,
//!                  u64 offset (relative to the data section) }
//! padding to `general.alignment` (default 32), then the data section.
//! ```
//!
//! The input is untrusted: every read is bounds-checked, every size computation is checked, and
//! no allocation is sized from a count that has not been checked against the remaining bytes.

use super::{DType, TensorMeta};
use anyhow::{Context, Result, anyhow, bail};

const DEFAULT_ALIGNMENT: u64 = 32;
/// Array elements shown in a metadata summary.
const PREVIEW_ELEMENTS: usize = 8;
/// Characters kept of a string inside an array summary.
const PREVIEW_STRING_CHARS: usize = 48;
/// Characters kept of a top-level string value.
const MAX_STRING_CHARS: usize = 2000;
/// Arrays of arrays deeper than this are rejected.
const MAX_ARRAY_DEPTH: u32 = 8;
/// ggml allows 4 dimensions; be a little lenient.
const MAX_DIMS: u32 = 8;
/// Upper bound for any `Vec::with_capacity` taken from a file count.
const MAX_PREALLOC: usize = 4096;

// GGUF metadata value types.
const T_U8: u32 = 0;
const T_I8: u32 = 1;
const T_U16: u32 = 2;
const T_I16: u32 = 3;
const T_U32: u32 = 4;
const T_I32: u32 = 5;
const T_F32: u32 = 6;
const T_BOOL: u32 = 7;
const T_STRING: u32 = 8;
const T_ARRAY: u32 = 9;
const T_U64: u32 = 10;
const T_I64: u32 = 11;
const T_F64: u32 = 12;

/// Name, and `(weights per block, bytes per block)` where known, of every GGML type id.
fn ggml_type_info(id: u32) -> Option<(&'static str, Option<(u64, u64)>)> {
    Some(match id {
        0 => ("F32", Some((1, 4))),
        1 => ("F16", Some((1, 2))),
        2 => ("Q4_0", Some((32, 18))),
        3 => ("Q4_1", Some((32, 20))),
        4 => ("Q4_2", None), // removed from ggml
        5 => ("Q4_3", None), // removed from ggml
        6 => ("Q5_0", Some((32, 22))),
        7 => ("Q5_1", Some((32, 24))),
        8 => ("Q8_0", Some((32, 34))),
        9 => ("Q8_1", Some((32, 40))),
        10 => ("Q2_K", Some((256, 84))),
        11 => ("Q3_K", Some((256, 110))),
        12 => ("Q4_K", Some((256, 144))),
        13 => ("Q5_K", Some((256, 176))),
        14 => ("Q6_K", Some((256, 210))),
        15 => ("Q8_K", Some((256, 292))),
        16 => ("IQ2_XXS", Some((256, 66))),
        17 => ("IQ2_XS", Some((256, 74))),
        18 => ("IQ3_XXS", Some((256, 98))),
        19 => ("IQ1_S", Some((256, 50))),
        20 => ("IQ4_NL", Some((32, 18))),
        21 => ("IQ3_S", Some((256, 110))),
        22 => ("IQ2_S", Some((256, 82))),
        23 => ("IQ4_XS", Some((256, 136))),
        24 => ("I8", Some((1, 1))),
        25 => ("I16", Some((1, 2))),
        26 => ("I32", Some((1, 4))),
        27 => ("I64", Some((1, 8))),
        28 => ("F64", Some((1, 8))),
        29 => ("IQ1_M", Some((256, 56))),
        30 => ("BF16", Some((1, 2))),
        // Interleaved variants, removed from GGUF files; same block size as their base type.
        31 => ("Q4_0_4_4", Some((32, 18))),
        32 => ("Q4_0_4_8", Some((32, 18))),
        33 => ("Q4_0_8_8", Some((32, 18))),
        34 => ("TQ1_0", Some((256, 54))),
        35 => ("TQ2_0", Some((256, 66))),
        36 => ("IQ4_NL_4_4", Some((32, 18))),
        37 => ("IQ4_NL_4_8", Some((32, 18))),
        38 => ("IQ4_NL_8_8", Some((32, 18))),
        39 => ("MXFP4", Some((32, 17))),
        40 => ("NVFP4", Some((64, 36))),
        41 => ("Q1_0", Some((128, 18))),
        42 => ("Q2_0", Some((64, 18))),
        43 => ("F8_E4M3", Some((1, 1))),
        _ => return None,
    })
}

/// Name of a GGML tensor type id, if known (including types that cannot be decoded).
pub fn ggml_type_name(id: u32) -> Option<&'static str> {
    ggml_type_info(id).map(|(name, _)| name)
}

/// The [`DType`] of a GGML type id. Ids without a decoder become [`DType::Unsupported`].
pub fn dtype_from_ggml(id: u32) -> DType {
    match id {
        0 => DType::F32,
        1 => DType::F16,
        2 => DType::Q4_0,
        3 => DType::Q4_1,
        6 => DType::Q5_0,
        7 => DType::Q5_1,
        8 => DType::Q8_0,
        10 => DType::Q2_K,
        11 => DType::Q3_K,
        12 => DType::Q4_K,
        13 => DType::Q5_K,
        14 => DType::Q6_K,
        15 => DType::Q8_K,
        16 => DType::IQ2_XXS,
        17 => DType::IQ2_XS,
        18 => DType::IQ3_XXS,
        19 => DType::IQ1_S,
        20 => DType::IQ4_NL,
        21 => DType::IQ3_S,
        22 => DType::IQ2_S,
        23 => DType::IQ4_XS,
        24 => DType::I8,
        25 => DType::I16,
        26 => DType::I32,
        27 => DType::I64,
        28 => DType::F64,
        29 => DType::IQ1_M,
        30 => DType::BF16,
        34 => DType::TQ1_0,
        35 => DType::TQ2_0,
        39 => DType::MXFP4,
        40 => DType::NVFP4,
        41 => DType::Q1_0,
        other => DType::Unsupported(other),
    }
}

/// Bounds-checked little-endian cursor.
struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
    /// Counts and string lengths are u64 (v2+) rather than u32 (v1).
    wide: bool,
}

impl<'a> Reader<'a> {
    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.buf.len())
            .ok_or_else(|| anyhow!("file ends early: need {n} bytes at offset {}", self.pos))?;
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        let s = self.take(N)?;
        let mut a = [0u8; N];
        a.copy_from_slice(s);
        Ok(a)
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    /// A count or length: u64 in v2+, u32 in v1.
    fn count(&mut self) -> Result<u64> {
        if self.wide { self.u64() } else { self.u32().map(u64::from) }
    }

    fn string(&mut self) -> Result<&'a [u8]> {
        let at = self.pos;
        let n = self.count()?;
        let n = usize::try_from(n)
            .ok()
            .filter(|&n| n <= self.remaining())
            .ok_or_else(|| anyhow!("string at offset {at} claims {n} bytes, more than the file holds"))?;
        self.take(n)
    }

    /// Checks that `count` items of at least `min_size` bytes each could fit in what is left.
    fn check_plausible(&self, count: u64, min_size: u64, what: &str) -> Result<()> {
        let fits = count.checked_mul(min_size).is_some_and(|need| need <= self.remaining() as u64);
        if !fits {
            bail!("{what} count {count} at offset {} is larger than the file allows", self.pos);
        }
        Ok(())
    }
}

/// Fixed byte size of a scalar metadata type; `None` for strings, arrays and unknown types.
fn scalar_size(ty: u32) -> Option<usize> {
    Some(match ty {
        T_U8 | T_I8 | T_BOOL => 1,
        T_U16 | T_I16 => 2,
        T_U32 | T_I32 | T_F32 => 4,
        T_U64 | T_I64 | T_F64 => 8,
        _ => return None,
    })
}

fn value_type_name(ty: u32) -> &'static str {
    match ty {
        T_U8 => "u8",
        T_I8 => "i8",
        T_U16 => "u16",
        T_I16 => "i16",
        T_U32 => "u32",
        T_I32 => "i32",
        T_F32 => "f32",
        T_BOOL => "bool",
        T_STRING => "strings",
        T_ARRAY => "arrays",
        T_U64 => "u64",
        T_I64 => "i64",
        T_F64 => "f64",
        _ => "?",
    }
}

/// Formats one scalar from exactly `scalar_size(ty)` bytes.
fn format_scalar(ty: u32, b: &[u8]) -> String {
    fn arr<const N: usize>(b: &[u8]) -> [u8; N] {
        let mut a = [0u8; N];
        a.copy_from_slice(&b[..N]);
        a
    }
    match ty {
        T_U8 => b[0].to_string(),
        T_I8 => (b[0] as i8).to_string(),
        T_U16 => u16::from_le_bytes(arr(b)).to_string(),
        T_I16 => i16::from_le_bytes(arr(b)).to_string(),
        T_U32 => u32::from_le_bytes(arr(b)).to_string(),
        T_I32 => i32::from_le_bytes(arr(b)).to_string(),
        T_F32 => f32::from_le_bytes(arr(b)).to_string(),
        T_BOOL => (b[0] != 0).to_string(),
        T_U64 => u64::from_le_bytes(arr(b)).to_string(),
        T_I64 => i64::from_le_bytes(arr(b)).to_string(),
        T_F64 => f64::from_le_bytes(arr(b)).to_string(),
        _ => String::new(),
    }
}

/// Up to `max_chars` characters of possibly invalid UTF-8, with "…" if cut.
fn truncated_text(bytes: &[u8], max_chars: usize) -> String {
    // A char (or a replacement for invalid bytes) never takes more than 4 bytes, so a string
    // longer than this prefix has more than `max_chars` chars.
    let limit = max_chars.saturating_mul(4);
    let cut = bytes.len() > limit;
    let text = String::from_utf8_lossy(&bytes[..bytes.len().min(limit)]);
    let mut chars = text.chars();
    let mut out: String = chars.by_ref().take(max_chars).collect();
    if cut || chars.next().is_some() {
        out.push('…');
    }
    out
}

/// Reads one metadata value of type `ty`. Returns its display string when `want` is set;
/// otherwise only skips over it (so that huge arrays are not formatted element by element).
fn read_value(r: &mut Reader, ty: u32, want: bool, in_array: bool, depth: u32) -> Result<Option<String>> {
    if let Some(size) = scalar_size(ty) {
        let b = r.take(size)?;
        return Ok(want.then(|| format_scalar(ty, b)));
    }
    match ty {
        T_STRING => {
            let s = r.string()?;
            Ok(want.then(|| {
                if in_array {
                    format!("{:?}", truncated_text(s, PREVIEW_STRING_CHARS))
                } else {
                    truncated_text(s, MAX_STRING_CHARS)
                }
            }))
        }
        T_ARRAY => read_array(r, want, depth + 1),
        other => bail!("unknown metadata value type {other} at offset {}", r.pos),
    }
}

/// Reads an array value: `u32 element_type, count, elements`. Summarised as
/// `[n type] first, second, …`.
fn read_array(r: &mut Reader, want: bool, depth: u32) -> Result<Option<String>> {
    if depth > MAX_ARRAY_DEPTH {
        bail!("metadata arrays nested more than {MAX_ARRAY_DEPTH} deep");
    }
    let ety = r.u32()?;
    let n = r.count()?;
    let mut shown: Vec<String> = Vec::new();
    if let Some(size) = scalar_size(ety) {
        r.check_plausible(n, size as u64, "array element")?;
        // Plausibility check passed, so n * size fits in usize and in the file.
        let bytes = r.take(n as usize * size)?;
        if want {
            shown = bytes.chunks_exact(size).take(PREVIEW_ELEMENTS).map(|b| format_scalar(ety, b)).collect();
        }
    } else {
        let min_size = match ety {
            T_STRING => {
                if r.wide {
                    8
                } else {
                    4
                }
            }
            T_ARRAY => {
                if r.wide {
                    12
                } else {
                    8
                }
            }
            other => bail!("unknown array element type {other} at offset {}", r.pos),
        };
        r.check_plausible(n, min_size, "array element")?;
        for i in 0..n {
            let keep = want && (i as usize) < PREVIEW_ELEMENTS;
            if let Some(s) = read_value(r, ety, keep, true, depth)? {
                shown.push(s);
            }
        }
    }
    if !want {
        return Ok(None);
    }
    let mut out = format!("[{n} {}]", value_type_name(ety));
    if !shown.is_empty() {
        out.push(' ');
        out.push_str(&shown.join(", "));
        if n > shown.len() as u64 {
            out.push_str(", …");
        }
    }
    Ok(Some(out))
}

/// Reads one metadata value in full.
fn read_full(r: &mut Reader, ty: u32, depth: u32) -> Result<MetaValue> {
    Ok(match ty {
        T_U8 => MetaValue::U8(r.take(1)?[0]),
        T_I8 => MetaValue::I8(r.take(1)?[0] as i8),
        T_U16 => MetaValue::U16(u16::from_le_bytes(r.array()?)),
        T_I16 => MetaValue::I16(i16::from_le_bytes(r.array()?)),
        T_U32 => MetaValue::U32(r.u32()?),
        T_I32 => MetaValue::I32(i32::from_le_bytes(r.array()?)),
        T_F32 => MetaValue::F32(f32::from_le_bytes(r.array()?)),
        T_BOOL => MetaValue::Bool(r.take(1)?[0] != 0),
        T_STRING => MetaValue::Str(String::from_utf8_lossy(r.string()?).into_owned()),
        T_U64 => MetaValue::U64(r.u64()?),
        T_I64 => MetaValue::I64(i64::from_le_bytes(r.array()?)),
        T_F64 => MetaValue::F64(f64::from_le_bytes(r.array()?)),
        T_ARRAY => {
            if depth >= MAX_ARRAY_DEPTH {
                bail!("metadata arrays nested more than {MAX_ARRAY_DEPTH} deep");
            }
            let ety = r.u32()?;
            let n = r.count()?;
            // Every element takes at least one byte.
            r.check_plausible(n, 1, "array element")?;
            let mut items = Vec::with_capacity(n as usize);
            for _ in 0..n {
                items.push(read_full(r, ety, depth + 1)?);
            }
            MetaValue::Array(items)
        }
        other => bail!("unknown metadata value type {other} at offset {}", r.pos),
    })
}

/// Reads the metadata of a GGUF file with every value in full, including the large arrays
/// (the tokenizer's vocabulary, for example) that [`parse`] only summarises.
pub fn read_metadata(bytes: &[u8]) -> Result<std::collections::HashMap<String, MetaValue>> {
    let mut r = Reader { buf: bytes, pos: 0, wide: true };
    if r.take(4).context("not a GGUF file: too short")? != b"GGUF" {
        bail!("not a GGUF file (bad magic)");
    }
    match r.u32().context("truncated GGUF header")? {
        1 => r.wide = false,
        2 | 3 => {}
        v => bail!("unsupported GGUF version {v}"),
    }
    let _tensor_count = r.count()?;
    let kv_count = r.count()?;
    r.check_plausible(kv_count, 6, "metadata key/value")?;
    let mut out = std::collections::HashMap::new();
    for _ in 0..kv_count {
        let key = String::from_utf8_lossy(r.string()?).into_owned();
        let ty = r.u32()?;
        let value = read_full(&mut r, ty, 0).with_context(|| format!("metadata {key}"))?;
        out.insert(key, value);
    }
    Ok(out)
}

impl MetaValue {
    /// The value as a number, for any numeric or boolean variant.
    pub fn as_f64(&self) -> Option<f64> {
        Some(match self {
            MetaValue::U8(v) => *v as f64,
            MetaValue::I8(v) => *v as f64,
            MetaValue::U16(v) => *v as f64,
            MetaValue::I16(v) => *v as f64,
            MetaValue::U32(v) => *v as f64,
            MetaValue::I32(v) => *v as f64,
            MetaValue::F32(v) => *v as f64,
            MetaValue::Bool(v) => u8::from(*v) as f64,
            MetaValue::U64(v) => *v as f64,
            MetaValue::I64(v) => *v as f64,
            MetaValue::F64(v) => *v,
            MetaValue::Str(_) | MetaValue::Array(_) => return None,
        })
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            MetaValue::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[MetaValue]> {
        match self {
            MetaValue::Array(a) => Some(a),
            _ => None,
        }
    }
}

struct RawTensor {
    name: String,
    /// Innermost first, as stored.
    dims: Vec<u64>,
    ggml_type: u32,
    rel_offset: u64,
}

#[allow(clippy::type_complexity)]
/// Parses a GGUF file. `file_index` is stored in each returned [`TensorMeta::file`].
///
/// Metadata is returned in file order with display-ready values, preceded by a synthetic
/// `GGUF.version` entry.
pub fn parse(bytes: &[u8], file_index: usize) -> Result<(Vec<TensorMeta>, Vec<(String, String)>)> {
    let mut r = Reader { buf: bytes, pos: 0, wide: true };
    if r.take(4).context("not a GGUF file: too short")? != b"GGUF" {
        bail!("not a GGUF file (bad magic)");
    }
    let version = r.u32().context("truncated GGUF header")?;
    match version {
        1 => r.wide = false,
        2 | 3 => {}
        v if v.swap_bytes() >= 1 && v.swap_bytes() <= 3 => {
            bail!("big-endian GGUF files are not supported (version field reads {v:#010x})")
        }
        v => bail!("unsupported GGUF version {v}"),
    }
    let tensor_count = r.count().context("truncated GGUF header")?;
    let kv_count = r.count().context("truncated GGUF header")?;

    // Smallest possible key/value: empty key, type, one-byte value.
    let min_kv = if r.wide { 8 + 4 + 1 } else { 4 + 4 + 1 };
    r.check_plausible(kv_count, min_kv, "metadata key/value")?;
    let mut metadata = Vec::with_capacity((kv_count as usize).saturating_add(1).min(MAX_PREALLOC));
    metadata.push(("GGUF.version".to_owned(), version.to_string()));
    let mut alignment = DEFAULT_ALIGNMENT;
    for i in 0..kv_count {
        let key_bytes = r.string().with_context(|| format!("metadata entry {i}"))?;
        let key = String::from_utf8_lossy(key_bytes).into_owned();
        let ty = r.u32().with_context(|| format!("metadata {key}"))?;
        if key == "general.alignment" {
            let at = r.pos;
            let value = match ty {
                T_U8 => u64::from(r.take(1)?[0]),
                T_U16 => u64::from(u16::from_le_bytes(r.array()?)),
                T_U32 => u64::from(r.u32()?),
                T_U64 => r.u64()?,
                T_I32 => u64::try_from(i32::from_le_bytes(r.array()?)).unwrap_or(0),
                other => bail!("general.alignment has type {} (expected an unsigned integer)", value_type_name(other)),
            };
            if value == 0 || !value.is_power_of_two() {
                bail!("general.alignment at offset {at} is {value}, which is not a power of two");
            }
            alignment = value;
            metadata.push((key, value.to_string()));
            continue;
        }
        let value =
            read_value(&mut r, ty, true, false, 0).with_context(|| format!("metadata {key}"))?.unwrap_or_default();
        metadata.push((key, value));
    }

    // Smallest possible tensor info: empty name, n_dims, type, offset.
    let min_tensor = if r.wide { 8 + 4 + 4 + 8 } else { 4 + 4 + 4 + 4 };
    r.check_plausible(tensor_count, min_tensor, "tensor")?;
    let mut raw = Vec::with_capacity((tensor_count as usize).min(MAX_PREALLOC));
    for i in 0..tensor_count {
        let t = read_tensor_info(&mut r).with_context(|| format!("tensor info {i}"))?;
        raw.push(t);
    }

    let header_end = r.pos as u64;
    let data_start = header_end.checked_next_multiple_of(alignment).context("data section offset overflows")?;
    let file_len = bytes.len() as u64;
    if !raw.is_empty() && data_start > file_len {
        bail!("file ends before the tensor data section (expected at offset {data_start}, file is {file_len} bytes)");
    }

    // Absolute starts of all tensors, sorted, for sizing tensors of unknown types.
    let mut starts: Vec<u64> = raw.iter().filter_map(|t| data_start.checked_add(t.rel_offset)).collect();
    starts.sort_unstable();

    let mut tensors = Vec::with_capacity(raw.len());
    for t in raw {
        let meta = tensor_meta(t, data_start, file_len, &starts, file_index)?;
        tensors.push(meta);
    }
    Ok((tensors, metadata))
}

fn read_tensor_info(r: &mut Reader) -> Result<RawTensor> {
    let name = String::from_utf8_lossy(r.string()?).into_owned();
    let n_dims = r.u32()?;
    if n_dims > MAX_DIMS {
        bail!("tensor {name} has {n_dims} dimensions (at most {MAX_DIMS} are allowed)");
    }
    let mut dims = Vec::with_capacity(n_dims as usize);
    for _ in 0..n_dims {
        dims.push(r.count()?);
    }
    let ggml_type = r.u32()?;
    let rel_offset = r.u64()?;
    Ok(RawTensor { name, dims, ggml_type, rel_offset })
}

fn tensor_meta(t: RawTensor, data_start: u64, file_len: u64, starts: &[u64], file_index: usize) -> Result<TensorMeta> {
    let RawTensor { name, dims, ggml_type, rel_offset } = t;
    let count = dims
        .iter()
        .try_fold(1u64, |a, &d| a.checked_mul(d))
        .with_context(|| format!("tensor {name}: element count overflows"))?;
    let offset = data_start
        .checked_add(rel_offset)
        .filter(|&o| o <= file_len)
        .with_context(|| format!("tensor {name}: data offset {rel_offset} is outside the file"))?;
    let dtype = dtype_from_ggml(ggml_type);
    let innermost = dims.first().copied().unwrap_or(1);

    // Bytes for `count` weights in blocks of `bw` weights / `bb` bytes, if well formed.
    let sized = |bw: u64, bb: u64| -> Option<u64> {
        if !innermost.is_multiple_of(bw) {
            return None;
        }
        (count / bw).checked_mul(bb)
    };

    let byte_len = if let Some((bw, bb)) = dtype.block() {
        let type_name = dtype.name();
        if !innermost.is_multiple_of(bw) {
            bail!("tensor {name}: row length {innermost} is not a multiple of the {type_name} block size {bw}");
        }
        let len = sized(bw, bb).with_context(|| format!("tensor {name}: byte size overflows"))?;
        if offset.checked_add(len).is_none_or(|end| end > file_len) {
            bail!("tensor {name}: {len} bytes at offset {offset} extend past the end of the file ({file_len} bytes)");
        }
        len
    } else {
        // Unknown layout: use the known type size if it fits, else everything up to the next
        // tensor (or the end of the file).
        let known = ggml_type_info(ggml_type)
            .and_then(|(_, size)| size)
            .and_then(|(bw, bb)| sized(bw, bb))
            .filter(|&len| offset.checked_add(len).is_some_and(|end| end <= file_len));
        known.unwrap_or_else(|| {
            let next = starts.get(starts.partition_point(|&s| s <= offset)).copied().unwrap_or(file_len);
            next.min(file_len) - offset
        })
    };

    let shape: Vec<u64> = dims.into_iter().rev().collect();
    Ok(TensorMeta::new(name, shape, dtype, file_index, offset, byte_len))
}

// ---------------------------------------------------------------------------------------------
// Writer (for tests and sample files).
// ---------------------------------------------------------------------------------------------

/// A metadata value for [`build`].
#[derive(Clone, Debug, PartialEq)]
pub enum MetaValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    U64(u64),
    I64(i64),
    F64(f64),
    /// Element type is taken from the first element (`u8` when empty). All elements must
    /// have the same variant.
    Array(Vec<MetaValue>),
}

impl MetaValue {
    fn type_id(&self) -> u32 {
        match self {
            MetaValue::U8(_) => T_U8,
            MetaValue::I8(_) => T_I8,
            MetaValue::U16(_) => T_U16,
            MetaValue::I16(_) => T_I16,
            MetaValue::U32(_) => T_U32,
            MetaValue::I32(_) => T_I32,
            MetaValue::F32(_) => T_F32,
            MetaValue::Bool(_) => T_BOOL,
            MetaValue::Str(_) => T_STRING,
            MetaValue::U64(_) => T_U64,
            MetaValue::I64(_) => T_I64,
            MetaValue::F64(_) => T_F64,
            MetaValue::Array(_) => T_ARRAY,
        }
    }

    fn write(&self, out: &mut Vec<u8>) {
        match self {
            MetaValue::U8(v) => out.push(*v),
            MetaValue::I8(v) => out.extend(v.to_le_bytes()),
            MetaValue::U16(v) => out.extend(v.to_le_bytes()),
            MetaValue::I16(v) => out.extend(v.to_le_bytes()),
            MetaValue::U32(v) => out.extend(v.to_le_bytes()),
            MetaValue::I32(v) => out.extend(v.to_le_bytes()),
            MetaValue::F32(v) => out.extend(v.to_le_bytes()),
            MetaValue::Bool(v) => out.push(u8::from(*v)),
            MetaValue::Str(s) => write_str(out, s),
            MetaValue::U64(v) => out.extend(v.to_le_bytes()),
            MetaValue::I64(v) => out.extend(v.to_le_bytes()),
            MetaValue::F64(v) => out.extend(v.to_le_bytes()),
            MetaValue::Array(items) => {
                let ety = items.first().map_or(T_U8, MetaValue::type_id);
                out.extend(ety.to_le_bytes());
                out.extend((items.len() as u64).to_le_bytes());
                for item in items {
                    assert_eq!(item.type_id(), ety, "GGUF arrays must be homogeneous");
                    item.write(out);
                }
            }
        }
    }
}

fn write_str(out: &mut Vec<u8>, s: &str) {
    out.extend((s.len() as u64).to_le_bytes());
    out.extend(s.as_bytes());
}

/// A tensor for [`build`]: name, shape outermost-first (PyTorch order), GGML type id, raw
/// data bytes.
pub type BuildTensor<'a> = (&'a str, &'a [u64], u32, &'a [u8]);

/// Writes a GGUF v3 file. Tensor data is laid out in order, each tensor aligned to
/// `general.alignment` (taken from `metadata` if present as `MetaValue::U32`, else 32).
/// The data bytes are written as given; nothing checks them against the shape and type.
pub fn build(metadata: &[(&str, MetaValue)], tensors: &[BuildTensor]) -> Vec<u8> {
    let alignment = metadata
        .iter()
        .find_map(|(k, v)| match (k, v) {
            (&"general.alignment", MetaValue::U32(a)) => Some(u64::from(*a).max(1)),
            _ => None,
        })
        .unwrap_or(DEFAULT_ALIGNMENT) as usize;
    let mut out = Vec::new();
    out.extend(b"GGUF");
    out.extend(3u32.to_le_bytes());
    out.extend((tensors.len() as u64).to_le_bytes());
    out.extend((metadata.len() as u64).to_le_bytes());
    for (key, value) in metadata {
        write_str(&mut out, key);
        out.extend(value.type_id().to_le_bytes());
        value.write(&mut out);
    }
    let mut rel = 0usize;
    for (name, shape, ty, data) in tensors {
        write_str(&mut out, name);
        out.extend((shape.len() as u32).to_le_bytes());
        for d in shape.iter().rev() {
            out.extend(d.to_le_bytes());
        }
        out.extend(ty.to_le_bytes());
        out.extend((rel as u64).to_le_bytes());
        rel = (rel + data.len()).next_multiple_of(alignment);
    }
    out.resize(out.len().next_multiple_of(alignment), 0);
    let data_start = out.len();
    for (_, _, _, data) in tensors {
        out.extend(*data);
        out.resize(data_start + (out.len() - data_start).next_multiple_of(alignment), 0);
    }
    out
}
