//! Safetensors: an 8-byte little-endian header length, a JSON header, then raw tensor data.

use super::{DType, TensorMeta};
use anyhow::{Context, Result, bail};
use serde_json::Value;

/// Headers larger than this are rejected; the reference implementation uses the same limit.
const MAX_HEADER: u64 = 100 * 1024 * 1024;

#[allow(clippy::type_complexity)]
pub fn parse(bytes: &[u8], file_index: usize) -> Result<(Vec<TensorMeta>, Vec<(String, String)>)> {
    if bytes.len() < 8 {
        bail!("file is too short to be a safetensors file");
    }
    let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap());
    if header_len > MAX_HEADER || header_len > bytes.len() as u64 - 8 {
        bail!("not a safetensors file (header length {header_len} is not plausible)");
    }
    let data_start = 8 + header_len;
    let data_len = bytes.len() as u64 - data_start;
    let header: Value =
        serde_json::from_slice(&bytes[8..data_start as usize]).context("safetensors header is not valid JSON")?;
    let Value::Object(map) = header else { bail!("safetensors header is not a JSON object") };

    let mut tensors = Vec::new();
    let mut metadata = Vec::new();
    for (name, entry) in map {
        if name == "__metadata__" {
            if let Value::Object(m) = entry {
                for (k, v) in m {
                    let v = match v {
                        Value::String(s) => s,
                        other => other.to_string(),
                    };
                    metadata.push((k, v));
                }
            }
            continue;
        }
        let dtype_name =
            entry.get("dtype").and_then(Value::as_str).with_context(|| format!("{name}: missing dtype"))?;
        let dtype = match dtype_name {
            "F64" => DType::F64,
            "F32" => DType::F32,
            "F16" => DType::F16,
            "BF16" => DType::BF16,
            "I64" => DType::I64,
            "I32" => DType::I32,
            "I16" => DType::I16,
            "I8" => DType::I8,
            "U64" => DType::U64,
            "U32" => DType::U32,
            "U16" => DType::U16,
            "U8" => DType::U8,
            "BOOL" => DType::Bool,
            other => bail!("{name}: unknown dtype {other}"),
        };
        let shape: Vec<u64> = entry
            .get("shape")
            .and_then(Value::as_array)
            .with_context(|| format!("{name}: missing shape"))?
            .iter()
            .map(|d| d.as_u64().with_context(|| format!("{name}: bad shape")))
            .collect::<Result<_>>()?;
        let offsets = entry
            .get("data_offsets")
            .and_then(Value::as_array)
            .filter(|a| a.len() == 2)
            .with_context(|| format!("{name}: missing data_offsets"))?;
        let begin = offsets[0].as_u64().with_context(|| format!("{name}: bad data_offsets"))?;
        let end = offsets[1].as_u64().with_context(|| format!("{name}: bad data_offsets"))?;
        if begin > end || end > data_len {
            bail!("{name}: data range {begin}..{end} is outside the file");
        }
        let count = shape
            .iter()
            .try_fold(1u64, |a, &d| a.checked_mul(d))
            .with_context(|| format!("{name}: shape overflows"))?;
        let elem = dtype.block().unwrap().1;
        if count.checked_mul(elem) != Some(end - begin) {
            bail!("{name}: shape {shape:?} of {dtype_name} does not match {} bytes of data", end - begin);
        }
        tensors.push(TensorMeta::new(name, shape, dtype, file_index, data_start + begin, end - begin));
    }
    tensors.sort_by_key(|t| t.offset);
    Ok((tensors, metadata))
}

/// Builds a safetensors file in memory. Used by tests and by the sample-model generator.
pub fn build(tensors: &[(&str, &str, &[u64], &[u8])], metadata: &[(&str, &str)]) -> Vec<u8> {
    let mut map = serde_json::Map::new();
    if !metadata.is_empty() {
        let m: serde_json::Map<String, Value> =
            metadata.iter().map(|(k, v)| (k.to_string(), Value::String(v.to_string()))).collect();
        map.insert("__metadata__".into(), Value::Object(m));
    }
    let mut data = Vec::new();
    for (name, dtype, shape, bytes) in tensors {
        let begin = data.len();
        data.extend_from_slice(bytes);
        map.insert(
            name.to_string(),
            serde_json::json!({ "dtype": dtype, "shape": shape, "data_offsets": [begin, data.len()] }),
        );
    }
    let mut header = serde_json::to_vec(&Value::Object(map)).unwrap();
    while !header.len().is_multiple_of(8) {
        header.push(b' ');
    }
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend(header);
    out.extend(data);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32s(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    #[test]
    fn round_trip() {
        let a = f32s(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let b = [1u8, 0, 1];
        let file = build(&[("w", "F32", &[2, 3], &a), ("mask", "BOOL", &[3], &b)], &[("format", "pt")]);
        let (tensors, meta) = parse(&file, 7).unwrap();
        assert_eq!(meta, vec![("format".to_string(), "pt".to_string())]);
        assert_eq!(tensors.len(), 2);
        let w = &tensors[0];
        assert_eq!((w.name.as_str(), w.rows, w.cols, w.count, w.file), ("w", 2, 3, 6, 7));
        assert_eq!(&file[w.offset as usize..(w.offset + w.byte_len) as usize], &a[..]);
        assert_eq!(tensors[1].dtype, DType::Bool);
    }

    #[test]
    fn malformed_files_are_errors() {
        assert!(parse(&[], 0).is_err());
        assert!(parse(&[1, 2, 3], 0).is_err());
        // Header length far beyond the file.
        let mut huge = u64::MAX.to_le_bytes().to_vec();
        huge.extend(b"{}");
        assert!(parse(&huge, 0).is_err());
        // Not JSON.
        let mut bad = 4u64.to_le_bytes().to_vec();
        bad.extend(b"nope");
        assert!(parse(&bad, 0).is_err());
        // Truncated data.
        let mut file = build(&[("w", "F32", &[2], &f32s(&[1.0, 2.0]))], &[]);
        file.truncate(file.len() - 1);
        assert!(parse(&file, 0).is_err());
        // Shape that does not match the data.
        let file = build(&[("w", "F32", &[3], &f32s(&[1.0, 2.0]))], &[]);
        assert!(parse(&file, 0).is_err());
        // Shape whose product overflows.
        let file = build(&[("w", "F32", &[u64::MAX, 16], &[])], &[]);
        assert!(parse(&file, 0).is_err());
    }
}
