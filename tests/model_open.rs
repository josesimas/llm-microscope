//! Opening whole files from disk: format detection, GGUF decoding through the public API,
//! and split models.

use llm_microscope::decode::{DecodeKind, decode_range};
use llm_microscope::source::gguf::{self, MetaValue};
use llm_microscope::source::{DType, Model, safetensors};

fn q4_0_block(scale: f32, nibbles: [u8; 32]) -> Vec<u8> {
    let mut b = half::f16::from_f32(scale).to_le_bytes().to_vec();
    for j in 0..16 {
        b.push(nibbles[j] | (nibbles[j + 16] << 4));
    }
    b
}

#[test]
fn gguf_file_decodes_through_model() {
    let nibbles: [u8; 32] = std::array::from_fn(|i| (i % 16) as u8);
    let mut data = q4_0_block(0.5, nibbles);
    data.extend(q4_0_block(2.0, nibbles));
    let floats: Vec<u8> = [1.0f32, -2.0, 3.5].iter().flat_map(|v| v.to_le_bytes()).collect();
    let file = gguf::build(
        &[("general.name", MetaValue::Str("tiny".into()))],
        &[("blk.0.w", &[2, 32], 2, &data), ("bias", &[3], 0, &floats)],
    );
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tiny.gguf");
    std::fs::write(&path, file).unwrap();

    let model = Model::open(&path).unwrap();
    assert_eq!(model.format, "GGUF");
    assert!(model.metadata.iter().any(|(k, v)| k == "general.name" && v.contains("tiny")));
    let w = model.tensors.iter().find(|t| t.name == "blk.0.w").unwrap();
    assert_eq!((w.dtype, w.rows, w.cols), (DType::Q4_0, 2, 32));
    let bytes = model.tensor_bytes(w).unwrap();
    // Second row, starting mid-block: value = scale × (code − 8).
    let mut out = [0f32; 3];
    decode_range(bytes, w.dtype, DecodeKind::Values, 32 + 5, &mut out).unwrap();
    assert_eq!(out, [-6.0, -4.0, -2.0]);
    decode_range(bytes, w.dtype, DecodeKind::Codes, 32 + 5, &mut out).unwrap();
    assert_eq!(out, [5.0, 6.0, 7.0]);

    let b = model.tensors.iter().find(|t| t.name == "bias").unwrap();
    decode_range(model.tensor_bytes(b).unwrap(), b.dtype, DecodeKind::Values, 0, &mut out).unwrap();
    assert_eq!(out, [1.0, -2.0, 3.5]);
}

#[test]
fn split_safetensors_open_as_one_model() {
    let dir = tempfile::tempdir().unwrap();
    for (i, name) in ["a.weight", "b.weight"].iter().enumerate() {
        let data: Vec<u8> = [i as f32; 4].iter().flat_map(|v| v.to_le_bytes()).collect();
        let file = safetensors::build(&[(name, "F32", &[2, 2], &data)], &[]);
        std::fs::write(dir.path().join(format!("model-0000{}-of-00002.safetensors", i + 1)), file).unwrap();
    }
    // Opening either part opens both.
    let model = Model::open(&dir.path().join("model-00002-of-00002.safetensors")).unwrap();
    assert_eq!(model.files.len(), 2);
    assert_eq!(model.tensors.len(), 2);
    assert_eq!(model.total_weights(), 8);
    let b = model.tensors.iter().find(|t| t.name == "b.weight").unwrap();
    assert_eq!(b.file, 1);
    let mut out = [0f32; 4];
    decode_range(model.tensor_bytes(b).unwrap(), b.dtype, DecodeKind::Values, 0, &mut out).unwrap();
    assert_eq!(out, [1.0; 4]);
}

#[test]
fn unreadable_files_report_errors() {
    let dir = tempfile::tempdir().unwrap();
    let empty = dir.path().join("empty.safetensors");
    std::fs::write(&empty, b"").unwrap();
    assert!(Model::open(&empty).is_err());
    let junk = dir.path().join("junk.gguf");
    std::fs::write(&junk, b"GGUF\x03\x00\x00\x00").unwrap();
    assert!(Model::open(&junk).is_err());
    let legacy = dir.path().join("old.bin");
    std::fs::write(&legacy, b"tjgg\x03\x00\x00\x00").unwrap();
    let err = Model::open(&legacy).err().unwrap().to_string();
    assert!(err.contains("legacy GGML"), "{err}");
    assert!(Model::open(&dir.path().join("missing.gguf")).is_err());
}
