//! GGUF parser tests, using the writer in `source::gguf::build`.

use llm_microscope::source::DType;
use llm_microscope::source::gguf::{self, MetaValue, build, ggml_type_name, parse};

fn meta<'a>(md: &'a [(String, String)], key: &str) -> &'a str {
    md.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str()).unwrap_or_else(|| panic!("no key {key}"))
}

/// A small valid file: a few metadata types and one tensor of each of F32, Q8_0 and IQ4_XS.
fn sample() -> Vec<u8> {
    let f32_data: Vec<u8> = (0..6).flat_map(|i| (i as f32).to_le_bytes()).collect();
    let q8_data = vec![1u8; 34 * 2];
    let iq_data = vec![7u8; 136];
    build(
        &[
            ("general.architecture", MetaValue::Str("llama".into())),
            ("llama.block_count", MetaValue::U32(2)),
            ("tokenizer.ggml.tokens", MetaValue::Array(vec![MetaValue::Str("a".into()), MetaValue::Str("b".into())])),
        ],
        &[("a", &[2, 3], 0, &f32_data), ("b", &[2, 32], 8, &q8_data), ("c", &[256], 23, &iq_data)],
    )
}

#[test]
fn round_trip_and_dimension_reversal() {
    let f32_data: Vec<u8> = (0..24).flat_map(|i| (i as f32).to_le_bytes()).collect();
    let q4k = vec![0u8; 144 * 4];
    let bytes = build(&[], &[("w", &[2, 3, 4], 0, &f32_data), ("q", &[2, 512], 12, &q4k)]);
    let (tensors, md) = parse(&bytes, 7).unwrap();
    assert_eq!(meta(&md, "GGUF.version"), "3");
    assert_eq!(tensors.len(), 2);
    let w = &tensors[0];
    assert_eq!(w.name, "w");
    assert_eq!(w.shape, vec![2, 3, 4]);
    assert_eq!(w.dtype, DType::F32);
    assert_eq!(w.file, 7);
    assert_eq!(w.count, 24);
    assert_eq!(w.byte_len, 96);
    assert_eq!(&bytes[w.offset as usize..][..96], &f32_data[..]);
    let q = &tensors[1];
    assert_eq!(q.shape, vec![2, 512]);
    assert_eq!(q.dtype, DType::Q4_K);
    assert_eq!(q.byte_len, 144 * 4);
    assert_eq!((q.rows, q.cols), (2, 512));

    // The stored dims are innermost first: check the raw bytes of tensor "w"'s dims.
    let mut stored = Vec::new();
    let name_at = 24 + 8; // after header and the name length
    assert_eq!(&bytes[name_at..name_at + 1], b"w");
    let n_dims = u32::from_le_bytes(bytes[name_at + 1..name_at + 5].try_into().unwrap());
    for i in 0..n_dims as usize {
        let at = name_at + 5 + 8 * i;
        stored.push(u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap()));
    }
    assert_eq!(stored, vec![4, 3, 2]);
}

#[test]
fn offsets_are_absolute_and_aligned() {
    for align in [32u32, 64, 1, 256] {
        let a = vec![1u8; 10];
        let b = vec![2u8; 4];
        let bytes = build(&[("general.alignment", MetaValue::U32(align))], &[("a", &[10], 24, &a), ("b", &[1], 0, &b)]);
        let (t, md) = parse(&bytes, 0).unwrap();
        assert_eq!(meta(&md, "general.alignment"), align.to_string());
        for x in &t {
            assert_eq!(x.offset % align as u64, 0, "alignment {align}");
        }
        assert_eq!(&bytes[t[0].offset as usize..][..10], &a[..]);
        assert_eq!(&bytes[t[1].offset as usize..][..4], &b[..]);
        assert_eq!(t[1].offset, t[0].offset + 10u64.next_multiple_of(align as u64));
    }
}

#[test]
fn bad_alignment_is_rejected() {
    let bytes = build(&[("general.alignment", MetaValue::U32(24))], &[]);
    assert!(parse(&bytes, 0).is_err());
    let bytes = build(&[("general.alignment", MetaValue::U32(0))], &[]);
    assert!(parse(&bytes, 0).is_err());
}

#[test]
fn every_metadata_type() {
    let bytes = build(
        &[
            ("u8", MetaValue::U8(200)),
            ("i8", MetaValue::I8(-5)),
            ("u16", MetaValue::U16(65535)),
            ("i16", MetaValue::I16(-300)),
            ("u32", MetaValue::U32(4_000_000_000)),
            ("i32", MetaValue::I32(-7)),
            ("f32", MetaValue::F32(1.5)),
            ("bool", MetaValue::Bool(true)),
            ("str", MetaValue::Str("héllo".into())),
            ("u64", MetaValue::U64(u64::MAX)),
            ("i64", MetaValue::I64(i64::MIN)),
            ("f64", MetaValue::F64(-0.25)),
            ("arr_i32", MetaValue::Array(vec![MetaValue::I32(1), MetaValue::I32(-2), MetaValue::I32(3)])),
            ("arr_empty", MetaValue::Array(vec![])),
            (
                "arr_nested",
                MetaValue::Array(vec![
                    MetaValue::Array(vec![MetaValue::U8(1), MetaValue::U8(2)]),
                    MetaValue::Array(vec![MetaValue::Bool(false)]),
                ]),
            ),
        ],
        &[],
    );
    let (_, md) = parse(&bytes, 0).unwrap();
    assert_eq!(meta(&md, "u8"), "200");
    assert_eq!(meta(&md, "i8"), "-5");
    assert_eq!(meta(&md, "u16"), "65535");
    assert_eq!(meta(&md, "i16"), "-300");
    assert_eq!(meta(&md, "u32"), "4000000000");
    assert_eq!(meta(&md, "i32"), "-7");
    assert_eq!(meta(&md, "f32"), "1.5");
    assert_eq!(meta(&md, "bool"), "true");
    assert_eq!(meta(&md, "str"), "héllo");
    assert_eq!(meta(&md, "u64"), u64::MAX.to_string());
    assert_eq!(meta(&md, "i64"), i64::MIN.to_string());
    assert_eq!(meta(&md, "f64"), "-0.25");
    assert_eq!(meta(&md, "arr_i32"), "[3 i32] 1, -2, 3");
    assert_eq!(meta(&md, "arr_empty"), "[0 u8]");
    assert_eq!(meta(&md, "arr_nested"), "[2 arrays] [2 u8] 1, 2, [1 bool] false");
    // Entry order follows the file, after the synthetic version entry.
    assert_eq!(md[0].0, "GGUF.version");
    assert_eq!(md[1].0, "u8");
    assert_eq!(md.len(), 16);
}

#[test]
fn long_values_are_summarised() {
    let vocab: Vec<MetaValue> = (0..151_936).map(|i| MetaValue::Str(format!("tok{i}"))).collect();
    let scores: Vec<MetaValue> = (0..100_000).map(|i| MetaValue::F32(i as f32)).collect();
    let template = "x".repeat(50_000);
    let bytes = build(
        &[
            ("tokenizer.ggml.tokens", MetaValue::Array(vocab)),
            ("tokenizer.ggml.scores", MetaValue::Array(scores)),
            ("tokenizer.chat_template", MetaValue::Str(template)),
            ("q", MetaValue::Array(vec![MetaValue::Str("\"".into()), MetaValue::Str("!".into())])),
        ],
        &[],
    );
    let (_, md) = parse(&bytes, 0).unwrap();
    let tokens = meta(&md, "tokenizer.ggml.tokens");
    assert!(tokens.starts_with("[151936 strings] \"tok0\", \"tok1\""), "{tokens}");
    assert!(tokens.ends_with(", …"));
    assert!(tokens.len() < 200);
    let scores = meta(&md, "tokenizer.ggml.scores");
    assert!(scores.starts_with("[100000 f32] 0, 1, 2"), "{scores}");
    assert!(scores.len() < 200);
    let t = meta(&md, "tokenizer.chat_template");
    assert_eq!(t.chars().count(), 2001);
    assert!(t.ends_with('…'));
    assert_eq!(meta(&md, "q"), r#"[2 strings] "\"", "!""#);
}

#[test]
fn unsupported_types_still_parse() {
    // Q2_0 has no decoder (yet); its size comes from the GGML type table. Q1_0 next to it does.
    let nv = vec![3u8; 18 * 4];
    let mx = vec![9u8; 18 * 4];
    let unknown = vec![5u8; 100];
    let f = vec![0u8; 8];
    let bytes = build(
        &[],
        &[
            ("mx", &[2, 256], 41, &mx),
            ("nv", &[256], 42, &nv),
            ("mystery", &[10, 10], 999, &unknown),
            ("tail", &[2], 0, &f),
        ],
    );
    let (t, _) = parse(&bytes, 0).unwrap();
    assert_eq!(t[0].dtype, DType::Q1_0);
    assert_eq!(t[0].byte_len, 72);
    assert!(t[0].drawable());
    assert_eq!(t[0].dtype.name(), "Q1_0");
    assert_eq!(t[1].dtype, DType::Unsupported(42));
    assert_eq!(t[1].byte_len, 72);
    assert!(!t[1].drawable());
    assert_eq!(t[1].dtype.name(), "Q2_0");
    // Unknown id: sized up to the next tensor (100 bytes padded to 128).
    assert_eq!(t[2].dtype, DType::Unsupported(999));
    assert_eq!(t[2].byte_len, 128);
    assert_eq!(t[2].offset + 128, t[3].offset);
    assert_eq!(t[2].shape, vec![10, 10]);
    assert_eq!(t[3].dtype, DType::F32);
}

#[test]
fn unknown_last_tensor_runs_to_end_of_file() {
    let unknown = vec![5u8; 40];
    let bytes = build(&[], &[("m", &[3], 77, &unknown)]);
    let (t, _) = parse(&bytes, 0).unwrap();
    assert_eq!(t[0].offset + t[0].byte_len, bytes.len() as u64);
}

#[test]
fn type_names() {
    assert_eq!(ggml_type_name(0), Some("F32"));
    assert_eq!(ggml_type_name(12), Some("Q4_K"));
    assert_eq!(ggml_type_name(23), Some("IQ4_XS"));
    assert_eq!(ggml_type_name(30), Some("BF16"));
    assert_eq!(ggml_type_name(35), Some("TQ2_0"));
    assert_eq!(ggml_type_name(39), Some("MXFP4"));
    assert_eq!(ggml_type_name(1000), None);
    assert_eq!(gguf::dtype_from_ggml(15), DType::Q8_K);
    assert_eq!(gguf::dtype_from_ggml(9), DType::Unsupported(9));
    assert_eq!(gguf::dtype_from_ggml(23), DType::IQ4_XS);
    assert_eq!(gguf::dtype_from_ggml(35), DType::TQ2_0);
    assert_eq!(gguf::dtype_from_ggml(39), DType::MXFP4);
    assert_eq!(gguf::dtype_from_ggml(40), DType::NVFP4);
    assert_eq!(gguf::dtype_from_ggml(41), DType::Q1_0);
    assert_eq!(gguf::dtype_from_ggml(42), DType::Unsupported(42));
}

/// The block sizes in `DType::block` agree with the GGML table used by the parser.
#[test]
fn dtype_block_sizes_match_ggml() {
    for id in 0..64u32 {
        let dt = gguf::dtype_from_ggml(id);
        if let Some(block) = dt.block() {
            let bytes = build(&[], &[("t", &[block.0], id, &vec![0u8; block.1 as usize])]);
            let (t, _) = parse(&bytes, 0).unwrap();
            assert_eq!(t[0].byte_len, block.1, "{dt:?}");
        }
    }
    let expected = [
        (DType::Q4_0, (32, 18)),
        (DType::Q4_1, (32, 20)),
        (DType::Q5_0, (32, 22)),
        (DType::Q5_1, (32, 24)),
        (DType::Q8_0, (32, 34)),
        (DType::Q2_K, (256, 84)),
        (DType::Q3_K, (256, 110)),
        (DType::Q4_K, (256, 144)),
        (DType::Q5_K, (256, 176)),
        (DType::Q6_K, (256, 210)),
        (DType::Q8_K, (256, 292)),
        (DType::IQ2_XXS, (256, 66)),
        (DType::IQ2_XS, (256, 74)),
        (DType::IQ3_XXS, (256, 98)),
        (DType::IQ1_S, (256, 50)),
        (DType::IQ4_NL, (32, 18)),
        (DType::IQ3_S, (256, 110)),
        (DType::IQ2_S, (256, 82)),
        (DType::IQ4_XS, (256, 136)),
        (DType::IQ1_M, (256, 56)),
        (DType::TQ1_0, (256, 54)),
        (DType::TQ2_0, (256, 66)),
        (DType::Q1_0, (128, 18)),
    ];
    for (dt, b) in expected {
        assert_eq!(dt.block(), Some(b), "{dt:?}");
    }
}

#[test]
fn version_2_parses_and_version_1_parses() {
    let mut bytes = sample();
    bytes[4..8].copy_from_slice(&2u32.to_le_bytes());
    let (t, md) = parse(&bytes, 0).unwrap();
    assert_eq!(t.len(), 3);
    assert_eq!(meta(&md, "GGUF.version"), "2");

    // A hand-written v1 file: u32 counts and lengths.
    let mut v1 = Vec::new();
    v1.extend(b"GGUF");
    v1.extend(1u32.to_le_bytes());
    v1.extend(1u32.to_le_bytes()); // tensors
    v1.extend(1u32.to_le_bytes()); // kv
    v1.extend(3u32.to_le_bytes());
    v1.extend(b"key");
    v1.extend(8u32.to_le_bytes()); // string
    v1.extend(2u32.to_le_bytes());
    v1.extend(b"hi");
    v1.extend(1u32.to_le_bytes());
    v1.extend(b"t");
    v1.extend(1u32.to_le_bytes()); // n_dims
    v1.extend(2u32.to_le_bytes()); // dim
    v1.extend(0u32.to_le_bytes()); // F32
    v1.extend(0u64.to_le_bytes()); // offset
    v1.resize(v1.len().next_multiple_of(32), 0);
    let data_at = v1.len() as u64;
    v1.extend([0u8; 8]);
    let (t, md) = parse(&v1, 0).unwrap();
    assert_eq!(meta(&md, "key"), "hi");
    assert_eq!(t[0].shape, vec![2]);
    assert_eq!(t[0].offset, data_at);
}

#[test]
fn bad_magic_version_and_big_endian() {
    let good = sample();
    let mut b = good.clone();
    b[0] = b'X';
    assert!(parse(&b, 0).is_err());

    let mut b = good.clone();
    b[4..8].copy_from_slice(&3u32.to_be_bytes());
    let err = parse(&b, 0).unwrap_err().to_string();
    assert!(err.contains("big-endian"), "{err}");

    let mut b = good.clone();
    b[4..8].copy_from_slice(&4u32.to_le_bytes());
    let err = parse(&b, 0).unwrap_err().to_string();
    assert!(err.contains("version 4"), "{err}");

    let mut b = good;
    b[4..8].copy_from_slice(&0u32.to_le_bytes());
    assert!(parse(&b, 0).is_err());
}

#[test]
fn every_truncation_fails_cleanly() {
    let good = sample();
    assert!(parse(&good, 0).is_ok());
    for len in 0..good.len() {
        // Must not panic. Short prefixes must fail; once all tensor data is present
        // (only trailing padding missing) Ok is acceptable.
        let r = parse(&good[..len], 0);
        if let Ok((t, _)) = r {
            for x in t {
                assert!(x.offset + x.byte_len <= len as u64);
            }
        }
    }
    // Cutting into the header or the data must fail.
    assert!(parse(&good[..good.len() / 2], 0).is_err());
}

#[test]
fn every_single_byte_corruption_does_not_panic() {
    let good = sample();
    for i in 0..good.len() {
        for v in [0x00u8, 0xFF, 0x7F, 0x80, 0x01] {
            let mut b = good.clone();
            b[i] = v;
            if let Ok((t, _)) = parse(&b, 0) {
                for x in t {
                    assert!(x.offset.checked_add(x.byte_len).is_some_and(|e| e <= b.len() as u64));
                }
            }
        }
    }
}

fn header(tensors: u64, kvs: u64) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend(b"GGUF");
    b.extend(3u32.to_le_bytes());
    b.extend(tensors.to_le_bytes());
    b.extend(kvs.to_le_bytes());
    b
}

#[test]
fn absurd_counts_are_rejected() {
    assert!(parse(&header(u64::MAX, 0), 0).is_err());
    assert!(parse(&header(0, u64::MAX), 0).is_err());
    assert!(parse(&header(1 << 40, 1 << 40), 0).is_err());

    // A string length of u64::MAX.
    let mut b = header(0, 1);
    b.extend(u64::MAX.to_le_bytes());
    assert!(parse(&b, 0).is_err());

    // An array claiming 2^62 u32 elements (size overflows), and 2^40 strings.
    for (ety, n) in [(4u32, 1u64 << 62), (8, 1 << 40), (9, u64::MAX)] {
        let mut b = header(0, 1);
        b.extend(1u64.to_le_bytes());
        b.extend(b"k");
        b.extend(9u32.to_le_bytes());
        b.extend(ety.to_le_bytes());
        b.extend(n.to_le_bytes());
        b.extend([0u8; 64]);
        assert!(parse(&b, 0).is_err(), "element type {ety}");
    }

    // An unknown metadata value type.
    let mut b = header(0, 1);
    b.extend(1u64.to_le_bytes());
    b.extend(b"k");
    b.extend(13u32.to_le_bytes());
    b.extend([0u8; 16]);
    assert!(parse(&b, 0).is_err());

    // Deeply nested arrays.
    let mut b = header(0, 1);
    b.extend(1u64.to_le_bytes());
    b.extend(b"k");
    b.extend(9u32.to_le_bytes());
    for _ in 0..100 {
        b.extend(9u32.to_le_bytes());
        b.extend(1u64.to_le_bytes());
    }
    b.extend([0u8; 16]);
    assert!(parse(&b, 0).is_err());
}

#[test]
fn bad_tensor_infos_are_rejected() {
    // Dimensions whose product overflows.
    let mut b = header(1, 0);
    b.extend(1u64.to_le_bytes());
    b.extend(b"t");
    b.extend(2u32.to_le_bytes());
    b.extend(u64::MAX.to_le_bytes());
    b.extend(4u64.to_le_bytes());
    b.extend(0u32.to_le_bytes());
    b.extend(0u64.to_le_bytes());
    b.resize(128, 0);
    assert!(parse(&b, 0).is_err());

    // Too many dimensions.
    let mut b = header(1, 0);
    b.extend(1u64.to_le_bytes());
    b.extend(b"t");
    b.extend(u32::MAX.to_le_bytes());
    b.resize(256, 0);
    assert!(parse(&b, 0).is_err());

    // Offset far beyond the end, and an offset that overflows when made absolute.
    for off in [1u64 << 40, u64::MAX] {
        let mut b = header(1, 0);
        b.extend(1u64.to_le_bytes());
        b.extend(b"t");
        b.extend(1u32.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        b.extend(0u32.to_le_bytes());
        b.extend(off.to_le_bytes());
        b.resize(128, 0);
        assert!(parse(&b, 0).is_err());
    }

    // Data that does not fit, and a quantized row that is not a whole number of blocks.
    let data = vec![0u8; 34];
    let bytes = build(&[], &[("q", &[2, 32], 8, &data)]);
    assert!(parse(&bytes, 0).is_err());
    let bytes = build(&[], &[("q", &[33], 8, &[0u8; 68])]);
    assert!(parse(&bytes, 0).is_err());

    // Unsupported type with a huge shape still parses, sized to end of file.
    let bytes = build(&[], &[("q2", &[1 << 40, 256], 42, &[0u8; 10])]);
    let (t, _) = parse(&bytes, 0).unwrap();
    assert_eq!(t[0].offset + t[0].byte_len, bytes.len() as u64);
}

#[test]
fn empty_file_with_no_tensors() {
    let bytes = header(0, 0);
    let (t, md) = parse(&bytes, 0).unwrap();
    assert!(t.is_empty());
    assert_eq!(md.len(), 1);
}
