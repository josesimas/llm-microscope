//! Reading model files: a format-independent manifest of tensors plus access to their bytes.

pub mod gguf;
pub mod safetensors;

use anyhow::{Context, Result, bail};
use memmap2::Mmap;
use std::fs::File;
use std::path::{Path, PathBuf};

/// Element type of a tensor as stored on disk.
#[allow(non_camel_case_types)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum DType {
    F64,
    F32,
    F16,
    BF16,
    I64,
    I32,
    I16,
    I8,
    U64,
    U32,
    U16,
    U8,
    Bool,
    // GGML block-quantized types.
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q2_K,
    Q3_K,
    Q4_K,
    Q5_K,
    Q6_K,
    Q8_K,
    IQ4_NL,
    IQ4_XS,
    MXFP4,
    NVFP4,
    TQ1_0,
    TQ2_0,
    IQ3_XXS,
    IQ3_S,
    IQ2_XXS,
    IQ2_XS,
    IQ2_S,
    IQ1_S,
    IQ1_M,
    Q1_0,
    /// A GGML type this program cannot decode. Holds the raw GGML type id.
    Unsupported(u32),
}

impl DType {
    /// `(weights per block, bytes per block)`. Plain types are blocks of one weight.
    /// `None` for unsupported types.
    pub fn block(self) -> Option<(u64, u64)> {
        use DType::*;
        Some(match self {
            F64 | I64 | U64 => (1, 8),
            F32 | I32 | U32 => (1, 4),
            F16 | BF16 | I16 | U16 => (1, 2),
            I8 | U8 | Bool => (1, 1),
            Q4_0 => (32, 18),
            Q4_1 => (32, 20),
            Q5_0 => (32, 22),
            Q5_1 => (32, 24),
            Q8_0 => (32, 34),
            Q2_K => (256, 84),
            Q3_K => (256, 110),
            Q4_K => (256, 144),
            Q5_K => (256, 176),
            Q6_K => (256, 210),
            Q8_K => (256, 292),
            IQ4_NL => (32, 18),
            MXFP4 => (32, 17),
            NVFP4 => (64, 36),
            IQ4_XS => (256, 136),
            TQ1_0 => (256, 54),
            TQ2_0 => (256, 66),
            IQ3_XXS => (256, 98),
            IQ3_S => (256, 110),
            IQ2_XXS => (256, 66),
            IQ2_XS => (256, 74),
            IQ2_S => (256, 82),
            IQ1_S => (256, 50),
            IQ1_M => (256, 56),
            Q1_0 => (128, 18),
            Unsupported(_) => return None,
        })
    }

    pub fn is_quantized(self) -> bool {
        matches!(self.block(), Some((n, _)) if n > 1)
    }

    pub fn is_supported(self) -> bool {
        self.block().is_some()
    }

    pub fn name(self) -> String {
        match self {
            DType::Unsupported(id) => {
                gguf::ggml_type_name(id).map(str::to_owned).unwrap_or_else(|| format!("ggml type {id}"))
            }
            other => format!("{other:?}"),
        }
    }
}

/// One memory-mapped model file.
pub struct SourceFile {
    pub path: PathBuf,
    pub len: u64,
    pub modified_unix: u64,
    mmap: Option<Mmap>,
}

impl SourceFile {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
        let meta = file.metadata()?;
        let len = meta.len();
        let modified_unix = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_secs())
            .unwrap_or(0);
        // Mapping an empty file fails on Windows, so leave it unmapped.
        let mmap = if len == 0 {
            None
        } else {
            // SAFETY: the mapping is read-only. If another process truncates the file while it
            // is mapped, reads can fault; this is the accepted risk of memory mapping.
            Some(unsafe { Mmap::map(&file) }.with_context(|| format!("cannot map {}", path.display()))?)
        };
        Ok(Self { path: path.to_owned(), len, modified_unix, mmap })
    }

    /// For tests: a source backed by a temporary file is the simplest route, see `tests/`.
    pub fn all(&self) -> &[u8] {
        self.mmap.as_deref().unwrap_or(&[])
    }

    /// Bounds-checked byte range.
    pub fn bytes(&self, offset: u64, len: u64) -> Result<&[u8]> {
        let end = offset.checked_add(len).context("byte range overflows")?;
        if end > self.len {
            bail!("byte range {offset}..{end} is outside the file ({} bytes)", self.len);
        }
        Ok(&self.all()[offset as usize..end as usize])
    }
}

/// Description of one tensor.
#[derive(Clone, Debug)]
pub struct TensorMeta {
    pub name: String,
    /// Outermost dimension first, as in PyTorch.
    pub shape: Vec<u64>,
    pub dtype: DType,
    /// Index into [`Model::files`].
    pub file: usize,
    /// Absolute byte offset of the tensor data in its file.
    pub offset: u64,
    pub byte_len: u64,
    /// Number of weights.
    pub count: u64,
    /// The 2-D arrangement used for drawing. `rows * cols >= count`; only folded 1-D tensors
    /// can have a partly filled last row.
    pub rows: u64,
    pub cols: u64,
}

impl TensorMeta {
    /// Builds the metadata and derives the 2-D drawing arrangement from the shape.
    pub fn new(name: String, shape: Vec<u64>, dtype: DType, file: usize, offset: u64, byte_len: u64) -> Self {
        let count = shape.iter().fold(1u64, |a, &d| a.saturating_mul(d));
        let (rows, cols) = grid_for_shape(&shape, count);
        Self { name, shape, dtype, file, offset, byte_len, count, rows, cols }
    }

    pub fn shape_string(&self) -> String {
        if self.shape.is_empty() {
            return "scalar".into();
        }
        self.shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(" × ")
    }

    /// True when the tensor has weights and a type that can be decoded.
    pub fn drawable(&self) -> bool {
        self.count > 0 && self.dtype.is_supported()
    }
}

/// Chooses rows × cols for drawing.
///
/// * Leading dimensions of size 1 are ignored.
/// * Two remaining dimensions: rows × columns as stored.
/// * Three or more: leading dimensions are flattened into rows and trailing ones into columns,
///   split where the result is closest to square. A stack of matrices `[n, r, c]` therefore
///   becomes `n·r` rows of `c` columns, the matrices one below the other.
/// * One dimension (or none): folded into a roughly square block with a power-of-two width,
///   so that vectors such as biases and norm gains stay visible when zoomed out.
pub fn grid_for_shape(shape: &[u64], count: u64) -> (u64, u64) {
    if count == 0 {
        return (0, 0);
    }
    let dims: Vec<u64> = shape.iter().copied().skip_while(|&d| d == 1).collect();
    if dims.len() >= 2 {
        let mut best = (dims[0], count / dims[0]);
        let mut rows = 1u64;
        for &d in &dims[..dims.len() - 1] {
            rows = rows.saturating_mul(d);
            let cols = count / rows;
            let skew = |(r, c): (u64, u64)| (r as f64 / c as f64).ln().abs();
            if skew((rows, cols)) < skew(best) {
                best = (rows, cols);
            }
        }
        return best;
    }
    if count <= 16 {
        return (1, count);
    }
    let side = (count as f64).sqrt().ceil() as u64;
    let cols = side.next_power_of_two();
    (count.div_ceil(cols), cols)
}

/// An opened model: one or more files and the tensors found in them.
pub struct Model {
    pub files: Vec<SourceFile>,
    pub tensors: Vec<TensorMeta>,
    /// Key/value metadata from the file headers, values already formatted for display.
    pub metadata: Vec<(String, String)>,
    pub format: &'static str,
}

impl Model {
    /// Opens a model. If `path` is one shard of a split model
    /// (`name-00001-of-00004.safetensors` or `.gguf`), all shards are opened.
    pub fn open(path: &Path) -> Result<Self> {
        let paths = shard_siblings(path);
        let mut model = Model { files: Vec::new(), tensors: Vec::new(), metadata: Vec::new(), format: "" };
        for (index, p) in paths.iter().enumerate() {
            let file = SourceFile::open(p)?;
            let bytes = file.all();
            let (format, parsed) = if bytes.starts_with(b"GGUF") {
                ("GGUF", gguf::parse(bytes, index))
            } else if bytes.starts_with(b"GGML") || bytes.starts_with(b"lmgg") || bytes.starts_with(b"tjgg") {
                bail!("{}: legacy GGML files (before GGUF) are not supported", p.display());
            } else {
                ("safetensors", safetensors::parse(bytes, index))
            };
            let (tensors, metadata) = parsed.with_context(|| format!("cannot read {}", p.display()))?;
            if index == 0 {
                model.format = format;
                model.metadata = metadata;
            }
            model.tensors.extend(tensors);
            model.files.push(file);
        }
        Ok(model)
    }

    /// The stored bytes of one tensor.
    pub fn tensor_bytes(&self, t: &TensorMeta) -> Result<&[u8]> {
        self.files[t.file].bytes(t.offset, t.byte_len)
    }

    pub fn total_weights(&self) -> u64 {
        self.tensors.iter().map(|t| t.count).sum()
    }

    pub fn total_bytes(&self) -> u64 {
        self.files.iter().map(|f| f.len).sum()
    }

    pub fn display_name(&self) -> String {
        self.files
            .first()
            .and_then(|f| f.path.file_name())
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default()
    }
}

/// If `path` looks like `stem-00002-of-00005.ext`, returns every shard that exists, in order.
/// Otherwise returns just `path`.
pub fn shard_siblings(path: &Path) -> Vec<PathBuf> {
    let single = vec![path.to_owned()];
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else { return single };
    let Some((stem, ext)) = name.rsplit_once('.') else { return single };
    // Expect "...-NNNNN-of-MMMMM".
    let Some((rest, total)) = stem.rsplit_once("-of-") else { return single };
    let Some((prefix, index)) = rest.rsplit_once('-') else { return single };
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    if !digits(total) || !digits(index) || total.len() != index.len() {
        return single;
    }
    let Ok(n) = total.parse::<u32>() else { return single };
    if n == 0 || n > 9999 {
        return single;
    }
    let dir = path.parent().unwrap_or(Path::new(""));
    let width = index.len();
    let all: Vec<PathBuf> = (1..=n).map(|i| dir.join(format!("{prefix}-{i:0width$}-of-{total}.{ext}"))).collect();
    if all.iter().all(|p| p.exists()) { all } else { single }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_shapes() {
        assert_eq!(grid_for_shape(&[4096, 1024], 4096 * 1024), (4096, 1024));
        assert_eq!(grid_for_shape(&[1, 1, 768], 768), (24, 32));
        assert_eq!(grid_for_shape(&[4096], 4096), (64, 64));
        assert_eq!(grid_for_shape(&[], 1), (1, 1));
        assert_eq!(grid_for_shape(&[8, 3, 3, 3], 216), (24, 9));
        // A stack of 128 expert matrices is drawn as the matrices one below the other.
        assert_eq!(grid_for_shape(&[128, 2560, 1536], 128 * 2560 * 1536), (128 * 2560, 1536));
        assert_eq!(grid_for_shape(&[0, 5], 0), (0, 0));
        // 1000 weights fold into 32 columns with a partly filled last row.
        let (r, c) = grid_for_shape(&[1000], 1000);
        assert_eq!((r, c), (32, 32));
        assert!(r * c >= 1000);
    }

    #[test]
    fn shard_names_without_siblings_fall_back() {
        let p = Path::new("nowhere/model-00001-of-00003.safetensors");
        assert_eq!(shard_siblings(p), vec![p.to_owned()]);
        let q = Path::new("nowhere/model.gguf");
        assert_eq!(shard_siblings(q), vec![q.to_owned()]);
    }
}
