//! The on-disk pyramid cache: one file per tensor view holding its stored levels.
//!
//! Layout: 8-byte magic, 8-byte little-endian header length, JSON header, then tile blobs.
//! A tile blob is the planes `mean, min, max, mean_sq` (f32), each `w * h` entries,
//! little-endian. Tiles that hold non-finite weights or padding ("irregular" tiles) are
//! followed by the planes `n` (u32) and `flags` (u8); for all others every weight under a
//! texel is finite, so the count follows from the tensor's shape and the flags are zero.

use super::build::BuiltPyramid;
use super::stats::{LevelAccum, LevelStats};
use super::tile::{Planes, TILE, Texel, Tile, TileData, View};
use crate::source::{Model, TensorMeta};
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

const MAGIC: &[u8; 8] = b"LMPYR003";
const MAX_HEADER: u64 = 64 * 1024 * 1024;

#[derive(Serialize, Deserialize, Clone, Copy)]
struct TileEntry {
    level: u8,
    tx: u32,
    ty: u32,
    w: u32,
    h: u32,
    offset: u64,
    /// False when the `n` and `flags` planes are stored.
    regular: bool,
}

#[derive(Serialize, Deserialize)]
struct Header {
    /// Size of the view at level 0.
    rows: u64,
    cols: u64,
    first_level: u8,
    max_level: u8,
    /// Statistics of levels `first_level ..= max_level`.
    levels: Vec<LevelStats>,
    /// The single texel of the top level: `[mean, min, max, mean_sq]`, `n`, `flags`.
    top: ([f32; 4], u32, u8),
    tiles: Vec<TileEntry>,
}

pub struct PyramidFile {
    pub first_level: u8,
    pub max_level: u8,
    pub levels: Vec<LevelStats>,
    pub top: Texel,
    index: HashMap<(u8, u32, u32), TileEntry>,
    pub rows: u64,
    pub cols: u64,
    blob_start: u64,
    file: Mutex<File>,
}

fn blob_len(w: u32, h: u32, regular: bool) -> u64 {
    w as u64 * h as u64 * if regular { 16 } else { 21 }
}

/// Number of weights under texel `(x, y)` of tile `(tx, ty)` at `level` of a `rows × cols` view.
fn coverage(rows: u64, cols: u64, level: u8, tx: u32, ty: u32, x: u32, y: u32) -> u32 {
    let s = 1u64 << level;
    let gx = (tx as u64 * TILE as u64 + x as u64) * s;
    let gy = (ty as u64 * TILE as u64 + y as u64) * s;
    let w = (gx + s).min(cols).saturating_sub(gx);
    let h = (gy + s).min(rows).saturating_sub(gy);
    w.saturating_mul(h).min(u32::MAX as u64) as u32
}

fn is_regular(t: &Tile, rows: u64, cols: u64, level: u8, tx: u32, ty: u32) -> bool {
    let TileData::Stats(p) = &t.data else { return false };
    p.flags.iter().all(|&f| f == 0)
        && (0..t.h).all(|y| (0..t.w).all(|x| p.n[(y * t.w + x) as usize] == coverage(rows, cols, level, tx, ty, x, y)))
}

/// Writes a built pyramid. The file appears under its final name only once complete.
pub fn write(path: &Path, pyramid: &BuiltPyramid) -> Result<()> {
    let mut keys: Vec<_> = pyramid.tiles.keys().copied().collect();
    keys.sort();
    let mut entries = Vec::with_capacity(keys.len());
    let mut offset = 0u64;
    let mut level_acc: Vec<LevelAccum> =
        (pyramid.first_level..=pyramid.max_level).map(|_| LevelAccum::default()).collect();
    for &(level, tx, ty) in &keys {
        let t = &pyramid.tiles[&(level, tx, ty)];
        let regular = is_regular(t, pyramid.rows, pyramid.cols, level, tx, ty);
        entries.push(TileEntry { level, tx, ty, w: t.w, h: t.h, offset, regular });
        offset += blob_len(t.w, t.h, regular);
        level_acc[(level - pyramid.first_level) as usize].add_tile(t);
    }
    let top = pyramid.tiles.get(&(pyramid.max_level, 0, 0)).map(|t| t.texel(0, 0)).unwrap_or(Texel::EMPTY);
    let header = Header {
        rows: pyramid.rows,
        cols: pyramid.cols,
        first_level: pyramid.first_level,
        max_level: pyramid.max_level,
        levels: level_acc.iter().map(LevelAccum::finish).collect(),
        top: ([top.mean, top.min, top.max, top.mean_sq], top.n, top.flags),
        tiles: entries,
    };
    let header_entries = header.tiles.clone();
    let header = serde_json::to_vec(&header)?;

    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let tmp = path.with_extension(format!("tmp{}", std::process::id()));
    {
        let mut out = std::io::BufWriter::new(File::create(&tmp)?);
        out.write_all(MAGIC)?;
        out.write_all(&(header.len() as u64).to_le_bytes())?;
        out.write_all(&header)?;
        for (key, entry) in keys.iter().zip(&header_entries) {
            let t = &pyramid.tiles[key];
            match &t.data {
                TileData::Stats(p) => {
                    for plane in [&p.mean, &p.min, &p.max, &p.mean_sq] {
                        out.write_all(bytemuck::cast_slice(plane))?;
                    }
                    if !entry.regular {
                        out.write_all(bytemuck::cast_slice(&p.n))?;
                        out.write_all(&p.flags)?;
                    }
                }
                TileData::Values(_) => bail!("stored levels never hold raw values"),
            }
        }
        out.flush()?;
    }
    if std::fs::rename(&tmp, path).is_err() {
        // Another instance may have written the same file first; that copy is as good.
        let _ = std::fs::remove_file(&tmp);
        if !path.exists() {
            bail!("cannot move the cache file into place at {}", path.display());
        }
    }
    Ok(())
}

impl PyramidFile {
    pub fn open(path: &Path) -> Result<Self> {
        let mut file = File::open(path)?;
        let file_len = file.metadata()?.len();
        let mut head = [0u8; 16];
        file.read_exact(&mut head)?;
        if &head[..8] != MAGIC {
            bail!("not a pyramid cache file of this version");
        }
        let header_len = u64::from_le_bytes(head[8..].try_into().unwrap());
        if header_len > MAX_HEADER || 16 + header_len > file_len {
            bail!("corrupt pyramid cache header");
        }
        let mut raw = vec![0u8; header_len as usize];
        file.read_exact(&mut raw)?;
        let header: Header = serde_json::from_slice(&raw).context("corrupt pyramid cache header")?;
        let blob_start = 16 + header_len;
        let mut index = HashMap::new();
        for e in &header.tiles {
            let end = e.offset.checked_add(blob_len(e.w, e.h, e.regular)).and_then(|v| v.checked_add(blob_start));
            if e.w == 0
                || e.h == 0
                || e.w > super::tile::TILE
                || e.h > super::tile::TILE
                || end.is_none_or(|v| v > file_len)
            {
                bail!("corrupt pyramid cache index");
            }
            index.insert((e.level, e.tx, e.ty), *e);
        }
        let ([mean, min, max, mean_sq], n, flags) = header.top;
        Ok(Self {
            first_level: header.first_level,
            max_level: header.max_level,
            levels: header.levels,
            top: Texel { mean, min, max, mean_sq, n, flags },
            index,
            rows: header.rows,
            cols: header.cols,
            blob_start,
            file: Mutex::new(file),
        })
    }

    pub fn read_tile(&self, level: u8, tx: u32, ty: u32) -> Result<Option<Tile>> {
        let Some(e) = self.index.get(&(level, tx, ty)) else { return Ok(None) };
        let len = (e.w * e.h) as usize;
        let mut raw = vec![0u8; blob_len(e.w, e.h, e.regular) as usize];
        {
            let mut file = self.file.lock().unwrap();
            file.seek(SeekFrom::Start(self.blob_start + e.offset))?;
            file.read_exact(&mut raw)?;
        }
        let f32s = |i: usize| -> Vec<f32> {
            raw[i * len * 4..(i + 1) * len * 4].as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
        };
        let (n, flags) = if e.regular {
            let n = (0..e.h)
                .flat_map(|y| (0..e.w).map(move |x| (x, y)))
                .map(|(x, y)| coverage(self.rows, self.cols, level, tx, ty, x, y))
                .collect();
            (n, vec![0u8; len])
        } else {
            let n = raw[len * 16..len * 20].as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
            (n, raw[len * 20..].to_vec())
        };
        let planes = Planes { mean: f32s(0), min: f32s(1), max: f32s(2), mean_sq: f32s(3), n, flags };
        Ok(Some(Tile { w: e.w, h: e.h, level, preview: false, data: TileData::Stats(planes) }))
    }
}

/// Bump when tile contents or decoders change in a way that invalidates cached pyramids.
const CACHE_VERSION: u32 = 3;

/// Directory holding the cache files of one model.
pub fn model_cache_dir(root: &Path, model: &Model) -> PathBuf {
    let mut h = blake3::Hasher::new();
    for f in &model.files {
        h.update(f.path.to_string_lossy().as_bytes());
        h.update(&f.len.to_le_bytes());
        h.update(&f.modified_unix.to_le_bytes());
    }
    root.join(&h.finalize().to_hex()[..24])
}

/// Cache file of one tensor view inside [`model_cache_dir`].
/// For [`ViewMode::Diff`], `minus` is the cache directory of the other model and the tensor
/// that is subtracted.
pub fn pyramid_path(model_dir: &Path, meta: &TensorMeta, view: View, minus: Option<(&Path, &TensorMeta)>) -> PathBuf {
    let mode = view.mode;
    fn identity(h: &mut blake3::Hasher, meta: &TensorMeta) {
        h.update(meta.name.as_bytes());
        h.update(&(meta.file as u64).to_le_bytes());
        h.update(&meta.offset.to_le_bytes());
        h.update(&meta.byte_len.to_le_bytes());
        h.update(meta.dtype.name().as_bytes());
        for d in &meta.shape {
            h.update(&d.to_le_bytes());
        }
    }
    let mut h = blake3::Hasher::new();
    h.update(&CACHE_VERSION.to_le_bytes());
    h.update(&[super::tile::STORED_LEVEL]);
    identity(&mut h, meta);
    h.update(format!("{mode:?}").as_bytes());
    if view.wrap > 0 {
        h.update(&view.wrap.to_le_bytes());
    }
    if let Some((dir, other)) = minus {
        h.update(dir.to_string_lossy().as_bytes());
        identity(&mut h, other);
    }
    model_dir.join(format!("{}.pyr", &h.finalize().to_hex()[..24]))
}

/// Cache file of the weights of the whole model in order of value, or wound into a spiral. For [`ViewMode::Diff`],
/// `minus` is the cache directory of the other model.
pub fn sorted_path(model_dir: &Path, view: View, minus: Option<&Path>) -> PathBuf {
    let mut h = blake3::Hasher::new();
    h.update(&CACHE_VERSION.to_le_bytes());
    h.update(&[super::tile::STORED_LEVEL]);
    let group = super::tile::disc_of(view.tensor).map(|g| format!("disc {g}"));
    let what = match view.tensor {
        _ if let Some(group) = &group => group.as_str(),
        super::tile::SPIRAL => "spiral",
        super::tile::ROUND => "round",
        super::tile::SPIRAL_BACK => "spiral back",
        super::tile::ROUND_BACK => "round back",
        _ => "sorted",
    };
    h.update(format!("{what} {:?} {}", view.mode, view.wrap).as_bytes());
    if let Some(dir) = minus {
        h.update(dir.to_string_lossy().as_bytes());
    }
    model_dir.join(format!("{}.pyr", &h.finalize().to_hex()[..24]))
}

/// Total size in bytes of everything under `root`.
pub fn cache_size(root: &Path) -> u64 {
    fn walk(dir: &Path) -> u64 {
        let Ok(rd) = std::fs::read_dir(dir) else { return 0 };
        rd.flatten()
            .map(|e| match e.metadata() {
                Ok(m) if m.is_dir() => walk(&e.path()),
                Ok(m) => m.len(),
                Err(_) => 0,
            })
            .sum()
    }
    walk(root)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pyramid::ViewMode;
    use crate::pyramid::build::{build_pyramid, test_util::model_from_f32};
    use crate::pyramid::tile::View;

    #[test]
    fn write_then_read_back() {
        let values: Vec<f32> = (0..300 * 700).map(|i| ((i * 31) % 97) as f32 - 48.0).collect();
        let (_tmp, model) = model_from_f32(&[300, 700], &values);
        let view = View { tensor: 0, mode: ViewMode::Scalar, wrap: 0 };
        let built = build_pyramid(&model, None, view, &|| false).unwrap().unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = pyramid_path(dir.path(), &model.tensors[0], view, None);
        write(&path, &built).unwrap();

        let file = PyramidFile::open(&path).unwrap();
        assert_eq!((file.first_level, file.max_level), (built.first_level, built.max_level));
        assert_eq!(file.top.n, 300 * 700);
        assert_eq!(file.levels.len(), (built.max_level - built.first_level + 1) as usize);
        for (&(level, tx, ty), tile) in &built.tiles {
            assert_eq!(file.read_tile(level, tx, ty).unwrap().as_ref(), Some(tile));
        }
        assert!(file.read_tile(0, 0, 0).unwrap().is_none());
        // Every weight is finite and there is no padding, so the count planes are left out.
        let texels: u64 = built.tiles.values().map(|t| (t.w * t.h) as u64).sum();
        assert!(std::fs::metadata(&path).unwrap().len() < texels * 17 + 4096);
    }

    #[test]
    fn irregular_tiles_keep_their_counts() {
        // A folded vector has padding, and a NaN must survive the round trip.
        let mut values: Vec<f32> = (0..5000).map(|i| i as f32).collect();
        values[77] = f32::NAN;
        let (_tmp, model) = model_from_f32(&[5000], &values);
        let view = View { tensor: 0, mode: ViewMode::Scalar, wrap: 0 };
        let built = build_pyramid(&model, None, view, &|| false).unwrap().unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("v.pyr");
        write(&path, &built).unwrap();
        let file = PyramidFile::open(&path).unwrap();
        for (&(level, tx, ty), tile) in &built.tiles {
            assert_eq!(file.read_tile(level, tx, ty).unwrap().as_ref(), Some(tile));
        }
        assert_eq!(file.top.n, 4999);
        assert_eq!(file.top.flags, crate::pyramid::tile::FLAG_NAN);
        assert!(cache_size(dir.path()) > 0);
    }

    #[test]
    fn corrupt_files_are_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("x.pyr");
        std::fs::write(&p, b"garbage").unwrap();
        assert!(PyramidFile::open(&p).is_err());
        let mut bad = MAGIC.to_vec();
        bad.extend(u64::MAX.to_le_bytes());
        std::fs::write(&p, &bad).unwrap();
        assert!(PyramidFile::open(&p).is_err());
    }
}
