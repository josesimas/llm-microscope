//! Making tiles: directly from the weights, by reducing four child tiles, or by sampling.

use super::round::{Piece, Round};
use super::sorted::Sorted;
use super::spiral::{self, Order};
use super::tile::{Accum, Geom, Planes, STORED_LEVEL, TILE, Texel, Tile, TileData, View, ViewMode};
use crate::decode::{DecodeKind, decode_range};
use crate::source::{DType, Model, TensorMeta};
use anyhow::{Context, Result};
use rayon::prelude::*;
use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

/// A second model to compare with: [`ViewMode::Diff`] shows each weight minus the weight at
/// the same position of the tensor with the same name in this model.
pub struct Reference {
    pub model: Arc<Model>,
    /// For each tensor of the main model its counterpart here, or why it has none.
    pub pairs: Vec<Result<u32, &'static str>>,
}

impl Reference {
    /// Pairs tensors by name. A pair must have the same shape; the stored types may differ.
    pub fn new(model: &Model, reference: Arc<Model>) -> Self {
        let pairs = {
            let by_name: HashMap<&str, u32> =
                reference.tensors.iter().enumerate().map(|(i, t)| (t.name.as_str(), i as u32)).collect();
            model
                .tensors
                .iter()
                .map(|t| {
                    let &i = by_name.get(t.name.as_str()).ok_or("not in the other model")?;
                    let other = &reference.tensors[i as usize];
                    if other.shape != t.shape {
                        Err("shape differs")
                    } else if !t.drawable() || !other.drawable() {
                        Err("type not supported")
                    } else {
                        Ok(i)
                    }
                })
                .collect()
        };
        Self { model: reference, pairs }
    }

    /// The counterpart of tensor `tensor` of the main model.
    pub fn meta(&self, tensor: u32) -> Option<&TensorMeta> {
        let i = *self.pairs.get(tensor as usize)?.as_ref().ok()?;
        self.model.tensors.get(i as usize)
    }

    pub fn paired(&self) -> usize {
        self.pairs.iter().filter(|p| p.is_ok()).count()
    }
}

/// What a tensor's weights are multiplied by in [`ViewMode::Contrib`]: the activations that
/// met them while the model processed one token.
#[derive(Clone, Debug)]
pub enum Scale {
    /// The input vector of a matrix: column `j` is multiplied by element `j`.
    Cols(Arc<[f32]>),
    /// A table lookup: this row was read, all others count as zero.
    Row(u64),
}

/// The activations of one token, for every tensor that took part.
pub struct Activations {
    /// Distinguishes this set from earlier ones; part of [`ViewMode::Contrib`].
    pub epoch: u32,
    /// Indexed by tensor.
    pub scales: Vec<Option<Scale>>,
}

/// Reads rows of one tensor view.
pub struct Reader<'a> {
    bytes: &'a [u8],
    dtype: DType,
    /// Stored bytes and type of the tensor to subtract, for [`ViewMode::Diff`].
    minus: Option<(&'a [u8], DType)>,
    scale: Option<Scale>,
    pub geom: Geom,
    tmp: Vec<f32>,
    /// Whole columns of a row, from which a strided view picks its own.
    wide: Vec<f32>,
    /// Read from here instead of from a tensor.
    sorted: Option<Arc<Sorted>>,
    /// Give the quantization step around each weight instead of the weight.
    steps: bool,
    /// Read all tensors, wound into a spiral, instead of one.
    spiral: Option<Box<Spiral<'a>>>,
}

/// Opens the reader of one tensor for a [`Spiral`].
pub type MakeReader<'a> = Box<dyn Fn(u32) -> Result<Reader<'a>> + Send + 'a>;

/// Rows a [`Spiral`] reads ahead when it is asked for one row after the other. Up and down
/// the sides of the spiral the weights of one column follow each other in the file, so that
/// reading them a row at a time would decode a whole block for every single weight.
const SPIRAL_AHEAD: u64 = 64;

/// Which cells of a row that was read exist.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Valid {
    /// From the first to past the last cell that exists.
    pub cells: Range<usize>,
    /// Cells within `cells` that do not exist: where the outermost ring of a round spiral
    /// ends. Empty in every other row.
    pub hole: Range<usize>,
}

impl Valid {
    fn first(n: usize) -> Self {
        Self { cells: 0..n, hole: 0..0 }
    }

    /// Whether all of `n` cells exist.
    pub fn is_all(&self, n: usize) -> bool {
        self.cells == (0..n) && self.hole.start >= self.hole.end
    }

    /// The cells that exist, as two stretches of which the second is mostly empty.
    pub fn parts(&self) -> [Range<usize>; 2] {
        if self.hole.start >= self.hole.end {
            [self.cells.clone(), 0..0]
        } else {
            [self.cells.start..self.hole.start, self.hole.end..self.cells.end]
        }
    }

    /// From a mark per cell.
    fn of(seen: &[bool]) -> Self {
        let Some(first) = seen.iter().position(|&s| s) else { return Self::default() };
        let last = seen.iter().rposition(|&s| s).unwrap_or(first);
        let hole = match seen[first..=last].iter().position(|&s| !s) {
            Some(gap) => {
                let start = first + gap;
                start..start + seen[start..=last].iter().position(|&s| s).unwrap_or(0)
            }
            None => 0..0,
        };
        Self { cells: first..last + 1, hole }
    }
}

/// The source of a reader of [`super::tile::SPIRAL`] or [`super::tile::ROUND`].
struct Spiral<'a> {
    order: Arc<Order>,
    /// The round spiral, when the weights are not wound into a square one.
    round: Option<Arc<Round>>,
    /// Start from the end of the file: the last weight is in the middle.
    back: bool,
    /// Rings around the middle cell.
    rings: i64,
    make: MakeReader<'a>,
    /// The reader of each tensor of `order`, once it has been asked for; `None` inside when it
    /// could not be opened, and its weights read as zero.
    readers: Vec<Option<Option<Box<Reader<'a>>>>>,
    tmp: Vec<f32>,
    seen: Vec<bool>,
    pieces: Vec<Piece>,
    cells: Vec<(u32, u32)>,
    /// Rows `ahead_row ..` of the cells `ahead_col .. + ahead_len`, read ahead.
    ahead: Vec<f32>,
    /// For each row read ahead, the cells that exist.
    ahead_valid: Vec<Valid>,
    ahead_row: u64,
    ahead_col: u64,
    ahead_len: usize,
    /// Row, first cell and length of the last request.
    last: (u64, u64, usize),
}

impl<'a> Spiral<'a> {
    /// The weights at the places `first ..` along the spiral, which all hold one.
    fn along(&mut self, first: u64, out: &mut [f32]) {
        if self.back {
            self.read(self.order.total() - first - out.len() as u64, out);
            out.reverse();
        } else {
            self.read(first, out);
        }
    }

    /// Weights `start ..` in the order of the file.
    fn read(&mut self, start: u64, out: &mut [f32]) {
        let (mut at, mut done) = (start, 0usize);
        while done < out.len() {
            let Some(slot) = self.order.slot(at) else {
                out[done..].fill(0.0);
                return;
            };
            let within = at - self.order.starts[slot];
            let len = ((self.order.starts[slot + 1] - at).min((out.len() - done) as u64)) as usize;
            let part = &mut out[done..done + len];
            let reader =
                self.readers[slot].get_or_insert_with(|| (self.make)(self.order.tensors[slot]).ok().map(Box::new));
            if !reader.as_mut().is_some_and(|r| r.read_flat(within, part).is_ok()) {
                part.fill(0.0);
            }
            at += len as u64;
            done += len;
        }
    }

    /// Fills `rows` rows of `len` cells from row `row`, cell `col`, and notes for each row
    /// which of its cells exist. Cells that do not are left as they are.
    fn fill(&mut self, row: u64, rows: usize, col: u64, len: usize, out: &mut [f32], valid: &mut [Valid]) {
        let total = self.order.total();
        let (x0, y0) = (col as i64 - self.rings, row as i64 - self.rings);
        let (x1, y1) = (x0 + len as i64, y0 + rows as i64);
        let mut seen = std::mem::take(&mut self.seen);
        seen.clear();
        seen.resize(rows * len, false);
        let mut tmp = std::mem::take(&mut self.tmp);
        if let Some(round) = self.round.clone() {
            let (mut pieces, mut cells) = (std::mem::take(&mut self.pieces), std::mem::take(&mut self.cells));
            pieces.clear();
            cells.clear();
            round.pieces(x0, x1, y0, y1, &mut pieces, &mut cells);
            let mut at = 0;
            for piece in &pieces {
                let here = &cells[at..at + piece.len];
                at += piece.len;
                if piece.first >= total {
                    continue;
                }
                tmp.resize((piece.len as u64).min(total - piece.first) as usize, 0.0);
                self.along(piece.first, &mut tmp);
                for (&v, &(x, y)) in tmp.iter().zip(here) {
                    let cell = y as usize * len + x as usize;
                    out[cell] = v;
                    seen[cell] = true;
                }
            }
            (self.pieces, self.cells) = (pieces, cells);
        } else {
            let mut runs = Vec::new();
            spiral::runs(x0, x1, y0, y1, |run| runs.push(run));
            for run in runs {
                if run.first >= total {
                    continue;
                }
                tmp.resize(run.len.min(total - run.first) as usize, 0.0);
                self.along(run.first, &mut tmp);
                for (j, &v) in tmp.iter().enumerate() {
                    let x = (run.x + j as i64 * run.dx - x0) as usize;
                    let y = (run.y + j as i64 * run.dy - y0) as usize;
                    out[y * len + x] = v;
                    seen[y * len + x] = true;
                }
            }
        }
        for (valid, seen) in valid.iter_mut().zip(seen.chunks(len)) {
            *valid = Valid::of(seen);
        }
        self.tmp = tmp;
        self.seen = seen;
    }

    /// Reads cells `col .. col + out.len()` of row `row`, and returns which of them exist.
    fn row(&mut self, row: u64, col: u64, out: &mut [f32]) -> Valid {
        let len = out.len();
        let side = 2 * self.rings as u64 + 1;
        if row >= side || len == 0 {
            return Valid::default();
        }
        let ahead_rows = self.ahead_valid.len() as u64;
        let held = (self.ahead_col, self.ahead_len) == (col, len)
            && row >= self.ahead_row
            && row < self.ahead_row + ahead_rows;
        if !held {
            // The second of two rows in a row: more are likely to follow.
            let following = self.last == (row.wrapping_sub(1), col, len);
            self.last = (row, col, len);
            if !following {
                let mut valid = [Valid::default()];
                self.fill(row, 1, col, len, out, &mut valid);
                let [valid] = valid;
                return valid;
            }
            let rows = SPIRAL_AHEAD.min(side - row) as usize;
            let (mut ahead, mut valid) = (std::mem::take(&mut self.ahead), std::mem::take(&mut self.ahead_valid));
            ahead.resize(rows * len, 0.0);
            valid.resize(rows, Valid::default());
            self.fill(row, rows, col, len, &mut ahead, &mut valid);
            (self.ahead, self.ahead_valid) = (ahead, valid);
            (self.ahead_row, self.ahead_col, self.ahead_len) = (row, col, len);
        }
        self.last = (row, col, len);
        let i = (row - self.ahead_row) as usize;
        out.copy_from_slice(&self.ahead[i * len..(i + 1) * len]);
        self.ahead_valid[i].clone()
    }
}

/// Weights that share one quantization scale in every block-quantized type, at least.
const STEP_GROUP: u64 = 16;

impl<'a> Reader<'a> {
    pub fn new(model: &'a Model, view: View) -> Result<Self> {
        Self::with_reference(model, None, view)
    }

    /// `reference` is needed for [`ViewMode::Diff`] only.
    pub fn with_reference(model: &'a Model, reference: Option<&'a Reference>, view: View) -> Result<Self> {
        let meta = &model.tensors[view.tensor as usize];
        let minus = if view.mode.whole() == ViewMode::Diff {
            let reference = reference.context("no model to compare with")?;
            let other = reference.meta(view.tensor).context("tensor has no counterpart")?;
            Some((reference.model.tensor_bytes(other)?, other.dtype))
        } else {
            None
        };
        Ok(Self {
            bytes: model.tensor_bytes(meta)?,
            dtype: meta.dtype,
            minus,
            scale: None,
            geom: Geom::of(meta, view),
            tmp: Vec::new(),
            wide: Vec::new(),
            sorted: None,
            steps: view.mode == ViewMode::Steps,
            spiral: None,
        })
    }

    /// A reader of all weights in order of value, for a view of [`super::tile::ALL`].
    pub fn sorted(sorted: Arc<Sorted>, view: View) -> Reader<'a> {
        Reader {
            bytes: &[],
            dtype: DType::F32,
            minus: None,
            scale: None,
            geom: Geom::flat(sorted.count, view.mode, view.wrap),
            tmp: Vec::new(),
            wide: Vec::new(),
            sorted: Some(sorted),
            steps: false,
            spiral: None,
        }
    }

    /// A reader of the tensors of `order` wound into a spiral, for a view of
    /// [`super::tile::SPIRAL`] or, with `round`, of [`super::tile::ROUND`]; with `back`, from
    /// the end of the file. `make` opens the reader of one tensor; the weights of a tensor it
    /// cannot open read as zero.
    pub fn spiral(
        order: Arc<Order>,
        round: Option<Arc<Round>>,
        back: bool,
        view: View,
        make: MakeReader<'a>,
    ) -> Reader<'a> {
        let spiral = Spiral {
            back,
            rings: round.as_ref().map_or(order.rings() as i64, |r| r.rings),
            round,
            seen: Vec::new(),
            pieces: Vec::new(),
            cells: Vec::new(),
            readers: (0..order.tensors.len()).map(|_| None).collect(),
            make,
            tmp: Vec::new(),
            ahead: Vec::new(),
            ahead_valid: Vec::new(),
            ahead_row: 0,
            ahead_col: 0,
            ahead_len: 0,
            last: (u64::MAX, 0, 0),
            order,
        };
        Reader {
            bytes: &[],
            dtype: DType::F32,
            minus: None,
            scale: None,
            geom: Geom::square(2 * spiral.rings as u64 + 1, spiral.order.total(), view.mode),
            tmp: Vec::new(),
            wide: Vec::new(),
            sorted: None,
            steps: false,
            spiral: Some(Box::new(spiral)),
        }
    }

    /// A reader whose weights are multiplied by `scale`, for [`ViewMode::Contrib`].
    pub fn with_scale(model: &'a Model, view: View, scale: Scale) -> Result<Self> {
        let mut reader = Self::with_reference(model, None, view)?;
        if let Scale::Cols(x) = &scale
            && x.len() as u64 != reader.geom.natural_cols
        {
            anyhow::bail!("{} activations for {} columns", x.len(), reader.geom.natural_cols);
        }
        reader.scale = Some(scale);
        Ok(reader)
    }

    /// Reads weights `start..` in flattened tensor order, ignoring the view's stride. Of a
    /// spiral these are the weights in the order of the file.
    pub fn read_flat(&mut self, start: u64, out: &mut [f32]) -> Result<()> {
        if let Some(spiral) = &mut self.spiral {
            spiral.read(start, out);
            return Ok(());
        }
        if let Some(sorted) = &self.sorted {
            sorted.read(start, out);
            return Ok(());
        }
        if self.steps {
            return self.read_steps(start, out);
        }
        decode_range(self.bytes, self.dtype, self.geom.kind, start, out)?;
        if let Some((bytes, dtype)) = self.minus {
            self.tmp.resize(out.len(), 0.0);
            decode_range(bytes, dtype, DecodeKind::Values, start, &mut self.tmp)?;
            for (o, b) in out.iter_mut().zip(&self.tmp) {
                *o -= *b;
            }
        }
        let cols = self.geom.natural_cols.max(1);
        match &self.scale {
            Some(Scale::Cols(x)) => {
                let mut c = (start % cols) as usize;
                for o in out.iter_mut() {
                    *o *= x[c];
                    c = if c + 1 == x.len() { 0 } else { c + 1 };
                }
            }
            Some(Scale::Row(row)) => {
                for (i, o) in out.iter_mut().enumerate() {
                    if (start + i as u64) / cols != *row {
                        *o = 0.0;
                    }
                }
            }
            None => {}
        }
        Ok(())
    }

    /// For [`ViewMode::Steps`]: per group of [`STEP_GROUP`] weights, how much the value changes
    /// from one code to the next, found by fitting a line through the group's codes and values.
    /// Zero where all codes of a group are the same.
    fn read_steps(&mut self, start: u64, out: &mut [f32]) -> Result<()> {
        let count = self.geom.count;
        let from = start / STEP_GROUP * STEP_GROUP;
        let to = (start + out.len() as u64).div_ceil(STEP_GROUP).saturating_mul(STEP_GROUP).min(count);
        let len = (to.saturating_sub(from)) as usize;
        let mut values = vec![0f32; len];
        self.tmp.resize(len, 0.0);
        decode_range(self.bytes, self.dtype, DecodeKind::Values, from, &mut values)?;
        decode_range(self.bytes, self.dtype, DecodeKind::Codes, from, &mut self.tmp)?;
        let group = STEP_GROUP as usize;
        for (g, (v, c)) in values.chunks(group).zip(self.tmp.chunks(group)).enumerate() {
            let n = v.len() as f64;
            let (mut sc, mut sv, mut scc, mut scv) = (0f64, 0f64, 0f64, 0f64);
            for (&v, &c) in v.iter().zip(c) {
                let (v, c) = (v as f64, c as f64);
                sc += c;
                sv += v;
                scc += c * c;
                scv += c * v;
            }
            let spread = n * scc - sc * sc;
            let step = if spread > 0.0 { ((n * scv - sc * sv) / spread).abs() as f32 } else { 0.0 };
            // The part of this group that was asked for.
            let first = from + (g * group) as u64;
            let lo = first.max(start);
            let hi = (first + v.len() as u64).min(start + out.len() as u64);
            if lo < hi {
                out[(lo - start) as usize..(hi - start) as usize].fill(step);
            }
        }
        Ok(())
    }

    /// Reads view cells `c0 .. c0 + out.len()` of row `r`. Returns which of them exist; the
    /// others, past the end of a partly filled last row or outside a spiral, hold nothing of
    /// meaning.
    pub fn read_row(&mut self, r: u64, c0: u64, out: &mut [f32]) -> Result<Valid> {
        if let Some(spiral) = &mut self.spiral {
            return Ok(spiral.row(r, c0, out));
        }
        let g = self.geom;
        let first = r * g.real_cols + c0 * g.stride;
        if first + g.chan >= g.count {
            return Ok(Valid::default());
        }
        // Cell i is valid when first + i * stride + chan < count.
        let valid = ((g.count - first - g.chan).div_ceil(g.stride)).min(out.len() as u64) as usize;
        if g.stride == 1 {
            self.read_flat(first, &mut out[..valid])?;
        } else {
            let stride = g.stride as usize;
            let need = ((valid * stride) as u64).min(g.count - first) as usize;
            let mut wide = std::mem::take(&mut self.wide);
            wide.resize(need, 0.0);
            let read = self.read_flat(first, &mut wide);
            for (i, o) in out[..valid].iter_mut().enumerate() {
                *o = wide[i * stride + g.chan as usize];
            }
            self.wide = wide;
            read?;
        }
        Ok(Valid::first(valid))
    }
}

/// Builds a tile from every weight it covers.
pub fn build_direct(reader: &mut Reader, level: u8, tx: u32, ty: u32) -> Result<Option<Tile>> {
    let g = reader.geom;
    let Some((w, h)) = g.tile_size(level, tx, ty) else { return Ok(None) };
    let (wu, hu) = (w as usize, h as usize);
    let s = 1u64 << level;
    let x0 = tx as u64 * TILE as u64 * s;
    let y0 = ty as u64 * TILE as u64 * s;

    if level == 0 {
        let mut values = vec![0f32; wu * hu];
        let mut valid_per_row = Vec::with_capacity(hu);
        for y in 0..hu {
            valid_per_row.push(reader.read_row(y0 + y as u64, x0, &mut values[y * wu..(y + 1) * wu])?);
        }
        if valid_per_row.iter().all(|v| v.is_all(wu)) {
            return Ok(Some(Tile { w, h, level, preview: false, data: TileData::Values(values) }));
        }
        let mut planes = Planes::with_len(wu * hu);
        for y in 0..hu {
            for x in valid_per_row[y].parts().into_iter().flatten() {
                planes.set(y * wu + x, Texel::from_value(values[y * wu + x]));
            }
        }
        return Ok(Some(Tile { w, h, level, preview: false, data: TileData::Stats(planes) }));
    }

    let seg = ((wu as u64 * s).min(g.cols - x0)) as usize;
    let su = s as usize;
    let mut buf = vec![0f32; seg];
    let mut accs = vec![Accum::default(); wu];
    let mut planes = Planes::with_len(wu * hu);
    for y in 0..hu {
        accs.fill(Accum::default());
        let r0 = y0 + y as u64 * s;
        for r in r0..(r0 + s).min(g.rows) {
            let valid = reader.read_row(r, x0, &mut buf)?;
            for part in valid.parts() {
                if part.start >= part.end {
                    continue;
                }
                for (j, acc) in accs.iter_mut().enumerate().take((part.end - 1) / su + 1).skip(part.start / su) {
                    let (lo, hi) = ((j * su).max(part.start), (j * su + su).min(part.end));
                    acc.add_slice(&buf[lo..hi]);
                }
            }
        }
        for (x, acc) in accs.iter().enumerate() {
            planes.set(y * wu + x, acc.texel());
        }
    }
    Ok(Some(Tile { w, h, level, preview: false, data: TileData::Stats(planes) }))
}

/// Builds a tile of size `w × h` at `level` from its four children at `level - 1`, given in the
/// order (0,0), (1,0), (0,1), (1,1). Missing children contribute nothing.
pub fn reduce(children: [Option<&Tile>; 4], w: u32, h: u32, level: u8) -> Tile {
    let mut planes = Planes::with_len((w * h) as usize);
    for y in 0..h {
        for x in 0..w {
            let mut acc = Accum::default();
            for dy in 0..2 {
                for dx in 0..2 {
                    let cx = 2 * x + dx;
                    let cy = 2 * y + dy;
                    let child = children[((cy / TILE) * 2 + cx / TILE) as usize];
                    if let Some(c) = child {
                        let (lx, ly) = (cx % TILE, cy % TILE);
                        if lx < c.w && ly < c.h {
                            acc.add_texel(c.texel(lx, ly));
                        }
                    }
                }
            }
            planes.set((y * w + x) as usize, acc.texel());
        }
    }
    Tile { w, h, level, preview: false, data: TileData::Stats(planes) }
}

/// Weights sampled per texel by [`build_preview`].
const PREVIEW_RUN: u64 = 32;

/// Builds an approximate tile by reading a short run of weights from the middle of each texel.
pub fn build_preview(reader: &mut Reader, level: u8, tx: u32, ty: u32) -> Result<Option<Tile>> {
    let g = reader.geom;
    let Some((w, h)) = g.tile_size(level, tx, ty) else { return Ok(None) };
    let s = 1u64 << level;
    let run = s.min(PREVIEW_RUN);
    let x0 = tx as u64 * TILE as u64 * s;
    let y0 = ty as u64 * TILE as u64 * s;
    let mut buf = vec![0f32; run as usize];
    let mut planes = Planes::with_len((w * h) as usize);
    for y in 0..h as u64 {
        let top = y0 + y * s;
        let r = (top + (s.min(g.rows - top)) / 2).min(g.rows - 1);
        for x in 0..w as u64 {
            let left = x0 + x * s;
            let span = s.min(g.cols - left);
            let len = run.min(span);
            let c = left + (span - len) / 2;
            let valid = reader.read_row(r, c, &mut buf[..len as usize])?;
            let mut acc = Accum::default();
            for part in valid.parts() {
                acc.add_slice(&buf[part]);
            }
            planes.set((y * w as u64 + x) as usize, acc.texel());
        }
    }
    Ok(Some(Tile { w, h, level, preview: true, data: TileData::Stats(planes) }))
}

/// Every stored level of one view, built in memory.
pub struct BuiltPyramid {
    /// `(level, tx, ty) → tile` for levels `STORED_LEVEL ..= max_level`.
    pub tiles: HashMap<(u8, u32, u32), Tile>,
    pub first_level: u8,
    pub max_level: u8,
    /// Size of the view at level 0.
    pub rows: u64,
    pub cols: u64,
}

/// Builds all stored levels of a view. Returns `None` when the view is too small to have any.
/// `cancel` is polled between tiles.
pub fn build_pyramid(
    model: &Model,
    reference: Option<&Reference>,
    view: View,
    cancel: &(dyn Fn() -> bool + Sync),
) -> Result<Option<BuiltPyramid>> {
    let geom = Geom::of(&model.tensors[view.tensor as usize], view);
    build_pyramid_with(geom, &|| Reader::with_reference(model, reference, view), cancel)
}

/// As [`build_pyramid`], of whatever the readers that `make` opens read; `geom` is theirs.
pub fn build_pyramid_with<'a>(
    geom: Geom,
    make: &(dyn Fn() -> Result<Reader<'a>> + Sync),
    cancel: &(dyn Fn() -> bool + Sync),
) -> Result<Option<BuiltPyramid>> {
    let max_level = geom.max_level();
    if geom.is_empty() || max_level < STORED_LEVEL {
        return Ok(None);
    }
    let (nx, ny) = geom.tiles(STORED_LEVEL);
    let coords: Vec<(u32, u32)> = (0..ny).flat_map(|ty| (0..nx).map(move |tx| (tx, ty))).collect();
    let base: Vec<((u32, u32), Tile)> = coords
        .par_iter()
        .map_init(make, |reader, &(tx, ty)| -> Result<Option<((u32, u32), Tile)>> {
            if cancel() {
                anyhow::bail!("cancelled");
            }
            let reader = reader.as_mut().map_err(|e| anyhow::anyhow!("{e:#}"))?;
            Ok(build_direct(reader, STORED_LEVEL, tx, ty)?.map(|t| ((tx, ty), t)))
        })
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .flatten()
        .collect();

    let mut tiles: HashMap<(u8, u32, u32), Tile> =
        base.into_iter().map(|((tx, ty), t)| ((STORED_LEVEL, tx, ty), t)).collect();
    for level in STORED_LEVEL + 1..=max_level {
        let (nx, ny) = geom.tiles(level);
        for ty in 0..ny {
            for tx in 0..nx {
                let Some((w, h)) = geom.tile_size(level, tx, ty) else { continue };
                let child = |dx: u32, dy: u32| tiles.get(&(level - 1, 2 * tx + dx, 2 * ty + dy));
                let tile = reduce([child(0, 0), child(1, 0), child(0, 1), child(1, 1)], w, h, level);
                tiles.insert((level, tx, ty), tile);
            }
        }
    }
    Ok(Some(BuiltPyramid { tiles, first_level: STORED_LEVEL, max_level, rows: geom.rows, cols: geom.cols }))
}

#[cfg(test)]
pub(crate) mod test_util {
    use crate::source::{Model, SourceFile, safetensors};
    use std::io::Write;

    /// Writes a one-tensor F32 safetensors file and opens it.
    pub fn model_from_f32(shape: &[u64], values: &[f32]) -> (tempfile::NamedTempFile, Model) {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let file = safetensors::build(&[("t", "F32", shape, &bytes)], &[]);
        let mut tmp = tempfile::NamedTempFile::new().unwrap();
        tmp.write_all(&file).unwrap();
        tmp.flush().unwrap();
        let src = SourceFile::open(tmp.path()).unwrap();
        let (tensors, metadata) = safetensors::parse(src.all(), 0).unwrap();
        let model = Model { files: vec![src], tensors, metadata, format: "safetensors" };
        (tmp, model)
    }
}

#[cfg(test)]
mod tests {
    use super::test_util::model_from_f32;
    use super::*;
    use crate::pyramid::tile::ViewMode;
    use proptest::prelude::*;

    fn pseudo(n: usize) -> Vec<f32> {
        let mut x = 0x2545F491u32;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                (x as f32 / u32::MAX as f32) - 0.5
            })
            .collect()
    }

    const SCALAR: View = View { tensor: 0, mode: ViewMode::Scalar, wrap: 0 };

    #[test]
    fn level_zero_is_the_weights() {
        let values = pseudo(300 * 5);
        let (_tmp, model) = model_from_f32(&[5, 300], &values);
        let mut r = Reader::new(&model, SCALAR).unwrap();
        let t = build_direct(&mut r, 0, 1, 0).unwrap().unwrap();
        assert_eq!((t.w, t.h), (44, 5));
        assert_eq!(t.texel(0, 2).mean, values[2 * 300 + 256]);
        assert!(build_direct(&mut r, 0, 2, 0).unwrap().is_none());
    }

    #[test]
    fn folded_vector_marks_padding_empty() {
        let values = pseudo(1000);
        let (_tmp, model) = model_from_f32(&[1000], &values);
        let mut r = Reader::new(&model, SCALAR).unwrap();
        let t = build_direct(&mut r, 0, 0, 0).unwrap().unwrap();
        assert_eq!((t.w, t.h), (32, 32));
        assert_eq!(t.texel(7, 31).n, 1); // weight 999
        assert_eq!(t.texel(8, 31).n, 0); // padding
        let top = build_direct(&mut r, 5, 0, 0).unwrap().unwrap();
        assert_eq!(top.texel(0, 0).n, 1000);
    }

    #[test]
    fn rgb_channels_pick_every_third_column() {
        let values: Vec<f32> = (0..20).map(|v| v as f32).collect();
        let (_tmp, model) = model_from_f32(&[2, 10], &values);
        let mut r = Reader::new(&model, View { tensor: 0, mode: ViewMode::Rgb(1), wrap: 0 }).unwrap();
        let t = build_direct(&mut r, 0, 0, 0).unwrap().unwrap();
        assert_eq!((t.w, t.h), (3, 2));
        assert_eq!(t.data, TileData::Values(vec![1.0, 4.0, 7.0, 11.0, 14.0, 17.0]));
    }

    #[test]
    fn rgb_channels_of_contributions_are_scaled_by_their_own_column() {
        let values: Vec<f32> = (0..20).map(|v| v as f32).collect();
        let (_tmp, model) = model_from_f32(&[2, 10], &values);
        let x: Vec<f32> = (0..10).map(|c| 10f32.powi(c % 3)).collect();
        let view = View { tensor: 0, mode: ViewMode::ContribRgb(7, 1), wrap: 0 };
        let mut r = Reader::with_scale(&model, view, Scale::Cols(x.into())).unwrap();
        let t = build_direct(&mut r, 0, 0, 0).unwrap().unwrap();
        // Columns 1, 4 and 7 of each row, each times 10.
        assert_eq!(t.data, TileData::Values(vec![10.0, 40.0, 70.0, 110.0, 140.0, 170.0]));
    }

    #[test]
    fn non_finite_values_stay_flagged_up_the_pyramid() {
        let mut values = pseudo(64 * 64);
        values[1234] = f32::NAN;
        let (_tmp, model) = model_from_f32(&[64, 64], &values);
        let p = build_pyramid(&model, None, SCALAR, &|| false).unwrap().unwrap();
        let top = &p.tiles[&(p.max_level, 0, 0)];
        let t = top.texel(0, 0);
        assert_eq!(t.n, 64 * 64 - 1);
        assert_eq!(t.flags, crate::pyramid::tile::FLAG_NAN);
    }

    #[test]
    fn preview_matches_exact_when_texels_are_small() {
        let values = pseudo(64 * 64);
        let (_tmp, model) = model_from_f32(&[64, 64], &values);
        let mut r = Reader::new(&model, SCALAR).unwrap();
        // At level 0 the preview run covers the whole texel.
        let exact = build_direct(&mut r, 0, 0, 0).unwrap().unwrap();
        let preview = build_preview(&mut r, 0, 0, 0).unwrap().unwrap();
        for y in 0..64 {
            for x in 0..64 {
                assert_eq!(exact.texel(x, y).mean, preview.texel(x, y).mean);
            }
        }
        assert!(preview.preview);
    }

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() <= 1e-5 * (1.0 + a.abs().max(b.abs()))
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(24))]
        /// A tile reduced from its children equals the tile computed straight from the weights.
        #[test]
        fn reduce_equals_direct(rows in 1u64..700, cols in 1u64..700, level in 1u8..4) {
            let values = pseudo((rows * cols) as usize);
            let (_tmp, model) = model_from_f32(&[rows, cols], &values);
            let mut r = Reader::new(&model, SCALAR).unwrap();
            let geom = r.geom;
            prop_assume!(level <= geom.max_level());
            let (nx, ny) = geom.tiles(level);
            for ty in 0..ny {
                for tx in 0..nx {
                    let direct = build_direct(&mut r, level, tx, ty).unwrap().unwrap();
                    let mut kids = Vec::new();
                    for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                        kids.push(build_direct(&mut r, level - 1, 2 * tx + dx, 2 * ty + dy).unwrap());
                    }
                    let reduced = reduce([kids[0].as_ref(), kids[1].as_ref(), kids[2].as_ref(), kids[3].as_ref()], direct.w, direct.h, level);
                    for y in 0..direct.h {
                        for x in 0..direct.w {
                            let (a, b) = (direct.texel(x, y), reduced.texel(x, y));
                            prop_assert_eq!(a.n, b.n);
                            prop_assert_eq!(a.min, b.min);
                            prop_assert_eq!(a.max, b.max);
                            prop_assert!(close(a.mean, b.mean), "mean {} vs {}", a.mean, b.mean);
                            prop_assert!(close(a.mean_sq, b.mean_sq));
                        }
                    }
                }
            }
        }
    }
}
