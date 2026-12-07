//! Pictures larger than the window, for printing: the flat view is drawn off screen, strip by
//! strip, straight into a PNG file, so that neither the window nor the memory limits its size.

use super::Doc;
use super::canvas::{Background, activation, views_for};
use llm_microscope::layout::Rect64;
use llm_microscope::mapping::{Colormap, Display, Highlight, Mapping, Scope};
use llm_microscope::pyramid::{Geom, TILE, TensorStats, Tile, TileKey, TileStore, View};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

pub const MIN_WIDTH: u32 = 256;
pub const MAX_WIDTH: u32 = 65_000;
/// The most pixels a picture may have.
pub const MAX_PIXELS: u64 = 4_000_000_000;
/// The resolution written into the file, and the one print sizes are given for.
pub const DPI: f64 = 300.0;
/// Rows drawn and written at a time.
const STRIP: u32 = 256;

/// What the export window asks for.
#[derive(Clone, Copy)]
pub struct Dialog {
    pub width: u32,
    /// The whole picture instead of the part in the window.
    pub whole: bool,
    pub transparent: bool,
}

impl Default for Dialog {
    fn default() -> Self {
        Self { width: 12_000, whole: false, transparent: false }
    }
}

/// The height of a picture of `area` that is `width` pixels wide.
pub fn height_for(area: &Rect64, width: u32) -> u32 {
    if area.w <= 0.0 || area.h <= 0.0 {
        return 0;
    }
    (width as f64 * area.h / area.w).round().clamp(1.0, u32::MAX as f64) as u32
}

/// One band of a tensor.
struct Part {
    views: [View; 3],
    nviews: usize,
    geom: Geom,
    stats: Arc<TensorStats>,
    rect: Rect64,
    /// The row of the tensor at the top of the band.
    row0: u64,
}

/// Everything a picture is drawn from, gathered while the document cannot change.
pub struct Plan {
    parts: Vec<Part>,
    /// The rectangles behind the tensors. None on a transparent background.
    backs: Vec<Rect64>,
    area: Rect64,
    pub width: u32,
    pub height: u32,
    mapping: Mapping,
    highlight: Option<Highlight>,
    /// Background at the top and at the bottom, and the colour behind the tensors.
    top: [u8; 3],
    bottom: [u8; 3],
    back: [u8; 3],
    transparent: bool,
}

impl Plan {
    /// A picture of `area` of the layout, `width` pixels wide, as the canvas would draw it now:
    /// the weights on the background, without names, outlines and written values.
    pub fn new(
        doc: &Doc,
        mapping: &Mapping,
        background: Background,
        highlight: Option<Highlight>,
        area: Rect64,
        width: u32,
        transparent: bool,
    ) -> Plan {
        let (mut parts, mut backs) = (Vec::new(), Vec::new());
        for group in doc.layout.groups.iter().filter(|g| g.rect.intersects(&area)) {
            for &tensor in &group.tensors {
                if !doc.layout.rect(tensor).is_some_and(|r| r.intersects(&area)) {
                    continue;
                }
                let bands = doc.layout.bands_of(tensor);
                if !transparent {
                    backs.extend(bands.iter().map(|b| b.rect).filter(|r| r.intersects(&area)));
                }
                let meta = doc.model.tensors.get(tensor as usize);
                if let Some(meta) = meta {
                    let unpaired = mapping.display == Display::Diff
                        && matches!(doc.store.reference().map(|r| r.pairs[tensor as usize]), Some(Err(_)));
                    let unused = mapping.display == Display::Contribution && activation(doc, tensor).is_none();
                    if !meta.drawable() || unused || unpaired {
                        continue;
                    }
                }
                let (views, nviews) = views_for(mapping.display, mapping.colormap == Colormap::Rgb, tensor, doc);
                let Some((geom, true)) = doc.geom(views[0]) else { continue };
                if geom.is_empty() {
                    continue;
                }
                let stats = match mapping.scope {
                    Scope::Model if meta.is_some() => doc.pooled_stats(views[0].mode),
                    _ => doc.store.stats(views[0]),
                };
                let Some(stats) = stats else { continue };
                for band in bands.iter().filter(|b| b.rect.intersects(&area)) {
                    parts.push(Part { views, nviews, geom, stats: stats.clone(), rect: band.rect, row0: band.row0 });
                }
            }
        }
        let (bottom, top) = background.ends();
        let rgb = |c: egui::Color32| [c.r(), c.g(), c.b()];
        Plan {
            parts,
            backs,
            area,
            width,
            height: height_for(&area, width),
            mapping: *mapping,
            highlight,
            top: rgb(top),
            bottom: rgb(bottom),
            back: rgb(background.under_tensors()),
            transparent,
        }
    }

    /// The background of the row at `at` of the way down, as [`Background::paint`] shades it.
    fn background(&self, at: f32) -> [u8; 4] {
        if self.transparent {
            return [0; 4];
        }
        let mix = |a: u8, b: u8, t: f32| (a as f32 + (b as f32 - a as f32) * t + 0.5) as u8;
        let mut out = [255; 4];
        for (c, out) in out.iter_mut().take(3).enumerate() {
            let (top, bottom) = (self.top[c], self.bottom[c]);
            let between = ((top as u16 * 3 + bottom as u16) / 4) as u8;
            *out = if at < 0.55 { mix(top, between, at / 0.55) } else { mix(between, bottom, (at - 0.55) / 0.45) };
        }
        out
    }

    /// The pixels whose centres lie in `lo .. hi` of the layout, along an axis that starts at
    /// `origin` and is `limit` pixels long.
    fn pixels(&self, lo: f64, hi: f64, origin: f64, limit: u32) -> (u32, u32) {
        let zoom = self.width as f64 / self.area.w;
        let at = |v: f64| ((v - origin) * zoom - 0.5).ceil().clamp(0.0, limit as f64) as u32;
        (at(lo), at(hi))
    }
}

/// The pixels of one tile, coloured.
struct Pixels {
    w: u32,
    h: u32,
    rgba: Vec<u8>,
}

/// The part of a band that crosses the strip being drawn.
struct Span {
    part: usize,
    level: u8,
    /// First pixel across, and for it and each one after it the column of texels it shows.
    x0: u32,
    cols: Vec<u32>,
    /// First row of pixels, and for it and each one after it the row of texels it shows.
    y0: u32,
    rows: Vec<u32>,
}

impl Span {
    fn new(plan: &Plan, index: usize, strip: (u32, u32)) -> Option<Span> {
        let part = &plan.parts[index];
        let zoom = plan.width as f64 / plan.area.w;
        let (x0, x1) = plan.pixels(part.rect.x, part.rect.right(), plan.area.x, plan.width);
        let (y0, y1) = plan.pixels(part.rect.y, part.rect.bottom(), plan.area.y, plan.height);
        let (y0, y1) = (y0.max(strip.0), y1.min(strip.1));
        if x0 >= x1 || y0 >= y1 {
            return None;
        }
        // The finest level whose texels are no smaller than a pixel: none is skipped.
        let level = ((1.0 / zoom).log2().ceil().max(0.0) as u8).min(part.geom.max_level());
        let (wide, high) = part.geom.texels(level);
        let texel_w = (part.geom.stride << level) as f64;
        let texel_h = (1u64 << level) as f64;
        let centre = |px: u32, origin: f64| origin + (px as f64 + 0.5) / zoom;
        let cols = (x0..x1).map(|px| (((centre(px, plan.area.x) - part.rect.x) / texel_w) as u64).min(wide - 1) as u32);
        let rows = (y0..y1).map(|py| {
            let row = centre(py, plan.area.y) - part.rect.y + part.row0 as f64;
            ((row / texel_h) as u64).min(high - 1) as u32
        });
        Some(Span { part: index, level, x0, cols: cols.collect(), y0, rows: rows.collect() })
    }

    /// The tiles the span shows.
    fn tiles(&self) -> impl Iterator<Item = (usize, u32, u32)> + '_ {
        let ends = |v: &[u32]| v[0] / TILE..=v[v.len() - 1] / TILE;
        ends(&self.rows).flat_map(move |ty| ends(&self.cols).map(move |tx| (self.part, tx, ty)))
    }
}

/// Colours one tile, reading or building it first. `None` where there is nothing to show.
fn colour(store: &TileStore, plan: &Plan, part: &Part, level: u8, tx: u32, ty: u32) -> Option<Pixels> {
    let mut tiles: Vec<Arc<Tile>> = Vec::with_capacity(part.nviews);
    for &view in &part.views[..part.nviews] {
        match store.tile_now(TileKey { view, level, tx, ty }) {
            Ok(Some(tile)) => tiles.push(tile),
            Ok(None) => return None,
            Err(e) => {
                log::warn!("export: tile {tx}, {ty} of tensor {} failed: {e:#}", view.tensor);
                return None;
            }
        }
    }
    let first = &tiles[0];
    let norm = plan.mapping.norm(&part.stats, level, first.preview);
    let mut rgba = match &tiles[..] {
        [a, b, c] => plan.mapping.render_rgb(norm, [a, b, c]),
        _ => plan.mapping.render(norm, first),
    };
    if let Some(h) = plan.highlight.filter(|h| h.tensor == part.views[0].tensor) {
        let shown: Vec<&Tile> = tiles.iter().map(|t| &**t).collect();
        h.paint(&mut rgba, &shown);
    }
    Some(Pixels { w: first.w, h: first.h, rgba })
}

/// Draws the picture into a PNG file. Returns false when it was cancelled.
pub fn render(
    store: &TileStore,
    plan: &Plan,
    path: &Path,
    progress: &AtomicU32,
    cancel: &AtomicBool,
) -> anyhow::Result<bool> {
    let (width, height) = (plan.width, plan.height);
    anyhow::ensure!(width > 0 && height > 0, "there is nothing to draw");
    let file = std::io::BufWriter::new(std::fs::File::create(path)?);
    let mut encoder = png::Encoder::new(file, width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.set_compression(png::Compression::Fast);
    let per_metre = (DPI / 0.0254).round() as u32;
    encoder.set_pixel_dims(Some(png::PixelDimensions { xppu: per_metre, yppu: per_metre, unit: png::Unit::Meter }));
    let mut writer = encoder.write_header()?.into_stream_writer()?;

    let backs: Vec<[u32; 4]> = plan
        .backs
        .iter()
        .map(|r| {
            let (x0, x1) = plan.pixels(r.x, r.right(), plan.area.x, width);
            let (y0, y1) = plan.pixels(r.y, r.bottom(), plan.area.y, height);
            [x0, x1, y0, y1]
        })
        .collect();
    let back = [plan.back[0], plan.back[1], plan.back[2], 255];
    let mut tiles: HashMap<(usize, u32, u32), Option<Pixels>> = HashMap::new();
    let mut strip = vec![0u8; STRIP as usize * width as usize * 4];
    for top in (0..height).step_by(STRIP as usize) {
        if cancel.load(Ordering::Relaxed) {
            return Ok(false);
        }
        let bottom = (top + STRIP).min(height);
        let spans: Vec<Span> =
            (0..plan.parts.len()).filter_map(|index| Span::new(plan, index, (top, bottom))).collect();
        // Keep the tiles this strip shares with the last one, and colour the others.
        let needed: HashSet<(usize, u32, u32)> = spans.iter().flat_map(Span::tiles).collect();
        tiles.retain(|key, _| needed.contains(key));
        let level_of: HashMap<usize, u8> = spans.iter().map(|s| (s.part, s.level)).collect();
        let missing: Vec<(usize, u32, u32)> = needed.iter().filter(|key| !tiles.contains_key(key)).copied().collect();
        let coloured: Vec<_> = missing
            .par_iter()
            .map(|&(part, tx, ty)| {
                let pixels = (!cancel.load(Ordering::Relaxed))
                    .then(|| colour(store, plan, &plan.parts[part], level_of[&part], tx, ty))
                    .flatten();
                ((part, tx, ty), pixels)
            })
            .collect();
        tiles.extend(coloured);
        if cancel.load(Ordering::Relaxed) {
            return Ok(false);
        }

        let rows = &mut strip[..(bottom - top) as usize * width as usize * 4];
        rows.par_chunks_mut(width as usize * 4).enumerate().for_each(|(i, row)| {
            let y = top + i as u32;
            let ground = plan.background((y as f32 + 0.5) / height as f32);
            for px in row.as_chunks_mut::<4>().0 {
                *px = ground;
            }
            for &[x0, x1, y0, y1] in &backs {
                if (y0..y1).contains(&y) {
                    for px in &mut row.as_chunks_mut::<4>().0[x0 as usize..x1 as usize] {
                        *px = back;
                    }
                }
            }
            for span in &spans {
                let Some(&texel_y) = y.checked_sub(span.y0).and_then(|j| span.rows.get(j as usize)) else {
                    continue;
                };
                let (ty, v) = (texel_y / TILE, texel_y % TILE);
                let out = &mut row.as_chunks_mut::<4>().0[span.x0 as usize..];
                let mut held: Option<(u32, Option<&Pixels>)> = None;
                for (px, &texel_x) in out.iter_mut().zip(&span.cols) {
                    let (tx, u) = (texel_x / TILE, texel_x % TILE);
                    let tile = match held {
                        Some((at, tile)) if at == tx => tile,
                        _ => {
                            let tile = tiles.get(&(span.part, tx, ty)).and_then(Option::as_ref);
                            held = Some((tx, tile));
                            tile
                        }
                    };
                    if let Some(tile) = tile
                        && u < tile.w
                        && v < tile.h
                    {
                        let at = (v * tile.w + u) as usize * 4;
                        // Texels that hold no weight are transparent: the background stays.
                        if tile.rgba[at + 3] == 255 {
                            px.copy_from_slice(&tile.rgba[at..at + 4]);
                        }
                    }
                }
            }
        });
        writer.write_all(rows)?;
        progress.store((bottom as u64 * 1000 / height as u64) as u32, Ordering::Relaxed);
    }
    writer.finish()?;
    Ok(true)
}

/// A picture being drawn on another thread.
pub struct Job {
    progress: Arc<AtomicU32>,
    cancel: Arc<AtomicBool>,
    result: Arc<Mutex<Option<String>>>,
}

impl Job {
    /// Starts drawing. `repaint` is called when there is news.
    pub fn start(store: Arc<TileStore>, plan: Plan, path: PathBuf, repaint: impl Fn() + Send + 'static) -> Job {
        let job = Job {
            progress: Arc::new(AtomicU32::new(0)),
            cancel: Arc::new(AtomicBool::new(false)),
            result: Arc::new(Mutex::new(None)),
        };
        let (progress, cancel, result) = (job.progress.clone(), job.cancel.clone(), job.result.clone());
        std::thread::spawn(move || {
            let started = std::time::Instant::now();
            let outcome = render(&store, &plan, &path, &progress, &cancel);
            let message = match &outcome {
                Ok(true) => format!(
                    "Saved {}  ({} × {} pixels, {:.0} s)",
                    path.display(),
                    plan.width,
                    plan.height,
                    started.elapsed().as_secs_f32()
                ),
                Ok(false) => "Export cancelled".to_string(),
                Err(e) => format!("Could not save {}: {e:#}", path.display()),
            };
            if !matches!(outcome, Ok(true)) {
                let _ = std::fs::remove_file(&path);
            }
            *result.lock().unwrap() = Some(message);
            repaint();
        });
        job
    }

    /// How far it is, from 0 to 1.
    pub fn progress(&self) -> f32 {
        self.progress.load(Ordering::Relaxed) as f32 / 1000.0
    }

    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }

    /// What to tell the user, once it has ended.
    pub fn finished(&self) -> Option<String> {
        self.result.lock().unwrap().clone()
    }
}
