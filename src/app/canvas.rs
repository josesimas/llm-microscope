//! The zoomable canvas: picks the tiles to show, turns them into textures and paints them.

use super::Doc;
use egui::{
    Align2, Color32, FontId, Pos2, Rect, Sense, Stroke, StrokeKind, TextureHandle, TextureId, Vec2, pos2, vec2,
};
use llm_microscope::camera::Camera;
use llm_microscope::decode::{DecodeKind, decode_range};
use llm_microscope::layout::{Arrangement, Fan, Rect64};
use llm_microscope::mapping::{Colormap, Display, Highlight, Mapping, Scope};
use llm_microscope::pyramid::disc;
use llm_microscope::pyramid::{
    ALL, Geom, STORED_LEVEL, Scale, TILE, TensorStats, Tile, TileKey, View, ViewMode, WHOLE,
};
use llm_microscope::source::{Model, TensorMeta};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// What is behind the tensors.
#[derive(Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum Background {
    #[default]
    Dark,
    White,
    /// Light grey at the bottom rising to almost white.
    Sweep,
}

impl Background {
    pub const ALL: [Background; 3] = [Background::Dark, Background::White, Background::Sweep];

    pub fn label(self) -> &'static str {
        match self {
            Background::Dark => "Dark",
            Background::White => "White",
            Background::Sweep => "Grey sweep",
        }
    }

    pub fn light(self) -> bool {
        self != Background::Dark
    }

    /// Colours at the bottom and at the top.
    pub(super) fn ends(self) -> (Color32, Color32) {
        match self {
            Background::Dark => (BACKGROUND, BACKGROUND),
            Background::White => (Color32::WHITE, Color32::WHITE),
            Background::Sweep => (Color32::from_rgb(196, 200, 207), Color32::from_rgb(252, 252, 253)),
        }
    }

    pub fn paint(self, painter: &egui::Painter, rect: Rect) {
        let (bottom, top) = self.ends();
        let mut mesh = egui::Mesh::default();
        mesh.colored_vertex(rect.left_top(), top);
        mesh.colored_vertex(rect.right_top(), top);
        // Most of the height stays close to the top colour; the grey gathers at the bottom.
        let mid = pos2(0.0, rect.top() + rect.height() * 0.55);
        let between = Color32::from_rgb(
            ((top.r() as u16 * 3 + bottom.r() as u16) / 4) as u8,
            ((top.g() as u16 * 3 + bottom.g() as u16) / 4) as u8,
            ((top.b() as u16 * 3 + bottom.b() as u16) / 4) as u8,
        );
        mesh.colored_vertex(pos2(rect.left(), mid.y), between);
        mesh.colored_vertex(pos2(rect.right(), mid.y), between);
        mesh.colored_vertex(rect.left_bottom(), bottom);
        mesh.colored_vertex(rect.right_bottom(), bottom);
        for [a, b, c] in [[0, 1, 3], [0, 3, 2], [2, 3, 5], [2, 5, 4]] {
            mesh.add_triangle(a, b, c);
        }
        painter.add(egui::Shape::mesh(mesh));
    }

    /// The colour behind the weights of a tensor.
    pub(super) fn under_tensors(self) -> Color32 {
        if self.light() { Color32::from_rgb(214, 217, 223) } else { TENSOR_BACK }
    }

    /// Text drawn straight on the background.
    pub fn text(self) -> Color32 {
        if self.light() { Color32::from_gray(80) } else { Color32::from_gray(150) }
    }
}

/// Canvas options that are saved between sessions.
#[derive(Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct ViewSettings {
    pub labels: bool,
    pub outlines: bool,
    pub values: bool,
    pub minimap: bool,
    /// Draw the weights as columns in 3D instead of flat.
    pub columns: bool,
    /// Height of the columns, as a multiple of the usual.
    pub column_height: f32,
    /// In 3D, draw each column as a vertical line one pixel wide.
    pub lines: bool,
    pub background: Background,
    /// Where the weights are placed.
    pub arrangement: Arrangement,
    /// The space between stacked tensors and the steepness of a helix, as a multiple of the usual.
    pub spacing: f32,
    /// In 3D, where the light comes from: the angle around the upright axis, in degrees, and
    /// the angle above level.
    pub light_turn: f32,
    pub light_rise: f32,
    /// Whether those angles are counted from where the camera is, so that the light turns with
    /// it, and not from the scene.
    pub light_follows: bool,
    /// How strongly the light shades what it falls on, as a multiple of the usual; 0 for none.
    pub shading: f32,
}

impl ViewSettings {
    /// The direction to the light of the 3D view: across, up and along the ground, or, where
    /// the light follows the camera, to the right of the camera, up from it and towards it.
    pub fn light(&self) -> [f32; 3] {
        let (turn, rise) = (self.light_turn.to_radians(), self.light_rise.clamp(0.0, 90.0).to_radians());
        [turn.sin() * rise.cos(), rise.sin(), turn.cos() * rise.cos()]
    }

    /// Whether the 3D view is drawn: when asked for, and always for the stacked tensors and
    /// the helixes.
    pub fn three_d(&self) -> bool {
        self.columns || self.arrangement.only_3d()
    }
}

impl Default for ViewSettings {
    fn default() -> Self {
        Self {
            labels: true,
            outlines: true,
            values: true,
            minimap: true,
            columns: false,
            column_height: 1.0,
            lines: false,
            background: Background::Dark,
            arrangement: Arrangement::Logical,
            spacing: 1.0,
            light_turn: 330.0,
            light_rise: 30.0,
            light_follows: false,
            shading: 1.0,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct TexKey {
    tensor: u32,
    display: Display,
    level: u8,
    tx: u32,
    ty: u32,
}

/// Identity of everything a texture was rendered from; a change means it must be redrawn.
#[derive(Clone, Copy, PartialEq)]
struct Signature {
    tiles: [usize; 3],
    stats: usize,
    mapping_gen: u64,
    highlight: Option<Highlight>,
}

struct TexEntry {
    handle: TextureHandle,
    signature: Signature,
    preview: bool,
    last_used: u64,
    /// The texture this one replaced and when, while the new one fades in over it.
    under: Option<(TextureHandle, Instant)>,
}

/// A tile texture ready to paint.
struct Shown {
    id: TextureId,
    preview: bool,
    /// The previous texture and how far the new one has faded in over it, 0 to 1.
    under: Option<(TextureId, f32)>,
}

impl TexEntry {
    fn shown(&mut self, frame: u64, fade: Option<Duration>, ctx: &egui::Context) -> Shown {
        self.last_used = frame;
        let under = match (&self.under, fade) {
            (Some((old, since)), Some(fade)) if since.elapsed() < fade => {
                ctx.request_repaint();
                Some((old.id(), since.elapsed().as_secs_f32() / fade.as_secs_f32()))
            }
            _ => None,
        };
        if under.is_none() {
            self.under = None;
        }
        Shown { id: self.handle.id(), preview: self.preview, under }
    }
}

/// A tile of a disc that is drawn on a stem of a plant seen from above.
struct Warp<'a> {
    fan: &'a Fan,
    /// The tile in the square of the disc in the layout.
    world: Rect64,
    to_screen: &'a dyn Fn((f64, f64)) -> Pos2,
}

impl Warp<'_> {
    /// How far the nearest and the furthest place of the tile are from the middle of the disc.
    fn reach(&self) -> (f64, f64) {
        let (w, f) = (&self.world, self.fan);
        let near = (w.x - f.cx).max(f.cx - w.right()).max(0.0).hypot((w.y - f.cy).max(f.cy - w.bottom()).max(0.0));
        let far = (w.x - f.cx).abs().max((w.right() - f.cx).abs());
        (near, far.hypot((w.y - f.cy).abs().max((w.bottom() - f.cy).abs())))
    }

    /// The rectangle around where the tile is drawn, or `None` for a tile beyond the disc.
    fn bounds(&self) -> Option<Rect64> {
        let (near, far) = self.reach();
        let f = self.fan;
        if near > f.radius {
            return None;
        }
        let (a0, a1) = (f.along(near), f.along(far.min(f.radius)));
        Some(llm_microscope::layout::around(f.edges(a0, a1, 8), f.wide(a1)))
    }

    /// The tile cut into small pieces, each drawn where the stem has it. The pieces end at the
    /// middle of the disc and at the cut of its rings, so that none lies across them.
    fn mesh(&self, id: TextureId, uv: Rect, tint: Color32) -> egui::Mesh {
        let (w, f) = (&self.world, self.fan);
        // Finer where the rings are small and turn within a few weights.
        let (near, _) = self.reach();
        let size = w.w.max(w.h);
        let close = near < 1.5 * size;
        let n = if close { 16 } else { 12 };
        // Near the middle of the disc a few weights are a long way along the stem: there the
        // pieces also end at the rings that lie at even steps along it.
        let rings: Vec<f64> = (0..=16)
            .filter(|_| close)
            .flat_map(|i| {
                let r = f.radius * (i as f64 / 16.0).powf((f.power + 1.0) / 2.0);
                [-r, r]
            })
            .collect();
        let lines = |from: f64, len: f64, middle: f64| {
            let mut out: Vec<f64> = (0..=n).map(|i| from + len * i as f64 / n as f64).collect();
            out.extend(rings.iter().map(|r| middle + r).filter(|&at| at > from && at < from + len));
            out.sort_by(f64::total_cmp);
            out.dedup();
            out
        };
        let (xs, ys) = (lines(w.x, w.w, f.cx), lines(w.y, w.h, f.cy));
        let row =
            |y: f64, below: bool| -> Vec<Pos2> { xs.iter().map(|&x| (self.to_screen)(f.at(x, y, below))).collect() };
        let u = |x: f64| uv.left() + ((x - w.x) / w.w) as f32 * uv.width();
        let v = |y: f64| uv.top() + ((y - w.y) / w.h) as f32 * uv.height();
        let outside = |x: f64, y: f64| (x - f.cx).hypot(y - f.cy) > f.radius;
        let mut mesh = egui::Mesh::with_texture(id);
        let mut top = row(ys[0], ys[0] == f.cy);
        for j in 0..ys.len() - 1 {
            let bottom = row(ys[j + 1], false);
            for i in 0..xs.len() - 1 {
                let (x0, x1, y0, y1) = (xs[i], xs[i + 1], ys[j], ys[j + 1]);
                if outside(x0, y0) && outside(x1, y0) && outside(x0, y1) && outside(x1, y1) {
                    continue;
                }
                let at = mesh.vertices.len() as u32;
                for (pos, x, y) in
                    [(top[i], x0, y0), (top[i + 1], x1, y0), (bottom[i], x0, y1), (bottom[i + 1], x1, y1)]
                {
                    mesh.vertices.push(egui::epaint::Vertex { pos, uv: pos2(u(x), v(y)), color: tint });
                }
                mesh.indices.extend_from_slice(&[at, at + 1, at + 2, at + 2, at + 1, at + 3]);
            }
            // The pieces under the cut go to the other edge of the stem.
            top = if ys[j + 1] == f.cy { row(ys[j + 1], true) } else { bottom };
        }
        mesh
    }
}

fn paint_tile(painter: &egui::Painter, screen: Rect, uv: Rect, shown: &Shown, warp: Option<&Warp>) {
    let put = |id: TextureId, tint: Color32| match warp {
        Some(warp) => {
            painter.add(egui::Shape::mesh(warp.mesh(id, uv, tint)));
        }
        None => {
            painter.image(id, screen, uv, tint);
        }
    };
    match shown.under {
        Some((old, t)) => {
            put(old, Color32::WHITE);
            // Smoothstep, so that the change neither starts nor ends abruptly.
            let t = t * t * (3.0 - 2.0 * t);
            put(shown.id, Color32::from_white_alpha((t * 255.0) as u8));
        }
        None => put(shown.id, Color32::WHITE),
    }
}

/// Something that can be explained in a large label.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Explained {
    /// A group of the layout, by index.
    Group(usize),
    Tensor(u32),
}

/// What is under the pointer.
#[derive(Clone, Debug)]
pub struct Hover {
    pub tensor: u32,
    pub row: u64,
    pub col: u64,
    /// Flattened index of the weight, `None` over the padding of a folded vector.
    pub index: Option<u64>,
    pub value: Option<f32>,
    pub code: Option<f32>,
    /// The same weight in the model compared with.
    pub other: Option<f32>,
    /// The activation this weight's column was multiplied by for the selected token.
    pub input: Option<f32>,
}

/// Counters from the last frame, for the status bar and for automated screenshots.
#[derive(Clone, Copy, Default)]
pub struct FrameInfo {
    pub missing_tiles: usize,
    /// Tiles still showing an earlier token because the new one's colour scale is not known.
    pub waiting_scale: usize,
    pub preview_tiles: usize,
    pub drawn_tiles: usize,
    pub pending_uploads: bool,
}

pub struct Canvas {
    pub camera: Camera,
    pub hover: Option<Hover>,
    pub info: FrameInfo,
    /// The canvas area in screen points during the last frame.
    pub rect: Rect,
    /// Set to fit the whole model on the next frame.
    pub fit_all: bool,
    /// Set to fit one tensor on the next frame.
    pub fit_tensor: Option<u32>,
    /// The height of the stack of tensors or of the helix the 3D view shows, which zooming out
    /// must make room for; 0 when the weights lie on the ground.
    pub tall: f64,
    /// How long a contribution tile takes to fade into the one for the next token. `None`
    /// swaps them at once.
    pub fade: Option<Duration>,
    /// Values of one tensor to pick out, chosen in its distribution chart.
    pub highlight: Option<Highlight>,
    /// What the open explanation is about, chosen by clicking a name.
    pub explained: Option<Explained>,
    textures: HashMap<TexKey, TexEntry>,
    frame: u64,
}

const BACKGROUND: Color32 = Color32::from_rgb(14, 15, 17);
const TENSOR_BACK: Color32 = Color32::from_rgb(30, 32, 36);
const OUTLINE: Color32 = Color32::from_rgb(70, 76, 86);
const OUTLINE_HOVER: Color32 = Color32::from_rgb(150, 160, 175);
const ACCENT: Color32 = Color32::from_rgb(255, 176, 46);
/// Textures created per frame at most, to keep panning smooth.
const UPLOADS_PER_FRAME: u32 = 48;
/// Zoom from which the value of each weight is written in its cell.
const VALUE_TEXT_ZOOM: f64 = 56.0;

impl Default for Canvas {
    fn default() -> Self {
        Self {
            camera: Camera::default(),
            hover: None,
            info: FrameInfo::default(),
            rect: Rect::NOTHING,
            fit_all: true,
            fit_tensor: None,
            tall: 0.0,
            fade: None,
            highlight: None,
            explained: None,
            textures: HashMap::new(),
            frame: 0,
        }
    }
}

/// The activations of the selected token for `tensor`, with the number that identifies them.
pub(super) fn activation(doc: &Doc, tensor: u32) -> Option<(u32, Scale)> {
    let a = doc.store.activations()?;
    Some((a.epoch, a.scales.get(tensor as usize)?.clone()?))
}

/// The views drawn for a tensor: one, or the three channels when `rgb` asks for RGB triples.
pub(super) fn views_for(display: Display, rgb: bool, tensor: u32, doc: &Doc) -> ([View; 3], usize) {
    let v = |mode| doc.view(tensor, mode);
    let Some(meta) = doc.model.tensors.get(tensor as usize) else {
        // All weights in order of value: whatever the display shows of any tensor.
        let mode = match display {
            Display::Contribution if let Some(a) = doc.store.activations() => ViewMode::Contrib(a.epoch),
            Display::Codes | Display::Steps
                if doc.model.tensors.iter().any(|t| t.drawable() && t.dtype.is_quantized()) =>
            {
                if display == Display::Codes { ViewMode::Codes } else { ViewMode::Steps }
            }
            Display::Diff if doc.store.reference().is_some() => ViewMode::Diff,
            _ => ViewMode::Scalar,
        };
        // Triples of neighbours mean nothing along a spiral.
        return if rgb && tensor == ALL && mode.rgb(0) != mode && mode != ViewMode::Steps {
            ([v(mode.rgb(0)), v(mode.rgb(1)), v(mode.rgb(2))], 3)
        } else {
            ([v(mode); 3], 1)
        };
    };
    let mode = match display {
        Display::Contribution if let Some((epoch, _)) = activation(doc, tensor) => ViewMode::Contrib(epoch),
        Display::Codes if meta.dtype.is_quantized() => ViewMode::Codes,
        Display::Steps if meta.dtype.is_quantized() => ViewMode::Steps,
        Display::Diff if doc.store.reference().is_some_and(|r| r.meta(tensor).is_some()) => ViewMode::Diff,
        _ => ViewMode::Scalar,
    };
    // Codes have no RGB-triple view: `rgb` leaves them as they are.
    if rgb && (meta.cols >= 3 || doc.layout.wrap >= 3) && mode.rgb(0) != mode && mode != ViewMode::Steps {
        ([v(mode.rgb(0)), v(mode.rgb(1)), v(mode.rgb(2))], 3)
    } else {
        ([v(mode); 3], 1)
    }
}

pub fn format_value(v: f32) -> String {
    let a = v.abs();
    if v == 0.0 {
        "0".into()
    } else if !v.is_finite() {
        format!("{v}")
    } else if !(1e-3..1e4).contains(&a) {
        format!("{v:.2e}")
    } else if a >= 100.0 {
        format!("{v:.1}")
    } else {
        format!("{v:.4}")
    }
}

impl Canvas {
    pub fn clear(&mut self) {
        self.textures.clear();
        self.hover = None;
        self.fit_all = true;
        self.fit_tensor = None;
        self.explained = None;
    }

    pub(super) fn min_zoom(&self, doc: &Doc) -> f64 {
        let fit = Camera::fit_zoom(&doc.layout.bounds, self.rect.width() as f64, self.rect.height() as f64);
        let fit = if self.tall > 0.0 { fit.min(self.rect.height() as f64 / self.tall) } else { fit };
        fit * 0.5
    }

    pub fn zoom_by(&mut self, doc: &Doc, factor: f64) {
        let min = self.min_zoom(doc);
        self.camera.zoom_at(0.0, 0.0, factor, min);
    }

    fn world_rect_to_screen(&self, r: &Rect64) -> Rect {
        let c = self.rect.center();
        let (x0, y0) = self.camera.to_screen(r.x, r.y);
        let (x1, y1) = self.camera.to_screen(r.right(), r.bottom());
        Rect::from_min_max(pos2(c.x + x0 as f32, c.y + y0 as f32), pos2(c.x + x1 as f32, c.y + y1 as f32))
    }

    fn screen_to_world(&self, p: Pos2) -> (f64, f64) {
        let c = self.rect.center();
        self.camera.to_world((p.x - c.x) as f64, (p.y - c.y) as f64)
    }

    /// Handles a pending request to fit the whole model or one tensor in a view of `vw` × `vh`.
    pub(super) fn apply_fit(&mut self, doc: &Doc, vw: f64, vh: f64) {
        if let Some(t) = self.fit_tensor.take()
            && let Some(r) = doc.layout.rect(t)
        {
            self.camera.fit(&r, vw, vh);
            self.fit_all = false;
        }
        if self.fit_all && vw > 1.0 && vh > 1.0 {
            self.camera.fit(&doc.layout.bounds, vw, vh);
            self.fit_all = false;
        }
    }

    /// What lies at a point of the layout.
    pub(super) fn hover_at(&self, doc: &Doc, mapping: &Mapping, wx: f64, wy: f64) -> Option<Hover> {
        let (t, row, col) = doc.layout.hit(wx, wy)?;
        self.hover_of(doc, mapping, t, row, col)
    }

    /// What lies in a row and column of a tensor of the layout.
    pub(super) fn hover_of(&self, doc: &Doc, mapping: &Mapping, t: u32, row: u64, col: u64) -> Option<Hover> {
        let mut t = t;
        // On the spiral the position stands for a weight of one of the tensors.
        let wound = if t >= WHOLE && t != ALL {
            let Some((tensor, index)) = doc.store.wound_at(t, row, col) else {
                return Some(Hover {
                    tensor: t,
                    row,
                    col,
                    index: None,
                    value: None,
                    code: None,
                    other: None,
                    input: None,
                });
            };
            t = tensor;
            Some(index)
        } else {
            None
        };
        let Some(meta) = doc.model.tensors.get(t as usize) else {
            // All weights in order of value: the position is a rank.
            let (view, _) = views_for(mapping.display, false, t, doc);
            let rank = row * view[0].wrap as u64 + col;
            let value = doc.store.sorted_value(view[0].mode, rank);
            let index = value.map(|_| rank);
            return Some(Hover { tensor: t, row, col, index, value, code: None, other: None, input: None });
        };
        // Wrapped to another width, the position is counted along the weights.
        let (row, col, index) = match doc.layout.wrap as u64 {
            _ if let Some(i) = wound => (i / meta.cols.max(1), i % meta.cols.max(1), Some(i)),
            0 => (row, col, Some(row * meta.cols + col).filter(|&i| i < meta.count)),
            width => match Some(row * width + col).filter(|&i| i < meta.count) {
                Some(i) => (i / meta.cols.max(1), i % meta.cols.max(1), Some(i)),
                None => (row, col, None),
            },
        };
        let read = |model: &Model, meta: &TensorMeta, kind| {
            let bytes = model.tensor_bytes(meta).ok()?;
            let mut out = [0f32; 1];
            decode_range(bytes, meta.dtype, kind, index?, &mut out).ok()?;
            Some(out[0])
        };
        let value = if meta.drawable() { read(&doc.model, meta, DecodeKind::Values) } else { None };
        let code = if meta.dtype.is_quantized() { read(&doc.model, meta, DecodeKind::Codes) } else { None };
        let other = doc
            .store
            .reference()
            .and_then(|r| read(&r.model, r.meta(t)?, DecodeKind::Values))
            .filter(|_| mapping.display == Display::Diff);
        let input = match activation(doc, t).filter(|_| mapping.display == Display::Contribution) {
            Some((_, Scale::Cols(x))) => x.get(col as usize).copied(),
            Some((_, Scale::Row(r))) => Some((r == row) as u8 as f32),
            None => None,
        };
        Some(Hover { tensor: t, row, col, index, value, code, other, input })
    }

    pub fn show(
        &mut self,
        ui: &mut egui::Ui,
        doc: &Doc,
        mapping: &Mapping,
        mapping_gen: u64,
        settings: &ViewSettings,
        selected: &mut Option<u32>,
    ) {
        self.frame += 1;
        self.tall = 0.0;
        let rect = ui.available_rect_before_wrap();
        self.rect = rect;
        let response = ui.allocate_rect(rect, Sense::click_and_drag());
        let painter = ui.painter_at(rect);
        settings.background.paint(&painter, rect);
        let (vw, vh) = (rect.width() as f64, rect.height() as f64);

        self.apply_fit(doc, vw, vh);

        // ---- input -------------------------------------------------------------------------
        let min_zoom = self.min_zoom(doc);
        if response.dragged() {
            let d = response.drag_delta();
            self.camera.pan_pixels(d.x as f64, d.y as f64);
        }
        if response.hovered() {
            let (scroll, pinch) = ui.input(|i| (i.smooth_scroll_delta(), i.zoom_delta()));
            let factor = pinch as f64 * (scroll.y as f64 * 0.0045).exp();
            if factor != 1.0 {
                let anchor = response.hover_pos().unwrap_or(rect.center()) - rect.center();
                self.camera.zoom_at(anchor.x as f64, anchor.y as f64, factor, min_zoom);
            }
            if scroll.x != 0.0 {
                self.camera.pan_pixels(scroll.x as f64, 0.0);
            }
        }

        // ---- hover ---------------------------------------------------------------------------
        self.hover = None;
        if let Some(p) = response.hover_pos() {
            let (wx, wy) = self.screen_to_world(p);
            self.hover = self.hover_at(doc, mapping, wx, wy);
        }
        if response.clicked() {
            *selected = self.hover.as_ref().map(|h| h.tensor).filter(|&t| t < WHOLE);
        }
        if response.double_clicked() {
            match self.hover.as_ref() {
                Some(h) => self.fit_tensor = Some(h.tensor),
                None => self.fit_all = true,
            }
            ui.ctx().request_repaint();
        }

        // ---- tiles ---------------------------------------------------------------------------
        let tensor_back = settings.background.under_tensors();
        let visible = self.camera.visible(vw, vh);
        let visible_all = visible;
        let focus = response.hover_pos().unwrap_or(rect.center());
        let mut wanted: Vec<(f32, TileKey)> = Vec::new();
        let mut wanted_views: Vec<View> = Vec::new();
        let mut budget = UPLOADS_PER_FRAME;
        let mut info = FrameInfo::default();
        let ctx = ui.ctx().clone();
        let mut labels: Vec<(u32, Rect)> = Vec::new();

        // The stems of a plant seen from above lie over its base, so the base is drawn first.
        let fan_of = |index: usize| doc.layout.fans.get(index).copied().flatten();
        let mut order: Vec<usize> = (0..doc.layout.groups.len()).collect();
        order.sort_by_key(|&index| fan_of(index).is_some());
        let mut stems: Vec<(usize, Fan)> = Vec::new();
        let centre = rect.center();
        let camera = self.camera;
        let to_screen = move |(x, y): (f64, f64)| {
            let (sx, sy) = camera.to_screen(x, y);
            pos2(centre.x + sx as f32, centre.y + sy as f32)
        };

        for index in order {
            let group = &doc.layout.groups[index];
            let fan = fan_of(index);
            if !fan.map_or(group.rect, |f| f.bounds()).intersects(&visible) {
                continue;
            }
            if let Some(fan) = fan {
                stems.push((index, fan));
            }
            for &tensor in &group.tensors {
                let Some(wr) = doc.layout.rect(tensor) else { continue };
                if fan.is_none() && !wr.intersects(&visible) {
                    continue;
                }
                let meta = doc.model.tensors.get(tensor as usize);
                let sr = self.world_rect_to_screen(&wr);
                if sr.width() < 0.4 && sr.height() < 0.4 {
                    continue;
                }
                let bands = doc.layout.bands_of(tensor);
                if fan.is_none() {
                    for band in bands {
                        painter.rect_filled(self.world_rect_to_screen(&band.rect), 0.0, tensor_back);
                    }
                    labels.push((tensor, sr));
                }
                if let Some(meta) = meta {
                    if !meta.drawable() {
                        paint_unsupported(&painter, sr, &format!("{}: not supported", meta.dtype.name()));
                        continue;
                    }
                    if mapping.display == Display::Contribution && activation(doc, tensor).is_none() {
                        paint_unsupported(&painter, sr, "not multiplied in this run");
                        continue;
                    }
                    if mapping.display == Display::Diff
                        && let Some(Err(why)) = doc.store.reference().map(|r| r.pairs[tensor as usize])
                    {
                        paint_unsupported(&painter, sr, why);
                        continue;
                    }
                }

                let (views, nviews) = views_for(mapping.display, mapping.colormap == Colormap::Rgb, tensor, doc);
                let views = &views[..nviews];
                // `ready` is false while all weights are still being put in order.
                let Some((geom, ready)) = doc.geom(views[0]) else {
                    info.missing_tiles += 1;
                    painter.text(
                        sr.intersect(rect).center(),
                        Align2::CENTER_CENTER,
                        "Sorting all weights by value…",
                        FontId::proportional(14.0),
                        settings.background.text(),
                    );
                    continue;
                };
                if geom.is_empty() {
                    continue;
                }
                if !ready {
                    info.missing_tiles += 1;
                }
                let stats: Option<Arc<TensorStats>> = match mapping.scope {
                    _ if !ready => None,
                    Scope::Model if meta.is_some() => doc.pooled_stats(views[0].mode),
                    _ => doc.store.stats(views[0]),
                };

                // The level whose texels are between half a pixel and one pixel on screen.
                let level = ((1.0 / self.camera.zoom).log2().floor().max(0.0) as u8).min(geom.max_level());
                if level >= STORED_LEVEL {
                    wanted_views.extend_from_slice(views);
                }
                let texel_w = (geom.stride << level) as f64;
                let texel_h = (1u64 << level) as f64;
                let tile_w = texel_w * TILE as f64;
                let tile_h = texel_h * TILE as f64;
                let (nx, ny) = geom.tiles(level);
                for band in bands {
                    let wr = band.rect;
                    if fan.is_none() && !wr.intersects(&visible) {
                        continue;
                    }
                    // A band shows rows `row0 ..` of the tensor; tiles are clipped to it. A stem
                    // is drawn elsewhere than its disc lies, so any of its tiles may be in view.
                    let seen = if fan.is_some() { wr } else { visible };
                    let visible = &seen;
                    let clip = if fan.is_some() { rect } else { self.world_rect_to_screen(&wr).intersect(rect) };
                    let painter = painter.with_clip_rect(clip);
                    let origin_y = wr.y - band.row0 as f64;
                    let top = visible.y.max(wr.y) - origin_y;
                    let bottom = visible.bottom().min(wr.bottom()) - origin_y;
                    let tx0 = (((visible.x - wr.x) / tile_w).floor().max(0.0) as u32).min(nx.saturating_sub(1));
                    let ty0 = ((top / tile_h).floor().max(0.0) as u32).min(ny.saturating_sub(1));
                    let tx1 = (((visible.right() - wr.x) / tile_w).ceil().max(1.0) as u32).min(nx);
                    let ty1 = ((bottom / tile_h).ceil().max(1.0) as u32).min(ny);

                    for ty in ty0..ty1 {
                        for tx in tx0..tx1 {
                            let Some((w, h)) = geom.tile_size(level, tx, ty) else { continue };
                            let world = Rect64 {
                                x: wr.x + tx as f64 * tile_w,
                                y: origin_y + ty as f64 * tile_h,
                                w: w as f64 * texel_w,
                                h: h as f64 * texel_h,
                            };
                            let screen = self.world_rect_to_screen(&world);
                            let warp = fan.as_ref().map(|fan| Warp { fan, world, to_screen: &to_screen });
                            let warp = warp.as_ref();
                            if warp.is_some_and(|w| w.bounds().is_none_or(|b| !b.intersects(&visible_all))) {
                                continue;
                            }
                            let full_uv = Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
                            let mut drawn = false;
                            if let Some(stats) = &stats
                                && let Some(shown) = self.texture(
                                    &ctx,
                                    doc,
                                    mapping,
                                    mapping_gen,
                                    stats,
                                    views,
                                    level,
                                    tx,
                                    ty,
                                    &mut budget,
                                )
                            {
                                paint_tile(&painter, screen, full_uv, &shown, warp);
                                info.drawn_tiles += 1;
                                info.preview_tiles += shown.preview as usize;
                                drawn = true;
                            }
                            // Between two tokens the colour scale of the new one is not known
                            // yet; keep the old picture instead of going blank.
                            if stats.is_none() {
                                info.waiting_scale += 1;
                                let key = TexKey { tensor, display: mapping.display, level, tx, ty };
                                let (frame, fade) = (self.frame, self.fade);
                                if let Some(e) = self.textures.get_mut(&key) {
                                    paint_tile(&painter, screen, full_uv, &e.shown(frame, fade, &ctx), warp);
                                    drawn = true;
                                }
                            }
                            let have_all =
                                views.iter().all(|&view| doc.store.get(TileKey { view, level, tx, ty }).is_some());
                            if !have_all && ready {
                                let failed =
                                    views.iter().any(|&view| doc.store.failed(TileKey { view, level, tx, ty }));
                                if !failed {
                                    info.missing_tiles += 1;
                                    let dist = (screen.center() - focus).length();
                                    for &view in views {
                                        wanted.push((dist, TileKey { view, level, tx, ty }));
                                    }
                                }
                            }
                            if drawn {
                                continue;
                            }
                            // Stand in a coarser tile, stretched, until the right one is ready.
                            if let Some(stats) = &stats {
                                for up in 1..=(geom.max_level() - level) {
                                    let l = level + up;
                                    let (ax, ay) = (tx >> up, ty >> up);
                                    let Some((aw, ah)) = geom.tile_size(l, ax, ay) else { break };
                                    let Some(shown) = self.texture(
                                        &ctx,
                                        doc,
                                        mapping,
                                        mapping_gen,
                                        stats,
                                        views,
                                        l,
                                        ax,
                                        ay,
                                        &mut budget,
                                    ) else {
                                        continue;
                                    };
                                    // Part of the ancestor covered by this tile, in its texels.
                                    let scale = (1u64 << up) as f32;
                                    let u0 = (tx as f32 * TILE as f32 / scale - ax as f32 * TILE as f32) / aw as f32;
                                    let v0 = (ty as f32 * TILE as f32 / scale - ay as f32 * TILE as f32) / ah as f32;
                                    let u1 = u0 + w as f32 / scale / aw as f32;
                                    let v1 = v0 + h as f32 / scale / ah as f32;
                                    let uv = Rect::from_min_max(pos2(u0, v0), pos2(u1.min(1.0), v1.min(1.0)));
                                    paint_tile(&painter, screen, uv, &shown, warp);
                                    break;
                                }
                            }
                        }
                    }

                    if settings.values
                        && fan.is_none()
                        && self.camera.zoom >= VALUE_TEXT_ZOOM
                        && views.len() == 1
                        && let Some(stats) = &stats
                    {
                        self.paint_values(&painter, doc, mapping, stats, views[0], &geom, &wr, band.row0, visible);
                    }
                }
            }
        }

        wanted.sort_by(|a, b| a.0.total_cmp(&b.0));
        info.pending_uploads = budget == 0;
        if info.pending_uploads {
            ctx.request_repaint();
        }
        doc.store.set_wanted(wanted.into_iter().map(|(_, k)| k).collect(), wanted_views);
        self.info = info;

        // Forget textures that have not been drawn for a while.
        let frame = self.frame;
        if self.textures.len() > 256 {
            self.textures.retain(|_, e| frame - e.last_used < 240);
        }

        // ---- decorations -------------------------------------------------------------------
        let hovered = self.hover.as_ref().map(|h| h.tensor);
        let mut open = None;
        for &(tensor, sr) in &labels {
            let is_sel = *selected == Some(tensor);
            let is_hover = hovered == Some(tensor);
            if is_sel {
                painter.rect_stroke(sr.expand(1.5), 0.0, Stroke::new(2.0, ACCENT), StrokeKind::Outside);
            } else if settings.outlines && (is_hover || sr.width().max(sr.height()) > 12.0) {
                let colour = if is_hover { OUTLINE_HOVER } else { OUTLINE };
                painter.rect_stroke(sr, 0.0, Stroke::new(1.0, colour), StrokeKind::Outside);
            }
            if settings.labels && sr.width() > 150.0 && sr.height() > 28.0 {
                // Keep the label on screen while its tensor is.
                let anchor = pos2(sr.left().max(rect.left()) + 5.0, sr.top().max(rect.top()) + 4.0);
                let text = doc.title(tensor);
                let galley = painter.layout_no_wrap(text, FontId::proportional(12.0), Color32::from_gray(235));
                if galley.size().x + 12.0 < sr.right().min(rect.right()) - anchor.x {
                    let bg = Rect::from_min_size(anchor - vec2(3.0, 2.0), galley.size() + vec2(6.0, 4.0));
                    // The name opens and closes the explanation of the tensor.
                    let what = Explained::Tensor(tensor);
                    let explained = self.explained == Some(what);
                    let response = ui
                        .interact(bg, ui.scope_id().with(("tensor-label", tensor)), Sense::click())
                        .on_hover_cursor(egui::CursorIcon::PointingHand)
                        .on_hover_text("Click for what this tensor is for");
                    if response.clicked() {
                        self.explained = (!explained).then_some(what);
                    }
                    painter.rect_filled(bg, 3.0, Color32::from_black_alpha(190));
                    if explained || response.hovered() {
                        painter.rect_stroke(bg, 3.0, Stroke::new(1.5, ACCENT), StrokeKind::Outside);
                    }
                    painter.galley(anchor, galley, Color32::WHITE);
                    if explained {
                        open = Some((what, bg.center_bottom()));
                    }
                }
            }
        }
        // The edge of each stem of a plant seen from above.
        if settings.outlines {
            for (index, fan) in &stems {
                let edge = |part: f64| {
                    (0..=48)
                        .map(move |i| i as f64 / 48.0)
                        .map(move |along| to_screen(fan.place(along, part * fan.wide(along))))
                };
                let line: Vec<Pos2> = edge(-0.5).chain(edge(0.5).rev()).collect();
                let colour = if hovered == Some(disc(*index)) { OUTLINE_HOVER } else { OUTLINE };
                painter.add(egui::Shape::closed_line(line, Stroke::new(1.0, colour)));
            }
        }
        if settings.labels {
            for (index, group) in doc.layout.groups.iter().enumerate() {
                if !group.rect.intersects(&visible) {
                    continue;
                }
                let sr = self.world_rect_to_screen(&group.rect);
                let at =
                    pos2(sr.center().x.clamp(rect.left() + 30.0, rect.right() - 30.0), sr.top().max(rect.top() + 16.0));
                let what = Explained::Group(index);
                let explained = self.explained == Some(what);
                // Only while the tensors inside are too small to carry their own labels, or
                // while its explanation is open.
                if (sr.width() > 46.0 && sr.width() < 900.0) || explained {
                    if block_label(ui, &painter, index, at - vec2(0.0, 3.0), &group.label, explained, settings) {
                        self.explained = (!explained).then_some(what);
                    }
                    if explained {
                        open = Some((what, at));
                    }
                }
            }
        }
        if let Some((what, at)) = open
            && let Some((title, text)) = doc.explain(what)
            && paint_explanation(ui, &painter, rect, at, &title, &text)
        {
            self.explained = None;
        }

        if settings.minimap {
            self.minimap(ui, doc, rect, &visible);
        }
    }

    /// Returns the texture for a tile, creating or refreshing it if the tile data is in memory.
    /// A stale texture is returned when the data is gone or the upload budget is spent.
    #[allow(clippy::too_many_arguments)]
    fn texture(
        &mut self,
        ctx: &egui::Context,
        doc: &Doc,
        mapping: &Mapping,
        mapping_gen: u64,
        stats: &Arc<TensorStats>,
        views: &[View],
        level: u8,
        tx: u32,
        ty: u32,
        budget: &mut u32,
    ) -> Option<Shown> {
        // Only the walk from token to token is faded; other changes should show at once.
        let fade = self.fade.filter(|_| mapping.display == Display::Contribution);
        let key = TexKey { tensor: views[0].tensor, display: mapping.display, level, tx, ty };
        let frame = self.frame;
        let mut tiles: [Option<Arc<Tile>>; 3] = [None, None, None];
        for (slot, &view) in tiles.iter_mut().zip(views) {
            *slot = doc.store.get(TileKey { view, level, tx, ty });
        }
        let complete = tiles[..views.len()].iter().all(Option::is_some);
        let stale =
            |textures: &mut HashMap<TexKey, TexEntry>| textures.get_mut(&key).map(|e| e.shown(frame, fade, ctx));
        if !complete {
            return stale(&mut self.textures);
        }
        let ptr = |t: &Option<Arc<Tile>>| t.as_ref().map_or(0, |a| Arc::as_ptr(a) as usize);
        let highlight = self.highlight.filter(|h| h.tensor == views[0].tensor);
        let signature = Signature {
            tiles: [ptr(&tiles[0]), ptr(&tiles[1]), ptr(&tiles[2])],
            stats: Arc::as_ptr(stats) as usize,
            mapping_gen,
            highlight,
        };
        if let Some(e) = self.textures.get_mut(&key)
            && e.signature == signature
        {
            return Some(e.shown(frame, fade, ctx));
        }
        if *budget == 0 {
            return stale(&mut self.textures);
        }
        *budget -= 1;

        let first = tiles[0].as_ref().unwrap();
        let norm = mapping.norm(stats, level, first.preview);
        let mut pixels = if views.len() == 3 {
            mapping.render_rgb(norm, [first, tiles[1].as_ref().unwrap(), tiles[2].as_ref().unwrap()])
        } else {
            mapping.render(norm, first)
        };
        if let Some(h) = highlight {
            let shown: Vec<&Tile> = tiles[..views.len()].iter().map(|t| t.as_deref().unwrap()).collect();
            h.paint(&mut pixels, &shown);
        }
        let image = egui::ColorImage::from_rgba_premultiplied([first.w as usize, first.h as usize], &pixels);
        let options = egui::TextureOptions {
            magnification: egui::TextureFilter::Nearest,
            minification: egui::TextureFilter::Linear,
            ..Default::default()
        };
        let preview = first.preview;
        match self.textures.get_mut(&key) {
            Some(e) => {
                // A new token's tile fades in over the old one; anything else replaces it.
                if fade.is_some() && e.signature.mapping_gen == mapping_gen {
                    let old = std::mem::replace(&mut e.handle, ctx.load_texture("tile", image, options));
                    e.under = Some((old, Instant::now()));
                } else {
                    e.handle.set(image, options);
                    e.under = None;
                }
                e.signature = signature;
                e.preview = preview;
            }
            None => {
                let handle = ctx.load_texture("tile", image, options);
                self.textures.insert(key, TexEntry { handle, signature, preview, last_used: frame, under: None });
            }
        }
        self.textures.get_mut(&key).map(|e| e.shown(frame, fade, ctx))
    }

    /// Writes each weight's value in its cell. Only called at high zoom.
    #[allow(clippy::too_many_arguments)]
    fn paint_values(
        &self,
        painter: &egui::Painter,
        doc: &Doc,
        mapping: &Mapping,
        stats: &TensorStats,
        view: View,
        geom: &Geom,
        wr: &Rect64,
        row0: u64,
        visible: &Rect64,
    ) {
        let norm = mapping.norm(stats, 0, false);
        let c0 = ((visible.x - wr.x).floor().max(0.0)) as u64;
        let r0 = row0 + ((visible.y - wr.y).floor().max(0.0)) as u64;
        let c1 = (((visible.right() - wr.x).ceil().max(0.0)) as u64).min(geom.cols);
        let r1 = row0 + (((visible.bottom() - wr.y).ceil().max(0.0)) as u64).min(wr.h as u64);
        let r1 = r1.min(geom.rows);
        if (c1.saturating_sub(c0)) * (r1.saturating_sub(r0)) > 4000 {
            return;
        }
        let size = (self.camera.zoom as f32 * 0.2).clamp(10.0, 15.0);
        let codes = view.mode == ViewMode::Codes;
        for r in r0..r1 {
            for c in c0..c1 {
                let key = TileKey { view, level: 0, tx: (c / TILE as u64) as u32, ty: (r / TILE as u64) as u32 };
                let Some(tile) = doc.store.get(key) else { continue };
                let t = tile.texel((c % TILE as u64) as u32, (r % TILE as u64) as u32);
                if t.n == 0 && t.flags == 0 {
                    continue;
                }
                let text = if t.n == 0 {
                    if t.flags & 1 != 0 { "NaN".to_string() } else { "Inf".to_string() }
                } else if codes {
                    format!("{}", t.mean)
                } else {
                    format_value(t.mean)
                };
                let cell = self.world_rect_to_screen(&Rect64 {
                    x: wr.x + c as f64,
                    y: wr.y + (r - row0) as f64,
                    w: 1.0,
                    h: 1.0,
                });
                // Dark text on light cells and the reverse, judged from the colour drawn.
                let [cr, cg, cb] =
                    llm_microscope::mapping::lut(mapping.colormap)[(mapping.unit(norm, t.mean) * 255.0) as usize];
                let luminance = 0.299 * cr as f32 + 0.587 * cg as f32 + 0.114 * cb as f32;
                let colour = if t.n == 0 || luminance > 140.0 { Color32::BLACK } else { Color32::WHITE };
                painter.text(cell.center(), Align2::CENTER_CENTER, text, FontId::monospace(size), colour);
            }
        }
    }

    fn minimap(&mut self, ui: &mut egui::Ui, doc: &Doc, canvas: Rect, visible: &Rect64) {
        let b = doc.layout.bounds;
        if b.w <= 0.0 || b.h <= 0.0 {
            return;
        }
        let max = vec2(210.0, 150.0);
        let scale = (max.x as f64 / b.w).min(max.y as f64 / b.h);
        let size = vec2((b.w * scale) as f32, (b.h * scale) as f32);
        let frame = Rect::from_min_size(canvas.right_bottom() - size - Vec2::splat(18.0), size).expand(6.0);
        if frame.width() > canvas.width() * 0.5 || frame.height() > canvas.height() * 0.5 {
            return;
        }
        let origin = frame.min + Vec2::splat(6.0);
        let to_mini =
            |x: f64, y: f64| pos2(origin.x + ((x - b.x) * scale) as f32, origin.y + ((y - b.y) * scale) as f32);
        let response = ui.interact(frame, ui.scope_id().with("minimap"), Sense::click_and_drag());
        let painter = ui.painter_at(frame);
        painter.rect_filled(frame, 4.0, Color32::from_rgba_unmultiplied(20, 22, 26, 235));
        painter.rect_stroke(frame, 4.0, Stroke::new(1.0, OUTLINE), StrokeKind::Inside);
        for g in &doc.layout.groups {
            for &t in &g.tensors {
                for band in doc.layout.bands_of(t) {
                    let r = band.rect;
                    let mr = Rect::from_min_max(to_mini(r.x, r.y), to_mini(r.right(), r.bottom()));
                    if mr.width() < 0.3 && mr.height() < 0.3 {
                        continue;
                    }
                    painter.rect_filled(mr, 0.0, Color32::from_gray(120));
                }
            }
        }
        let view = Rect::from_min_max(to_mini(visible.x, visible.y), to_mini(visible.right(), visible.bottom()));
        let view = if view.width() < 4.0 || view.height() < 4.0 {
            Rect::from_center_size(view.center(), view.size().max(Vec2::splat(4.0)))
        } else {
            view
        };
        painter.rect_stroke(view.intersect(frame), 0.0, Stroke::new(1.5, ACCENT), StrokeKind::Middle);
        if let Some(p) = response.interact_pointer_pos() {
            self.camera.cx = b.x + ((p.x - origin.x) as f64 / scale).clamp(0.0, b.w);
            self.camera.cy = b.y + ((p.y - origin.y) as f64 / scale).clamp(0.0, b.h);
            ui.ctx().request_repaint();
        }
    }
}

/// Draws the name of a block as something to click, with its bottom centre at `at`. True when
/// it was clicked.
pub(super) fn block_label(
    ui: &egui::Ui,
    painter: &egui::Painter,
    index: usize,
    at: Pos2,
    label: &str,
    explained: bool,
    settings: &ViewSettings,
) -> bool {
    let galley = painter.layout_no_wrap(label.to_string(), FontId::proportional(11.0), settings.background.text());
    let frame = Rect::from_min_size(pos2(at.x - galley.size().x / 2.0, at.y - galley.size().y), galley.size())
        .expand2(vec2(4.0, 1.0));
    let response = ui
        .interact(frame, ui.scope_id().with(("block-label", index)), Sense::click())
        .on_hover_cursor(egui::CursorIcon::PointingHand)
        .on_hover_text("Click for what this block is for");
    if explained || response.hovered() {
        let (fill, text) =
            if explained { (ACCENT, Color32::BLACK) } else { (Color32::from_black_alpha(200), Color32::WHITE) };
        painter.rect_filled(frame, 3.0, fill);
        painter.galley(frame.min + vec2(4.0, 1.0), galley, text);
    } else {
        painter.galley(frame.min + vec2(4.0, 1.0), galley, settings.background.text());
    }
    response.clicked()
}

/// Draws the explanation of a block as a large label under `anchor`, kept inside `bounds`.
/// True when it was clicked, which closes it.
pub(super) fn paint_explanation(
    ui: &egui::Ui,
    painter: &egui::Painter,
    bounds: Rect,
    anchor: Pos2,
    title: &str,
    text: &str,
) -> bool {
    let width = 440.0f32.min(bounds.width() - 40.0).max(120.0);
    let heading = painter.layout(title.to_string(), FontId::proportional(17.0), Color32::WHITE, width);
    let body = painter.layout(text.to_string(), FontId::proportional(14.0), Color32::from_gray(225), width);
    let hint =
        painter.layout_no_wrap("Click to close".to_string(), FontId::proportional(11.0), Color32::from_gray(140));
    let size = vec2(width, heading.size().y + 8.0 + body.size().y + 8.0 + hint.size().y) + vec2(28.0, 24.0);
    let left =
        (anchor.x - size.x / 2.0).clamp(bounds.left() + 8.0, (bounds.right() - size.x - 8.0).max(bounds.left() + 8.0));
    let top = (anchor.y + 6.0).clamp(bounds.top() + 8.0, (bounds.bottom() - size.y - 8.0).max(bounds.top() + 8.0));
    let frame = Rect::from_min_size(pos2(left, top), size);
    let response = ui.interact(frame, ui.scope_id().with("block-explanation"), Sense::click());
    painter.rect_filled(frame, 6.0, Color32::from_rgba_unmultiplied(18, 20, 24, 245));
    painter.rect_stroke(frame, 6.0, Stroke::new(1.5, ACCENT), StrokeKind::Inside);
    let mut at = frame.min + vec2(14.0, 12.0);
    let heading_height = heading.size().y;
    painter.galley(at, heading, Color32::WHITE);
    at.y += heading_height + 8.0;
    let body_height = body.size().y;
    painter.galley(at, body, Color32::WHITE);
    at.y += body_height + 8.0;
    painter.galley(at, hint, Color32::WHITE);
    response.clicked()
}

fn paint_unsupported(painter: &egui::Painter, sr: Rect, text: &str) {
    let p = painter.with_clip_rect(sr.intersect(painter.clip_rect()));
    let stroke = Stroke::new(1.0, Color32::from_gray(58));
    let clip = p.clip_rect();
    let step = 14.0;
    // Diagonal hatching, only across the part that is on screen.
    let mut x = clip.left() - clip.height() - ((clip.left() - sr.left()) % step);
    while x < clip.right() {
        p.line_segment([pos2(x, clip.bottom()), pos2(x + clip.height(), clip.top())], stroke);
        x += step;
    }
    if sr.width() > 120.0 && sr.height() > 30.0 {
        p.text(
            sr.intersect(clip).center(),
            Align2::CENTER_CENTER,
            text,
            FontId::proportional(12.0),
            Color32::from_gray(150),
        );
    }
}
