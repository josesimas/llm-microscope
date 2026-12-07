//! Placing every tensor on one canvas. World units are weights: a tensor of `rows × cols`
//! occupies a rectangle `cols` wide and `rows` tall.

use crate::pyramid::spiral::Order;
use crate::pyramid::{ALL, ROUND, ROUND_BACK, SPIRAL, SPIRAL_BACK, WHOLE};
use crate::source::Model;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Rect64 {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

impl Rect64 {
    pub fn right(&self) -> f64 {
        self.x + self.w
    }
    pub fn bottom(&self) -> f64 {
        self.y + self.h
    }
    pub fn contains(&self, x: f64, y: f64) -> bool {
        x >= self.x && x < self.right() && y >= self.y && y < self.bottom()
    }
    pub fn intersects(&self, o: &Rect64) -> bool {
        self.x < o.right() && o.x < self.right() && self.y < o.bottom() && o.y < self.bottom()
    }
    pub fn union(&self, o: &Rect64) -> Rect64 {
        let x = self.x.min(o.x);
        let y = self.y.min(o.y);
        Rect64 { x, y, w: self.right().max(o.right()) - x, h: self.bottom().max(o.bottom()) - y }
    }
}

#[derive(Clone, Debug)]
pub struct Group {
    /// For example `blk.12`, or `model` for tensors that belong to no numbered block.
    pub label: String,
    pub tensors: Vec<u32>,
    pub rect: Rect64,
}

/// A run of consecutive rows of a tensor, drawn as one rectangle. Most tensors have a single
/// band; very tall ones (a vocabulary-sized embedding, say) are cut into several bands placed
/// side by side so that they stay compact.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Band {
    pub rect: Rect64,
    pub row0: u64,
    pub rows: u64,
}

#[derive(Clone, Debug, Default)]
pub struct Layout {
    /// Bounding rectangle of each tensor; `None` for tensors without weights.
    pub rects: Vec<Option<Rect64>>,
    /// The bands of each tensor, left to right.
    pub bands: Vec<Vec<Band>>,
    pub groups: Vec<Group>,
    pub bounds: Rect64,
    /// The width every tensor's weights are wrapped to; 0 when tensors keep their shape.
    pub wrap: u32,
    /// The rectangle of all weights in order of value and the width of its rows, when that is
    /// what is laid out, or the square of all weights wound into a spiral and its side. It is
    /// drawn as the tensor [`ALL`], or as [`SPIRAL`], [`ROUND`] and the like.
    pub all: Option<(Band, u32)>,
}

/// Where the weights are placed.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
pub enum Arrangement {
    /// Every tensor in its own shape, grouped by block.
    #[default]
    Logical,
    /// One rectangle of all weights in the order they have in the file.
    Physical,
    /// One rectangle of all weights in order of value.
    Sorted,
    /// One square of all weights in the order of the file, wound outwards from the middle.
    Spiral,
    /// One disc of all weights in the order of the file, wound outwards from the middle.
    RoundSpiral,
    /// As [`Arrangement::Spiral`], from the end of the file: the last weight is in the middle.
    SpiralBack,
    /// As [`Arrangement::RoundSpiral`], from the end of the file.
    RoundSpiralBack,
}

impl Arrangement {
    pub const ALL: [Arrangement; 7] = [
        Arrangement::Logical,
        Arrangement::Physical,
        Arrangement::Sorted,
        Arrangement::Spiral,
        Arrangement::RoundSpiral,
        Arrangement::SpiralBack,
        Arrangement::RoundSpiralBack,
    ];
    pub fn label(self) -> &'static str {
        match self {
            Arrangement::Logical => "Logical",
            Arrangement::Physical => "Physical",
            Arrangement::Sorted => "Sorted by value",
            Arrangement::Spiral => "Square spiral",
            Arrangement::RoundSpiral => "Round spiral",
            Arrangement::SpiralBack => "Square spiral, inverse",
            Arrangement::RoundSpiralBack => "Round spiral, inverse",
        }
    }
}

impl Layout {
    /// The rectangle of a tensor, or of [`ALL`].
    pub fn rect(&self, tensor: u32) -> Option<Rect64> {
        match &self.all {
            Some((band, _)) if tensor >= WHOLE => Some(band.rect),
            _ => self.rects.get(tensor as usize).copied().flatten(),
        }
    }

    /// The bands of a tensor, or of [`ALL`].
    pub fn bands_of(&self, tensor: u32) -> &[Band] {
        match &self.all {
            Some((band, _)) if tensor >= WHOLE => std::slice::from_ref(band),
            _ => self.bands.get(tensor as usize).map_or(&[], Vec::as_slice),
        }
    }

    /// The tensor under a world position.
    pub fn tensor_at(&self, x: f64, y: f64) -> Option<u32> {
        let group = self.groups.iter().find(|g| g.rect.contains(x, y))?;
        // Where every tensor is as wide as the group they are stacked in order.
        if self.wrap > 0 {
            let i = group.tensors.partition_point(|&t| self.rect(t).is_some_and(|r| r.bottom() <= y));
            return group.tensors.get(i).copied().filter(|&t| self.rect(t).is_some_and(|r| r.contains(x, y)));
        }
        group.tensors.iter().copied().find(|&t| self.rect(t).is_some_and(|r| r.contains(x, y)))
    }

    /// The tensor, row and column under a world position.
    pub fn hit(&self, x: f64, y: f64) -> Option<(u32, u64, u64)> {
        let t = self.tensor_at(x, y)?;
        let band = self.bands_of(t).iter().find(|b| b.rect.contains(x, y))?;
        let row = band.row0 + ((y - band.rect.y) as u64).min(band.rows.saturating_sub(1));
        let col = ((x - band.rect.x) as u64).min((band.rect.w as u64).saturating_sub(1));
        Some((t, row, col))
    }
}

/// Space between the bands of one tensor.
const BAND_GAP: f64 = 16.0;
/// Tensors taller than this many times their width are cut into bands.
const MAX_TALL: f64 = 4.0;
/// Band heights are multiples of this, so that band edges fall on texel edges at most levels.
const BAND_QUANTUM: u64 = 4096;

/// Rows per band and number of bands for a tensor of `rows × cols`.
pub fn banding(rows: u64, cols: u64) -> (u64, u64) {
    if cols == 0 || rows as f64 <= MAX_TALL * cols as f64 || rows <= BAND_QUANTUM {
        return (rows, 1);
    }
    // Aim for a roughly square block: n bands of `cols` wide, each `rows / n` tall.
    let n = (rows as f64 / cols as f64).sqrt().round().max(2.0);
    let per = ((rows as f64 / n).ceil() as u64).div_ceil(BAND_QUANTUM) * BAND_QUANTUM;
    (per, rows.div_ceil(per))
}

/// Space between tensors inside a group, and between groups.
const GAP: f64 = 48.0;
const GROUP_GAP: f64 = 640.0;
/// Target width : height of the whole canvas.
const ASPECT: f64 = 1.6;

/// Splits a tensor name into its block: the path up to and including the first purely numeric
/// segment. `model.layers.12.mlp.fc.weight` → `Some(("model.layers", 12))`.
pub fn block_of(name: &str) -> Option<(&str, u64)> {
    let mut pos = 0;
    for seg in name.split('.') {
        if !seg.is_empty() && seg.len() <= 9 && seg.bytes().all(|b| b.is_ascii_digit()) {
            let prefix = name[..pos].trim_end_matches('.');
            return Some((prefix, seg.parse().ok()?));
        }
        pos += seg.len() + 1;
    }
    None
}

/// Groups tensors by block and packs them: tensors without a block first, then each block as a
/// column, columns running left to right and wrapping into rows to keep the canvas compact.
pub fn layout(model: &Model) -> Layout {
    // Group membership, in order of first appearance of each block prefix, then block number.
    let mut prefixes: Vec<&str> = Vec::new();
    let mut keyed: Vec<((usize, u64), u32)> = Vec::new();
    for (i, t) in model.tensors.iter().enumerate() {
        if t.count == 0 {
            continue;
        }
        let key = match block_of(&t.name) {
            None => (0, 0),
            Some((prefix, n)) => {
                let p = prefixes.iter().position(|&x| x == prefix).unwrap_or_else(|| {
                    prefixes.push(prefix);
                    prefixes.len() - 1
                });
                (p + 1, n)
            }
        };
        keyed.push((key, i as u32));
    }
    keyed.sort_by_key(|&(k, i)| (k, i));

    let mut groups: Vec<Group> = Vec::new();
    let mut last_key = None;
    for (key, tensor) in keyed {
        if last_key != Some(key) {
            let label = if key.0 == 0 {
                "model".to_string()
            } else {
                let prefix = prefixes[key.0 - 1];
                if prefix.is_empty() { key.1.to_string() } else { format!("{prefix}.{}", key.1) }
            };
            groups.push(Group { label, tensors: Vec::new(), rect: Rect64::default() });
            last_key = Some(key);
        }
        groups.last_mut().unwrap().tensors.push(tensor);
    }

    // Pack each group at the origin: shelves of tensors, as wide as the widest tensor.
    let mut rects: Vec<Option<Rect64>> = vec![None; model.tensors.len()];
    let footprint = |t: u32| -> (f64, f64) {
        let m = &model.tensors[t as usize];
        let (per, n) = banding(m.rows, m.cols);
        (n as f64 * m.cols as f64 + (n - 1) as f64 * BAND_GAP, per as f64)
    };
    for g in &mut groups {
        let mut width = g.tensors.iter().map(|&t| footprint(t).0).fold(0.0, f64::max);
        if g.label == "model" {
            // Tensors outside the numbered blocks (embeddings, output head) are often the
            // largest in the file; let them sit side by side instead of in one tall column.
            let area: f64 = g.tensors.iter().map(|&t| footprint(t)).map(|(w, h)| w * h).sum();
            width = width.max(1.1 * (2.0 * area).sqrt());
        }
        let (mut x, mut y, mut shelf_h, mut used_w) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for &t in &g.tensors {
            let (w, h) = footprint(t);
            if x > 0.0 && x + w > width {
                y += shelf_h + GAP;
                x = 0.0;
                shelf_h = 0.0;
            }
            rects[t as usize] = Some(Rect64 { x, y, w, h });
            used_w = used_w.max(x + w);
            x += w + GAP;
            shelf_h = shelf_h.max(h);
        }
        g.rect = Rect64 { x: 0.0, y: 0.0, w: used_w, h: y + shelf_h };
    }

    // Arrange the groups in rows: try every row width that some run of groups would need and
    // keep the one whose overall shape is closest to the target.
    let sizes: Vec<(f64, f64)> = groups.iter().map(|g| (g.rect.w, g.rect.h)).collect();
    let place = |row_w: f64| -> (Vec<(f64, f64)>, f64, f64) {
        let (mut x, mut y, mut row_h, mut max_x) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let mut pos = Vec::with_capacity(sizes.len());
        for &(w, h) in &sizes {
            if x > 0.0 && x + w > row_w {
                y += row_h + GROUP_GAP;
                x = 0.0;
                row_h = 0.0;
            }
            pos.push((x, y));
            max_x = max_x.max(x + w);
            x += w + GROUP_GAP;
            row_h = row_h.max(h);
        }
        (pos, max_x, y + row_h)
    };
    let mut candidates: Vec<f64> = Vec::new();
    let mut run = 0.0;
    for &(w, _) in &sizes {
        run += w;
        candidates.push(run + 1.0);
        run += GROUP_GAP;
    }
    let mut best: Option<(f64, Vec<(f64, f64)>)> = None;
    for row_w in candidates {
        let (pos, w, h) = place(row_w);
        if w <= 0.0 || h <= 0.0 {
            continue;
        }
        let score = ((w / h) / ASPECT).ln().abs();
        if best.as_ref().is_none_or(|(s, _)| score < *s) {
            best = Some((score, pos));
        }
    }
    let positions = best.map(|(_, p)| p).unwrap_or_default();
    let mut bounds: Option<Rect64> = None;
    for (g, &(x, y)) in groups.iter_mut().zip(&positions) {
        g.rect.x = x;
        g.rect.y = y;
        for &t in &g.tensors {
            if let Some(r) = &mut rects[t as usize] {
                r.x += x;
                r.y += y;
            }
        }
        bounds = Some(bounds.map_or(g.rect, |b| b.union(&g.rect)));
    }

    let bands = rects
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let Some(r) = r else { return Vec::new() };
            let m = &model.tensors[i];
            let (per, n) = banding(m.rows, m.cols);
            (0..n)
                .map(|b| {
                    let row0 = b * per;
                    let rows = per.min(m.rows - row0);
                    let x = r.x + b as f64 * (m.cols as f64 + BAND_GAP);
                    Band { rect: Rect64 { x, y: r.y, w: m.cols as f64, h: rows as f64 }, row0, rows }
                })
                .collect()
        })
        .collect();
    Layout { rects, bands, groups, bounds: bounds.unwrap_or_default(), wrap: 0, all: None }
}

/// The width of one rectangle that holds `total` weights: a multiple of three, so that RGB
/// triples fill it.
fn width_for(total: u64) -> u64 {
    ((total as f64 * ASPECT).sqrt().ceil() as u64).div_ceil(3).max(1) * 3
}

/// Lays the model out in one of the three arrangements.
pub fn arrange(model: &Model, arrangement: Arrangement) -> Layout {
    let n = model.tensors.len();
    match arrangement {
        Arrangement::Logical => layout(model),
        Arrangement::Physical => {
            // In the order of the file. Every tensor starts a new row, so the last row of
            // each is only partly filled.
            let mut order: Vec<u32> = (0..n as u32).filter(|&t| model.tensors[t as usize].count > 0).collect();
            order.sort_by_key(|&t| (model.tensors[t as usize].file, model.tensors[t as usize].offset));
            let total: u64 = order.iter().map(|&t| model.tensors[t as usize].count).sum();
            let width = width_for(total).min(u32::MAX as u64 / 3 * 3);
            let mut out =
                Layout { rects: vec![None; n], bands: vec![Vec::new(); n], wrap: width as u32, ..Layout::default() };
            let mut y = 0u64;
            for &t in &order {
                let rows = model.tensors[t as usize].count.div_ceil(width);
                let rect = Rect64 { x: 0.0, y: y as f64, w: width as f64, h: rows as f64 };
                out.rects[t as usize] = Some(rect);
                out.bands[t as usize] = vec![Band { rect, row0: 0, rows }];
                y += rows;
            }
            out.bounds = Rect64 { x: 0.0, y: 0.0, w: width as f64, h: y as f64 };
            out.groups = vec![Group { label: "all tensors, in file order".into(), tensors: order, rect: out.bounds }];
            out
        }
        Arrangement::Sorted => {
            let total: u64 = model.tensors.iter().filter(|t| t.drawable()).map(|t| t.count).sum();
            let width = width_for(total).min(u32::MAX as u64 / 3 * 3);
            let rows = total.div_ceil(width);
            let rect = Rect64 { x: 0.0, y: 0.0, w: width as f64, h: rows as f64 };
            Layout {
                rects: vec![None; n],
                bands: vec![Vec::new(); n],
                groups: vec![Group { label: "all weights, sorted by value".into(), tensors: vec![ALL], rect }],
                bounds: rect,
                wrap: 0,
                all: Some((Band { rect, row0: 0, rows }, width as u32)),
            }
        }
        Arrangement::Spiral | Arrangement::RoundSpiral | Arrangement::SpiralBack | Arrangement::RoundSpiralBack => {
            let order = Order::new(model);
            let round = matches!(arrangement, Arrangement::RoundSpiral | Arrangement::RoundSpiralBack);
            let side = if round { 2 * crate::pyramid::round::rings_for(order.total()) + 1 } else { order.side() };
            let side = side.min(u32::MAX as u64);
            let (label, tensor) = match arrangement {
                Arrangement::Spiral => ("all weights, in a square spiral", SPIRAL),
                Arrangement::RoundSpiral => ("all weights, in a round spiral", ROUND),
                Arrangement::SpiralBack => ("all weights, in a square spiral from the end", SPIRAL_BACK),
                _ => ("all weights, in a round spiral from the end", ROUND_BACK),
            };
            let rect = Rect64 { x: 0.0, y: 0.0, w: side as f64, h: side as f64 };
            Layout {
                rects: vec![None; n],
                bands: vec![Vec::new(); n],
                groups: vec![Group { label: label.into(), tensors: vec![tensor], rect }],
                bounds: rect,
                wrap: 0,
                all: Some((Band { rect, row0: 0, rows: side }, side as u32)),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::source::{DType, TensorMeta};

    #[test]
    fn physical_and_sorted_are_one_rectangle() {
        use crate::source::{DType, TensorMeta};
        let t =
            |name: &str, shape: &[u64], offset| TensorMeta::new(name.into(), shape.to_vec(), DType::F32, 0, offset, 0);
        // Out of file order on purpose.
        let tensors = vec![t("b", &[100, 30], 4000), t("a", &[1000], 0)];
        let model = Model { files: vec![], tensors, metadata: vec![], format: "test" };
        let p = arrange(&model, Arrangement::Physical);
        let w = p.wrap as u64;
        assert_eq!((w % 3, p.groups[0].tensors.clone()), (0, vec![1, 0]));
        let (a, b) = (p.rect(1).unwrap(), p.rect(0).unwrap());
        assert_eq!((a.y, a.h, b.y, b.h), (0.0, 1000u64.div_ceil(w) as f64, a.h, 3000u64.div_ceil(w) as f64));
        assert_eq!(p.tensor_at(1.0, a.h + 0.5), Some(0));
        assert_eq!(p.hit(2.0, 1.5), Some((1, 1, 2)));

        let s = arrange(&model, Arrangement::Sorted);
        let (band, width) = s.all.unwrap();
        assert_eq!(band.rows, 4000u64.div_ceil(width as u64));
        assert_eq!(s.tensor_at(1.0, 1.0), Some(ALL));
        assert_eq!(s.bands_of(ALL).len(), 1);
        assert!(s.rect(0).is_none() && s.bands_of(0).is_empty());

        // 4000 weights need 32 rings; the middle of the square is the first weight of "a".
        let s = arrange(&model, Arrangement::Spiral);
        let order = Order::new(&model);
        assert_eq!((order.tensors.clone(), order.total(), order.side()), (vec![1, 0], 4000, 65));
        assert_eq!(s.hit(32.5, 32.5), Some((SPIRAL, 32, 32)));
        assert_eq!((order.at(32, 32), order.at(32, 33), order.at(31, 33)), (Some((1, 0)), Some((1, 1)), Some((1, 2))));
        // The outermost ring is only partly filled: it ends on its way up the right side.
        assert_eq!(order.at(63, 64), Some((0, 2969)));
        assert_eq!(order.at(0, 0), None);

        // A disc of 4000 weights has 35 rings; it is drawn in a square of 71.
        let s = arrange(&model, Arrangement::RoundSpiral);
        assert_eq!(s.bounds.w, 71.0);
        assert_eq!(s.hit(35.5, 35.5), Some((ROUND, 35, 35)));
        assert!(s.rect(ROUND).is_some() && s.rect(0).is_none());
        // From the end of the file the squares are the same.
        assert_eq!(arrange(&model, Arrangement::SpiralBack).hit(32.5, 32.5), Some((SPIRAL_BACK, 32, 32)));
        assert_eq!(arrange(&model, Arrangement::RoundSpiralBack).hit(35.5, 35.5), Some((ROUND_BACK, 35, 35)));
    }

    #[test]
    fn block_names() {
        assert_eq!(block_of("blk.3.attn_q.weight"), Some(("blk", 3)));
        assert_eq!(block_of("model.layers.12.mlp.fc.weight"), Some(("model.layers", 12)));
        assert_eq!(block_of("h.0.ln_1.bias"), Some(("h", 0)));
        assert_eq!(block_of("7.weight"), Some(("", 7)));
        assert_eq!(block_of("token_embd.weight"), None);
        assert_eq!(block_of("layer1x.weight"), None);
    }

    fn model(names_shapes: &[(&str, [u64; 2])]) -> Model {
        let tensors = names_shapes
            .iter()
            .map(|(n, s)| TensorMeta::new(n.to_string(), s.to_vec(), DType::F32, 0, 0, s[0] * s[1] * 4))
            .collect();
        Model { files: vec![], tensors, metadata: vec![], format: "test" }
    }

    #[test]
    fn groups_and_no_overlap() {
        let m = model(&[
            ("embed.weight", [1000, 64]),
            ("layers.1.a.weight", [64, 64]),
            ("layers.0.a.weight", [64, 64]),
            ("layers.0.b.weight", [256, 64]),
            ("layers.1.b.weight", [256, 64]),
            ("empty", [0, 4]),
            ("layers.10.a.weight", [64, 64]),
            ("layers.2.a.weight", [64, 64]),
        ]);
        let l = layout(&m);
        let labels: Vec<&str> = l.groups.iter().map(|g| g.label.as_str()).collect();
        assert_eq!(labels, ["model", "layers.0", "layers.1", "layers.2", "layers.10"]);
        assert!(l.rects[5].is_none());
        let placed: Vec<Rect64> = l.rects.iter().flatten().copied().collect();
        assert_eq!(placed.len(), 7);
        for (i, a) in placed.iter().enumerate() {
            assert!(a.x >= l.bounds.x && a.right() <= l.bounds.right() && a.bottom() <= l.bounds.bottom());
            for b in &placed[i + 1..] {
                assert!(!a.intersects(b), "{a:?} overlaps {b:?}");
            }
        }
        // Hit testing finds the tensor whose rectangle holds the point.
        let r = l.rects[3].unwrap();
        assert_eq!(l.tensor_at(r.x + 1.0, r.y + 1.0), Some(3));
        assert_eq!(l.tensor_at(-5.0, -5.0), None);
        assert_eq!(l.hit(r.x + 10.5, r.y + 200.5), Some((3, 200, 10)));
    }

    #[test]
    fn tall_tensors_are_cut_into_bands() {
        assert_eq!(banding(4096, 4096), (4096, 1));
        assert_eq!(banding(8192, 2048), (8192, 1));
        let (per, n) = banding(250_000, 2048);
        assert_eq!(per % BAND_QUANTUM, 0);
        assert!(per * n >= 250_000 && per * (n - 1) < 250_000);
        assert!((8..=14).contains(&n));

        let m = model(&[("embed.weight", [250_000, 2048]), ("layers.0.w", [2048, 2048])]);
        let l = layout(&m);
        let bands = &l.bands[0];
        assert_eq!(bands.len() as u64, n);
        assert_eq!(bands.iter().map(|b| b.rows).sum::<u64>(), 250_000);
        let outer = l.rects[0].unwrap();
        assert!(outer.h / outer.w < 2.0 && outer.w / outer.h < 2.0);
        // A point in the third band maps to a row two bands down.
        let b = bands[2];
        assert_eq!(l.hit(b.rect.x + 5.5, b.rect.y + 7.5), Some((0, 2 * per + 7, 5)));
        // The gap between bands belongs to no row.
        assert_eq!(l.hit(bands[0].rect.right() + 1.0, b.rect.y + 7.5), None);
        assert_eq!(l.bands[1].len(), 1);
    }
}
