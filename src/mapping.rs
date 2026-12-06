//! From texel statistics to colour: aggregate → normalise → transfer curve → colour map.

use crate::pyramid::stats::{Aggregate, LevelStats, Moments, TensorStats};
use crate::pyramid::tile::{FLAG_INF, FLAG_NAN, Texel, Tile, TileData};
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

/// What is drawn for each tensor.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum Display {
    /// One weight per pixel. Settings saved when RGB triples were a display of their own
    /// read as this.
    #[serde(alias = "RgbTriples")]
    Values,
    /// Raw quantization codes of block-quantized tensors.
    Codes,
    /// The size of one quantization step around each weight of a block-quantized tensor.
    Steps,
    /// Each weight minus the same weight of the model compared with.
    Diff,
    /// Each weight times the activation that met it for the token selected in the run panel.
    Contribution,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum Curve {
    Linear,
    /// Stretches values near the centre and compresses the tails.
    Asinh,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum Colormap {
    Grey,
    BlueRed,
    Viridis,
    Inferno,
    PurpleGreen,
    BrownTeal,
    Spectral,
    Magma,
    Plasma,
    Cividis,
    Turbo,
    Hot,
    /// Three consecutive weights of a row become the red, green and blue of one pixel.
    /// Quantization codes, and tensors less than three columns wide, are drawn in grey.
    Rgb,
}

impl Colormap {
    /// In the order they are offered: grey, the three with a neutral middle, then the rest.
    pub const ALL: [Colormap; 13] = [
        Colormap::Grey,
        Colormap::BlueRed,
        Colormap::PurpleGreen,
        Colormap::BrownTeal,
        Colormap::Spectral,
        Colormap::Viridis,
        Colormap::Inferno,
        Colormap::Magma,
        Colormap::Plasma,
        Colormap::Cividis,
        Colormap::Turbo,
        Colormap::Hot,
        Colormap::Rgb,
    ];
    pub fn label(self) -> &'static str {
        match self {
            Colormap::Grey => "Grey",
            Colormap::BlueRed => "Blue – white – red",
            Colormap::Viridis => "Viridis",
            Colormap::Inferno => "Inferno",
            Colormap::PurpleGreen => "Purple – white – green",
            Colormap::BrownTeal => "Brown – white – teal",
            Colormap::Spectral => "Spectral",
            Colormap::Magma => "Magma",
            Colormap::Plasma => "Plasma",
            Colormap::Cividis => "Cividis",
            Colormap::Turbo => "Turbo",
            Colormap::Hot => "Hot",
            Colormap::Rgb => "RGB triples",
        }
    }
}

/// Which value sits at the middle of the colour scale for signed aggregates.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum Centre {
    /// Zero, unless the tensor's values sit far from zero (norm gains near 1, for example).
    Auto,
    Zero,
    Mean,
}

/// How wide the colour scale is.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum RangeMode {
    /// A multiple of the standard deviation at the zoom level shown.
    Sigma,
    /// The tensor's full minimum to maximum.
    MinMax,
}

/// Whose statistics set the colour scale.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum Scope {
    Tensor,
    Model,
}

#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Mapping {
    pub display: Display,
    pub aggregate: Aggregate,
    pub curve: Curve,
    pub colormap: Colormap,
    pub centre: Centre,
    pub range: RangeMode,
    pub scope: Scope,
    /// Half-width of the colour scale in standard deviations, for [`RangeMode::Sigma`].
    pub sigmas: f32,
    /// Lightens (above 1) or darkens (below 1) the whole picture.
    pub brightness: f32,
    /// The brightness of the darkest point of the picture, 0 (black) … 1; `brightness` works
    /// on the range from here up to white.
    pub darkest: f32,
}

impl Default for Mapping {
    fn default() -> Self {
        Self {
            display: Display::Values,
            aggregate: Aggregate::Rms,
            curve: Curve::Linear,
            colormap: Colormap::BlueRed,
            centre: Centre::Auto,
            range: RangeMode::Sigma,
            scope: Scope::Tensor,
            sigmas: 3.0,
            brightness: 1.0,
            darkest: 0.0,
        }
    }
}

/// A linear normalisation: `value` maps to `(value - centre) / scale` in −1 … 1.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Norm {
    pub centre: f32,
    pub scale: f32,
}

impl Norm {
    pub fn lo(&self) -> f32 {
        self.centre - self.scale
    }
    pub fn hi(&self) -> f32 {
        self.centre + self.scale
    }
}

/// Sampled preview tiles summarise about 32 weights per texel whatever their level, so they
/// are normalised with the statistics of this level.
const PREVIEW_STATS_LEVEL: u8 = 2;

impl Mapping {
    /// The colour scale for tiles of `level` of a tensor with statistics `stats`.
    pub fn norm(&self, stats: &TensorStats, level: u8, preview: bool) -> Norm {
        // At one weight per pixel there is nothing to aggregate: the weight itself is shown.
        let aggregate = if level == 0 && !preview { Aggregate::Mean } else { self.aggregate };
        let level = if preview { level.min(PREVIEW_STATS_LEVEL) } else { level };
        let m: Moments = stats.level(level).agg[aggregate as usize];
        let (centre, scale) = if aggregate.signed() {
            let around_mean = match self.centre {
                Centre::Zero => false,
                Centre::Mean => true,
                Centre::Auto => stats.mean.abs() > stats.std,
            };
            let centre = if around_mean { m.avg } else { 0.0 };
            let scale = match self.range {
                RangeMode::Sigma => {
                    let spread = if around_mean { m.std } else { (m.avg * m.avg + m.std * m.std).sqrt() };
                    self.sigmas * spread
                }
                RangeMode::MinMax => (stats.max - centre).abs().max((stats.min - centre).abs()),
            };
            (centre, scale)
        } else {
            let (lo, hi) = match self.range {
                RangeMode::Sigma => ((m.avg - self.sigmas * m.std).max(0.0), m.avg + self.sigmas * m.std),
                RangeMode::MinMax => {
                    let top = match aggregate {
                        Aggregate::Range => stats.max - stats.min,
                        _ => stats.max.abs().max(stats.min.abs()),
                    };
                    (0.0, top)
                }
            };
            ((lo + hi) / 2.0, (hi - lo) / 2.0)
        };
        let scale = if scale.is_finite() && scale > 0.0 { scale } else { centre.abs().max(1.0) * 1e-6 };
        Norm { centre, scale }
    }

    /// Position on the colour scale, 0 … 1.
    #[inline]
    pub fn unit(&self, norm: Norm, value: f32) -> f32 {
        let x = ((value - norm.centre) / norm.scale).clamp(-1.0, 1.0);
        let x = match self.curve {
            Curve::Linear => x,
            Curve::Asinh => (x * ASINH_GAIN).asinh() / ASINH_GAIN.asinh(),
        };
        0.5 + 0.5 * x
    }

    #[inline]
    fn value(&self, t: &Texel, level0: bool) -> f32 {
        // A level-0 texel is a single weight, shown as it is whatever the aggregate.
        if level0 { t.mean } else { self.aggregate.of(t) }
    }

    #[inline]
    fn byte(&self, norm: Norm, t: &Texel, level0: bool) -> u8 {
        (self.unit(norm, self.value(t, level0)) * 255.0 + 0.5) as u8
    }

    /// Colours a tile. Returns `w * h` RGBA pixels (premultiplied; empty texels transparent).
    pub fn render(&self, norm: Norm, tile: &Tile) -> Vec<u8> {
        let lut = lut(self.colormap);
        let mut out = vec![0u8; (tile.w * tile.h * 4) as usize];
        let level0 = tile.level == 0;
        match &tile.data {
            TileData::Values(values) => {
                for (px, &v) in out.as_chunks_mut::<4>().0.iter_mut().zip(values) {
                    px.copy_from_slice(&match special(&Texel::from_value(v)) {
                        Some(c) => c,
                        None => {
                            let [r, g, b] = lut[self.byte(norm, &Texel::from_value(v), true) as usize];
                            [r, g, b, 255]
                        }
                    });
                }
            }
            TileData::Stats(p) => {
                for (i, px) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let t = p.get(i);
                    px.copy_from_slice(&match special(&t) {
                        Some(c) => c,
                        None => {
                            let [r, g, b] = lut[self.byte(norm, &t, level0) as usize];
                            [r, g, b, 255]
                        }
                    });
                }
            }
        }
        self.brighten(&mut out);
        out
    }

    /// Applies [`Mapping::brightness`] and [`Mapping::darkest`] to finished pixels. Brightness
    /// bends the scale from dark to light instead of multiplying, so that nothing is pushed to
    /// plain white or black; the result is then fitted between the darkest level and white.
    fn brighten(&self, pixels: &mut [u8]) {
        let bend = if self.brightness > 0.0 { 1.0 / self.brightness } else { 1.0 };
        let floor = if self.darkest > 0.0 { self.darkest.min(1.0) } else { 0.0 };
        if bend == 1.0 && floor == 0.0 {
            return;
        }
        let mut table = [0u8; 256];
        for (i, t) in table.iter_mut().enumerate() {
            let bent = (i as f32 / 255.0).powf(bend);
            *t = ((floor + (1.0 - floor) * bent) * 255.0 + 0.5) as u8;
        }
        for px in pixels.as_chunks_mut::<4>().0 {
            for c in &mut px[..3] {
                *c = table[*c as usize];
            }
        }
    }

    /// Height of each texel for the 3D view. Values that can be negative give −1 … 1 around
    /// the centre of the colour scale; magnitudes give 0 … 1 from its low end. Empty and
    /// non-finite texels are flat.
    pub fn heights(&self, norm: Norm, tile: &Tile) -> Vec<f32> {
        let level0 = tile.level == 0;
        let signed = level0 || self.aggregate.signed();
        let mut out = Vec::with_capacity((tile.w * tile.h) as usize);
        for y in 0..tile.h {
            for x in 0..tile.w {
                let t = tile.texel(x, y);
                out.push(if special(&t).is_some() {
                    0.0
                } else {
                    let unit = self.unit(norm, self.value(&t, level0));
                    if signed { 2.0 * unit - 1.0 } else { unit }
                });
            }
        }
        out
    }

    /// Colours three channel tiles as one RGB image. The tiles must have equal dimensions.
    pub fn render_rgb(&self, norm: Norm, tiles: [&Tile; 3]) -> Vec<u8> {
        let (w, h) = (tiles[0].w, tiles[0].h);
        let mut out = vec![0u8; (w * h * 4) as usize];
        if tiles.iter().any(|t| t.w != w || t.h != h) {
            return out;
        }
        let level0 = tiles[0].level == 0;
        for y in 0..h {
            for x in 0..w {
                let t = [tiles[0].texel(x, y), tiles[1].texel(x, y), tiles[2].texel(x, y)];
                let px = t.iter().find_map(special).unwrap_or_else(|| {
                    [
                        self.byte(norm, &t[0], level0),
                        self.byte(norm, &t[1], level0),
                        self.byte(norm, &t[2], level0),
                        255,
                    ]
                });
                let i = ((y * w + x) * 4) as usize;
                out[i..i + 4].copy_from_slice(&px);
            }
        }
        self.brighten(&mut out);
        out
    }
}

const ASINH_GAIN: f32 = 10.0;

/// A range of values of one tensor that is picked out in the picture.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Highlight {
    pub tensor: u32,
    /// Values from `lo` up to, but not including, `hi`.
    pub lo: f32,
    pub hi: f32,
}

pub const HIGHLIGHT_COLOUR: [u8; 4] = [255, 230, 0, 255];

impl Highlight {
    /// Whether a texel holds a weight in the range. Above one weight per texel this is known
    /// only from the smallest and largest weight under it, so it can say yes too often.
    pub fn holds(&self, t: &Texel) -> bool {
        t.n > 0 && t.max >= self.lo && t.min < self.hi
    }

    /// Repaints the picture of `tiles` (one, or the three channels of an RGB picture): texels
    /// holding a weight in the range get the highlight colour, the others are dimmed.
    pub fn paint(&self, pixels: &mut [u8], tiles: &[&Tile]) {
        let Some(first) = tiles.first() else { return };
        if tiles.iter().any(|t| (t.w, t.h) != (first.w, first.h)) {
            return;
        }
        for (i, px) in pixels.as_chunks_mut::<4>().0.iter_mut().enumerate().take((first.w * first.h) as usize) {
            let (x, y) = (i as u32 % first.w, i as u32 / first.w);
            if px[3] == 0 {
                continue;
            }
            if tiles.iter().any(|t| self.holds(&t.texel(x, y))) {
                *px = HIGHLIGHT_COLOUR;
            } else {
                for c in &mut px[..3] {
                    *c = (*c as u16 * 3 / 10) as u8;
                }
            }
        }
    }
}

pub const NAN_COLOUR: [u8; 4] = [255, 0, 255, 255];
pub const INF_COLOUR: [u8; 4] = [0, 255, 255, 255];

/// Fixed colours for texels that are empty or hold non-finite weights.
#[inline]
fn special(t: &Texel) -> Option<[u8; 4]> {
    if t.flags & FLAG_NAN != 0 {
        Some(NAN_COLOUR)
    } else if t.flags & FLAG_INF != 0 {
        Some(INF_COLOUR)
    } else if t.n == 0 {
        Some([0, 0, 0, 0])
    } else {
        None
    }
}

/// Colours along a map from its low to its high end, as `RRGGBB`.
fn stops(map: Colormap) -> &'static [u32] {
    match map {
        Colormap::Grey | Colormap::Rgb => &[0x000000, 0xffffff],
        Colormap::BlueRed => &[0x162a85, 0x3b6fcc, 0x90b8eb, 0xf6f6f6, 0xf2a387, 0xcc453b, 0x800a14],
        Colormap::PurpleGreen => &[
            0x40004b, 0x762a83, 0x9970ab, 0xc2a5cf, 0xe7d4e8, 0xf7f7f7, 0xd9f0d3, 0xa6dba0, 0x5aae61, 0x1b7837,
            0x00441b,
        ],
        Colormap::BrownTeal => &[
            0x543005, 0x8c510a, 0xbf812d, 0xdfc27d, 0xf6e8c3, 0xf5f5f5, 0xc7eae5, 0x80cdc1, 0x35978f, 0x01665e,
            0x003c30,
        ],
        Colormap::Spectral => &[
            0x5e4fa2, 0x3288bd, 0x66c2a5, 0xabdda4, 0xe6f598, 0xffffbf, 0xfee08b, 0xfdae61, 0xf46d43, 0xd53e4f,
            0x9e0142,
        ],
        Colormap::Viridis => &[
            0x440154, 0x482475, 0x414487, 0x355f8d, 0x2a788e, 0x21918c, 0x22a884, 0x44bf70, 0x7ad151, 0xbddf26,
            0xfde725,
        ],
        Colormap::Inferno => &[
            0x000004, 0x160b39, 0x420a68, 0x6a176e, 0x932667, 0xbc3754, 0xdd513a, 0xf37819, 0xfca50a, 0xf6d746,
            0xfcffa4,
        ],
        Colormap::Magma => &[
            0x000004, 0x140e36, 0x3b0f70, 0x641a80, 0x8c2981, 0xb73779, 0xde4968, 0xf7705c, 0xfe9f6d, 0xfecf92,
            0xfcfdbf,
        ],
        Colormap::Plasma => {
            &[0x0d0887, 0x46039f, 0x7201a8, 0x9c179e, 0xbd3786, 0xd8576b, 0xed7953, 0xfb9f3a, 0xfdca26, 0xf0f921]
        }
        Colormap::Cividis => {
            &[0x00224e, 0x123570, 0x3b496c, 0x575d6d, 0x707173, 0x8a8678, 0xa59c74, 0xc3b369, 0xe1cc55, 0xfee838]
        }
        Colormap::Turbo => &[
            0x30123b, 0x4145ab, 0x4675ed, 0x39a2fc, 0x1bcfd4, 0x24eca6, 0x61fc6c, 0xa4fc3b, 0xd1e834, 0xf3c63a,
            0xfe9b2d, 0xf36315, 0xd93806, 0xb11901, 0x7a0402,
        ],
        Colormap::Hot => &[0x000000, 0x8c0000, 0xff2a00, 0xffa000, 0xffe45c, 0xffffff],
    }
}

/// The 256-entry colour table of a colour map.
pub fn lut(map: Colormap) -> &'static [[u8; 3]; 256] {
    static TABLES: OnceLock<Vec<[[u8; 3]; 256]>> = OnceLock::new();
    let tables = TABLES.get_or_init(|| {
        Colormap::ALL
            .iter()
            .map(|&m| {
                let floats: Vec<[f32; 3]> = stops(m)
                    .iter()
                    .map(|&c| [(c >> 16) as u8, (c >> 8) as u8, c as u8].map(|v| v as f32 / 255.0))
                    .collect();
                ramp(&floats)
            })
            .collect()
    });
    &tables[Colormap::ALL.iter().position(|&m| m == map).unwrap_or(0)]
}

fn ramp(stops: &[[f32; 3]]) -> [[u8; 3]; 256] {
    let mut out = [[0u8; 3]; 256];
    for (i, o) in out.iter_mut().enumerate() {
        let pos = i as f32 / 255.0 * (stops.len() - 1) as f32;
        let k = (pos as usize).min(stops.len() - 2);
        let f = pos - k as f32;
        for c in 0..3 {
            let v = stops[k][c] + (stops[k + 1][c] - stops[k][c]) * f;
            o[c] = (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        }
    }
    out
}

/// Combines the statistics of several tensors, weighted by their weight counts, for
/// [`Scope::Model`].
pub fn pool(parts: &[(u64, &TensorStats)]) -> TensorStats {
    let total: f64 = parts.iter().map(|(n, _)| *n as f64).sum();
    if total == 0.0 {
        return TensorStats::default();
    }
    let levels = parts.iter().map(|(_, s)| s.levels.len()).max().unwrap_or(0);
    let combine = |get: &dyn Fn(&TensorStats) -> Moments| -> Moments {
        let (mut sum, mut sum_sq) = (0f64, 0f64);
        for (n, s) in parts {
            let m = get(s);
            let w = *n as f64 / total;
            sum += w * m.avg as f64;
            sum_sq += w * (m.std as f64 * m.std as f64 + m.avg as f64 * m.avg as f64);
        }
        Moments { avg: sum as f32, std: (sum_sq - sum * sum).max(0.0).sqrt() as f32 }
    };
    let overall = combine(&|s| Moments { avg: s.mean, std: s.std });
    let mut out = TensorStats {
        min: parts.iter().map(|(_, s)| s.min).fold(f32::INFINITY, f32::min),
        max: parts.iter().map(|(_, s)| s.max).fold(f32::NEG_INFINITY, f32::max),
        mean: overall.avg,
        std: overall.std,
        has_nan: parts.iter().any(|(_, s)| s.has_nan),
        has_inf: parts.iter().any(|(_, s)| s.has_inf),
        exact: parts.iter().all(|(_, s)| s.exact),
        ..Default::default()
    };
    for level in 0..levels {
        let mut ls = LevelStats::default();
        for a in Aggregate::ALL {
            ls.agg[a as usize] = combine(&|s| s.level(level as u8).agg[a as usize]);
        }
        out.levels.push(ls);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pyramid::tile::Planes;

    /// Mean on a grey scale, whatever the application default is.
    fn base() -> Mapping {
        Mapping { aggregate: Aggregate::Mean, colormap: Colormap::Grey, ..Mapping::default() }
    }

    #[test]
    fn defaults() {
        let m = Mapping::default();
        assert_eq!((m.aggregate, m.colormap), (Aggregate::Rms, Colormap::BlueRed));
        // The aggregate applies only when zoomed out: at 1:1 the signed weight is shown.
        let s = stats(0.0, 0.02, -0.5, 0.4);
        assert_eq!(m.norm(&s, 0, false), base().norm(&s, 0, false));
        assert!(m.unit(m.norm(&s, 0, false), -0.03) < 0.5);
        assert!(m.norm(&s, 1, false).lo() >= 0.0);
    }

    fn stats(mean: f32, std: f32, min: f32, max: f32) -> TensorStats {
        let m = Moments { avg: mean, std };
        let abs = Moments { avg: std * 0.8, std: std * 0.6 };
        let mut l = LevelStats::default();
        for a in [Aggregate::Mean, Aggregate::Min, Aggregate::Max] {
            l.agg[a as usize] = m;
        }
        l.agg[Aggregate::Rms as usize] = abs;
        l.agg[Aggregate::MaxAbs as usize] = abs;
        TensorStats { min, max, mean, std, levels: vec![l], ..Default::default() }
    }

    #[test]
    fn zero_centred_by_default() {
        let m = base();
        let n = m.norm(&stats(0.001, 0.02, -0.5, 0.4), 0, false);
        assert_eq!(n.centre, 0.0);
        assert!((n.scale - 0.06).abs() < 1e-3);
        assert_eq!(m.unit(n, 0.0), 0.5);
        assert_eq!(m.unit(n, 1.0), 1.0);
        assert_eq!(m.unit(n, -1.0), 0.0);
        assert!((m.unit(n, 0.03) - 0.75).abs() < 0.01);
    }

    #[test]
    fn gains_near_one_are_centred_on_their_mean() {
        let m = base();
        let n = m.norm(&stats(1.0, 0.05, 0.8, 1.3), 0, false);
        assert_eq!(n.centre, 1.0);
        assert!((n.scale - 0.15).abs() < 1e-4);
        let zero = Mapping { centre: Centre::Zero, ..m };
        assert_eq!(zero.norm(&stats(1.0, 0.05, 0.8, 1.3), 0, false).centre, 0.0);
    }

    #[test]
    fn min_max_range_and_magnitudes() {
        let s = stats(0.0, 0.02, -0.5, 0.4);
        let m = Mapping { range: RangeMode::MinMax, ..base() };
        assert_eq!(m.norm(&s, 0, false), Norm { centre: 0.0, scale: 0.5 });
        let rms = Mapping { aggregate: Aggregate::Rms, ..m };
        let n = rms.norm(&s, 1, false);
        assert_eq!((n.lo(), n.hi()), (0.0, 0.5));
        let sig = Mapping { aggregate: Aggregate::Rms, ..Default::default() };
        let n = sig.norm(&s, 1, false);
        assert_eq!(n.lo(), 0.0);
        assert!((n.hi() - (0.016 + 3.0 * 0.012)).abs() < 1e-5);
    }

    #[test]
    fn constant_tensor_does_not_divide_by_zero() {
        let m = base();
        let n = m.norm(&stats(1.0, 0.0, 1.0, 1.0), 0, false);
        assert!(n.scale > 0.0);
        assert_eq!(m.unit(n, 1.0), 0.5);
    }

    #[test]
    fn asinh_is_monotonic_and_keeps_the_ends() {
        let m = Mapping { curve: Curve::Asinh, ..base() };
        let n = Norm { centre: 0.0, scale: 1.0 };
        assert_eq!(m.unit(n, -1.0), 0.0);
        assert_eq!(m.unit(n, 1.0), 1.0);
        assert!(m.unit(n, 0.1) > base().unit(n, 0.1));
        let mut last = -1.0;
        for i in -10..=10 {
            let u = m.unit(n, i as f32 / 10.0);
            assert!(u > last);
            last = u;
        }
    }

    #[test]
    fn render_marks_nan_inf_and_padding() {
        let m = base();
        let n = Norm { centre: 0.0, scale: 1.0 };
        let tile = Tile {
            w: 4,
            h: 1,
            level: 0,
            preview: false,
            data: TileData::Values(vec![f32::NAN, f32::NEG_INFINITY, 1.0, -1.0]),
        };
        let px = m.render(n, &tile);
        assert_eq!(&px[0..4], &NAN_COLOUR);
        assert_eq!(&px[4..8], &INF_COLOUR);
        assert_eq!(&px[8..12], &[255, 255, 255, 255]);
        assert_eq!(&px[12..16], &[0, 0, 0, 255]);

        let mut planes = Planes::with_len(2);
        planes.set(0, Texel::from_value(0.0));
        let tile = Tile { w: 2, h: 1, level: 3, preview: false, data: TileData::Stats(planes) };
        let px = m.render(n, &tile);
        assert_eq!(&px[0..4], &[128, 128, 128, 255]);
        assert_eq!(&px[4..8], &[0, 0, 0, 0]);
    }

    #[test]
    fn rgb_uses_one_channel_per_tile() {
        let m = base();
        let n = Norm { centre: 0.0, scale: 1.0 };
        let t = |v: f32| Tile { w: 1, h: 1, level: 0, preview: false, data: TileData::Values(vec![v]) };
        let (r, g, b) = (t(1.0), t(0.0), t(-1.0));
        assert_eq!(m.render_rgb(n, [&r, &g, &b]), vec![255, 128, 0, 255]);
    }

    #[test]
    fn heights_follow_the_colour_scale() {
        let n = Norm { centre: 0.0, scale: 2.0 };
        // Single weights keep their sign: half the scale up, all of it down, and no further.
        let weights = Tile { w: 4, h: 1, level: 0, preview: false, data: TileData::Values(vec![1.0, -2.0, 9.0, 0.0]) };
        assert_eq!(base().heights(n, &weights), vec![0.5, -1.0, 1.0, 0.0]);
        // A magnitude such as RMS rises from the low end of its scale; empty texels are flat.
        let mut planes = crate::pyramid::tile::Planes::with_len(2);
        planes.set(0, Texel { mean: 0.0, min: -3.0, max: 3.0, mean_sq: 9.0, n: 4, flags: 0 });
        let coarse = Tile { w: 2, h: 1, level: 3, preview: false, data: TileData::Stats(planes) };
        let rms = Mapping { aggregate: Aggregate::Rms, ..base() };
        assert_eq!(rms.heights(Norm { centre: 2.0, scale: 2.0 }, &coarse), vec![0.75, 0.0]);
    }

    #[test]
    fn highlight_picks_texels_holding_the_range() {
        let h = Highlight { tensor: 0, lo: 0.5, hi: 1.0 };
        let tile = Tile { w: 3, h: 1, level: 0, preview: false, data: TileData::Values(vec![0.5, 1.0, f32::NAN]) };
        let mut pixels = vec![100, 200, 50, 255, 100, 200, 50, 255, 9, 9, 9, 0];
        h.paint(&mut pixels, &[&tile]);
        // The low end is in the range and the high end is not; empty pixels are left alone.
        assert_eq!(pixels, [255, 230, 0, 255, 30, 60, 15, 255, 9, 9, 9, 0]);
        // A texel of several weights counts when its smallest to largest weight reaches the range.
        let spans = |min, max| Texel { mean: 0.0, min, max, mean_sq: 0.0, n: 8, flags: 0 };
        assert!(h.holds(&spans(-2.0, 0.6)) && h.holds(&spans(0.9, 5.0)));
        assert!(!h.holds(&spans(-2.0, 0.4)) && !h.holds(&spans(1.0, 5.0)));
    }

    #[test]
    fn brightness_bends_the_scale_and_keeps_its_ends() {
        let tile = Tile { w: 3, h: 1, level: 0, preview: false, data: TileData::Values(vec![-1.0, 0.0, 1.0]) };
        let n = Norm { centre: 0.0, scale: 1.0 };
        let grey = |brightness| Mapping { brightness, ..base() }.render(n, &tile);
        assert_eq!(grey(1.0), [0, 0, 0, 255, 128, 128, 128, 255, 255, 255, 255, 255]);
        let (lighter, darker) = (grey(2.0), grey(0.5));
        assert!(lighter[4] > 170 && darker[4] < 80);
        assert_eq!((lighter[0], lighter[8], darker[0], darker[8]), (0, 255, 0, 255));

        // The darkest level lifts black and leaves white; brightness works from there up.
        let lifted = |brightness| Mapping { brightness, darkest: 0.4, ..base() }.render(n, &tile);
        assert_eq!(lifted(1.0), [102, 102, 102, 255, 179, 179, 179, 255, 255, 255, 255, 255]);
        let (lighter, darker) = (lifted(2.0), lifted(0.5));
        assert!(lighter[4] > 179 && darker[4] < 179 && darker[4] > 102);
        assert_eq!((lighter[0], lighter[8], darker[0], darker[8]), (102, 255, 102, 255));
    }

    #[test]
    fn every_colour_map_has_a_table() {
        for map in Colormap::ALL {
            let table = lut(map);
            assert_ne!(table[0], table[255], "{}", map.label());
        }
        // The ones with a neutral middle are light there.
        for map in [Colormap::BlueRed, Colormap::PurpleGreen, Colormap::BrownTeal] {
            assert!(lut(map)[128].iter().all(|&c| c > 235), "{}", map.label());
        }
    }

    #[test]
    fn colour_tables_have_expected_ends() {
        assert_eq!(lut(Colormap::Grey)[0], [0, 0, 0]);
        assert_eq!(lut(Colormap::Grey)[255], [255, 255, 255]);
        assert_eq!(lut(Colormap::Grey)[128], [128, 128, 128]);
        let mid = lut(Colormap::BlueRed)[128];
        assert!(mid.iter().all(|&c| c > 235));
        assert!(lut(Colormap::BlueRed)[0][2] > lut(Colormap::BlueRed)[0][0]);
    }

    #[test]
    fn pooling_weights_by_count() {
        let a = stats(0.0, 1.0, -3.0, 3.0);
        let b = stats(0.0, 3.0, -9.0, 9.0);
        let p = pool(&[(1, &a), (1, &b)]);
        assert_eq!((p.min, p.max, p.mean), (-9.0, 9.0, 0.0));
        assert!((p.std - 5f32.sqrt()).abs() < 1e-5);
        assert_eq!(p.levels.len(), 1);
    }
}
