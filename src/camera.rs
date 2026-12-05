//! Pan and zoom. World coordinates are `f64` because a large model spans hundreds of
//! thousands of units and single weights must still be addressable.

use crate::layout::Rect64;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    /// World position shown at the centre of the viewport.
    pub cx: f64,
    pub cy: f64,
    /// Screen pixels per weight.
    pub zoom: f64,
}

pub const MAX_ZOOM: f64 = 160.0;

impl Default for Camera {
    fn default() -> Self {
        Self { cx: 0.0, cy: 0.0, zoom: 1.0 }
    }
}

impl Camera {
    /// World → screen offset from the viewport centre.
    pub fn to_screen(&self, wx: f64, wy: f64) -> (f64, f64) {
        ((wx - self.cx) * self.zoom, (wy - self.cy) * self.zoom)
    }

    /// Screen offset from the viewport centre → world.
    pub fn to_world(&self, sx: f64, sy: f64) -> (f64, f64) {
        (self.cx + sx / self.zoom, self.cy + sy / self.zoom)
    }

    pub fn pan_pixels(&mut self, dx: f64, dy: f64) {
        self.cx -= dx / self.zoom;
        self.cy -= dy / self.zoom;
    }

    /// Zooms by `factor`, keeping the world point under screen offset `(sx, sy)` fixed.
    pub fn zoom_at(&mut self, sx: f64, sy: f64, factor: f64, min_zoom: f64) {
        let (wx, wy) = self.to_world(sx, sy);
        self.zoom = (self.zoom * factor).clamp(min_zoom.min(MAX_ZOOM), MAX_ZOOM);
        self.cx = wx - sx / self.zoom;
        self.cy = wy - sy / self.zoom;
    }

    /// Shows all of `rect` with a small margin in a viewport of `w × h` pixels.
    pub fn fit(&mut self, rect: &Rect64, w: f64, h: f64) {
        if rect.w <= 0.0 || rect.h <= 0.0 || w <= 0.0 || h <= 0.0 {
            return;
        }
        self.zoom = (w / rect.w).min(h / rect.h) * 0.94;
        self.zoom = self.zoom.min(MAX_ZOOM);
        self.cx = rect.x + rect.w / 2.0;
        self.cy = rect.y + rect.h / 2.0;
    }

    /// The zoom at which `rect` fits a viewport of `w × h` pixels.
    pub fn fit_zoom(rect: &Rect64, w: f64, h: f64) -> f64 {
        if rect.w <= 0.0 || rect.h <= 0.0 { 1.0 } else { (w / rect.w).min(h / rect.h) }
    }

    /// World rectangle visible in a viewport of `w × h` pixels.
    pub fn visible(&self, w: f64, h: f64) -> Rect64 {
        Rect64 {
            x: self.cx - w / 2.0 / self.zoom,
            y: self.cy - h / 2.0 / self.zoom,
            w: w / self.zoom,
            h: h / self.zoom,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zoom_keeps_the_anchor_fixed() {
        let mut c = Camera { cx: 1000.0, cy: 500.0, zoom: 0.25 };
        let before = c.to_world(120.0, -40.0);
        c.zoom_at(120.0, -40.0, 3.0, 0.001);
        let after = c.to_world(120.0, -40.0);
        assert!((before.0 - after.0).abs() < 1e-9 && (before.1 - after.1).abs() < 1e-9);
        assert_eq!(c.zoom, 0.75);
        c.zoom_at(0.0, 0.0, 1e9, 0.001);
        assert_eq!(c.zoom, MAX_ZOOM);
    }

    #[test]
    fn fit_and_round_trip() {
        let mut c = Camera::default();
        let r = Rect64 { x: 100.0, y: 200.0, w: 4000.0, h: 1000.0 };
        c.fit(&r, 800.0, 600.0);
        assert!((c.zoom - 0.188).abs() < 1e-9);
        let v = c.visible(800.0, 600.0);
        assert!(v.x < r.x && v.right() > r.right() && v.y < r.y && v.bottom() > r.bottom());
        let (sx, sy) = c.to_screen(300_000.25, 7.5);
        let (wx, wy) = c.to_world(sx, sy);
        assert!((wx - 300_000.25).abs() < 1e-6 && (wy - 7.5).abs() < 1e-6);
    }
}
