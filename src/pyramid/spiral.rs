//! All weights of the model wound into a square spiral: the first weight of the file in the
//! middle, the following ones around it, ring after ring.
//!
//! Positions are counted from the middle, `x` to the right and `y` down. Ring `k` holds the
//! cells whose larger distance from the middle is `k`: `8k` of them, from index `(2k-1)²`.
//! A ring starts to the right of the middle, one cell above its bottom right corner, runs up
//! the right side, leftwards along the top, down the left side and rightwards along the
//! bottom, and ends in the bottom right corner.

use crate::source::Model;

/// The index of the weight at `(x, y)`.
pub fn index_of(x: i64, y: i64) -> u64 {
    let k = x.abs().max(y.abs());
    if k == 0 {
        return 0;
    }
    let base = ((2 * k - 1) * (2 * k - 1)) as u64;
    let along = if x == k && y < k {
        k - 1 - y
    } else if y == -k && x < k {
        2 * k + (k - 1 - x)
    } else if x == -k {
        4 * k + (y + k - 1)
    } else {
        6 * k + (x + k - 1)
    };
    base + along as u64
}

/// Rings around the middle cell that `count` weights need.
pub fn rings_for(count: u64) -> u64 {
    let mut k = ((count as f64).sqrt() / 2.0) as u64;
    while (2 * k + 1) * (2 * k + 1) < count {
        k += 1;
    }
    while k > 0 && (2 * k - 1) * (2 * k - 1) >= count {
        k -= 1;
    }
    k
}

/// A straight piece of the spiral inside a rectangle: `len` weights from index `first`, the
/// first of them at `(x, y)` and each next one a step of `(dx, dy)` on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Run {
    pub first: u64,
    pub len: u64,
    pub x: i64,
    pub y: i64,
    pub dx: i64,
    pub dy: i64,
}

/// The pieces of the spiral that cover the cells `x0 .. x1` of the rows `y0 .. y1`.
pub fn runs(x0: i64, x1: i64, y0: i64, y1: i64, mut each: impl FnMut(Run)) {
    if x0 >= x1 || y0 >= y1 {
        return;
    }
    // Distance from the middle to the nearest and to the farthest cell, along one axis.
    let near = |lo: i64, hi: i64| if lo <= 0 && 0 < hi { 0 } else { lo.abs().min((hi - 1).abs()) };
    let far = |lo: i64, hi: i64| lo.abs().max((hi - 1).abs());
    let first = near(x0, x1).max(near(y0, y1));
    let last = far(x0, x1).max(far(y0, y1));
    for k in first..=last {
        if k == 0 {
            each(Run { first: 0, len: 1, x: 0, y: 0, dx: 0, dy: 0 });
            continue;
        }
        let base = ((2 * k - 1) * (2 * k - 1)) as u64;
        // Up the right side, from y = k - 1 to -k.
        if x0 <= k && k < x1 {
            let (lo, hi) = (y0.max(-k), (y1 - 1).min(k - 1));
            if lo <= hi {
                each(Run { first: base + (k - 1 - hi) as u64, len: (hi - lo + 1) as u64, x: k, y: hi, dx: 0, dy: -1 });
            }
        }
        // Leftwards along the top, from x = k - 1 to -k.
        if y0 <= -k && -k < y1 {
            let (lo, hi) = (x0.max(-k), (x1 - 1).min(k - 1));
            if lo <= hi {
                let first = base + (2 * k + k - 1 - hi) as u64;
                each(Run { first, len: (hi - lo + 1) as u64, x: hi, y: -k, dx: -1, dy: 0 });
            }
        }
        // Down the left side, from y = -k + 1 to k.
        if x0 <= -k && -k < x1 {
            let (lo, hi) = (y0.max(-k + 1), (y1 - 1).min(k));
            if lo <= hi {
                let first = base + (4 * k + lo + k - 1) as u64;
                each(Run { first, len: (hi - lo + 1) as u64, x: -k, y: lo, dx: 0, dy: 1 });
            }
        }
        // Rightwards along the bottom, from x = -k + 1 to k.
        if y0 <= k && k < y1 {
            let (lo, hi) = (x0.max(-k + 1), (x1 - 1).min(k));
            if lo <= hi {
                let first = base + (6 * k + lo + k - 1) as u64;
                each(Run { first, len: (hi - lo + 1) as u64, x: lo, y: k, dx: 1, dy: 0 });
            }
        }
    }
}

/// The tensors that are wound up, in the order of the file, and where each begins.
#[derive(Clone, Debug, Default)]
pub struct Order {
    pub tensors: Vec<u32>,
    /// Index of the first weight of each tensor, and at the end the number of all weights.
    pub starts: Vec<u64>,
}

impl Order {
    /// Every tensor that can be read, by file and place in it.
    pub fn new(model: &Model) -> Self {
        let all: Vec<u32> = (0..model.tensors.len() as u32).collect();
        Self::of(model, &all)
    }

    /// Those of `tensors` that can be read, by file and place in it.
    pub fn of(model: &Model, tensors: &[u32]) -> Self {
        let mut tensors: Vec<u32> =
            tensors.iter().copied().filter(|&t| model.tensors.get(t as usize).is_some_and(|m| m.drawable())).collect();
        tensors.retain(|&t| model.tensors[t as usize].count > 0);
        tensors.sort_by_key(|&t| (model.tensors[t as usize].file, model.tensors[t as usize].offset));
        let mut starts = Vec::with_capacity(tensors.len() + 1);
        let mut at = 0u64;
        for &t in &tensors {
            starts.push(at);
            at += model.tensors[t as usize].count;
        }
        starts.push(at);
        Self { tensors, starts }
    }

    /// Number of weights.
    pub fn total(&self) -> u64 {
        self.starts.last().copied().unwrap_or(0)
    }

    /// Rings around the middle cell.
    pub fn rings(&self) -> u64 {
        rings_for(self.total())
    }

    /// Cells along one side of the square the spiral fills.
    pub fn side(&self) -> u64 {
        2 * self.rings() + 1
    }

    /// Place in `tensors` of the tensor that holds weight `index`.
    pub fn slot(&self, index: u64) -> Option<usize> {
        (index < self.total()).then(|| self.starts.partition_point(|&s| s <= index) - 1)
    }

    /// The tensor that holds weight `index`, and the weight's place in it.
    pub fn locate(&self, index: u64) -> Option<(u32, u64)> {
        let slot = self.slot(index)?;
        Some((self.tensors[slot], index - self.starts[slot]))
    }

    /// The tensor and place in it of the weight in column `col` of row `row` of the square.
    pub fn at(&self, row: u64, col: u64) -> Option<(u32, u64)> {
        let k = self.rings() as i64;
        self.locate(index_of(col as i64 - k, row as i64 - k))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_spiral_winds_outwards() {
        // The first ring, by hand.
        let ring = [(1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1)];
        assert_eq!(index_of(0, 0), 0);
        for (i, &(x, y)) in ring.iter().enumerate() {
            assert_eq!(index_of(x, y), i as u64 + 1, "({x}, {y})");
        }
        assert_eq!((index_of(2, 1), index_of(2, 2), index_of(3, 2)), (9, 24, 25));
        // Every cell of a square has its own index, and neighbours in the order touch.
        let k = 6i64;
        let side = (2 * k + 1) as usize;
        let mut cells = vec![None; side * side];
        for y in -k..=k {
            for x in -k..=k {
                let i = index_of(x, y) as usize;
                assert!(cells[i].is_none());
                cells[i] = Some((x, y));
            }
        }
        for pair in cells.windows(2) {
            let ((ax, ay), (bx, by)) = (pair[0].unwrap(), pair[1].unwrap());
            assert_eq!((ax - bx).abs() + (ay - by).abs(), 1);
        }
    }

    #[test]
    fn rings_hold_the_weights() {
        for (count, rings) in [(0, 0), (1, 0), (2, 1), (9, 1), (10, 2), (25, 2), (26, 3), (2_516_756_480, 25_084)] {
            assert_eq!(rings_for(count), rings, "{count}");
        }
    }

    #[test]
    fn runs_cover_a_rectangle_once() {
        for (x0, x1, y0, y1) in
            [(-3, 4, -3, 4), (2, 9, -1, 0), (-8, -2, 3, 7), (0, 1, 0, 1), (-5, 6, 4, 5), (5, 6, -9, 9)]
        {
            let (w, h) = ((x1 - x0) as usize, (y1 - y0) as usize);
            let mut seen = vec![false; w * h];
            let mut pieces = 0;
            runs(x0, x1, y0, y1, |run| {
                pieces += 1;
                for j in 0..run.len as i64 {
                    let (x, y) = (run.x + j * run.dx, run.y + j * run.dy);
                    assert_eq!(index_of(x, y), run.first + j as u64);
                    let cell = (y - y0) as usize * w + (x - x0) as usize;
                    assert!(!seen[cell]);
                    seen[cell] = true;
                }
            });
            assert!(seen.iter().all(|&s| s), "{x0} {x1} {y0} {y1}");
            // A tall strip far to the right is one piece per column.
            if (x0, x1) == (5, 6) {
                assert_eq!(pieces, 9);
            }
        }
    }
}
