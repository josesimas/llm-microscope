//! All weights of the model wound into a round spiral: the first weight of the file in the
//! middle, the following ones in rings around it, out to the rim of a disc.
//!
//! Positions are counted from the middle. Ring `r` holds the cells whose distance from the
//! middle is at least `r` and less than `r + 1`. A ring starts on the right of the middle and
//! goes round anticlockwise, in four quarters that are each other turned by a right angle.
//! Within the first quarter (right of the middle and not below it) the cells are taken row by
//! row upwards, and in every row from the outside inwards; along that path a cell is never
//! further right nor lower than the one before it.
//!
//! In this file `(u, v)` is a cell with `v` counted upwards, and `(U, V)` the same cell turned
//! back into the first quarter.

use rayon::prelude::*;

/// Rows between the places of a quarter ring whose position along the ring is kept.
const MARK: i64 = 64;

/// The smallest `x ≥ 0` with `x² + t² ≥ rho²`.
fn reach(rho: i64, t: i64) -> i64 {
    let need = rho * rho - t * t;
    if need <= 0 {
        return 0;
    }
    let mut x = (need as f64).sqrt().ceil() as i64;
    while x > 0 && (x - 1) * (x - 1) >= need {
        x -= 1;
    }
    while x * x < need {
        x += 1;
    }
    x
}

/// `reach(rho, t + 1)`, given `x = reach(rho, t)`.
fn step(rho: i64, t: i64, mut x: i64) -> i64 {
    let need = rho * rho - (t + 1) * (t + 1);
    while x > 0 && (x - 1) * (x - 1) >= need {
        x -= 1;
    }
    x
}

/// The largest `r` with `r² ≤ d`.
fn root(d: i64) -> i64 {
    let mut r = (d as f64).sqrt() as i64;
    while r * r > d {
        r -= 1;
    }
    while (r + 1) * (r + 1) <= d {
        r += 1;
    }
    r
}

/// Cells nearer to the middle than `rho`.
fn within(rho: i64) -> u64 {
    if rho <= 0 {
        return 0;
    }
    let side: u64 = (1..rho).map(|t| 2 * reach(rho, t) as u64 - 1).sum();
    2 * rho as u64 - 1 + 2 * side
}

/// Rings around the middle cell that `count` weights need.
pub fn rings_for(count: u64) -> u64 {
    let mut r = ((count as f64 / std::f64::consts::PI).sqrt() as i64 - 2).max(0);
    while within(r + 1) < count {
        r += 1;
    }
    while r > 0 && within(r) >= count {
        r -= 1;
    }
    r as u64
}

/// A stretch of the spiral inside a rectangle: `len` weights that follow each other, from
/// index `first`. Where they lie is listed apart.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Piece {
    pub first: u64,
    pub len: usize,
}

/// Turns a cell of quarter `quarter` back into the first quarter.
fn turned_back(quarter: usize, u: i64, v: i64) -> (i64, i64) {
    match quarter {
        0 => (u, v),
        1 => (v, -u),
        2 => (-u, -v),
        _ => (-v, u),
    }
}

/// The cell of quarter `quarter` that `(U, V)` of the first quarter stands for.
fn turned(quarter: usize, u: i64, v: i64) -> (i64, i64) {
    match quarter {
        0 => (u, v),
        1 => (-v, u),
        2 => (-u, -v),
        _ => (v, -u),
    }
}

/// The spiral of a given number of rings.
pub struct Round {
    /// Rings around the middle cell.
    pub rings: i64,
    /// Index of the first weight of each ring, and at the end the number of cells of the disc.
    starts: Vec<u64>,
    /// Per ring, for every [`MARK`]th row of its first quarter, the cells of the quarter
    /// before that row.
    marks: Vec<u32>,
    /// Where the marks of each ring begin.
    mark_at: Vec<usize>,
}

impl Round {
    /// The spiral that holds `count` weights.
    pub fn new(count: u64) -> Self {
        let rings = rings_for(count) as i64;
        // Per ring: the marks, and the number of cells of a quarter.
        let per: Vec<(Vec<u32>, u32)> = (1..=rings)
            .into_par_iter()
            .map(|r| {
                let mut marks = Vec::with_capacity((r / MARK + 1) as usize);
                let (mut outer, mut inner, mut before) = (r + 1, r, 0u32);
                for t in 0..=r {
                    if t % MARK == 0 {
                        marks.push(before);
                    }
                    before += (outer - inner.max(1)) as u32;
                    outer = step(r + 1, t, outer);
                    inner = step(r, t, inner);
                }
                (marks, before)
            })
            .collect();
        let mut starts = Vec::with_capacity(rings as usize + 2);
        let mut mark_at = Vec::with_capacity(rings as usize + 1);
        let mut marks = Vec::with_capacity(per.iter().map(|p| p.0.len()).sum());
        starts.extend([0u64, 1]);
        mark_at.push(0);
        for (ring, quarter) in &per {
            mark_at.push(marks.len());
            marks.extend_from_slice(ring);
            starts.push(starts.last().unwrap() + 4 * *quarter as u64);
        }
        Self { rings, starts, marks, mark_at }
    }

    /// Cells along one side of the square the disc lies in.
    pub fn side(&self) -> u64 {
        2 * self.rings as u64 + 1
    }

    /// Cells of the disc.
    pub fn cells(&self) -> u64 {
        *self.starts.last().unwrap()
    }

    /// Cells of one quarter of ring `r`.
    fn quarter(&self, r: i64) -> u64 {
        (self.starts[r as usize + 1] - self.starts[r as usize]) / 4
    }

    /// The cells of the first quarter of ring `r` in the rows before row `t`, and how far the
    /// outer and the inner edge of the ring reach in row `t`.
    fn before(&self, r: i64, t: i64) -> (u64, i64, i64) {
        let mark = t / MARK;
        let mut before = self.marks[self.mark_at[r as usize] + mark as usize] as u64;
        let mut s = mark * MARK;
        let (mut outer, mut inner) = (reach(r + 1, s), reach(r, s));
        while s < t {
            before += (outer - inner.max(1)) as u64;
            outer = step(r + 1, s, outer);
            inner = step(r, s, inner);
            s += 1;
        }
        (before, outer, inner)
    }

    /// The index of the weight at `x` to the right of and `y` below the middle; `None` outside
    /// the disc.
    pub fn index_of(&self, x: i64, y: i64) -> Option<u64> {
        let (u, v) = (x, -y);
        let r = root(u * u + v * v);
        if r == 0 {
            return Some(0);
        }
        if r > self.rings {
            return None;
        }
        let quarter = if u > 0 && v >= 0 {
            0
        } else if u <= 0 && v > 0 {
            1
        } else if u < 0 {
            2
        } else {
            3
        };
        let (cu, cv) = turned_back(quarter, u, v);
        let (before, outer, _) = self.before(r, cv);
        Some(self.starts[r as usize] + quarter as u64 * self.quarter(r) + before + (outer - 1 - cu) as u64)
    }

    /// The stretches of the spiral that cover the cells `x0 .. x1` of the rows `y0 .. y1`
    /// (`y` counted downwards), added to `pieces`. `cells` gets, for every weight of every
    /// piece in turn, its column and row within the rectangle. Cells outside the disc belong
    /// to no piece.
    pub fn pieces(&self, x0: i64, x1: i64, y0: i64, y1: i64, pieces: &mut Vec<Piece>, cells: &mut Vec<(u32, u32)>) {
        if x0 >= x1 || y0 >= y1 {
            return;
        }
        // The rectangle with v counted upwards: u0 .. u1 and v0 .. v1.
        let (u0, u1, v0, v1) = (x0, x1, 1 - y1, 1 - y0);
        let near = |lo: i64, hi: i64| if lo <= 0 && 0 < hi { 0 } else { lo.abs().min((hi - 1).abs()) };
        let far = |lo: i64, hi: i64| lo.abs().max((hi - 1).abs());
        let (nu, nv, fu, fv) = (near(u0, u1), near(v0, v1), far(u0, u1), far(v0, v1));
        let first = root(nu * nu + nv * nv);
        let last = root(fu * fu + fv * fv).min(self.rings);
        if first == 0 {
            pieces.push(Piece { first: 0, len: 1 });
            cells.push(((-x0) as u32, (-y0) as u32));
        }
        for r in first.max(1)..=last {
            for quarter in 0..4 {
                // The rectangle turned back into the first quarter: columns cu0 .. cu1, rows cv0 .. cv1.
                let (cu0, cu1, cv0, cv1) = match quarter {
                    0 => (u0, u1, v0, v1),
                    1 => (v0, v1, 1 - u1, 1 - u0),
                    2 => (1 - u1, 1 - u0, 1 - v1, 1 - v0),
                    _ => (1 - v1, 1 - v0, u0, u1),
                };
                let (cu0, cv0, cv1) = (cu0.max(1), cv0.max(0), cv1.min(r + 1));
                if cu0 >= cu1 || cv0 >= cv1 {
                    continue;
                }
                // Rows in which the ring has cells left of cu1 and from cu0 on.
                let low = cv0.max(reach(r, cu1 - 1));
                let high = (cv1 - 1).min(reach(r + 1, cu0) - 1);
                if low > high {
                    continue;
                }
                let (mut before, mut outer, mut inner) = self.before(r, low);
                let base = self.starts[r as usize] + quarter as u64 * self.quarter(r);
                let mut piece: Option<Piece> = None;
                for t in low..=high {
                    let (from, to) = ((outer - 1).min(cu1 - 1), inner.max(1).max(cu0));
                    if from >= to {
                        if piece.is_none() {
                            let skipped = (outer - 1 - from) as u64;
                            piece = Some(Piece { first: base + before + skipped, len: 0 });
                        }
                        let piece = piece.as_mut().unwrap();
                        for cu in (to..=from).rev() {
                            let (u, v) = turned(quarter, cu, t);
                            cells.push(((u - x0) as u32, (-v - y0) as u32));
                        }
                        piece.len += (from - to + 1) as usize;
                    }
                    before += (outer - inner.max(1)) as u64;
                    outer = step(r + 1, t, outer);
                    inner = step(r, t, inner);
                }
                pieces.extend(piece.filter(|p| p.len > 0));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reach_and_counts() {
        assert_eq!((reach(2, 0), reach(2, 1), reach(2, 2), reach(5, 4), reach(5, 3), reach(1, 1)), (2, 2, 0, 3, 4, 0));
        for rho in 1..40 {
            let mut x = reach(rho, 0);
            for t in 0..rho + 2 {
                assert_eq!(x, reach(rho, t));
                x = step(rho, t, x);
            }
        }
        // Counted one by one.
        for rho in 0..30i64 {
            let n =
                (-rho..=rho).flat_map(|y| (-rho..=rho).map(move |x| (x, y))).filter(|(x, y)| x * x + y * y < rho * rho);
            assert_eq!(within(rho), n.count() as u64, "{rho}");
        }
        for (count, rings) in [(0, 0), (1, 0), (2, 1), (9, 1), (10, 2), (25, 2), (26, 3)] {
            assert_eq!(rings_for(count), rings, "{count}");
        }
        let big = rings_for(2_516_756_480) as i64;
        assert!(within(big + 1) >= 2_516_756_480 && within(big) < 2_516_756_480);
    }

    #[test]
    fn the_spiral_goes_round_anticlockwise() {
        let round = Round::new(3000);
        assert_eq!(round.cells(), within(round.rings + 1));
        // The first ring, by hand: right, then up and round to the left.
        let ring = [(1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1)];
        assert_eq!(round.index_of(0, 0), Some(0));
        for (i, &(x, y)) in ring.iter().enumerate() {
            assert_eq!(round.index_of(x, y), Some(i as u64 + 1), "({x}, {y})");
        }
        // Every cell of the disc has its own index, and no cell outside it has one.
        let k = round.rings;
        let mut cells = vec![None; round.cells() as usize];
        for y in -k - 2..=k + 2 {
            for x in -k - 2..=k + 2 {
                match round.index_of(x, y) {
                    Some(i) => {
                        assert!(cells[i as usize].is_none(), "({x}, {y})");
                        cells[i as usize] = Some((x, y));
                    }
                    None => assert!(x * x + y * y >= (k + 1) * (k + 1)),
                }
            }
        }
        // Along the spiral the distance from the middle never falls by a whole cell, and
        // neighbours in the order are close together.
        for pair in cells.windows(2) {
            let ((ax, ay), (bx, by)) = (pair[0].unwrap(), pair[1].unwrap());
            assert!(root(bx * bx + by * by) >= root(ax * ax + ay * ay));
            assert!((ax - bx).abs() + (ay - by).abs() <= 3, "{:?}", pair);
        }
    }

    #[test]
    fn pieces_cover_a_rectangle_once() {
        // Marks every few rows are exercised by a disc of more than MARK rings.
        let round = Round::new(60_000);
        assert!(round.rings > 2 * MARK);
        let k = round.rings;
        let rects = [
            (-5, 6, -5, 6),
            (20, 90, -3, -2),
            (-140, -100, 30, 71),
            (0, 1, 0, 1),
            (-k - 3, k + 4, 70, 71),
            (97, 98, -k, k),
        ];
        for (x0, x1, y0, y1) in rects {
            let (w, h) = ((x1 - x0) as usize, (y1 - y0) as usize);
            let (mut pieces, mut cells) = (Vec::new(), Vec::new());
            round.pieces(x0, x1, y0, y1, &mut pieces, &mut cells);
            let mut seen = vec![false; w * h];
            let mut at = 0;
            for piece in &pieces {
                for j in 0..piece.len {
                    let (cx, cy) = cells[at];
                    at += 1;
                    let (x, y) = (cx as i64 + x0, cy as i64 + y0);
                    assert_eq!(round.index_of(x, y), Some(piece.first + j as u64), "({x}, {y})");
                    assert!(!std::mem::replace(&mut seen[cy as usize * w + cx as usize], true));
                }
            }
            assert_eq!(at, cells.len());
            for y in y0..y1 {
                for x in x0..x1 {
                    let inside = round.index_of(x, y).is_some();
                    assert_eq!(seen[(y - y0) as usize * w + (x - x0) as usize], inside, "({x}, {y})");
                }
            }
            // A thin upright strip is few stretches, not one per cell.
            if (x0, x1) == (97, 98) {
                assert!(pieces.len() < 100, "{}", pieces.len());
            }
        }
    }
}
