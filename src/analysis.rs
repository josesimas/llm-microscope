//! Figures about one tensor that take a pass over all of its weights: the strength of its rows
//! and columns, its singular values, and a flat map of the rows of an embedding.

use crate::pyramid::build::Reader;
use crate::pyramid::{View, ViewMode};
use crate::source::Model;
use anyhow::{Result, bail};
use rayon::prelude::*;

fn view(tensor: u32) -> View {
    View { tensor, mode: ViewMode::Scalar, wrap: 0 }
}

/// Runs `each(row, weights)` over the rows `rows` of a tensor, in parallel, and folds the
/// results of each thread into one value with `merge`.
fn fold_rows<T: Send>(
    model: &Model,
    tensor: u32,
    rows: &[u64],
    new: impl Fn() -> T + Sync + Send,
    each: impl Fn(&mut T, u64, &[f32]) + Sync + Send,
    merge: impl Fn(T, T) -> T + Sync + Send,
) -> Result<T> {
    let cols = model.tensors[tensor as usize].cols as usize;
    rows.par_iter()
        .try_fold(
            || (None, vec![0f32; cols], new()),
            |(reader, mut buf, mut acc), &r| -> Result<_> {
                let mut reader = match reader {
                    Some(reader) => reader,
                    None => Reader::new(model, view(tensor))?,
                };
                reader.read_flat(r * cols as u64, &mut buf)?;
                each(&mut acc, r, &buf);
                Ok((Some(reader), buf, acc))
            },
        )
        .map(|r| r.map(|(_, _, acc)| acc))
        .try_reduce(&new, |a, b| Ok(merge(a, b)))
}

fn check(model: &Model, tensor: u32) -> Result<(u64, u64)> {
    let Some(meta) = model.tensors.get(tensor as usize) else { bail!("no such tensor") };
    if !meta.drawable() || meta.rows == 0 || meta.cols == 0 || meta.rows * meta.cols != meta.count {
        bail!("{} is not a matrix that can be read", meta.name);
    }
    Ok((meta.rows, meta.cols))
}

/// At most `most` of `0 .. rows`, evenly spread.
fn spread(rows: u64, most: u64) -> Vec<u64> {
    if rows <= most { (0..rows).collect() } else { (0..most).map(|i| i * rows / most).collect() }
}

// ---------------------------------------------------------------------------------------------
// Strength of rows and columns

/// The strength of every row and column of a matrix, and two small pictures of it.
pub struct Structure {
    /// Root mean square of every row and of every column.
    pub row_rms: Vec<f32>,
    pub col_rms: Vec<f32>,
    /// Size of the pictures.
    pub width: usize,
    pub height: usize,
    /// The root mean square of the weights under each cell, rows and columns in their own
    /// order, and with both put in order of strength, strongest first.
    pub plain: Vec<f32>,
    pub sorted: Vec<f32>,
}

/// Where each index goes when `values` are put in order, largest first.
fn ranks(values: &[f64]) -> Vec<u32> {
    let mut order: Vec<u32> = (0..values.len() as u32).collect();
    order.sort_by(|&a, &b| values[b as usize].total_cmp(&values[a as usize]));
    let mut rank = vec![0u32; values.len()];
    for (place, &i) in order.iter().enumerate() {
        rank[i as usize] = place as u32;
    }
    rank
}

/// Reads all of `tensor`, twice. The pictures are at most `size` cells on a side.
pub fn structure(model: &Model, tensor: u32, size: usize) -> Result<Structure> {
    let (rows, cols) = check(model, tensor)?;
    let all: Vec<u64> = (0..rows).collect();
    let (ru, cu) = (rows as usize, cols as usize);
    let sq = |w: &[f32]| w.iter().map(|&v| if v.is_finite() { v as f64 * v as f64 } else { 0.0 }).sum::<f64>();
    let (row_sq, col_sq) = fold_rows(
        model,
        tensor,
        &all,
        || (Vec::<(u64, f64)>::new(), vec![0f64; cu]),
        |(row, col), r, w| {
            row.push((r, sq(w)));
            for (c, &v) in col.iter_mut().zip(w) {
                if v.is_finite() {
                    *c += v as f64 * v as f64;
                }
            }
        },
        |(mut ra, mut ca), (rb, cb)| {
            ra.extend(rb);
            ca.iter_mut().zip(&cb).for_each(|(a, b)| *a += b);
            (ra, ca)
        },
    )?;
    let mut rows_sq = vec![0f64; ru];
    for (r, v) in row_sq {
        rows_sq[r as usize] = v;
    }
    let (row_rank, col_rank) = (ranks(&rows_sq), ranks(&col_sq));
    let (width, height) = (cu.min(size).max(1), ru.min(size).max(1));
    let cell_x = |c: usize| c * width / cu;
    let cell_y = |r: usize| r * height / ru;
    let xs: Vec<(u32, u32)> = (0..cu).map(|c| (cell_x(c) as u32, cell_x(col_rank[c] as usize) as u32)).collect();
    let (plain, sorted) = fold_rows(
        model,
        tensor,
        &all,
        || (vec![0f64; width * height], vec![0f64; width * height]),
        |(plain, sorted), r, w| {
            let py = cell_y(r as usize) * width;
            let sy = cell_y(row_rank[r as usize] as usize) * width;
            for (&v, &(px, sx)) in w.iter().zip(&xs) {
                if v.is_finite() {
                    let v = v as f64 * v as f64;
                    plain[py + px as usize] += v;
                    sorted[sy + sx as usize] += v;
                }
            }
        },
        |(mut pa, mut sa), (pb, sb)| {
            pa.iter_mut().zip(&pb).for_each(|(a, b)| *a += b);
            sa.iter_mut().zip(&sb).for_each(|(a, b)| *a += b);
            (pa, sa)
        },
    )?;
    // Weights per cell: the same for both pictures, since a rank is as good as an index.
    let mut per = vec![0f64; width * height];
    let (mut in_x, mut in_y) = (vec![0f64; width], vec![0f64; height]);
    (0..cu).for_each(|c| in_x[cell_x(c)] += 1.0);
    (0..ru).for_each(|r| in_y[cell_y(r)] += 1.0);
    for y in 0..height {
        for x in 0..width {
            per[y * width + x] = in_x[x] * in_y[y];
        }
    }
    let rms = |sums: Vec<f64>| sums.iter().zip(&per).map(|(s, n)| (s / n.max(1.0)).sqrt() as f32).collect();
    Ok(Structure {
        row_rms: rows_sq.iter().map(|s| (s / cols as f64).sqrt() as f32).collect(),
        col_rms: col_sq.iter().map(|s| (s / rows as f64).sqrt() as f32).collect(),
        width,
        height,
        plain: rms(plain),
        sorted: rms(sorted),
    })
}

// ---------------------------------------------------------------------------------------------
// Singular values

/// The singular values of a matrix, largest first.
pub struct Spectrum {
    pub values: Vec<f32>,
    /// Rows the values were computed from, when that is not all of them.
    pub sampled_rows: Option<u64>,
}

impl Spectrum {
    /// How many directions carry the matrix: the exponential of the entropy of the shares of
    /// the squared singular values. A matrix that uses `k` directions equally gives `k`.
    pub fn effective_rank(&self) -> f32 {
        let total: f64 = self.values.iter().map(|&v| v as f64 * v as f64).sum();
        if total <= 0.0 {
            return 0.0;
        }
        let entropy: f64 =
            self.values.iter().map(|&v| v as f64 * v as f64 / total).filter(|&p| p > 0.0).map(|p| -p * p.ln()).sum();
        entropy.exp() as f32
    }

    /// How many of the largest singular values hold `share` of the squared total.
    pub fn count_for(&self, share: f64) -> usize {
        let total: f64 = self.values.iter().map(|&v| v as f64 * v as f64).sum();
        let mut sum = 0.0;
        for (i, &v) in self.values.iter().enumerate() {
            sum += v as f64 * v as f64;
            if sum >= share * total {
                return i + 1;
            }
        }
        self.values.len()
    }
}

/// `count` vectors of `len` laid end to end: the symmetric matrix of all their dot products.
fn gram(vectors: &[f32], len: usize) -> Vec<f64> {
    let n = vectors.len() / len.max(1);
    let mut g = vec![0f64; n * n];
    g.par_chunks_mut(n.max(1)).enumerate().for_each(|(i, row)| {
        let a = &vectors[i * len..(i + 1) * len];
        for (j, out) in row.iter_mut().enumerate().take(i + 1) {
            let b = &vectors[j * len..(j + 1) * len];
            // In pieces, so that the sum does not lose the small terms.
            *out = a
                .chunks(256)
                .zip(b.chunks(256))
                .map(|(a, b)| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>() as f64)
                .sum();
        }
    });
    for i in 0..n {
        for j in i + 1..n {
            g[i * n + j] = g[j * n + i];
        }
    }
    g
}

/// The eigenvalues of the symmetric `n × n` matrix `a`, in no particular order.
pub fn symmetric_eigenvalues(mut a: Vec<f64>, n: usize) -> Vec<f64> {
    if n == 0 {
        return Vec::new();
    }
    // Householder reflections bring the matrix to three diagonals: `d` and, beside it, `e`.
    let mut e = vec![0f64; n];
    for k in 0..n.saturating_sub(2) {
        let m = n - k - 1;
        let mut v: Vec<f64> = (k + 1..n).map(|i| a[i * n + k]).collect();
        let size = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        let alpha = if v[0] > 0.0 { -size } else { size };
        e[k] = alpha;
        if size == 0.0 {
            continue;
        }
        v[0] -= alpha;
        let len = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if len == 0.0 {
            continue;
        }
        v.iter_mut().for_each(|x| *x /= len);
        let rest = &mut a[(k + 1) * n..];
        let p: Vec<f64> =
            rest.par_chunks(n).map(|row| row[k + 1..].iter().zip(&v).map(|(x, y)| x * y).sum::<f64>()).collect();
        let along: f64 = p.iter().zip(&v).map(|(x, y)| x * y).sum();
        let w: Vec<f64> = p.iter().zip(&v).map(|(p, v)| p - along * v).collect();
        rest.par_chunks_mut(n).enumerate().for_each(|(i, row)| {
            let (vi, wi) = (v[i], w[i]);
            for j in 0..m {
                row[k + 1 + j] -= 2.0 * (vi * w[j] + wi * v[j]);
            }
        });
    }
    if n >= 2 {
        e[n - 2] = a[(n - 1) * n + n - 2];
    }
    let mut d: Vec<f64> = (0..n).map(|i| a[i * n + i]).collect();
    drop(a);

    // The QL method with implicit shifts turns the three diagonals into the eigenvalues.
    for l in 0..n {
        for _ in 0..80 {
            let mut m = l;
            while m + 1 < n {
                let scale = d[m].abs() + d[m + 1].abs();
                if e[m].abs() <= f64::EPSILON * scale {
                    break;
                }
                m += 1;
            }
            if m == l {
                break;
            }
            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let mut r = g.hypot(1.0);
            g = d[m] - d[l] + e[l] / (g + r.copysign(g));
            let (mut s, mut c, mut p) = (1.0f64, 1.0f64, 0.0f64);
            let mut stopped = false;
            for i in (l..m).rev() {
                let f = s * e[i];
                let b = c * e[i];
                r = f.hypot(g);
                e[i + 1] = r;
                if r == 0.0 {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    stopped = true;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
            }
            if stopped {
                continue;
            }
            d[l] -= p;
            e[l] = g;
            e[m] = 0.0;
        }
    }
    d
}

/// The singular values of a `rows × cols` matrix given row by row, largest first.
pub fn singular_values(matrix: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    if rows == 0 || cols == 0 {
        return Vec::new();
    }
    // They are the square roots of the eigenvalues of the dot products of the rows with each
    // other, or of the columns, whichever are fewer.
    let g = if rows <= cols {
        gram(matrix, cols)
    } else {
        let mut turned = vec![0f32; matrix.len()];
        turned.par_chunks_mut(rows).enumerate().for_each(|(c, column)| {
            for (r, v) in column.iter_mut().enumerate() {
                *v = matrix[r * cols + c];
            }
        });
        gram(&turned, rows)
    };
    let mut values: Vec<f32> =
        symmetric_eigenvalues(g, rows.min(cols)).into_iter().map(|v| v.max(0.0).sqrt() as f32).collect();
    values.sort_by(|a, b| b.total_cmp(a));
    values
}

/// Rows read for the singular values of a matrix with many more rows than columns.
const SPECTRUM_ROWS: u64 = 16_384;

fn load(model: &Model, tensor: u32, rows: &[u64]) -> Result<Vec<f32>> {
    let cols = model.tensors[tensor as usize].cols as usize;
    let mut matrix = vec![0f32; rows.len() * cols];
    matrix.par_chunks_mut(cols).zip(rows).try_for_each_init(
        || Reader::new(model, view(tensor)),
        |reader, (out, &r)| -> Result<()> {
            let reader = reader.as_mut().map_err(|e| anyhow::anyhow!("{e:#}"))?;
            reader.read_flat(r * cols as u64, out)?;
            out.iter_mut().filter(|v| !v.is_finite()).for_each(|v| *v = 0.0);
            Ok(())
        },
    )?;
    Ok(matrix)
}

/// The singular values of a tensor. A matrix much taller than wide is sampled: evenly spread
/// rows, with the values scaled up to stand for all of them.
pub fn spectrum(model: &Model, tensor: u32) -> Result<Spectrum> {
    let (rows, cols) = check(model, tensor)?;
    if rows.min(cols) > 8192 {
        bail!("too large: {rows} × {cols}");
    }
    let most = SPECTRUM_ROWS.max(4 * cols);
    let picked = spread(rows, most);
    let matrix = load(model, tensor, &picked)?;
    let mut values = singular_values(&matrix, picked.len(), cols as usize);
    let sampled = (picked.len() as u64) < rows;
    if sampled {
        let scale = (rows as f64 / picked.len() as f64).sqrt() as f32;
        values.iter_mut().for_each(|v| *v *= scale);
    }
    Ok(Spectrum { values, sampled_rows: sampled.then_some(picked.len() as u64) })
}

// ---------------------------------------------------------------------------------------------
// A flat map of the rows of an embedding

/// Every row of a matrix as a point on a plane: its position along the two directions in
/// which the rows differ most.
pub struct RowMap {
    pub points: Vec<[f32; 2]>,
    /// The share of the differences between rows that each of the two directions holds.
    pub explained: [f32; 2],
}

/// Rows the two directions are found from.
const MAP_ROWS: u64 = 12_288;

/// The largest eigenvalue of the symmetric `n × n` matrix `g` and its direction, leaving out
/// the directions in `without`.
fn strongest(g: &[f64], n: usize, without: &[Vec<f64>]) -> (f64, Vec<f64>) {
    let mut v: Vec<f64> = (0..n).map(|i| ((i * 2_654_435_761) % 1000) as f64 / 1000.0 - 0.5).collect();
    let mut value = 0.0;
    for _ in 0..300 {
        for w in without {
            let along: f64 = v.iter().zip(w).map(|(a, b)| a * b).sum();
            v.iter_mut().zip(w).for_each(|(a, b)| *a -= along * b);
        }
        let next: Vec<f64> = g.par_chunks(n).map(|row| row.iter().zip(&v).map(|(a, b)| a * b).sum()).collect();
        let size = next.iter().map(|x| x * x).sum::<f64>().sqrt();
        if size == 0.0 {
            return (0.0, v);
        }
        let moved: f64 = next.iter().zip(&v).map(|(a, b)| (a / size - b).powi(2)).sum();
        v = next.into_iter().map(|x| x / size).collect();
        value = size;
        if moved < 1e-14 {
            break;
        }
    }
    (value, v)
}

pub fn row_map(model: &Model, tensor: u32) -> Result<RowMap> {
    let (rows, cols) = check(model, tensor)?;
    let cu = cols as usize;
    if cols > 8192 {
        bail!("too wide: {cols} columns");
    }
    let picked = spread(rows, MAP_ROWS);
    let mut sample = load(model, tensor, &picked)?;
    let mut mean = vec![0f64; cu];
    for row in sample.chunks_exact(cu) {
        mean.iter_mut().zip(row).for_each(|(m, &v)| *m += v as f64);
    }
    mean.iter_mut().for_each(|m| *m /= picked.len() as f64);
    sample.par_chunks_mut(cu).for_each(|row| row.iter_mut().zip(&mean).for_each(|(v, m)| *v -= *m as f32));
    // Dot products of the columns with each other: how the features vary together.
    let mut turned = vec![0f32; sample.len()];
    let n = picked.len();
    turned.par_chunks_mut(n).enumerate().for_each(|(c, column)| {
        for (r, v) in column.iter_mut().enumerate() {
            *v = sample[r * cu + c];
        }
    });
    drop(sample);
    let g = gram(&turned, n);
    drop(turned);
    let total: f64 = (0..cu).map(|i| g[i * cu + i]).sum();
    let (first_value, first) = strongest(&g, cu, &[]);
    let (second_value, second) = strongest(&g, cu, std::slice::from_ref(&first));
    let all: Vec<u64> = (0..rows).collect();
    let mut found = fold_rows(
        model,
        tensor,
        &all,
        Vec::<(u64, [f32; 2])>::new,
        |out, r, w| {
            let along =
                |d: &[f64]| w.iter().zip(d).zip(&mean).map(|((&v, d), m)| (v as f64 - m) * d).sum::<f64>() as f32;
            out.push((r, [along(&first), along(&second)]));
        },
        |mut a, b| {
            a.extend(b);
            a
        },
    )?;
    found.sort_by_key(|f| f.0);
    let share = |v: f64| if total > 0.0 { (v / total) as f32 } else { 0.0 };
    Ok(RowMap {
        points: found.into_iter().map(|f| f.1).collect(),
        explained: [share(first_value), share(second_value)],
    })
}

/// The `count` rows of a matrix that point most nearly the same way as row `row`, with the
/// cosine of the angle between them, nearest first. The row itself is left out.
pub fn nearest_rows(model: &Model, tensor: u32, row: u64, count: usize) -> Result<Vec<(u64, f32)>> {
    let (rows, cols) = check(model, tensor)?;
    if row >= rows {
        bail!("row {row} of {rows}");
    }
    let target = load(model, tensor, &[row])?;
    let size = target.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-30);
    let all: Vec<u64> = (0..rows).collect();
    let mut found = fold_rows(
        model,
        tensor,
        &all,
        Vec::<(u64, f32)>::new,
        |out, r, w| {
            let dot: f32 = w.iter().zip(&target).map(|(a, b)| a * b).sum();
            let len = w.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-30);
            out.push((r, dot / (len * size)));
            // Keep the list short as it grows.
            if out.len() > 4 * count.max(8) {
                out.sort_by(|a, b| b.1.total_cmp(&a.1));
                out.truncate(count + 1);
            }
        },
        |mut a, b| {
            a.extend(b);
            a
        },
    )?;
    let _ = cols;
    found.retain(|f| f.0 != row);
    found.sort_by(|a, b| b.1.total_cmp(&a.1));
    found.truncate(count);
    Ok(found)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pyramid::build::test_util::model_from_f32;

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

    #[test]
    fn eigenvalues_of_known_matrices() {
        let mut v = symmetric_eigenvalues(vec![2.0, 1.0, 1.0, 2.0], 2);
        v.sort_by(f64::total_cmp);
        assert!((v[0] - 1.0).abs() < 1e-12 && (v[1] - 3.0).abs() < 1e-12);

        // A random symmetric matrix: the eigenvalues add up to the diagonal, and their squares
        // to the squares of all entries.
        let n = 40;
        let r = pseudo(n * n);
        let mut a = vec![0f64; n * n];
        for i in 0..n {
            for j in 0..=i {
                a[i * n + j] = r[i * n + j] as f64;
                a[j * n + i] = r[i * n + j] as f64;
            }
        }
        let trace: f64 = (0..n).map(|i| a[i * n + i]).sum();
        let squares: f64 = a.iter().map(|x| x * x).sum();
        let v = symmetric_eigenvalues(a, n);
        assert!((v.iter().sum::<f64>() - trace).abs() < 1e-9);
        assert!((v.iter().map(|x| x * x).sum::<f64>() - squares).abs() < 1e-9);
    }

    #[test]
    fn singular_values_of_known_matrices() {
        // Two rows at right angles, of lengths 5 and 2, in a wide and in a tall matrix.
        let wide = [3.0, 4.0, 0.0, 0.0, 0.0, 2.0];
        let v = singular_values(&wide, 2, 3);
        assert!((v[0] - 5.0).abs() < 1e-5 && (v[1] - 2.0).abs() < 1e-5, "{v:?}");
        let tall = [3.0, 0.0, 4.0, 0.0, 0.0, 2.0];
        let v = singular_values(&tall, 3, 2);
        assert!((v[0] - 5.0).abs() < 1e-5 && (v[1] - 2.0).abs() < 1e-5, "{v:?}");
        // One direction only: every row a multiple of the same vector.
        let one: Vec<f32> = (0..6).flat_map(|r| (0..5).map(move |c| (r + 1) as f32 * (c as f32 - 2.0))).collect();
        let s = Spectrum { values: singular_values(&one, 6, 5), sampled_rows: None };
        assert!(s.values[1] < s.values[0] * 1e-3);
        assert!((s.effective_rank() - 1.0).abs() < 1e-3);
        assert_eq!(s.count_for(0.9), 1);
    }

    #[test]
    fn strength_of_rows_and_columns() {
        // Row r is r + 1 everywhere, except that column 2 is doubled.
        let values: Vec<f32> =
            (0..6).flat_map(|r| (0..4).map(move |c| (r + 1) as f32 * if c == 2 { 2.0 } else { 1.0 })).collect();
        let (_tmp, model) = model_from_f32(&[6, 4], &values);
        let s = structure(&model, 0, 64).unwrap();
        assert_eq!((s.width, s.height), (4, 6));
        assert!(s.row_rms.windows(2).all(|w| w[0] < w[1]));
        assert!(s.col_rms[2] > s.col_rms[0] * 1.9 && s.col_rms[0] == s.col_rms[3]);
        // In their own order the picture is the matrix; sorted, the strongest corner is first.
        assert_eq!(s.plain[2], 2.0);
        assert_eq!(s.sorted[0], 12.0);
        assert_eq!(*s.sorted.last().unwrap(), 1.0);
        let spec = spectrum(&model, 0).unwrap();
        assert!(spec.sampled_rows.is_none() && spec.values[1] < spec.values[0] * 1e-3);
    }

    #[test]
    fn rows_on_a_plane_and_their_neighbours() {
        // Rows along two directions: a strong one and a weak one.
        let mut values = Vec::new();
        for r in 0..50 {
            let (a, b) = ((r % 10) as f32 - 4.5, (r / 10) as f32 - 2.0);
            values.extend([a * 3.0, b * 0.5, a * 3.0, 0.0]);
        }
        let (_tmp, model) = model_from_f32(&[50, 4], &values);
        let map = row_map(&model, 0).unwrap();
        assert_eq!(map.points.len(), 50);
        assert!(map.explained[0] > 0.9 && map.explained[0] + map.explained[1] > 0.999);
        // The first direction separates rows by `a`, the second by `b`.
        assert!((map.points[0][0] - map.points[10][0]).abs() < 1e-3);
        assert!((map.points[0][0] - map.points[9][0]).abs() > 10.0);
        assert!((map.points[0][1] - map.points[40][1]).abs() > 0.5);
        let near = nearest_rows(&model, 0, 0, 3).unwrap();
        assert_eq!(near.len(), 3);
        assert!(near.iter().all(|n| n.0 != 0) && near[0].1 >= near[2].1 && near[0].1 > 0.99);
    }
}
