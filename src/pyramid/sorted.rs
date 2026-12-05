//! Every weight of a model in order of value, without keeping the weights.
//!
//! The weights are counted into a million narrow ranges of values. A range is so narrow (its
//! ends differ by less than 0.05 %) that the weights in it are spread evenly between the
//! smallest and the largest one found, which gives the weight at any rank at once.

use super::build::Reader;
use anyhow::Result;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Bits of a weight that choose its range: the sign, the exponent and 11 bits of the fraction.
const BITS: u32 = 20;
/// Weights decoded per step.
const CHUNK: u64 = 1 << 20;

/// The range of a value. Ranges are in order of value, negative NaN first and NaN last.
fn bin(v: f32) -> usize {
    let bits = v.to_bits();
    let key = if bits >> 31 == 1 { !bits } else { bits | 0x8000_0000 };
    (key >> (32 - BITS)) as usize
}

struct Bins {
    n: Vec<u64>,
    lo: Vec<f32>,
    hi: Vec<f32>,
}

impl Bins {
    fn new() -> Self {
        let len = 1usize << BITS;
        Self { n: vec![0; len], lo: vec![f32::INFINITY; len], hi: vec![f32::NEG_INFINITY; len] }
    }

    fn add(&mut self, values: &[f32]) {
        for &v in values {
            let b = bin(v);
            self.n[b] += 1;
            if v < self.lo[b] {
                self.lo[b] = v;
            }
            if v > self.hi[b] {
                self.hi[b] = v;
            }
        }
    }

    fn merge(&mut self, other: &Bins) {
        for b in 0..self.n.len() {
            self.n[b] += other.n[b];
            self.lo[b] = self.lo[b].min(other.lo[b]);
            self.hi[b] = self.hi[b].max(other.hi[b]);
        }
    }
}

/// The weights in order of value.
#[derive(Default)]
pub struct Sorted {
    /// Rank of the first weight of each range that holds any, and the number of weights last.
    starts: Vec<u64>,
    lo: Vec<f32>,
    hi: Vec<f32>,
    pub count: u64,
}

impl Sorted {
    /// Sorts the weights of `tensors`, given with their number of weights. `make` opens a
    /// tensor; one that cannot be read is left out. `cancel` is polled between steps.
    pub fn build<'a>(
        tensors: &[(u32, u64)],
        make: &(dyn Fn(u32) -> Result<Reader<'a>> + Sync),
        cancel: &(dyn Fn() -> bool + Sync),
    ) -> Sorted {
        let mut steps: Vec<(u32, u64, usize)> = Vec::new();
        for &(tensor, count) in tensors {
            let mut start = 0;
            while start < count {
                let len = CHUNK.min(count - start);
                steps.push((tensor, start, len as usize));
                start += len;
            }
        }
        let next = AtomicUsize::new(0);
        let total = Mutex::new(Bins::new());
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(1, 16).min(steps.len().max(1));
        std::thread::scope(|scope| {
            for _ in 0..threads {
                scope.spawn(|| {
                    let mut bins = Bins::new();
                    let mut buf = vec![0f32; CHUNK as usize];
                    let mut open: Option<(u32, Option<Reader>)> = None;
                    while !cancel() {
                        let Some(&(tensor, start, len)) = steps.get(next.fetch_add(1, Ordering::Relaxed)) else {
                            break;
                        };
                        if open.as_ref().is_none_or(|(t, _)| *t != tensor) {
                            open = Some((tensor, make(tensor).ok()));
                        }
                        if let Some((_, Some(reader))) = &mut open
                            && reader.read_flat(start, &mut buf[..len]).is_ok()
                        {
                            bins.add(&buf[..len]);
                        }
                    }
                    total.lock().unwrap().merge(&bins);
                });
            }
        });
        let bins = total.into_inner().unwrap();
        let mut sorted = Sorted::default();
        for b in 0..bins.n.len() {
            if bins.n[b] > 0 {
                sorted.starts.push(sorted.count);
                sorted.lo.push(bins.lo[b]);
                sorted.hi.push(bins.hi[b]);
                sorted.count += bins.n[b];
            }
        }
        sorted.starts.push(sorted.count);
        sorted
    }

    /// The weights of rank `start ..`. Ranks past the last weight give NaN.
    pub fn read(&self, start: u64, out: &mut [f32]) {
        let mut b = self.starts.partition_point(|&s| s <= start).saturating_sub(1);
        let mut k = start - self.starts.get(b).copied().unwrap_or(0);
        for o in out {
            while b < self.lo.len() && k >= self.starts[b + 1] - self.starts[b] {
                k = 0;
                b += 1;
            }
            if b >= self.lo.len() {
                *o = f32::NAN;
                continue;
            }
            let (lo, hi, n) = (self.lo[b], self.hi[b], self.starts[b + 1] - self.starts[b]);
            *o = if lo > hi {
                // Only NaN was counted into this range.
                f32::NAN
            } else if n < 2 || lo == hi {
                lo
            } else {
                (lo as f64 + (hi as f64 - lo as f64) * (k as f64 / (n - 1) as f64)) as f32
            };
            k += 1;
        }
    }

    /// The weight of one rank.
    pub fn value(&self, rank: u64) -> Option<f32> {
        let mut out = [0f32];
        (rank < self.count).then(|| {
            self.read(rank, &mut out);
            out[0]
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pyramid::build::test_util::model_from_f32;
    use crate::pyramid::{View, ViewMode};

    #[test]
    fn ranks_are_in_order_and_keep_the_values() {
        let values: Vec<f32> = (0..5000).map(|i| ((i * 7919) % 5000) as f32 / 2500.0 - 1.0).collect();
        let (_file, model) = model_from_f32(&[50, 100], &values);
        let make = |t: u32| Reader::new(&model, View { tensor: t, mode: ViewMode::Scalar, wrap: 0 });
        let sorted = Sorted::build(&[(0, 5000)], &make, &|| false);
        assert_eq!(sorted.count, 5000);
        let mut out = vec![0f32; 5000];
        sorted.read(0, &mut out);
        let mut expect = values.clone();
        expect.sort_by(f32::total_cmp);
        for (a, b) in out.iter().zip(&expect) {
            assert!((a - b).abs() <= b.abs() * 6e-4 + 1e-9, "{a} {b}");
        }
        assert!(out.windows(2).all(|w| w[0] <= w[1]));
        assert_eq!((out[0], out[4999]), (expect[0], expect[4999]));
        // Reading from the middle agrees with reading from the start.
        let mut part = [0f32; 3];
        sorted.read(2500, &mut part);
        assert_eq!(part, out[2500..2503]);
        assert_eq!(sorted.value(4999), Some(expect[4999]));
        assert_eq!(sorted.value(5000), None);
    }
}
