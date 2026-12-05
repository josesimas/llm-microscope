//! The tile store: an in-memory cache fed by worker threads, plus a background thread that
//! builds the stored pyramid levels of each tensor.
//!
//! The caller (the UI) never touches the model file. Each frame it calls [`TileStore::get`]
//! for the tiles it wants to draw and [`TileStore::set_wanted`] with those it is missing.

use super::build::{Activations, Reader, Reference, build_direct, build_preview, build_pyramid};
use super::disk::{self, PyramidFile};
use super::stats::{TensorStats, sample_stats_with};
use super::tile::{Geom, STORED_LEVEL, Tile, TileKey, View, ViewMode};
use crate::source::Model;
use anyhow::{Context, Result};
use lru::LruCache;
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

/// Memory budget for cached tiles.
const TILE_BUDGET_BYTES: usize = 1536 * 1024 * 1024;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BuildState {
    Pending,
    Building,
    Built,
    Failed,
}

enum ViewState {
    Building,
    /// `None` when the view is too small to have stored levels.
    Built(Option<Arc<PyramidFile>>),
    Failed,
}

#[derive(Default)]
struct Shared {
    /// Tiles the UI is waiting for, most important first.
    wanted: Vec<TileKey>,
    /// Views on screen whose pyramids should be built before others.
    wanted_views: Vec<View>,
    inflight: HashSet<TileKey>,
    failed: HashSet<TileKey>,
    views: HashMap<View, ViewState>,
    stats: HashMap<View, Arc<TensorStats>>,
    stats_inflight: HashSet<View>,
    /// Next tensor the background builder will look at.
    background_cursor: usize,
}

struct TileCache {
    lru: LruCache<TileKey, Arc<Tile>>,
    bytes: usize,
}

struct Inner {
    model: Arc<Model>,
    reference: Option<Reference>,
    activations: Mutex<Option<Arc<Activations>>>,
    cache_dir: PathBuf,
    /// Cache directory of the reference model; part of the identity of difference pyramids.
    reference_dir: PathBuf,
    shared: Mutex<Shared>,
    wake: Condvar,
    tiles: Mutex<TileCache>,
    shutdown: AtomicBool,
    background: AtomicBool,
    built: AtomicU64,
    stats_done: AtomicU64,
    stats_version: AtomicU64,
    drawable: u64,
    started: std::time::Instant,
    repaint: Box<dyn Fn() + Send + Sync>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Progress {
    /// Tensors that can be drawn.
    pub total: u64,
    /// Tensors whose sampled statistics are ready.
    pub stats_done: u64,
    /// Tensors whose pyramid is built or loaded from the cache.
    pub built: u64,
}

pub struct TileStore {
    inner: Arc<Inner>,
}

/// The view whose statistics colour `view`: RGB channels share those of the plain values.
fn stats_key(view: View) -> View {
    let mode = if matches!(view.mode, ViewMode::Rgb(_)) { ViewMode::Scalar } else { view.mode };
    View { tensor: view.tensor, mode }
}

impl TileStore {
    /// Starts the worker threads. `cache_root` is the directory shared by all models;
    /// `repaint` is called from worker threads whenever new data is ready.
    pub fn new(model: Arc<Model>, cache_root: PathBuf, repaint: Box<dyn Fn() + Send + Sync>) -> Self {
        Self::with_reference(model, None, cache_root, repaint)
    }

    /// As [`TileStore::new`], with a second model that [`ViewMode::Diff`] views subtract.
    pub fn with_reference(
        model: Arc<Model>,
        reference: Option<Arc<Model>>,
        cache_root: PathBuf,
        repaint: Box<dyn Fn() + Send + Sync>,
    ) -> Self {
        let drawable = model.tensors.iter().filter(|t| t.drawable()).count() as u64;
        let cache_dir = disk::model_cache_dir(&cache_root, &model);
        let reference_dir = reference.as_ref().map(|r| disk::model_cache_dir(&cache_root, r)).unwrap_or_default();
        let reference = reference.map(|r| Reference::new(&model, r));
        let inner = Arc::new(Inner {
            model,
            reference,
            activations: Mutex::new(None),
            cache_dir,
            reference_dir,
            shared: Mutex::new(Shared::default()),
            wake: Condvar::new(),
            tiles: Mutex::new(TileCache { lru: LruCache::unbounded(), bytes: 0 }),
            shutdown: AtomicBool::new(false),
            background: AtomicBool::new(true),
            built: AtomicU64::new(0),
            stats_done: AtomicU64::new(0),
            stats_version: AtomicU64::new(0),
            drawable,
            started: std::time::Instant::now(),
            repaint,
        });
        let workers = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).saturating_sub(2).clamp(2, 12);
        for i in 0..workers {
            let inner = inner.clone();
            std::thread::Builder::new()
                .name(format!("tile-worker-{i}"))
                .spawn(move || inner.worker_loop())
                .expect("cannot start worker thread");
        }
        let b = inner.clone();
        std::thread::Builder::new()
            .name("pyramid-builder".into())
            .spawn(move || b.builder_loop())
            .expect("cannot start builder thread");
        Self { inner }
    }

    pub fn model(&self) -> &Arc<Model> {
        &self.inner.model
    }

    /// A cached tile, if present. Never blocks on I/O.
    pub fn get(&self, key: TileKey) -> Option<Arc<Tile>> {
        self.inner.tiles.lock().unwrap().lru.get(&key).cloned()
    }

    /// True when computing this tile failed; it will not be retried.
    pub fn failed(&self, key: TileKey) -> bool {
        self.inner.shared.lock().unwrap().failed.contains(&key)
    }

    /// Replaces the list of tiles to compute (most important first) and the views whose
    /// pyramids should be built first.
    pub fn set_wanted(&self, tiles: Vec<TileKey>, views: Vec<View>) {
        let mut s = self.inner.shared.lock().unwrap();
        let wake = !tiles.is_empty() || !views.is_empty();
        s.wanted = tiles;
        s.wanted_views = views;
        drop(s);
        if wake {
            self.inner.wake.notify_all();
        }
    }

    /// The model that difference views subtract, with the pairing of its tensors.
    pub fn reference(&self) -> Option<&Reference> {
        self.inner.reference.as_ref()
    }

    /// Replaces the activations that [`ViewMode::Contrib`] views multiply the weights by.
    /// Tiles and statistics of earlier activations are dropped.
    pub fn set_activations(&self, activations: Option<Arc<Activations>>) {
        let epoch = activations.as_ref().map(|a| a.epoch);
        *self.inner.activations.lock().unwrap() = activations;
        let old = |mode: ViewMode| matches!(mode, ViewMode::Contrib(e) if Some(e) != epoch);
        let mut s = self.inner.shared.lock().unwrap();
        s.stats.retain(|v, _| !old(v.mode));
        s.failed.retain(|k| !old(k.view.mode));
        drop(s);
        let mut c = self.inner.tiles.lock().unwrap();
        let stale: Vec<TileKey> = c.lru.iter().filter(|(k, _)| old(k.view.mode)).map(|(k, _)| *k).collect();
        for k in stale {
            if let Some(t) = c.lru.pop(&k) {
                c.bytes -= t.bytes();
            }
        }
    }

    pub fn activations(&self) -> Option<Arc<Activations>> {
        self.inner.activations.lock().unwrap().clone()
    }

    /// Statistics of what `mode` shows of a tensor.
    pub fn stats(&self, tensor: u32, mode: ViewMode) -> Option<Arc<TensorStats>> {
        self.inner.shared.lock().unwrap().stats.get(&stats_key(View { tensor, mode })).cloned()
    }

    /// Changes whenever the statistics of any tensor change.
    pub fn stats_version(&self) -> u64 {
        self.inner.stats_version.load(Ordering::Relaxed)
    }

    pub fn build_state(&self, view: View) -> BuildState {
        match self.inner.shared.lock().unwrap().views.get(&view) {
            None => BuildState::Pending,
            Some(ViewState::Building) => BuildState::Building,
            Some(ViewState::Built(_)) => BuildState::Built,
            Some(ViewState::Failed) => BuildState::Failed,
        }
    }

    pub fn progress(&self) -> Progress {
        Progress {
            total: self.inner.drawable,
            stats_done: self.inner.stats_done.load(Ordering::Relaxed),
            built: self.inner.built.load(Ordering::Relaxed),
        }
    }

    /// Whether pyramids of tensors that are not on screen are built in the background.
    pub fn background(&self) -> bool {
        self.inner.background.load(Ordering::Relaxed)
    }

    pub fn set_background(&self, on: bool) {
        self.inner.background.store(on, Ordering::Relaxed);
        self.inner.wake.notify_all();
    }

    pub fn cache_dir(&self) -> &PathBuf {
        &self.inner.cache_dir
    }

    /// Bytes of tile data currently held in memory.
    pub fn memory_bytes(&self) -> usize {
        self.inner.tiles.lock().unwrap().bytes
    }
}

impl Drop for TileStore {
    fn drop(&mut self) {
        self.inner.shutdown.store(true, Ordering::Relaxed);
        self.inner.wake.notify_all();
    }
}

impl Inner {
    fn stopping(&self) -> bool {
        self.shutdown.load(Ordering::Relaxed)
    }

    fn cached(&self, key: &TileKey) -> bool {
        self.tiles.lock().unwrap().lru.contains(key)
    }

    fn insert_tile(&self, key: TileKey, tile: Tile) {
        let mut c = self.tiles.lock().unwrap();
        c.bytes += tile.bytes();
        if let Some(old) = c.lru.put(key, Arc::new(tile)) {
            c.bytes -= old.bytes();
        }
        while c.bytes > TILE_BUDGET_BYTES {
            match c.lru.pop_lru() {
                Some((_, t)) => c.bytes -= t.bytes(),
                None => break,
            }
        }
    }

    fn worker_loop(&self) {
        loop {
            let key = {
                let mut s = self.shared.lock().unwrap();
                loop {
                    if self.stopping() {
                        return;
                    }
                    let next = s
                        .wanted
                        .iter()
                        .find(|k| !s.inflight.contains(k) && !s.failed.contains(k) && !self.cached(k))
                        .copied();
                    if let Some(k) = next {
                        s.inflight.insert(k);
                        break k;
                    }
                    s = self.wake.wait(s).unwrap();
                }
            };
            // Activations replaced since the tile was asked for: nobody wants it any more.
            if self.outdated(key.view) {
                self.shared.lock().unwrap().inflight.remove(&key);
                continue;
            }
            self.ensure_stats(stats_key(key.view));
            let result = self.compute(key);
            let mut s = self.shared.lock().unwrap();
            s.inflight.remove(&key);
            if result.is_err() && self.outdated(key.view) {
                continue;
            }
            match result {
                Ok(Some(tile)) => {
                    // A preview that finished after the real pyramid arrived is stale.
                    let stale = tile.preview && matches!(s.views.get(&key.view), Some(ViewState::Built(_)));
                    drop(s);
                    if !stale {
                        self.insert_tile(key, tile);
                    }
                }
                Ok(None) => {
                    s.failed.insert(key);
                }
                Err(e) => {
                    log::warn!("tile {key:?} failed: {e:#}");
                    s.failed.insert(key);
                }
            }
            (self.repaint)();
        }
    }

    /// True for a contribution view of activations that are no longer the current ones.
    fn outdated(&self, view: View) -> bool {
        let ViewMode::Contrib(epoch) = view.mode else { return false };
        self.activations.lock().unwrap().as_ref().is_none_or(|a| a.epoch != epoch)
    }

    fn reader(&self, view: View) -> Result<Reader<'_>> {
        if let ViewMode::Contrib(epoch) = view.mode {
            let current = self.activations.lock().unwrap().clone().filter(|a| a.epoch == epoch);
            let scale = current
                .and_then(|a| a.scales.get(view.tensor as usize).cloned().flatten())
                .context("no activations for this tensor")?;
            return Reader::with_scale(&self.model, view, scale);
        }
        Reader::with_reference(&self.model, self.reference.as_ref(), view)
    }

    fn compute(&self, key: TileKey) -> Result<Option<Tile>> {
        if key.level >= STORED_LEVEL {
            let pyramid = match self.shared.lock().unwrap().views.get(&key.view) {
                Some(ViewState::Built(Some(p))) => Some(p.clone()),
                _ => None,
            };
            if let Some(p) = pyramid {
                return p.read_tile(key.level, key.tx, key.ty);
            }
            let mut reader = self.reader(key.view)?;
            return build_preview(&mut reader, key.level, key.tx, key.ty);
        }
        let mut reader = self.reader(key.view)?;
        build_direct(&mut reader, key.level, key.tx, key.ty)
    }

    /// Computes sampled statistics unless they exist or another thread is on it.
    fn ensure_stats(&self, key: View) {
        {
            let mut s = self.shared.lock().unwrap();
            if s.stats.contains_key(&key) || !s.stats_inflight.insert(key) {
                return;
            }
        }
        let stats = self.reader(key).and_then(|r| sample_stats_with(r, key.tensor)).unwrap_or_else(|e| {
            if !self.outdated(key) {
                log::warn!("statistics for tensor {} failed: {e:#}", key.tensor);
            }
            TensorStats::default()
        });
        let mut s = self.shared.lock().unwrap();
        s.stats_inflight.remove(&key);
        // A finished build may have stored exact statistics meanwhile; keep those.
        s.stats.entry(key).or_insert_with(|| Arc::new(stats));
        self.stats_version.fetch_add(1, Ordering::Relaxed);
        if key.mode == ViewMode::Scalar {
            self.stats_done.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn builder_loop(&self) {
        // First pass: sampled statistics for every tensor, so that everything can be drawn.
        let drawable: Vec<u32> =
            (0..self.model.tensors.len() as u32).filter(|&i| self.model.tensors[i as usize].drawable()).collect();
        drawable.par_iter().for_each(|&t| {
            if !self.stopping() {
                self.ensure_stats(View { tensor: t, mode: ViewMode::Scalar });
                (self.repaint)();
            }
        });
        log::info!(
            "sampled statistics of {} tensors after {:.1} s",
            drawable.len(),
            self.started.elapsed().as_secs_f32()
        );

        loop {
            let view = {
                let mut s = self.shared.lock().unwrap();
                loop {
                    if self.stopping() {
                        return;
                    }
                    if let Some(v) = self.next_view(&mut s) {
                        s.views.insert(v, ViewState::Building);
                        break v;
                    }
                    s = self.wake.wait_timeout(s, Duration::from_millis(500)).unwrap().0;
                }
            };
            let result = self.load_or_build(view);
            if self.stopping() {
                return;
            }
            self.ensure_stats(stats_key(view));
            let mut s = self.shared.lock().unwrap();
            match result {
                Ok(pyramid) => {
                    // RGB channels share the scalar view's statistics.
                    if let (Some(p), false) = (&pyramid, matches!(view.mode, ViewMode::Rgb(_))) {
                        let key = stats_key(view);
                        if let Some(old) = s.stats.get(&key) {
                            let exact = old.with_exact(p.top, p.first_level, &p.levels);
                            s.stats.insert(key, Arc::new(exact));
                            self.stats_version.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    s.views.insert(view, ViewState::Built(pyramid));
                }
                Err(e) => {
                    log::warn!("building the pyramid of tensor {} failed: {e:#}", view.tensor);
                    s.views.insert(view, ViewState::Failed);
                }
            }
            if view.mode == ViewMode::Scalar {
                let built = self.built.fetch_add(1, Ordering::Relaxed) + 1;
                if built == self.drawable {
                    log::info!("all {built} tensor pyramids ready after {:.1} s", self.started.elapsed().as_secs_f32());
                }
            }
            drop(s);
            // Drop the sampled tiles of this view so that they are replaced by exact ones.
            let mut c = self.tiles.lock().unwrap();
            let stale: Vec<TileKey> =
                c.lru.iter().filter(|(k, t)| k.view == view && t.preview).map(|(k, _)| *k).collect();
            for k in stale {
                if let Some(t) = c.lru.pop(&k) {
                    c.bytes -= t.bytes();
                }
            }
            drop(c);
            (self.repaint)();
        }
    }

    /// Picks the next view to build: one that is on screen, else the next tensor in file order.
    fn next_view(&self, s: &mut Shared) -> Option<View> {
        // Contributions change with every token, so their coarse levels stay sampled previews.
        let stored = |v: &&View| !matches!(v.mode, ViewMode::Contrib(_));
        if let Some(v) = s.wanted_views.iter().filter(stored).find(|v| !s.views.contains_key(v)) {
            return Some(*v);
        }
        if !self.background.load(Ordering::Relaxed) {
            return None;
        }
        while s.background_cursor < self.model.tensors.len() {
            let i = s.background_cursor;
            s.background_cursor += 1;
            let v = View { tensor: i as u32, mode: ViewMode::Scalar };
            if self.model.tensors[i].drawable() && !s.views.contains_key(&v) {
                return Some(v);
            }
        }
        None
    }

    fn load_or_build(&self, view: View) -> Result<Option<Arc<PyramidFile>>> {
        let meta = &self.model.tensors[view.tensor as usize];
        let geom = Geom::new(meta, view.mode);
        if geom.is_empty() || geom.max_level() < STORED_LEVEL {
            return Ok(None);
        }
        let minus = match (view.mode, &self.reference) {
            (ViewMode::Diff, Some(r)) => r.meta(view.tensor).map(|other| (self.reference_dir.as_path(), other)),
            _ => None,
        };
        let path = disk::pyramid_path(&self.cache_dir, meta, view.mode, minus);
        if path.exists() {
            match PyramidFile::open(&path) {
                Ok(p) => return Ok(Some(Arc::new(p))),
                Err(e) => log::warn!("ignoring unreadable cache file {}: {e:#}", path.display()),
            }
        }
        let cancel = || self.stopping();
        let Some(built) = build_pyramid(&self.model, self.reference.as_ref(), view, &cancel)? else { return Ok(None) };
        disk::write(&path, &built)?;
        Ok(Some(Arc::new(PyramidFile::open(&path)?)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pyramid::build::test_util::model_from_f32;
    use std::time::Instant;

    fn wait_for<T>(mut f: impl FnMut() -> Option<T>) -> T {
        let start = Instant::now();
        loop {
            if let Some(v) = f() {
                return v;
            }
            assert!(start.elapsed() < Duration::from_secs(30), "timed out");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn serves_tiles_builds_pyramid_and_reuses_cache() {
        let values: Vec<f32> = (0..500 * 400).map(|i| ((i * 13) % 101) as f32 / 50.0 - 1.0).collect();
        let (_tmp, model) = model_from_f32(&[500, 400], &values);
        let model = Arc::new(model);
        let cache = tempfile::tempdir().unwrap();
        let view = View { tensor: 0, mode: ViewMode::Scalar };

        let store = TileStore::new(model.clone(), cache.path().to_owned(), Box::new(|| {}));
        let k0 = TileKey { view, level: 0, tx: 1, ty: 1 };
        let top = TileKey { view, level: 9, tx: 0, ty: 0 };
        assert!(store.get(k0).is_none());
        store.set_wanted(vec![k0, top], vec![view]);
        let t0 = wait_for(|| store.get(k0));
        assert_eq!(t0.texel(0, 0).mean, values[256 * 400 + 256]);

        wait_for(|| (store.build_state(view) == BuildState::Built).then_some(()));
        // The exact top tile replaces any preview.
        let exact = wait_for(|| {
            store.set_wanted(vec![top], vec![view]);
            store.get(top).filter(|t| !t.preview)
        });
        assert_eq!(exact.texel(0, 0).n, 500 * 400);
        let stats = store.stats(0, ViewMode::Scalar).unwrap();
        assert!(stats.exact);
        assert_eq!(stats.min, -1.0);
        assert_eq!(store.progress().built, 1);
        let dir = store.cache_dir().clone();
        drop(store);
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);

        // A second store finds the cache file.
        let store = TileStore::new(model, cache.path().to_owned(), Box::new(|| {}));
        wait_for(|| (store.build_state(view) == BuildState::Built).then_some(()));
        store.set_wanted(vec![top], vec![]);
        let again = wait_for(|| store.get(top).filter(|t| !t.preview));
        assert_eq!(*again, *exact);
    }

    #[test]
    fn difference_views_subtract_the_reference() {
        let n = 300 * 200;
        let a: Vec<f32> = (0..n).map(|i| ((i * 7) % 31) as f32 / 10.0).collect();
        let b: Vec<f32> = a.iter().enumerate().map(|(i, v)| if i / 200 == 5 { v - 2.0 } else { *v }).collect();
        let (_ta, ma) = model_from_f32(&[300, 200], &a);
        let (_tb, mb) = model_from_f32(&[300, 200], &b);
        let cache = tempfile::tempdir().unwrap();
        let store =
            TileStore::with_reference(Arc::new(ma), Some(Arc::new(mb)), cache.path().to_owned(), Box::new(|| {}));
        assert_eq!(store.reference().unwrap().paired(), 1);
        let view = View { tensor: 0, mode: ViewMode::Diff };
        let k0 = TileKey { view, level: 0, tx: 0, ty: 0 };
        let top = TileKey { view, level: 9, tx: 0, ty: 0 };
        store.set_wanted(vec![k0, top], vec![view]);
        let t0 = wait_for(|| store.get(k0));
        // Only row 5 differs, by exactly 2.
        assert_eq!((t0.texel(3, 4).mean, t0.texel(3, 5).mean, t0.texel(199, 5).mean), (0.0, 2.0, 2.0));
        wait_for(|| (store.build_state(view) == BuildState::Built).then_some(()));
        let exact = wait_for(|| {
            store.set_wanted(vec![top], vec![view]);
            store.get(top).filter(|t| !t.preview)
        });
        let t = exact.texel(0, 0);
        assert_eq!((t.min, t.max, t.n), (0.0, 2.0, n as u32));
        assert!((t.mean - 2.0 / 300.0).abs() < 1e-6);
        let stats = store.stats(0, ViewMode::Diff).unwrap();
        assert!(stats.exact && stats.max == 2.0);
        // The plain view of the same tensor is unaffected.
        let plain = TileKey { view: View { tensor: 0, mode: ViewMode::Scalar }, level: 0, tx: 0, ty: 0 };
        store.set_wanted(vec![plain], vec![]);
        assert_eq!(wait_for(|| store.get(plain)).texel(3, 5).mean, a[5 * 200 + 3]);
    }

    #[test]
    fn difference_needs_a_counterpart() {
        let (_ta, ma) = model_from_f32(&[4, 4], &[0.5; 16]);
        let (_tb, mb) = model_from_f32(&[2, 8], &[0.5; 16]);
        let cache = tempfile::tempdir().unwrap();
        let store =
            TileStore::with_reference(Arc::new(ma), Some(Arc::new(mb)), cache.path().to_owned(), Box::new(|| {}));
        assert_eq!(store.reference().unwrap().pairs[0], Err("shape differs"));
        let key = TileKey { view: View { tensor: 0, mode: ViewMode::Diff }, level: 0, tx: 0, ty: 0 };
        store.set_wanted(vec![key], vec![]);
        wait_for(|| store.failed(key).then_some(()));
    }

    #[test]
    fn contribution_views_multiply_by_the_activations() {
        use crate::pyramid::Scale;
        let values: Vec<f32> = (0..40 * 30).map(|i| (i % 7) as f32 - 3.0).collect();
        let (_tmp, model) = model_from_f32(&[40, 30], &values);
        let cache = tempfile::tempdir().unwrap();
        let store = TileStore::new(Arc::new(model), cache.path().to_owned(), Box::new(|| {}));
        let x: Vec<f32> = (0..30).map(|j| j as f32 * 0.5).collect();
        let tile = |epoch: u32, scale: Scale| {
            store.set_activations(Some(Arc::new(Activations { epoch, scales: vec![Some(scale)] })));
            let key = TileKey { view: View { tensor: 0, mode: ViewMode::Contrib(epoch) }, level: 0, tx: 0, ty: 0 };
            wait_for(|| {
                store.set_wanted(vec![key], vec![]);
                store.get(key)
            })
        };
        let t = tile(1, Scale::Cols(x.clone().into()));
        for (r, c) in [(0u32, 0u32), (3, 7), (39, 29)] {
            assert_eq!(t.texel(c, r).mean, values[(r * 30 + c) as usize] * x[c as usize]);
        }
        assert!(store.stats(0, ViewMode::Contrib(1)).is_some());
        // A lookup keeps one row and zeroes the rest; the earlier activations are forgotten.
        let t = tile(2, Scale::Row(5));
        assert_eq!((t.texel(4, 5).mean, t.texel(4, 6).mean), (values[5 * 30 + 4], 0.0));
        assert!(store.stats(0, ViewMode::Contrib(1)).is_none());
        let old = TileKey { view: View { tensor: 0, mode: ViewMode::Contrib(1) }, level: 0, tx: 0, ty: 0 };
        assert!(store.get(old).is_none());
    }

    #[test]
    fn missing_tiles_fail_once() {
        let (_tmp, model) = model_from_f32(&[4, 4], &[0.5; 16]);
        let cache = tempfile::tempdir().unwrap();
        let store = TileStore::new(Arc::new(model), cache.path().to_owned(), Box::new(|| {}));
        let bogus = TileKey { view: View { tensor: 0, mode: ViewMode::Scalar }, level: 0, tx: 9, ty: 9 };
        store.set_wanted(vec![bogus], vec![]);
        wait_for(|| store.failed(bogus).then_some(()));
    }
}
