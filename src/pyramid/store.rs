//! The tile store: an in-memory cache fed by worker threads, plus a background thread that
//! builds the stored pyramid levels of each tensor.
//!
//! The caller (the UI) never touches the model file. Each frame it calls [`TileStore::get`]
//! for the tiles it wants to draw and [`TileStore::set_wanted`] with those it is missing.

use super::build::{Activations, Reader, Reference, build_direct, build_preview, build_pyramid_with};
use super::disk::{self, PyramidFile};
use super::round::Round;
use super::sorted::Sorted;
use super::spiral::Order;
use super::stats::{TensorStats, sample_stats_with};
use super::tile::{ALL, Geom, STORED_LEVEL, Tile, TileKey, View, ViewMode, WHOLE, disc_of, wound};
use crate::source::Model;
use anyhow::{Context, Result};
use lru::LruCache;
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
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
    /// All weights in order of value, per whole view mode; `None` while they are being sorted.
    sorted: Mutex<HashMap<ViewMode, Option<Arc<Sorted>>>>,
    /// The tensors in the order of the file, for the views of all weights wound into a spiral.
    spiral: Arc<Order>,
    /// The round spiral that holds them, once it has been asked for.
    round: std::sync::OnceLock<Arc<Round>>,
    /// The same two for the tensors of each group of the logical layout, once asked for.
    discs: std::sync::OnceLock<Vec<Disc>>,
    /// One sort at a time.
    sorting: Mutex<()>,
    /// The width tensors are wrapped to in the views that are built in the background.
    wrap: AtomicU32,
    wake: Condvar,
    tiles: Mutex<TileCache>,
    shutdown: AtomicBool,
    background: AtomicBool,
    stats_done: AtomicU64,
    stats_version: AtomicU64,
    drawable: u64,
    started: std::time::Instant,
    repaint: Box<dyn Fn() + Send + Sync>,
}

/// The tensors of one group in the order of the file, and the round spiral that holds them.
type Disc = (Arc<Order>, std::sync::OnceLock<Arc<Round>>);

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
    View { mode: view.mode.whole(), ..view }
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
        let spiral = Arc::new(Order::new(&model));
        let inner = Arc::new(Inner {
            model,
            reference,
            activations: Mutex::new(None),
            cache_dir,
            reference_dir,
            shared: Mutex::new(Shared::default()),
            sorted: Mutex::new(HashMap::new()),
            spiral,
            round: std::sync::OnceLock::new(),
            discs: std::sync::OnceLock::new(),
            sorting: Mutex::new(()),
            wrap: AtomicU32::new(0),
            wake: Condvar::new(),
            tiles: Mutex::new(TileCache { lru: LruCache::unbounded(), bytes: 0 }),
            shutdown: AtomicBool::new(false),
            background: AtomicBool::new(true),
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
    /// A tile for a picture made outside the frame loop: computed on the calling thread unless
    /// it is in memory, and not kept. Zoomed-out levels come from the stored ones of the view,
    /// which are built first where there are none yet, so this can take long. Only
    /// contributions, which are never stored, are sampled.
    pub fn tile_now(&self, key: TileKey) -> Result<Option<Arc<Tile>>> {
        if let Some(tile) = self.get(key).filter(|t| !t.preview) {
            return Ok(Some(tile));
        }
        let inner = &self.inner;
        if key.level >= STORED_LEVEL && key.view.mode.epoch().is_none() {
            loop {
                if inner.stopping() {
                    return Ok(None);
                }
                let mut s = inner.shared.lock().unwrap();
                match s.views.get(&key.view) {
                    Some(ViewState::Building) => {
                        drop(s);
                        std::thread::sleep(Duration::from_millis(20));
                    }
                    Some(_) => break,
                    None => {
                        s.views.insert(key.view, ViewState::Building);
                        drop(s);
                        inner.build_view(key.view);
                    }
                }
            }
        }
        Ok(inner.compute(key)?.map(Arc::new))
    }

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
        let old = |mode: ViewMode| mode.epoch().is_some_and(|e| Some(e) != epoch);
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
    pub fn stats(&self, view: View) -> Option<Arc<TensorStats>> {
        self.inner.shared.lock().unwrap().stats.get(&stats_key(view)).cloned()
    }

    /// Sets the width tensors are wrapped to in the views built in the background.
    pub fn set_wrap(&self, wrap: u32) {
        if self.inner.wrap.swap(wrap, Ordering::Relaxed) != wrap {
            self.inner.shared.lock().unwrap().background_cursor = 0;
            self.inner.wake.notify_all();
        }
    }

    /// The geometry of a view of [`ALL`] or of a spiral, and whether it can be read yet. Starts the sort if
    /// nobody has. While the contributions of a new token are being sorted, the geometry is
    /// that of an earlier token, to keep its picture in place.
    pub fn sorted_geom(&self, view: View) -> Option<(Geom, bool)> {
        if wound(view.tensor).is_some() {
            let (order, round, _) = self.inner.wound_parts(view.tensor)?;
            let side = round.map_or(order.side(), |r| r.side());
            return Some((Geom::square(side, order.total(), view.mode), true));
        }
        let key = view.mode.whole();
        let mut map = self.inner.sorted.lock().unwrap();
        match map.get(&key) {
            Some(Some(s)) => return Some((Geom::flat(s.count, view.mode, view.wrap), true)),
            Some(None) => {}
            None => {
                map.insert(key, None);
                let inner = self.inner.clone();
                std::thread::Builder::new()
                    .name("sorter".into())
                    .spawn(move || inner.sort(key))
                    .expect("cannot start the sorting thread");
            }
        }
        key.epoch()?;
        let earlier = map.iter().find_map(|(k, s)| s.as_ref().filter(|_| k.epoch().is_some()))?;
        Some((Geom::flat(earlier.count, view.mode, view.wrap), false))
    }

    /// The tensor, and the place in it, of the weight in column `col` of row `row` of a view of
    /// weights wound into a spiral.
    pub fn wound_at(&self, tensor: u32, row: u64, col: u64) -> Option<(u32, u64)> {
        let (order, round, back) = self.inner.wound_parts(tensor)?;
        let along = match &round {
            Some(round) => round.index_of(col as i64 - round.rings, row as i64 - round.rings)?,
            None => {
                let rings = order.rings() as i64;
                crate::pyramid::spiral::index_of(col as i64 - rings, row as i64 - rings)
            }
        };
        let total = order.total();
        order.locate(if back { total.checked_sub(along + 1)? } else { along })
    }

    /// The weight of one rank in a view of [`ALL`].
    pub fn sorted_value(&self, mode: ViewMode, rank: u64) -> Option<f32> {
        self.inner.sorted.lock().unwrap().get(&mode.whole())?.as_ref()?.value(rank)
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
        let wrap = self.inner.wrap.load(Ordering::Relaxed);
        let ours = |v: &View| v.mode == ViewMode::Scalar && v.wrap == wrap && v.tensor < WHOLE;
        let s = self.inner.shared.lock().unwrap();
        let built = s.views.iter().filter(|(v, state)| ours(v) && matches!(state, ViewState::Built(_))).count();
        Progress {
            total: self.inner.drawable,
            stats_done: self.inner.stats_done.load(Ordering::Relaxed),
            built: built as u64,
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
        let Some(epoch) = view.mode.epoch() else { return false };
        self.activations.lock().unwrap().as_ref().is_none_or(|a| a.epoch != epoch)
    }

    /// Sorts all weights that `mode` shows, for views of [`ALL`].
    fn sort(&self, mode: ViewMode) {
        let _one = self.sorting.lock().unwrap();
        let plain = View { tensor: ALL, mode, wrap: 0 };
        if self.stopping() || self.outdated(plain) {
            self.sorted.lock().unwrap().remove(&mode);
            return;
        }
        let started = std::time::Instant::now();
        let activations = self.activations.lock().unwrap().clone();
        let takes_part = |t: usize| match mode {
            ViewMode::Codes | ViewMode::Steps => self.model.tensors[t].dtype.is_quantized(),
            ViewMode::Diff => self.reference.as_ref().is_some_and(|r| r.pairs[t].is_ok()),
            ViewMode::Contrib(_) => activations.as_ref().is_some_and(|a| a.scales.get(t).is_some_and(Option::is_some)),
            _ => true,
        };
        let tensors: Vec<(u32, u64)> = (0..self.model.tensors.len())
            .filter(|&t| self.model.tensors[t].drawable() && takes_part(t))
            .map(|t| (t as u32, self.model.tensors[t].count))
            .collect();
        let make = |tensor: u32| self.reader(View { tensor, ..plain });
        let cancel = || self.stopping() || self.outdated(plain);
        let sorted = Sorted::build(&tensors, &make, &cancel);
        let mut map = self.sorted.lock().unwrap();
        if cancel() {
            map.remove(&mode);
        } else {
            log::info!("sorted {} weights ({mode:?}) in {:.1} s", sorted.count, started.elapsed().as_secs_f32());
            // Only the newest token's contributions are kept.
            map.retain(|k, _| k.epoch().is_none());
            map.insert(mode, Some(Arc::new(sorted)));
        }
        drop(map);
        (self.repaint)();
    }

    fn round(&self) -> Arc<Round> {
        self.round.get_or_init(|| Arc::new(Round::new(self.spiral.total()))).clone()
    }

    /// What a view of weights wound into a spiral is read from: the tensors in order, the
    /// table of the spiral if it is a round one, and whether it starts from the end.
    fn wound_parts(&self, tensor: u32) -> Option<(Arc<Order>, Option<Arc<Round>>, bool)> {
        let (round, back) = wound(tensor)?;
        let Some(group) = disc_of(tensor) else {
            return Some((self.spiral.clone(), round.then(|| self.round()), back));
        };
        let discs = self.discs.get_or_init(|| {
            let groups = crate::layout::layout(&self.model).groups;
            groups.iter().map(|g| (Arc::new(Order::of(&self.model, &g.tensors)), Default::default())).collect()
        });
        let (order, table) = discs.get(group)?;
        let table = table.get_or_init(|| Arc::new(Round::new(order.total()))).clone();
        Some((order.clone(), Some(table), false))
    }

    fn reader(&self, view: View) -> Result<Reader<'_>> {
        if wound(view.tensor).is_some() {
            let Some((order, round, back)) = self.wound_parts(view.tensor) else {
                anyhow::bail!("there is no group for view {}", view.tensor);
            };
            let mode = view.mode.whole();
            let make = move |tensor: u32| {
                // As on the canvas: tensors that have no codes show their values.
                let plain = matches!(mode, ViewMode::Codes | ViewMode::Steps)
                    && !self.model.tensors[tensor as usize].dtype.is_quantized();
                self.reader(View { tensor, mode: if plain { ViewMode::Scalar } else { mode }, wrap: 0 })
            };
            return Ok(Reader::spiral(order, round, back, view, Box::new(make)));
        }
        if view.tensor == ALL {
            let sorted = self.sorted.lock().unwrap().get(&view.mode.whole()).cloned().flatten();
            return Ok(Reader::sorted(sorted.context("the weights are not sorted yet")?, view));
        }
        if let Some(epoch) = view.mode.epoch() {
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
        if key == (View { tensor: key.tensor, mode: ViewMode::Scalar, wrap: 0 }) && key.tensor < WHOLE {
            self.stats_done.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn builder_loop(&self) {
        // First pass: sampled statistics for every tensor, so that everything can be drawn.
        let drawable: Vec<u32> =
            (0..self.model.tensors.len() as u32).filter(|&i| self.model.tensors[i as usize].drawable()).collect();
        drawable.par_iter().for_each(|&t| {
            if !self.stopping() {
                self.ensure_stats(View { tensor: t, mode: ViewMode::Scalar, wrap: 0 });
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
            self.build_view(view);
            if self.stopping() {
                return;
            }
        }
    }

    /// Builds or loads the zoom levels of a view that has been marked as being built.
    fn build_view(&self, view: View) {
        let result = self.load_or_build(view);
        if self.stopping() {
            return;
        }
        self.ensure_stats(stats_key(view));
        // Another thread may be sampling them right now: wait, or the exact ones below would
        // find nothing to replace and be lost.
        while self.shared.lock().unwrap().stats_inflight.contains(&stats_key(view)) {
            if self.stopping() {
                return;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        let mut s = self.shared.lock().unwrap();
        match result {
            Ok(pyramid) => {
                // RGB channels share the scalar view's statistics.
                // Spirals mix tensors of very different sizes of weights; a few large ones would
                // stretch an exact scale until the rest is pale, so those keep the sampled one.
                if let (Some(p), false) = (&pyramid, view.mode.channel().is_some() || wound(view.tensor).is_some()) {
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
        drop(s);
        // Drop the sampled tiles of this view so that they are replaced by exact ones.
        let mut c = self.tiles.lock().unwrap();
        let stale: Vec<TileKey> = c.lru.iter().filter(|(k, t)| k.view == view && t.preview).map(|(k, _)| *k).collect();
        for k in stale {
            if let Some(t) = c.lru.pop(&k) {
                c.bytes -= t.bytes();
            }
        }
        drop(c);
        (self.repaint)();
    }

    /// Picks the next view to build: one that is on screen, else the next tensor in file order.
    fn next_view(&self, s: &mut Shared) -> Option<View> {
        // Contributions change with every token, so their coarse levels stay sampled previews.
        let stored = |v: &&View| v.mode.epoch().is_none();
        if let Some(v) = s.wanted_views.iter().filter(stored).find(|v| !s.views.contains_key(v)) {
            return Some(*v);
        }
        if !self.background.load(Ordering::Relaxed) {
            return None;
        }
        while s.background_cursor < self.model.tensors.len() {
            let i = s.background_cursor;
            s.background_cursor += 1;
            let v = View { tensor: i as u32, mode: ViewMode::Scalar, wrap: self.wrap.load(Ordering::Relaxed) };
            if self.model.tensors[i].drawable() && !s.views.contains_key(&v) {
                return Some(v);
            }
        }
        None
    }

    fn load_or_build(&self, view: View) -> Result<Option<Arc<PyramidFile>>> {
        let geom = self.reader(view)?.geom;
        if geom.is_empty() || geom.max_level() < STORED_LEVEL {
            return Ok(None);
        }
        let cancel = || self.stopping();
        if view.tensor >= WHOLE {
            let minus = (view.mode.whole() == ViewMode::Diff).then_some(self.reference_dir.as_path());
            let path = disk::sorted_path(&self.cache_dir, view, minus);
            // The file is from an earlier sort of the same weights, unless it has another size.
            if let Ok(p) = PyramidFile::open(&path)
                && (p.rows, p.cols) == (geom.rows, geom.cols)
            {
                return Ok(Some(Arc::new(p)));
            }
            let Some(built) = build_pyramid_with(geom, &|| self.reader(view), &cancel)? else { return Ok(None) };
            disk::write(&path, &built)?;
            return Ok(Some(Arc::new(PyramidFile::open(&path)?)));
        }
        let meta = &self.model.tensors[view.tensor as usize];
        let minus = match (view.mode.whole(), &self.reference) {
            (ViewMode::Diff, Some(r)) => r.meta(view.tensor).map(|other| (self.reference_dir.as_path(), other)),
            _ => None,
        };
        let path = disk::pyramid_path(&self.cache_dir, meta, view, minus);
        if path.exists() {
            match PyramidFile::open(&path) {
                Ok(p) => return Ok(Some(Arc::new(p))),
                Err(e) => log::warn!("ignoring unreadable cache file {}: {e:#}", path.display()),
            }
        }
        let Some(built) = build_pyramid_with(geom, &|| self.reader(view), &cancel)? else { return Ok(None) };
        disk::write(&path, &built)?;
        Ok(Some(Arc::new(PyramidFile::open(&path)?)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pyramid::build::test_util::model_from_f32;
    use crate::pyramid::tile::{ROUND, ROUND_BACK, SPIRAL, SPIRAL_BACK};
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
        let view = View { tensor: 0, mode: ViewMode::Scalar, wrap: 0 };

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
        let stats = store.stats(view).unwrap();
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
        let view = View { tensor: 0, mode: ViewMode::Diff, wrap: 0 };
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
        let stats = store.stats(View { tensor: 0, mode: ViewMode::Diff, wrap: 0 }).unwrap();
        assert!(stats.exact && stats.max == 2.0);
        // The plain view of the same tensor is unaffected.
        let plain = TileKey { view: View { tensor: 0, mode: ViewMode::Scalar, wrap: 0 }, level: 0, tx: 0, ty: 0 };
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
        let key = TileKey { view: View { tensor: 0, mode: ViewMode::Diff, wrap: 0 }, level: 0, tx: 0, ty: 0 };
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
            let key =
                TileKey { view: View { tensor: 0, mode: ViewMode::Contrib(epoch), wrap: 0 }, level: 0, tx: 0, ty: 0 };
            wait_for(|| {
                store.set_wanted(vec![key], vec![]);
                store.get(key)
            })
        };
        let t = tile(1, Scale::Cols(x.clone().into()));
        for (r, c) in [(0u32, 0u32), (3, 7), (39, 29)] {
            assert_eq!(t.texel(c, r).mean, values[(r * 30 + c) as usize] * x[c as usize]);
        }
        assert!(store.stats(View { tensor: 0, mode: ViewMode::Contrib(1), wrap: 0 }).is_some());
        // A lookup keeps one row and zeroes the rest; the earlier activations are forgotten.
        let t = tile(2, Scale::Row(5));
        assert_eq!((t.texel(4, 5).mean, t.texel(4, 6).mean), (values[5 * 30 + 4], 0.0));
        assert!(store.stats(View { tensor: 0, mode: ViewMode::Contrib(1), wrap: 0 }).is_none());
        let old = TileKey { view: View { tensor: 0, mode: ViewMode::Contrib(1), wrap: 0 }, level: 0, tx: 0, ty: 0 };
        assert!(store.get(old).is_none());
    }

    #[test]
    fn missing_tiles_fail_once() {
        let (_tmp, model) = model_from_f32(&[4, 4], &[0.5; 16]);
        let cache = tempfile::tempdir().unwrap();
        let store = TileStore::new(Arc::new(model), cache.path().to_owned(), Box::new(|| {}));
        let bogus = TileKey { view: View { tensor: 0, mode: ViewMode::Scalar, wrap: 0 }, level: 0, tx: 9, ty: 9 };
        store.set_wanted(vec![bogus], vec![]);
        wait_for(|| store.failed(bogus).then_some(()));
    }
    #[test]
    fn wraps_tensors_and_sorts_all_weights() {
        let values: Vec<f32> = (0..500 * 400).map(|i| ((i * 13) % 101) as f32 / 50.0 - 1.0).collect();
        let (_tmp, model) = model_from_f32(&[500, 400], &values);
        let cache = tempfile::tempdir().unwrap();
        let store = TileStore::new(Arc::new(model), cache.path().to_owned(), Box::new(|| {}));
        let tile = |view| {
            let key = TileKey { view, level: 0, tx: 0, ty: 0 };
            wait_for(|| {
                store.set_wanted(vec![key], vec![]);
                store.get(key)
            })
        };

        // Rows of 300 instead of 400: the second row starts at weight 300.
        let wrapped = tile(View { tensor: 0, mode: ViewMode::Scalar, wrap: 300 });
        assert_eq!(wrapped.texel(7, 1).mean, values[307]);
        assert!(store.stats(View { tensor: 0, mode: ViewMode::Scalar, wrap: 300 }).is_some());

        let all = View { tensor: ALL, mode: ViewMode::Scalar, wrap: 300 };
        let (geom, _) = wait_for(|| store.sorted_geom(all).filter(|g| g.1));
        assert_eq!((geom.count, geom.rows, geom.cols), (200_000, 667, 300));
        let sorted = tile(all);
        assert_eq!(sorted.texel(0, 0).mean, -1.0);
        let row: Vec<f32> = (0..256).map(|x| sorted.texel(x, 200).mean).collect();
        assert!(row.windows(2).all(|w| w[0] <= w[1]));
        assert_eq!(store.sorted_value(ViewMode::Scalar, 199_999), Some(1.0));
        assert_eq!(store.sorted_value(ViewMode::Scalar, 0), Some(-1.0));

        // Wound into a spiral: 200 000 weights need 224 rings, a square of 449.
        let wound = View { tensor: SPIRAL, mode: ViewMode::Scalar, wrap: 449 };
        let (geom, ready) = store.sorted_geom(wound).unwrap();
        assert!(ready && (geom.rows, geom.cols, geom.count) == (449, 449, 200_000));
        let at = |t: &Tile, x: i64, y: i64| t.texel((224 + x) as u32 % 256, (224 + y) as u32 % 256);
        let middle = tile(wound);
        assert_eq!(at(&middle, 0, 0).mean, values[0]);
        assert_eq!(at(&middle, 1, 0).mean, values[1]);
        assert_eq!(at(&middle, 1, -1).mean, values[2]);
        assert_eq!(at(&middle, -3, 7).mean, values[crate::pyramid::spiral::index_of(-3, 7) as usize]);
        // The last tile holds the bottom right corner, which no weight reaches.
        let key = TileKey { view: wound, level: 0, tx: 1, ty: 1 };
        store.set_wanted(vec![key], vec![]);
        let corner = wait_for(|| store.get(key));
        assert_eq!(at(&corner, 100, 50).mean, values[crate::pyramid::spiral::index_of(100, 50) as usize]);
        assert_eq!(at(&corner, 224, 224).n, 0);
        // One texel at the top level holds every weight exactly once.
        let top = TileKey { view: wound, level: 9, tx: 0, ty: 0 };
        wait_for(|| {
            store.set_wanted(vec![], vec![wound]);
            (store.build_state(wound) == BuildState::Built).then_some(())
        });
        let whole = wait_for(|| {
            store.set_wanted(vec![top], vec![wound]);
            store.get(top).filter(|t| !t.preview)
        });
        assert_eq!(whole.texel(0, 0).n, 200_000);
        // A tile asked for outside the frame loop is the same one.
        let now = store.tile_now(top).unwrap().unwrap();
        assert!(!now.preview && now.texel(0, 0).n == 200_000);

        // Wound into a round spiral: the same weights on a disc.
        let rings = crate::pyramid::round::rings_for(200_000) as i64;
        let side = 2 * rings as u32 + 1;
        let disc = View { tensor: ROUND, mode: ViewMode::Scalar, wrap: side };
        // Nobody has asked for this view yet: its zoom levels are built on the spot.
        let coarse = TileKey { view: disc, level: STORED_LEVEL, tx: 0, ty: 0 };
        assert_eq!(store.build_state(disc), BuildState::Pending);
        assert!(!store.tile_now(coarse).unwrap().unwrap().preview);
        assert_eq!(store.build_state(disc), BuildState::Built);
        let (geom, _) = store.sorted_geom(disc).unwrap();
        assert_eq!((geom.rows, geom.cols, geom.count), (side as u64, side as u64, 200_000));
        let round = crate::pyramid::round::Round::new(200_000);
        let key = |x: i64, y: i64| {
            let (cx, cy) = ((rings + x) as u32, (rings + y) as u32);
            (TileKey { view: disc, level: 0, tx: cx / 256, ty: cy / 256 }, cx % 256, cy % 256)
        };
        for (x, y) in [(0, 0), (1, 0), (0, -1), (-40, 90), (200, -100), (-3, rings - 2), (rings, 0)] {
            let (k, cx, cy) = key(x, y);
            let t = wait_for(|| {
                store.set_wanted(vec![k], vec![]);
                store.get(k)
            });
            match round.index_of(x, y).filter(|&i| i < 200_000) {
                Some(i) => {
                    assert_eq!(t.texel(cx, cy).mean, values[i as usize], "({x}, {y})");
                    assert_eq!(store.wound_at(ROUND, (rings + y) as u64, (rings + x) as u64), Some((0, i)));
                }
                None => assert_eq!(t.texel(cx, cy).n, 0, "({x}, {y})"),
            }
        }
        // The only group of this model wound into a disc of its own is the same disc again.
        let own = View { tensor: crate::pyramid::tile::disc(0), ..disc };
        assert_eq!(store.sorted_geom(own).map(|(g, _)| (g.rows, g.count)), Some((side as u64, 200_000)));
        assert!(store.sorted_geom(View { tensor: crate::pyramid::tile::disc(1), ..disc }).is_none());
        let middle = TileKey { view: own, level: 0, tx: rings as u32 / 256, ty: rings as u32 / 256 };
        let t = store.tile_now(middle).unwrap().unwrap();
        assert_eq!(t.texel(rings as u32 % 256, rings as u32 % 256).mean, values[0]);
        assert_eq!(store.wound_at(own.tensor, rings as u64, rings as u64), Some((0, 0)));

        // The corner of the square lies outside the disc.
        let (k, cx, cy) = key(-rings, -rings);
        let t = wait_for(|| {
            store.set_wanted(vec![k], vec![]);
            store.get(k)
        });
        assert_eq!(t.texel(cx, cy).n, 0);
        assert_eq!(store.wound_at(ROUND, 0, 0), None);

        // From the end of the file: the last weight is in the middle of both spirals.
        for (tensor, side) in [(SPIRAL_BACK, 449u32), (ROUND_BACK, side)] {
            let back = View { tensor, mode: ViewMode::Scalar, wrap: side };
            let mid = side / 2;
            let k = TileKey { view: back, level: 0, tx: mid / 256, ty: mid / 256 };
            let t = wait_for(|| {
                store.set_wanted(vec![k], vec![]);
                store.get(k)
            });
            assert_eq!(t.texel(mid % 256, mid % 256).mean, values[199_999]);
            assert_eq!(t.texel(mid % 256 + 1, mid % 256).mean, values[199_998]);
            assert_eq!(t.texel(mid % 256 + 1, mid % 256 - 1).mean, values[199_997]);
            assert_eq!(store.wound_at(tensor, mid as u64, mid as u64 + 1), Some((0, 199_998)));
            assert_eq!(store.wound_at(tensor, 0, 0), None);
        }
        let top = TileKey { view: disc, level: geom.max_level(), tx: 0, ty: 0 };
        let whole = wait_for(|| {
            store.set_wanted(vec![top], vec![disc]);
            store.get(top).filter(|t| !t.preview)
        });
        assert_eq!(whole.texel(0, 0).n, 200_000);
    }
}
