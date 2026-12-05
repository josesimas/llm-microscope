# LLM Microscope — Implementation Plan (Rust + egui)

Based on `README.md` and `docs/LLM Weight Visualisation Concept - 2026-12-05 05.29.md`.
Status: milestones M0 to M6 are implemented (see "Status" at the end). Toolchain: Rust 1.98.1.

## 1. Scope

**Version 1 delivers:** open a safetensors or GGUF file (including quantized GGUF), see every
tensor laid out on one zoomable canvas, zoom from "whole model on screen" down to one weight
per pixel (and further, to readable values), with greyscale, diverging and RGB-triple colour
mappings, hover readout, and per-tensor statistics. It must stay responsive on files larger
than RAM.

**Deferred until after v1:** diff/compare of two models, PyTorch pickle (`.pt`/`.bin`),
NumPy, ONNX, legacy pre-GGUF GGML files, region selection and export, FFT and SVD views,
checkpoint animation.

**Not planned:** 3-D stack mode, sonification, collaborative mode, attention overlays,
user-written shaders. They are in the concept doc but none is needed for the core tool.

## 2. Where this plan departs from the concept doc

The concept doc is a good feature list, but four of its technical choices would cause trouble.

| Concept doc | This plan | Why |
|---|---|---|
| All tensors concatenated into one 1-D stream, wrapped at a fixed row width (e.g. 8192) | Each tensor is drawn as its own rectangle in its natural shape (rows × cols). A layout step places the rectangles. | Wrapping a 4096-wide matrix at 8192 puts two matrix rows on each image row and destroys row/column structure, which is the main thing worth seeing. A flat layout can be added later as an alternative. |
| One mip pyramid over the whole laid-out image, storing mapped pixels | One pyramid **per tensor**, storing **statistics** (mean, min, max, mean of squares) per texel | Changing layout or colour mapping would otherwise invalidate the whole cache. Statistics also combine exactly from one level to the next, and averages never bleed across tensor boundaries. |
| Pyramid cache of about 1.33× the model size | Level 0 is never cached; it is decoded from the model file on demand. Only levels ≥ K are stored (K = 4 or 5), which is roughly 1–3% of the file size. | A 186 GB cache for a 140 GB model is not acceptable. |
| Mip generation on the GPU (CUDA/OpenCL/Metal) | CPU with `rayon` | The bottleneck is disk reads and dequantization, not the 2×2 reduction. GPU compute adds a large dependency for little gain. |

Also dropped: **median** aggregation (it cannot be computed from the level below, so it would
need its own full pass per level).

### A problem with plain averaging

Weights are centred on zero, so the mean of a 256×256 block is very close to zero for almost
every block. A zoomed-out view that maps the mean with the same scale used at 1:1 will be flat
mid-grey. Two measures, both in v1:

1. **Per-level contrast.** The normalisation range for the mean is taken from the spread of the
   texels at the level being shown, not from the raw weights.
2. **Other aggregates one click away.** RMS, max-abs, min, max and range (max − min) all come
   from the same stored statistics and show structure that the mean hides.

Mean stays the default, as the README specifies. If it proves uninformative in practice, the
default for zoomed-out views should switch to RMS. That is a decision for after M2, with real
models on screen.

## 3. Architecture

Single crate with a library (`src/lib.rs`, everything testable without a window) and a binary
(`src/main.rs`).

```
src/
  main.rs            eframe startup
  app.rs             eframe::App: panels, state, message pump
  source/            reading model files
    mod.rs           Manifest, TensorMeta, DType, ByteSource trait
    safetensors.rs
    gguf.rs          header, metadata key/values, tensor infos
  decode/            bytes → f32
    float.rs         f64/f32/f16/bf16/ints
    ggml_quant.rs    Q4_0 … Q6_K block decoders
  pyramid/
    tile.rs          Tile, Stats, reduce()
    build.rs         direct tiles from source; parent tiles from children
    store.rs         in-memory LRU, request queue, worker pool
    disk.rs          on-disk cache
    preview.rs       sampled approximate tiles
  layout/            tensor grouping and rectangle placement
  view/
    camera.rs        pan/zoom, world↔screen transforms (f64)
    mapping.rs       aggregate choice, normalisation, transfer curve, colour map
    canvas.rs        tile selection, texture management, painting
  ui/                tensor tree, inspector, mapping controls, minimap, info panel
```

### 3.1 Data model

```rust
struct Manifest { files: Vec<SourceFile>, tensors: Vec<TensorMeta>, metadata: Vec<(String, MetaValue)> }

struct TensorMeta {
    name: String,
    shape: Vec<u64>,      // outermost dimension first, as in PyTorch
    dtype: DType,         // F32, F16, BF16, I8.., Q4_0, Q4_K, ..
    file: usize, offset: u64, byte_len: u64,
    rows: u64, cols: u64, // the 2-D view used for drawing
}
```

Rules for the 2-D view:

- 2-D tensors: rows × cols as stored. GGUF lists dimensions innermost-first, so they are
  reversed on load to match safetensors.
- 1-D tensors: folded into a block of fixed width (default 64) so that they stay visible.
- 3-D and higher: first dimension is rows, the rest are flattened into columns.
- Scalars and empty tensors: listed in the tree, not drawn.

### 3.2 Reading bytes

A `ByteSource` trait with `read_at(offset, &mut [u8])`, implemented first with `memmap2`.
The trait exists because memory-mapped I/O errors (a network drive dropping, a removable disk)
crash the process instead of returning an error; a positional-read implementation can replace
it without touching callers.

Decoders work on block-aligned ranges: `decode(meta, first_weight, count, &mut [f32])`. For
quantized types the range is widened to whole blocks (32 weights for Q4_0/Q8_0, 256 for
K-quants).

### 3.3 Pyramid and tiles

- Tile = 256 × 256 texels. Level L texel = 2^L × 2^L weights. Levels continue until the tensor
  fits in one tile.
- Level 0 tiles hold decoded `f32` values. Higher levels hold
  `Stats { mean, min, max, mean_sq }` per texel. Non-finite values are excluded from the
  statistics and recorded in a per-tile bitmap, so a NaN stays visible at every zoom level.
- Edge texels cover fewer weights; `reduce()` weights children by their true coverage, which
  is known from the tensor shape.
- **Direct levels (0 … K−1):** computed from the model file when the viewport needs them, kept
  in a memory LRU only.
- **Stored levels (≥ K):** built once per tensor by a background job that streams the tensor,
  produces level K, and reduces upward. Written to the cache directory, one file per tensor,
  via temp file and rename.
- **Preview:** before a tensor's pyramid exists, tiles are filled by point-sampling one weight
  per texel (one quantization block per texel). This gives a picture within moments of opening
  a 100 GB file. Preview tiles are marked in the UI as approximate and replaced when the real
  ones arrive.
- Cache key: hash of file path, size, modification time, tensor offset and dtype, and a cache
  format version. Location: the OS cache directory (via the `directories` crate), with a
  size shown in the UI and a "clear cache" button.

### 3.4 Threading

The UI thread never reads the model file. It posts tile requests (tensor, level, x, y) to a
priority queue; visible tiles first, then the background pyramid build, ordered by distance
from the viewport. Workers return finished tiles over a channel and call
`ctx.request_repaint()`. Requests carry a generation number so that stale ones are dropped
after a fast pan.

### 3.5 Rendering

- `eframe` with the `wgpu` backend.
- The canvas chooses the level where one texel covers between one and two screen pixels,
  draws the tiles it has, and falls back to a coarser tile stretched over the area while a
  finer one loads.
- Colour mapping runs on the CPU into `egui::ColorImage`, uploaded as egui textures, with a
  cap on uploads per frame. A 4K viewport is about 8 million texels, which is cheap to remap
  with `rayon` when a mapping control changes. If slider dragging feels slow, the mapping moves
  to a fragment shader through an `egui_wgpu` paint callback; `mapping.rs` is kept free of
  egui types so that this is a contained change.
- Nearest-neighbour sampling when magnified, so weights are crisp squares. Above roughly
  40 screen pixels per weight, the numeric value is drawn inside each cell.
- Camera maths in `f64`. A 70-billion-weight canvas is about 265,000 units on a side and the
  layout can be far wider; `f32` cannot address single weights at that scale.

### 3.6 Layout

Tensor names are parsed for a block index (`blk.N.`, `model.layers.N.`, `h.N.`,
`encoder.layer.N.` and similar: the first purely numeric path segment). Tensors with the same
index form a group; each group is a column with its tensors stacked, and groups run left to
right. Tensors without an index (embeddings, final norm, output head) go in a leading and a
trailing group. Rectangles have a gap between them, and a name label is drawn when the
rectangle is large enough on screen.

### 3.7 Mapping pipeline

`texel → aggregate → normalise → transfer curve → colour map → RGBA`

- Aggregate: mean, RMS, max-abs, min, max, range.
- Normalisation scope: per tensor (default), whole model, or current viewport. Range: ±k·σ
  (default k = 3), min–max, or percentiles from the tensor histogram.
- Transfer curve: linear, zero-centred symmetric (default), asinh.
- Colour map: grey (default), blue–white–red diverging, and a perceptual sequential map, each
  as a 256-entry table.
- RGB triples: three consecutive weights in a row become one pixel, so the tensor is drawn
  one third as wide. Needs its own pyramid variant (three means per texel), part of the cache
  key.
- Quantization codes (GGUF): show the raw integer codes and per-block scales instead of
  reconstructed values.
- Fixed marker colours for NaN and Inf.

## 4. Milestones

Each milestone ends with something runnable.

### M0 — Scaffold
- `cargo init`, eframe window with an empty central panel, File → Open (`rfd`), drag and drop.
- `rustfmt`, `clippy -D warnings`, `cargo test` in a GitHub Actions workflow.
- Dev profile with `opt-level = 3` for dependencies, otherwise decoding is unusably slow in
  debug builds.

### M1 — First picture (safetensors, one tensor)
- Safetensors header parser → `Manifest`. Dtypes: F64, F32, F16, BF16, I8–I64, U8, BOOL.
- Tensor list in a side panel with name, shape, dtype, size. Clicking one shows it.
- Level-0 tiles decoded on worker threads, zero-centred grey mapping, pan and zoom anchored at
  the cursor.
- Hover readout: tensor name, row, column, exact value.

**Done when:** a small safetensors model opens and any of its matrices can be inspected weight
by weight.

### M2 — Pyramid
- `Stats` tiles, `reduce()`, direct and stored levels, memory LRU, disk cache.
- Background builder with progress display; sampled preview tiles.
- Level selection and coarse-tile fallback in the canvas.
- Per-tensor statistics (min, max, mean, standard deviation, non-finite count, histogram) as a
  by-product of the build.

**Done when:** a multi-gigabyte file opens in under a second, shows a preview immediately,
never blocks the UI, and reopening it uses the cache with no rebuild.

### M3 — Whole-model canvas
- Layout engine and name grouping. All tensors on one canvas.
- Labels, tensor outlines, minimap with draggable viewport rectangle.
- Tree view grouped by layer with search; clicking an entry flies the camera to that tensor.
- Model info panel: parameter count, file size, dtype breakdown, metadata.

**Done when:** zooming goes continuously from the whole model to a single weight.

### M4 — GGUF
- Parser for GGUF v2 and v3: metadata key/values, tensor infos, alignment. Big-endian files
  are detected and rejected with a clear message.
- Decoders, ported from `ggml-quants.c` in llama.cpp: F32, F16, BF16, F64, integers, Q8_0,
  Q4_0, Q4_1, Q5_0, Q5_1, then Q2_K, Q3_K, Q4_K, Q5_K, Q6_K.
- Tensors with an unsupported type (the IQ and ternary families at first) are drawn as a
  hatched placeholder with the type name. They never cause the file to fail to open.
- Hover readout shows the raw code and block scale alongside the reconstructed value.

**Done when:** common Q4_K_M and Q8_0 files display fully and decoded values match the
reference implementation.

### M5 — Mappings and statistics
- All of section 3.7: aggregates, normalisation scopes, transfer curves, colour maps.
- RGB-triple mode with its pyramid variant.
- Quantization-code view.
- Histogram panel for the hovered or selected tensor, with the mapping range drawn on it and
  draggable.

### M6 — Finish
- Multi-file models (`model-00001-of-0000N.safetensors`, split GGUF) opened as one manifest.
- Settings and recent files persisted through eframe storage.
- Keyboard navigation, export current view as PNG, cache management UI.
- IQ-family GGUF decoders if needed by then (they require large lookup tables).
- Performance pass on the largest model available, and a Windows release build.

### After v1, in rough priority order
1. Diff mode: second model with the same tensor names, per-texel |A − B| and signed
   difference. The per-tensor pyramid design makes this a third pyramid computed from two
   sources.
2. PyTorch zip checkpoints (uncompressed storages inside the zip can be read in place; needs a
   restricted pickle reader that never executes anything).
3. Rectangle selection with statistics and CSV/PNG export.
4. NumPy, ONNX, legacy GGML.
5. FFT and SVD views of a selected tensor.

## 5. Dependencies

Latest stable release of each at the time M0 starts.

| Purpose | Crate |
|---|---|
| GUI | `eframe` (wgpu backend), `egui`, `egui_extras` |
| File dialog | `rfd` |
| Memory mapping | `memmap2` |
| f16 / bf16 | `half` |
| Byte casting | `bytemuck` |
| Safetensors header | `serde`, `serde_json` |
| Parallelism | `rayon`, `crossbeam-channel` |
| Tile cache | `lru` |
| Cache directory | `directories` |
| Cache keys | `blake3` |
| PNG export | `image` |
| Errors, logging | `thiserror`, `anyhow`, `log`, `env_logger` |
| Dev only | `criterion`, `proptest`, `tempfile` |

The GGUF parser and the dequantizers are written in this repository. The format is simple, and
the available crates do not cover per-block random-access decoding.

## 6. Testing

- **Parsers:** fixtures are built in the tests themselves (a few tensors written out as
  safetensors or GGUF bytes), plus malformed-header cases: truncated file, overlapping
  offsets, absurd lengths. A corrupt header must produce an error, never a panic or a huge
  allocation.
- **Dequantizers:** golden vectors. A small script using the `gguf` Python package quantizes
  known arrays and dumps both the raw blocks and the reference decode; these small binaries
  are committed. Each decoder must match bit for bit.
- **Pyramid:** property test that a parent tile built from four children equals the tile
  computed directly from the weights, including edge tiles and tensors with awkward shapes
  (1 × N, N × 1, primes).
- **Mapping:** table tests for each transfer curve and for NaN/Inf handling.
- **Benchmarks:** decode throughput per dtype, and reduce throughput, tracked with
  `criterion`.
- **Manual:** a checklist run against one small safetensors model, one Q4_K_M GGUF of a few
  gigabytes, and the largest file available.

## 7. Risks

| Risk | Mitigation |
|---|---|
| Zoomed-out mean view is featureless | Per-level contrast and alternative aggregates (section 2). Decide the default after M2. |
| Cold zoom into a direct level on a huge quantized tensor needs gigabytes of reads | Coarse-tile fallback keeps the view filled; K is chosen per model to balance cache size against this cost. |
| Memory-map faults crash the process on flaky storage | `ByteSource` trait allows a positional-read backend. |
| GGUF types keep being added | Unknown type is a placeholder, not an error. |
| Texture upload stalls during fast panning | Per-frame upload budget and request generations. |
| Very thin tensors (biases, norm gains) vanish when zoomed out | Folded 1-D layout, plus a minimum on-screen size for outlines and labels. |

## 8. Open questions

Defaults are in place for each, so none blocks M0–M2.

1. **Default layout direction:** layers as columns running left to right (planned), or as rows
   running top to bottom?
2. **Cache location:** OS cache directory (planned), or next to the model file?
3. **Which models matter most for testing?** The decoder order in M4 assumes Q4_K_M and Q8_0
   are the common cases. If IQ quants are in regular use, they move up.

## 9. Status (2026-12-05)

Built: M0 to M6, including the IQ-family and ternary GGUF decoders that M6 listed as optional.

Differences from the plan as written above:

- **Banded layout.** Tensors more than four times taller than wide (a token embedding) are cut
  into side-by-side bands. Without this the canvas of a real model was one hair-thin strip.
- **3-D and higher tensors** are split into rows and columns where the result is closest to
  square, so a stack of expert matrices `[n, r, c]` is drawn as the matrices one below the other.
- **Block groups wrap into rows**; the arrangement closest to 1.6 : 1 is chosen.
- **Module layout** is flatter than section 3: `layout.rs`, `mapping.rs` and `camera.rs` sit at
  the top of the library and the GUI is in `src/app/`.
- **No `ByteSource` trait.** Files are memory-mapped behind `SourceFile::bytes`; a positional-read
  backend would replace that one method.
- **Statistics before the build.** Each tensor is sampled on open (overall figures, a histogram,
  and the spread of every aggregate at the levels that are never stored), so colour scales are
  available at once. The histogram always comes from the sample; min, max, mean and standard
  deviation become exact when the tensor's pyramid is built.
- **Cache size** is about 3.5 % of the file for a Q4_K_M model (K = 5, 16 bytes per texel).
- **Not built:** dragging the colour range on the histogram, and `criterion` benchmarks.

Measured on a 15.4 GB Q4_K_M file (26.9 billion weights): statistics for all 851 tensors in
under 2 s, full pyramid pass in 34 s, reopen from cache in 0.3 s, cache 539 MB.

### Comparing two models (added after M6)

A second model can be opened as a reference. `ViewMode::Diff` subtracts it inside
`pyramid::build::Reader`, so tiles, sampled statistics, stored zoom levels and the disk cache
all work on the difference without further changes. Tensors are paired by name and shape
(`pyramid::Reference`). Difference pyramids are built for the tensors on screen, not for the
whole model in the background, and their cache files are keyed by both models.

### Running a prompt (added after M6)

`infer` holds a forward pass for Llama-style GGUF models (`infer::Engine`, `infer::Session`)
and a byte-level BPE tokenizer. Weights are decoded from the mapped file per use, a row at a
time, so no weight-sized memory is needed. For every token the session records the input
vector of each matrix it multiplied. `ViewMode::Contrib(epoch)` multiplies a tensor's columns
by that vector inside `pyramid::build::Reader`; `epoch` changes with the selected token so
that tiles are not reused. Contribution views have no stored zoom levels: coarse levels are
always sampled previews. The run panel is `src/app/run.rs`.

Each step also keeps the attention weights of every head (`infer::Attention`), which the run
panel shows as token tints and a layer × head grid.

Not covered: other architectures, sampling other than greedy, chat templates and per-neuron
views.
