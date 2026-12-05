# The LLM Microscope window

A tour of every part of the window: what each button, frame and number means. The yellow
numbers in the pictures match the numbers in the table under each picture.

The pictures show `qwen2.5-0.5b-instruct-fp16.gguf` (291 tensors, 630 M weights) unless noted
otherwise. They were taken at 150 % display scaling, so your window may look smaller.

- [The window at a glance](#the-window-at-a-glance)
- [Welcome screen](#welcome-screen)
- [Menu bar](#menu-bar)
- [Tensor list](#tensor-list)
- [Canvas](#canvas)
- [Display panel](#display-panel)
- [Tensor inspector](#tensor-inspector)
- [Model summary](#model-summary)
- [Status bar](#status-bar)
- [Run panel](#run-panel)
- [Comparing two models](#comparing-two-models)

## The window at a glance

![The whole window with its seven areas outlined](docs/images/ui/01-window.png)

| # | Area | What it is for |
|---|---|---|
| 1 | [Menu bar](#menu-bar) | Opening files, view options and the cache. |
| 2 | [Tensor list](#tensor-list) | Every tensor in the file, grouped by block. Click one to go to it. |
| 3 | [Canvas](#canvas) | The picture of the weights. Zoom and pan here. |
| 4 | Inspector | Three sections from top to bottom: [Display](#display-panel) (how weights become colours), the [tensor](#tensor-inspector) that is selected or under the pointer, and the [model](#model-summary) as a whole. |
| 5 | [Run panel](#run-panel) | Feeds a prompt through the model and shows which weights each token used. |
| 6 | [Status bar](#status-bar) | The weight under the pointer on the left; background work and the zoom level on the right. |
| 7 | [Minimap](#minimap) | The whole model in small, with the part on screen marked. |

The tensor list, the inspector and the run panel can be resized by dragging their inner edge.
They only appear once a model is open.

## Welcome screen

Shown when no model is open.

![Welcome screen](docs/images/ui/02-welcome.png)

| # | Control | What it does |
|---|---|---|
| 1 | **Open a model…** | Opens a file dialog for a `.safetensors` or `.gguf` file. Opening one part of a split model opens all parts. |
| 2 | **Open the sample model** | Writes a small synthetic model to the temp folder and opens it. Useful for trying the controls without a download. |

A file can also be dropped anywhere on the window, at any time. If a file cannot be opened, the
reason is shown in red under the buttons.

## Menu bar

### File

![File menu](docs/images/ui/03-menu-file.png)

| # | Item | What it does |
|---|---|---|
| 1 | **Open…** | Opens a `.safetensors` or `.gguf` file, replacing the model that is open. |
| 2 | **Open sample model** | Opens the built-in synthetic model. |
| 3 | **Open sample comparison** | Opens the sample model compared with a copy in which a few tensors were changed, to try [comparing](#comparing-two-models). |
| 4 | **Recent** | The last ten files opened. Hover an entry to see its full path. |
| 5 | **Compare with…** | Opens a second model and shows the difference: each weight of the open model minus the same weight of the other. Greyed out until a model is open. |
| 6 | **Stop comparing** | Closes the second model. Greyed out unless a comparison is active. |
| 7 | **Export view as PNG…** | Saves the canvas as it is on screen (without the panels) to a PNG file. The status bar confirms where it was saved. |
| 8 | **Quit** | Closes the window. |

### View

![View menu](docs/images/ui/04-menu-view.png)

| # | Item | What it does |
|---|---|---|
| 1 | **Fit whole model** (`F`) | Clears the selection and zooms out until every tensor is on screen. |
| 2 | **One weight per pixel** (`1`) | Jumps to the zoom where each weight is exactly one pixel. |
| 3 | **Tensor names** | The name tags on tensors and the block names above groups. |
| 4 | **Tensor outlines** | The thin grey frame around each tensor. |
| 5 | **Weight values at high zoom** | The number written in each cell once cells are large enough. |
| 6 | **Minimap** | The overview in the bottom right corner of the canvas. |
| 7 | **Run panel** | The panel under the canvas. |

The ticks are remembered between sessions.

### Cache

Zoomed-out pictures are computed once per tensor and kept on disk so that the next visit is
instant.

![Cache menu](docs/images/ui/05-menu-cache.png)

| # | Item | What it does |
|---|---|---|
| 1 | **Build zoom levels for the whole model in the background** | Ticked: every tensor is processed after opening, whether you look at it or not. Unticked: only tensors that are on screen are processed. |
| 2 | **Cache on disk** | Total size of the cache folder, for all models ever opened. Expect roughly 3–4 % of each model's size. |
| 3 | Path | Where the cache lives. (The user name in the picture has been replaced.) |
| 4 | **Refresh size** | Measures the folder again. |
| 5 | **Clear cache** | Deletes the cache for all models. The open model is closed, the cache removed, and the model opened again. |

## Tensor list

![Tensor list](docs/images/ui/06-tensor-list.png)

| # | Element | Meaning |
|---|---|---|
| 1 | **Filter tensors by name** | Type part of a name. The groups are replaced by a flat list of matching tensors with their full names, and a count such as "12 of 291 tensors". Case does not matter. |
| 2 | Group header | A block of the model. `model (3, 272.3 M)` reads: group `model`, 3 tensors, 272.3 million weights. `model` holds everything that does not belong to a numbered block, such as the token embedding. Click the triangle to open or close a group. |
| 3 | Open group | Groups start closed, unless the model has three or fewer. |
| 4 | Matrix row | `ffn_down.weight  896 × 4864  F16`: the name without its block prefix, the shape as rows × columns, and the stored type. |
| 5 | Vector row | A single number for the shape (`896`) means a vector, such as a bias or a norm gain. |

Click a row to select the tensor and zoom the canvas to it. The selected row is highlighted.
Hovering a row shows the full name, shape, type and size on disk:

![Tooltip of a row in the tensor list](docs/images/ui/07-tensor-tooltip.png)

Units: `K`, `M`, `B` after a count are thousands, millions and billions of weights. `KB`, `MB`,
`GB` are bytes in the file.

## Canvas

Every tensor is a rectangle of `rows × columns`, one weight per unit. Tensors are grouped by
block, and blocks are laid out left to right, wrapping into rows.

![The canvas with the whole model fitted](docs/images/ui/08-canvas-overview.png)

| # | Element | Meaning |
|---|---|---|
| 1 | Block name | The group the tensors below it belong to. Shown while the tensors inside are too small to carry their own name tags. |
| 2 | Name tag | `output.weight · 151936 × 896 · F16`: name, shape, stored type. Appears once the tensor is large enough on screen, and stays in view while you pan across the tensor. |
| 3 | Bands | A very tall matrix (here 151 936 rows) is cut into side-by-side strips so that it stays compact. Rows continue from the bottom of one strip to the top of the next. |
| 4 | Dark remainder | The last strip is shorter than the others. Nothing is stored here. |
| 5 | Small tensors | Vectors (biases, norm gains) are folded into small blocks. The inspector shows the folded size as "Drawn as". |
| 6 | Minimap | See [below](#minimap). |

### Selection and hover

![A selected tensor fitted to the canvas](docs/images/ui/09-canvas-selected.png)

| # | Element | Meaning |
|---|---|---|
| 1 | Orange frame | The selected tensor. Its details stay in the inspector. |
| 2 | Name tag | Of the selected tensor. |
| 3 | Grey frame | Every other tensor. The frame turns lighter under the pointer. |
| 4 | Orange mark in the minimap | The part of the model that is on screen. |

### Mouse and keyboard

| Action | How |
|---|---|
| Zoom | Mouse wheel or pinch, towards the pointer. `+` and `-` zoom about the centre. |
| Pan | Drag. Arrow keys; hold `Shift` for bigger steps. |
| Select a tensor | Click it. Click empty space to clear. |
| Fit a tensor | Double-click it. Double-click empty space to fit the whole model. |
| Fit the selection, or the model if nothing is selected | `F` or `Home` |
| One weight per pixel | `1` |
| Clear the selection | `Esc` |
| Previous / next token of a run | `[` and `]` |

Keys are ignored while a text box has the focus.

### Zoomed all the way in

From 56 pixels per weight, each cell shows its value.

![Cells with their values at 64 pixels per weight](docs/images/ui/10-canvas-values.png)

| # | Element | Meaning |
|---|---|---|
| 1 | Cell | One weight. The colour comes from the [Display](#display-panel) settings; the text is the value to four decimals. Text is white on dark cells and black on light ones. |
| 2 | Name tag | Stays in the corner of the canvas while its tensor fills the view. |
| 3 | `9.82e-4` | Very small and very large values are written in scientific notation: 9.82 × 10⁻⁴. |

For the full precision of a weight, point at it and read the [status bar](#status-bar).

### Special drawing

| What you see | Meaning |
|---|---|
| Diagonal hatching with `<type>: not supported` | The tensor's storage type cannot be decoded, so it is not drawn. |
| Hatching with `not multiplied in this run` | In *Contributions* mode: the tensor is not a matrix in the forward pass (a norm gain, for example). |
| Hatching with another reason | In *Difference* mode: the tensor has no counterpart of the same shape in the other model. |
| Magenta pixels | NaN. |
| Cyan pixels | Infinity. |
| Blurry or blocky patch that sharpens | Data for this zoom level is still being read. A coarser picture stands in until it arrives. |

### Minimap

The grey shapes are the tensors of the whole model. The orange rectangle is the part the
canvas shows. Click or drag inside the minimap to move there. It hides itself when the window
is too small, and can be turned off in *View*.

## Display panel

The top of the inspector. It controls how numbers become colours. It never changes the data.

![Display panel](docs/images/ui/11-display.png)

| # | Control | Meaning |
|---|---|---|
| 1 | **Show** | What is drawn for each weight. See [the options](#show). |
| 2 | **Zoomed out** | How the weights under one pixel are combined when there are several. See [the options](#zoomed-out). |
| 3 | **Colours** | The colour map. See [the options](#colours). Greyed out for *RGB triples*, which make their own colours. |
| 4 | **Scale** | Which values span the colour map. **± σ**: a multiple of the standard deviation, so outliers saturate and the bulk has contrast. **Min – max**: the tensor's full range, so nothing saturates but most weights look alike. |
| 5 | **Width** | For **± σ**: how many standard deviations reach the ends of the colour map, 0.25 to 12. Lower gives more contrast. Greyed out for **Min – max**. |
| 6 | **Centre** | The value drawn in the middle colour. **Auto**: zero, unless the tensor sits far from zero (its mean is larger than its standard deviation, as for norm gains near 1), then the mean. **Zero** and **Mean** force one or the other. |
| 7 | **Curve** | **Linear**: colour changes evenly with value. **Asinh**: stretches small values and compresses large ones; useful with **Min – max**. |
| 8 | **Scale per** | **Tensor**: each tensor uses its own statistics, so every tensor has contrast. **Model**: one scale for all tensors, so brightness can be compared between them. |
| 9 | **Reset** | Puts every control in this panel back to its default. |

The settings are remembered between sessions.

The three drop-downs opened:

![The Show, Zoomed out and Colours drop-downs](docs/images/ui/12-display-dropdowns.png)

### Show

![The same kind of tensor in each Show mode](docs/images/ui/14-show-modes.png)

| Option | Meaning |
|---|---|
| **Weight values** | The value of each weight, through the colour map. |
| **RGB triples** | Three consecutive weights of a row become the red, green and blue of one pixel. The picture is a third as wide. |
| **Quantization codes** | For quantized tensors, the raw integers stored in the file before scaling (0 to 15 for a 4-bit type). Other tensors show their values. |
| **Contributions** | Listed only after a [run](#run-panel): each weight times the activation that met it for the selected token. |
| **Difference** | Listed only while [comparing](#comparing-two-models): each weight minus the same weight of the other model. |

### Zoomed out

When several weights share one pixel, one number has to stand for all of them.

| Option | The pixel shows | Good for |
|---|---|---|
| **Mean** | The average. | Tensors whose values are not centred on zero. Around zero it flattens to nothing quickly. |
| **RMS** (default) | The root mean square: typical magnitude, ignoring sign. | Seeing where weights are large. |
| **Max \|w\|** | The largest magnitude. | Finding outliers. |
| **Min** | The smallest value. | |
| **Max** | The largest value. | |
| **Range (max – min)** | The spread. | Seeing where values vary most. |

At one weight per pixel or closer, the weight itself is always shown, with its sign.

### Colours

![The four colour maps on the same tensor](docs/images/ui/13-colour-maps.png)

| Option | Low → middle → high |
|---|---|
| **Grey** | Black → grey → white. |
| **Blue – white – red** (default) | Blue for negative, white at the centre, red for positive. |
| **Viridis** | Purple → green → yellow. |
| **Inferno** | Black → red → yellow. |

## Tensor inspector

The middle of the inspector. Its title is **Selected tensor** when you have clicked one, and
**Tensor under pointer** otherwise, in which case it follows the mouse.

![Inspector section for a tensor](docs/images/ui/15-inspector-tensor.png)

| # | Field | Meaning |
|---|---|---|
| 1 | Name | The tensor's full name in the file. |
| 2 | **Shape** | Dimensions as stored, rows × columns for a matrix. |
| 3 | **Type** | How each weight is stored: `F32`, `F16`, `BF16` are floats; `Q4_0`, `Q5_K`, `IQ3_S` and similar are quantized. |
| 4 | **Weights** | The number of values, exact and rounded. |
| 5 | **Size** | Bytes this tensor takes in the file. |
| 6 | **Mean** | Average of all values. |
| 7 | **Std dev** | Standard deviation: the typical distance from the mean. |
| 8 | **Min** | Smallest value. |
| 9 | **Max** | Largest value. |
| 10 | Histogram | How the values are spread, from a sample. Bar height is on a square-root scale so that the tails stay visible. |
| 11 | Orange lines | The two ends of the colour scale at one weight per pixel. Values outside them are drawn in the end colours. Move **Width** and the lines move. |
| 12 | Axis labels | The lowest and highest value plotted. |
| 13 | Note | What the histogram counts, and how many sampled values fell outside the plotted range. |
| 14 | **Clear selection** | Deselects the tensor; the section follows the pointer again. Same as `Esc`. |

Rows that appear only sometimes:

| Row or mark | Meaning |
|---|---|
| **Drawn as** | The rectangle used on the canvas, when it differs from the shape: folded vectors and tensors with more than two dimensions. |
| `≈` after a figure | The figure comes from a sample. It becomes exact once the tensor has been read in full. |
| **Non-finite** | The tensor contains NaN, Inf, or both. |
| "Reading statistics…" | The first sample is still being read. |

The figures and the histogram follow **Show**: in *Quantization codes* they describe the
codes, in *Contributions* the weight × input products, in *Difference* the differences.

## Model summary

The bottom of the inspector.

![Model section of the inspector](docs/images/ui/16-inspector-model.png)

| # | Field | Meaning |
|---|---|---|
| 1 | **File** | The file name. For a split model, a **Parts** row gives the number of files. |
| 2 | **Format** | `GGUF` or `safetensors`. |
| 3 | **Size** | Size of the file, or of all parts together. |
| 4 | **Tensors** | How many tensors the file holds. |
| 5 | **Weights** | Total number of values, exact and rounded. |
| 6 | **Weights by type** | Click to fold. |
| 7 | Type rows | One row per storage type: its share of all weights and the count. Here almost everything is `F16`; the `F32` row is the biases and norm gains. A quantized file lists its mix, for example `Q4_0 59.6 %`, `Q6_K 33.8 %`. |
| 8 | **Metadata (27)** | Click to unfold the key–value pairs stored in the file: architecture, context length, tokenizer and so on. The number is the count of pairs. |

## Status bar

![Status bar with a weight under the pointer](docs/images/ui/17-status.png)

| # | Element | Meaning |
|---|---|---|
| 1 | Tensor name | The tensor under the pointer. |
| 2 | `row` | Row of the weight under the pointer, counted from 0. |
| 3 | `col` | Column, counted from 0. |
| 4 | `value` | The exact value of that weight, read from the file. `(padding)` instead means the pointer is over the unused end of a folded vector. For quantized tensors, `code` follows with the raw stored integer. |
| 5 | **Zoom levels: 41 / 291 tensors** | Background work: how many tensors have had their zoomed-out pictures built. Disappears when all are done. Reads "on demand" when background building is off. |
| 6 | Progress bar | The same as a bar. |
| 7 | Zoom | `1.3 px per weight` when zoomed in; `963 weights per px` when zoomed out, counting the weights that share one pixel. |

Other messages that can appear:

| Message | Meaning |
|---|---|
| "Scroll to zoom, drag to pan, …" | The pointer is not over a tensor. |
| **Sampled preview** (amber) | Part of the picture is drawn from a sample of the weights. It is replaced once every weight has been read. |
| "Saved …" | Where *Export view as PNG* wrote its file. |
| Red text | Something failed, such as a file that could not be compared or opened. |
| "No model open" | Shown on the welcome screen. |

In *Contributions* mode the readout adds the activation and the product:

![Status bar in Contributions mode](docs/images/ui/18-status-contrib.png)

| # | Element | Meaning |
|---|---|---|
| 1 | `value` | The weight. |
| 2 | `× input` | The activation this weight's column was multiplied by for the selected token. |
| 3 | `=` | Their product: what this weight added to its output. This is what the canvas draws. |

In *Difference* mode it adds the other model:

![Status bar in Difference mode](docs/images/ui/19-status-diff.png)

| # | Element | Meaning |
|---|---|---|
| 1 | `value` | The weight in the open model. |
| 2 | `other` | The same weight in the model compared with. |
| 3 | `difference` | `value` minus `other`. This is what the canvas draws. |

## Run panel

Feeds a prompt through the model with a small built-in forward pass, generates a few tokens
(always the most likely one), and lets you step through the tokens to see what each did.
It needs a GGUF model with the `llama`, `qwen2` or `qwen3` architecture; for other files the
panel says so. Hide it with *View → Run panel*.

Before the first run the panel shows only its first row. This is the panel after a run, cut
into its rows:

![Run panel after a run](docs/images/ui/20-run-panel.png)

| # | Control | Meaning |
|---|---|---|
| 1 | **Run** | Starts the run. Pressing `Enter` in the prompt box does the same. |
| 2 | **New tokens** | How many tokens to generate after the prompt, 0 to 256. Drag the number or double-click to type. Generation also ends at the model's end-of-text token. |
| 3 | **Chat format** | Wraps the prompt as one user message in ChatML (`<\|im_start\|>user …`). Only for models that have those tokens. |
| 4 | Prompt | The text to feed in. At most 256 tokens. Special tokens such as `<\|im_start\|>` can be typed directly. |
| 5 | `17 tokens · 0.16 s per token` | Tokens so far, prompt and generated together, and how long the last generated token took. |
| 6 | **Play** / **Pause** | After *Run*, the selection walks through the tokens by itself. **Pause** stops the walk; **Play** resumes it, or starts again from the first token when it has reached the end. |
| 7 | **Speed** slider | How fast the selection moves while playing, on a logarithmic scale. |
| 8 | Speed value | From `10.0 s per token` to `20.0 tokens/s`. |
| 9 | **Cross-fade** | Ticked: the canvas fades from one token's picture to the next. Unticked: it swaps at once. |
| 10 | Layer | Which layer's attention tints the tokens. `layer all` averages over all layers. |
| 11 | Head | Which attention head. `head all` averages over all heads. |
| 12 | **All** | Back to all layers and all heads. Shown only when a layer or head is chosen. |
| 13 | Tinted token | The stronger the orange, the more the selected token looked at this one. Hover for the exact share, such as "6.6 % of the selected token's attention". |
| 14 | Selected token | White frame. The canvas, inspector and status bar show what the model did while processing it. Click any token to select it, or step with `[` and `]`; both pause playing. |
| 15 | Later tokens | Not tinted: a token can only look at itself and what came before. Prompt tokens have grey text, generated ones white. |
| 16 | **Predicted next** | The six tokens the model considered most likely to follow the selected token, with their probabilities. The first is the one it generated. |

In token text, `·` stands for a space, `\n` for a line break and `∅` for an empty token.

While the model is still generating:

![Run panel while the model is generating](docs/images/ui/21-run-busy.png)

| # | Element | Meaning |
|---|---|---|
| 1 | **Run** greyed out | A run is in progress. |
| 2 | **Stop** | Ends generation after the current token. The tokens so far stay. |
| 3 | Spinner | The model is working. "Reading the tokenizer…" appears here for the first run on a model. |
| 4 | **Pause** | Playing is on: the selection follows along and waits at the newest token for the next one. |

### Attention head grid

At the right of the panel.

![The head grid with a tooltip](docs/images/ui/22-head-grid.png)

| # | Element | Meaning |
|---|---|---|
| 1 | Grid | One cell per attention head. Columns are layers, first layer at the left; rows are heads. A bright cell is a head that put most of its attention on a single token; a dark cell is a head that spread it out. |
| 2 | Tooltip | For the cell under the pointer: its layer and head, the token it looked at most, and the share that token got. |
| 3 | Cell under the pointer | Click it to tint the tokens by that head alone; the Layer and Head boxes follow. Click it again to go back to all. The chosen cell gets a white frame; if only a layer or only a head is chosen, the whole column or row does. |

### What the canvas shows during a run

On the first token of a run, **Show** switches to *Contributions*. Weights never change while a
model runs; what changes is what flows through them. A matrix `W` turns an input `x` into
`W·x`, and cell `W[i][j]` adds `W[i][j] · x[j]` to output `i`. That product is drawn.

![The canvas in Contributions mode](docs/images/ui/23-canvas-contrib.png)

| # | Element | Meaning |
|---|---|---|
| 1 | A matrix | Strong cells are where an active input met a large weight. |
| 2 | Hatched tensor | Not multiplied by anything in this run (a norm gain). |
| 3 | Vertical stripes | Columns whose input was large for this token. They change from token to token. |

For the embedding table only the row of the selected token is kept. Zoomed out, contributions
are drawn from a sample of each tensor and the status bar says "Sampled preview"; from about
16 weights per pixel inwards every weight is read.

## Comparing two models

*File → Compare with…* opens a second model. **Show** switches to *Difference*, and the window
title becomes `a − b`. The picture below is *File → Open sample comparison*.

![The canvas in Difference mode](docs/images/ui/24-compare.png)

| # | Element | Meaning |
|---|---|---|
| 1 | White tensor | Identical in both models: every difference is zero, drawn in the middle colour. |
| 2 | Coloured tensor | Changed throughout. Red where the open model is larger, blue where it is smaller. |
| 3 | Another changed tensor | With *Scale per: Tensor* each tensor has its own colour scale, which shows the pattern inside it. Switch to *Model* to see which tensors changed most. |
| 4 | Banded tensor | One band of rows changed differently from the rest of the tensor. |
| 5 | Thin red lines | A few changed rows in an otherwise identical tensor. |

Tensors are matched by name and must have the same shape; the stored types may differ. A
tensor without a counterpart is hatched, with the reason written on it.

The model summary gains two rows:

![Model summary while comparing](docs/images/ui/25-compare-model.png)

| # | Field | Meaning |
|---|---|---|
| 1 | **Compared with** | The file name of the other model. |
| 2 | **Matched** | How many tensors of the open model have a counterpart in the other. |

And the tensor inspector describes the difference:

![Tensor inspector while comparing](docs/images/ui/26-compare-tensor.png)

| # | Field | Meaning |
|---|---|---|
| 1 | **Type** | Reads `Q4_K − F16` when the two models store the tensor differently. |
| 2 | **Diff. RMS** | The typical size of the difference. |
| 3 | **Relative** | That size as a percentage of the typical size of the weights themselves. |
| 4 | Note | Mean, Std dev, Min and Max are of the difference. For an unchanged tensor it reads "Identical in both models."; for an unmatched one, "Not compared:" and the reason. |
| 5 | Histogram | Of the differences. |

Set **Show** to *Weight values* to see the open model's own weights again without closing the
other model.
