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
- [Arrangements](#arrangements)
- [The 3D view](#the-3d-view)
- [Background](#background)
- [Tensor inspector](#tensor-inspector)
- [Model summary](#model-summary)
- [Status bar](#status-bar)
- [Run panel](#run-panel)
- [Analysis window](#analysis-window)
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
They only appear once a model is open. The [Analysis window](#analysis-window) floats over the
canvas when it is switched on.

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
| 7 | **Analysis window** | Opens or closes the [Analysis window](#analysis-window). |
| 8 | **3D columns** | Switches between the flat picture and [the 3D view](#the-3d-view). |
| 9 | **3D: lines instead of columns** | In the 3D view, draws thin lines instead of columns. |
| 10 | **Arrangement** | Where the weights are placed: see [Arrangements](#arrangements). |
| 11 | **Background** | The colour behind the tensors: see [Background](#background). |
| 12 | **Run panel** | The panel under the canvas. |

The two submenus:

![The Arrangement and Background submenus](docs/images/ui/05-menu-view-submenus.png)

Items 8 to 10 are also in the [Display panel](#display-panel). The choices are remembered
between sessions.

### Cache

Zoomed-out pictures are computed once per tensor and kept on disk so that the next visit is
instant.

![Cache menu](docs/images/ui/06-menu-cache.png)

| # | Item | What it does |
|---|---|---|
| 1 | **Build zoom levels for the whole model in the background** | Ticked: every tensor is processed after opening, whether you look at it or not. Unticked: only tensors that are on screen are processed. |
| 2 | **Cache on disk** | Total size of the cache folder, for all models ever opened. Expect roughly 3–4 % of each model's size. |
| 3 | Path | Where the cache lives. (The user name in the picture has been replaced.) |
| 4 | **Refresh size** | Measures the folder again. |
| 5 | **Clear cache** | Deletes the cache for all models. The open model is closed, the cache removed, and the model opened again. |

## Tensor list

![Tensor list](docs/images/ui/07-tensor-list.png)

| # | Element | Meaning |
|---|---|---|
| 1 | **Filter tensors by name** | Type part of a name. The groups are replaced by a flat list of matching tensors with their full names, and a count such as "12 of 291 tensors". Case does not matter. |
| 2 | Group header | A block of the model. `model (3, 272.3 M)` reads: group `model`, 3 tensors, 272.3 million weights. `model` holds everything that does not belong to a numbered block, such as the token embedding. Click the triangle to open or close a group. |
| 3 | Open group | Groups start closed, unless the model has three or fewer. |
| 4 | Vector row | `attn_norm.weight  896  F32`: the name without its block prefix, the shape and the stored type. A single number for the shape means a vector, such as a bias or a norm gain. |
| 5 | Matrix row | `ffn_down.weight  896 × 4864  F16`: a shape of rows × columns. |

Click a row to select the tensor and zoom the canvas to it. The selected row is highlighted.
Hovering a row shows the full name, shape, type and size on disk:

![Tooltip of a row in the tensor list](docs/images/ui/08-tensor-tooltip.png)

Units: `K`, `M`, `B` after a count are thousands, millions and billions of weights. `KB`, `MB`,
`GB` are bytes in the file.

## Canvas

Every tensor is a rectangle of `rows × columns`, one weight per unit. Tensors are grouped by
block, and blocks are laid out left to right, wrapping into rows.

![The canvas with the whole model fitted](docs/images/ui/09-canvas-overview.png)

| # | Element | Meaning |
|---|---|---|
| 1 | Block name | The group the tensors below it belong to. Shown while the tensors inside are too small to carry their own name tags. Click it for an [explanation](#explanations). |
| 2 | Name tag | `output.weight · 151936 × 896 · F16`: name, shape, stored type. Appears once the tensor is large enough on screen, and stays in view while you pan across the tensor. Click it for an [explanation](#explanations). |
| 3 | Bands | A very tall matrix (here 151 936 rows) is cut into side-by-side strips so that it stays compact. Rows continue from the bottom of one strip to the top of the next. |
| 4 | Strip boundary | Where one strip ends and the next begins. The last strip is shorter than the others; nothing is stored in the dark remainder under it. |
| 5 | Small tensors | Vectors (biases, norm gains) are folded into small blocks. The inspector shows the folded size as "Drawn as". |
| 6 | Minimap | See [below](#minimap). |

### Selection and hover

![A selected tensor fitted to the canvas](docs/images/ui/10-canvas-selected.png)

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
| Explain a block or a tensor | Click its name |
| Trace the neuron of the weight under the pointer | `N` (see [Neuron trace](#neuron-trace)) |
| Cancel a video recording | `Esc` |

Keys are ignored while a text box has the focus. [The 3D view](#the-3d-view) uses the mouse
differently.

### Explanations

Click the name above a block and a label opens that says what the block is for and what each
of its tensors does, in the order the model uses them.

![The explanation of a block](docs/images/ui/12-explain-block.png)

| # | Element | Meaning |
|---|---|---|
| 1 | Block name | Highlighted while its label is open. Click it, or the label, to close. |
| 2 | Label | The block's place in the model (`block 13 of 24`), what a block does, and one line per tensor. |

Clicking the name tag of a tensor does the same for that tensor:

![The explanation of a tensor](docs/images/ui/13-explain-tensor.png)

| # | Element | Meaning |
|---|---|---|
| 1 | Title | Name, shape and stored type. |
| 2 | Text | The tensor's role, what its rows and columns are, and the block it belongs to. |

The explanations are general descriptions of the transformer design, matched to the tensors
by their names. They are not measured from the model.

### Zoomed all the way in

From 56 pixels per weight, each cell shows its value.

![Cells with their values at 64 pixels per weight](docs/images/ui/11-canvas-values.png)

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
is too small, is not drawn in the 3D view, and can be turned off in *View*.

## Display panel

The top of the inspector. It controls how numbers become a picture. It never changes the data.

![Display panel](docs/images/ui/14-display.png)

| # | Control | Meaning |
|---|---|---|
| 1 | **Show** | What is drawn for each weight. See [the options](#show). |
| 2 | **Zoomed out** | How the weights under one pixel are combined when there are several. See [the options](#zoomed-out). |
| 3 | **Colours** | The colour map. See [the options](#colours). |
| 4 | **Darkest** | How bright the darkest point of the picture is, from 0 (black) to 0.9. Raise it to keep dark colour maps readable. |
| 5 | **Brightness** | Lightens or darkens the picture between that darkest level and white, from 0.40 to 2.50; 1.00 leaves it as it is. |
| 6 | **Scale** | Which values span the colour map. **± σ**: a multiple of the standard deviation, so outliers saturate and the bulk has contrast. **Min – max**: the tensor's full range, so nothing saturates but most weights look alike. |
| 7 | **Width** | For **± σ**: how many standard deviations reach the ends of the colour map, 0.25 to 12. Lower gives more contrast. Greyed out for **Min – max**. |
| 8 | **Centre** | The value drawn in the middle colour. **Auto**: zero, unless the tensor sits far from zero (its mean is larger than its standard deviation, as for norm gains near 1), then the mean. **Zero** and **Mean** force one or the other. |
| 9 | **Curve** | **Linear**: colour changes evenly with value. **Asinh**: stretches small values and compresses large ones; useful with **Min – max**. |
| 10 | **Scale per** | **Tensor**: each tensor uses its own statistics, so every tensor has contrast. **Model**: one scale for all tensors, so brightness can be compared between them. |
| 11 | **Arrangement** | Where the weights are placed. See [Arrangements](#arrangements). |
| 12 | **View** | **Flat** or **3D columns**. See [The 3D view](#the-3d-view), which adds two more rows here. |
| 13 | **Reset** | Puts what is shown, the colours and the scale back as they were. |

The settings are remembered between sessions.

Three of the drop-downs opened (the pictures of open drop-downs were taken with other settings
than the panel above):

![The Show, Zoomed out and Arrangement drop-downs](docs/images/ui/15-display-dropdowns.png)

### Show

![The Show modes](docs/images/ui/18-show-modes.png)

| Option | Meaning |
|---|---|
| **Weight values** | The value of each weight, through the colour map. |
| **Quantization codes** | For quantized tensors, the raw integers stored in the file before scaling (0 to 15 for a 4-bit type). Other tensors show their values. |
| **Quantization steps** | For quantized tensors, the scale the quantizer chose for each group of weights, so the groups show as blocks of one colour. |
| **Contributions** | Listed only after a [run](#run-panel): each weight times the activation that met it for the selected token. |
| **Difference** | Listed only while [comparing](#comparing-two-models): each weight minus the same weight of the other model. |

### Zoomed out

When several weights share one pixel, one number has to stand for all of them.

![The Zoomed out and Colours lists](docs/images/ui/16-dropdown-zoomed-colours.png)

| Option | The pixel shows | Good for |
|---|---|---|
| **Mean** | The average. | Tensors whose values are not centred on zero, and the *Sorted by value* arrangement. Around zero it flattens to nothing quickly. |
| **RMS** (default) | The root mean square: typical magnitude, ignoring sign. | Seeing where weights are large. |
| **Max \|w\|** | The largest magnitude. | Finding outliers. |
| **Min** | The smallest value. | |
| **Max** | The largest value. | |
| **Range (max – min)** | The spread. | Seeing where values vary most. |

At one weight per pixel or closer, the weight itself is always shown, with its sign.

### Colours

The same corner of one tensor in each of the thirteen choices:

![The colour maps on the same tensor](docs/images/ui/17-colour-maps.png)

| Option | Low → middle → high |
|---|---|
| **Grey** | Black → grey → white. |
| **Blue – white – red** (default) | Blue for negative, white at the centre, red for positive. |
| **Purple – white – green**, **Brown – white – teal** | Two more maps with a light middle. |
| **Spectral** | Red → yellow → blue, with a light middle. |
| **Viridis**, **Inferno**, **Magma**, **Plasma**, **Cividis** | Dark to light in one sweep, so brightness alone tells low from high. |
| **Turbo** | A rainbow, blue → green → red. |
| **Hot** | Black → red → yellow → white. |
| **RGB triples** | Not a colour map: three consecutive weights of a row become the red, green and blue of one pixel, so every tensor is drawn a third as wide. Works with values, differences and contributions; codes stay grey. |

The list is longer than its box; scroll it for the last entries.

## Arrangements

**Arrangement** in the Display panel, or *View → Arrangement*, chooses where the weights are
placed. Colours, zoom levels, the 3D view, comparing and running a prompt work the same in
all three.

![The three arrangements of the same model](docs/images/ui/20-arrangements.png)

| Option | What you see |
|---|---|
| **Logical** (default) | Every tensor in its own shape, grouped by block, as described under [Canvas](#canvas). |
| **Physical** | One rectangle of all weights in the order they have in the file, blocks ignored. Each tensor is laid out in rows as wide as the rectangle, one tensor under the other, so each starts on a new row and its last row is only partly filled. Tensors can still be pointed at, selected and named; the status bar gives the row and column a weight has in its tensor. |
| **Sorted by value** | One rectangle of all weights of the model from the smallest, top left, to the largest. It sorts what **Show** shows: weights, codes, differences or contributions. The weights are no longer told apart by tensor, so there is nothing to select, and the [status bar](#status-bar) gives the rank of the weight under the pointer. Values are exact to within 0.05 %. *Zoomed out: Mean* shows the ramp best (used in the picture). |

## The 3D view

*View → 3D columns*, or **View: 3D columns** in the Display panel, stands the picture up: every
weight is a column as high as its value, in the colour it has in the flat view. Positive
weights rise from the ground and negative ones sink below it. Zoomed out, a column stands for
a group of weights and its height is what **Zoomed out** makes of them.

![The whole model in 3D](docs/images/ui/21-3d.png)

| # | Element | Meaning |
|---|---|---|
| 1 | Name tag | Floats above its tensor. Block names are shown while the tensors are too small for their own. |
| 2 | Columns | One per weight, or per group of weights when zoomed out. Columns stay a few pixels wide, so zooming in shows finer ones until each is a single weight. |
| 3 | Hint | The mouse controls, written at the bottom of the canvas. |

| Action | How |
|---|---|
| Turn the view, look from higher or lower | Drag |
| Move over the ground | Right-drag, middle-drag or `Shift`-drag; arrow keys |
| Zoom | Scroll |
| Details of a tensor | Point at it |
| Select / fit a tensor | Click / double-click |

In 3D the Display panel has two more rows:

![The extra Display rows in 3D](docs/images/ui/19-display-3d.png)

| # | Control | Meaning |
|---|---|---|
| 1 | **View** | **Flat** goes back to the flat picture. |
| 2 | **Height** | Stretches or flattens the columns, from 0.05 to 4. |
| 3 | **Drawn as** | **Columns**, or **Lines**: every column is replaced by thin vertical lines standing side by side without gaps, sixteen times as many as columns. A weight of zero has no line at all. |
| 4 | **Light** | **In the scene**: the light stays where it is while the view is turned. **With the camera**: it turns with the view. |
| 5 | **Light from** | The side the light comes from, 0° to 360° around the scene; with the camera, 0° is from behind it. |
| 6 | **Light height** | How high the light stands, from 0° (level) to 90° (straight above). |
| 7 | **Shading** | How strongly the light shades, from 0 (none: the colours of the flat view) to 3; 1 is the usual. |

![Columns and lines on the same tensor](docs/images/ui/22-3d-columns-lines.png)

Everything else in the Display panel applies as in the flat view, and so do comparing, running
a prompt and exporting a video. The written values and the minimap are not drawn in 3D.

## Background

*View → Background* sets the colour behind the tensors: **Dark** (default), **White**, or
**Grey sweep**, a light grey that rises to almost white.

![The three backgrounds](docs/images/ui/23-backgrounds.png)

## Tensor inspector

The middle of the inspector. Its title is **Selected tensor** when you have clicked one, and
**Tensor under pointer** otherwise, in which case it follows the mouse.

![Inspector section for a tensor](docs/images/ui/24-inspector-tensor.png)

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
| 10 | Histogram | How the values are spread, from a sample. Bar height is on a square-root scale so that the tails stay visible. Scroll to zoom in on part of the range, drag to move along it, double-click to see it all again. Point at a bar for its range of values and how many sampled weights fall in it. |
| 11 | Orange lines | The two ends of the colour scale at one weight per pixel. Values outside them are drawn in the end colours. Move **Width** and the lines move. |
| 12 | Axis labels | The lowest and highest value plotted. |
| 13 | Note | What the histogram counts, how many sampled values fell outside the plotted range, and a reminder of the mouse controls. |
| 14 | **Clear selection** | Deselects the tensor; the section follows the pointer again. Same as `Esc`. |

Rows that appear only sometimes:

| Row or mark | Meaning |
|---|---|
| **Drawn as** | The rectangle used on the canvas, when it differs from the shape: folded vectors and tensors with more than two dimensions. |
| `≈` after a figure | The figure comes from a sample. It becomes exact once the tensor has been read in full. |
| **Non-finite** | The tensor contains NaN, Inf, or both. |
| "Reading statistics…" | The first sample is still being read. |

The figures and the histogram follow **Show**: in *Quantization codes* they describe the
codes, in *Quantization steps* the steps, in *Contributions* the weight × input products, in
*Difference* the differences.

### Highlighting a range of values

Click a bar of the selected tensor's histogram and the weights with those values turn yellow
on the canvas, while the rest of the tensor is dimmed.

![Weights between 0.05 and 0.1 highlighted](docs/images/ui/25-highlight-canvas.png)

![The histogram with a highlighted range](docs/images/ui/26-highlight-panel.png)

| # | Element | Meaning |
|---|---|---|
| 1 | Yellow band | The range of values that is highlighted. |
| 2 | **Highlighted: 0.0500 … 0.1000** and **Clear** | The range in numbers. **Clear**, or a click on the same bar, removes the highlight. |

Zoomed out, a pixel turns yellow when the weights under it reach into the range. That is known
only from their smallest and largest value, so more lights up than at one weight per pixel.

## Model summary

The bottom of the inspector.

![Model section of the inspector](docs/images/ui/27-inspector-model.png)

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

![Status bar with a weight under the pointer](docs/images/ui/28-status.png)

| # | Element | Meaning |
|---|---|---|
| 1 | Tensor name | The tensor under the pointer. |
| 2 | `row` | Row of the weight under the pointer, counted from 0. |
| 3 | `col` | Column, counted from 0. |
| 4 | `value` | The exact value of that weight, read from the file. `(padding)` instead means the pointer is over the unused end of a folded vector. For quantized tensors, `code` follows with the raw stored integer. |
| 5 | **Zoom levels: 112 / 291 tensors** | Background work: how many tensors have had their zoomed-out pictures built. Disappears when all are done. Reads "on demand" when background building is off. |
| 6 | Progress bar | The same as a bar. |
| 7 | Zoom | `1.3 px per weight` when zoomed in; `963 weights per px` when zoomed out, counting the weights that share one pixel. |

Other messages that can appear:

| Message | Meaning |
|---|---|
| "Scroll to zoom, drag to pan, …" | The pointer is not over a tensor. |
| **Sampled preview** (amber) | Part of the picture is drawn from a sample of the weights. It is replaced once every weight has been read. |
| "Saved …" | Where *Export view as PNG* wrote its file. |
| Red text | Something failed, such as a file that could not be compared or opened. |
| "Recording video: token N of M" and **Cancel** | A [video](#exporting-a-video) is being recorded. "Writing the video…" follows while the file is finished. |
| "No model open" | Shown on the welcome screen. |

In *Contributions* mode the readout adds the activation and the product:

![Status bar in Contributions mode](docs/images/ui/29-status-contrib.png)

| Part | Meaning |
|---|---|
| `value` | The weight. |
| `× input` | The activation this weight's column was multiplied by for the selected token. |
| `=` | Their product: what this weight added to its output. This is what the canvas draws. |

In *Difference* mode it adds the other model:

![Status bar in Difference mode](docs/images/ui/30-status-diff.png)

| Part | Meaning |
|---|---|
| `value` | The weight in the open model. |
| `other` | The same weight in the model compared with. |
| `difference` | `value` minus `other`. This is what the canvas draws. |

In the *Sorted by value* arrangement there are no tensors to name:

![Status bar in the Sorted by value arrangement](docs/images/ui/31-status-sorted.png)

| Part | Meaning |
|---|---|
| `rank` | The position of the weight under the pointer among all weights of the model, counted from the smallest. |
| `value` | The value at that rank. |

## Run panel

Feeds a prompt through the model with a small built-in forward pass, generates a few tokens
(always the most likely one), and lets you step through the tokens to see what each did.
It needs a GGUF model with the `llama`, `qwen2` or `qwen3` architecture; for other files the
panel says so. Hide it with *View → Run panel*.

Before the first run the panel shows its first two rows, with a note where the token count
will be. This is the panel after a run, cut into its rows:

![Run panel after a run](docs/images/ui/32-run-panel.png)

| # | Control | Meaning |
|---|---|---|
| 1 | **Run** | Starts the run. Pressing `Enter` in the prompt box does the same. |
| 2 | **New tokens** | How many tokens to generate after the prompt. Drag the number or double-click to type. Generation also ends at the model's end-of-text token. |
| 3 | **Chat format** | Wraps the prompt as one user message in ChatML (`<\|im_start\|>user …`). Only for models that have those tokens. |
| 4 | Prompt | The text to feed in. Special tokens such as `<\|im_start\|>` can be typed directly. |
| 5 | **Play** / **Pause** | After *Run*, the selection walks through the tokens by itself. **Pause** stops the walk; **Play** resumes it, or starts again from the first token when it has reached the end. |
| 6 | **Speed** slider | How fast the selection moves while playing, on a logarithmic scale. |
| 7 | Speed value | From one token every ten seconds to twenty tokens a second. |
| 8 | **Cross-fade** | Ticked: the canvas fades from one token's picture to the next. Unticked: it swaps at once. |
| 9 | **Export video…** | Saves the walk through the tokens as an MP4 file. See [below](#exporting-a-video). Greyed out until a run has finished. |
| 10 | `17 tokens · 0.18 s per token` | Tokens so far, prompt and generated together, and how long the last generated token took. |
| 11 | **arcs** | Ticked: curved lines join the selected token to the tokens it looked at, thicker for more attention. |
| 12 | Layer | Which layer's attention tints the tokens. `layer all` averages over all layers. |
| 13 | Head | Which attention head. `head all` averages over all heads. |
| 14 | **All** | Back to all layers and all heads. Shown only when a layer or head is chosen. |
| 15 | Tinted token | The stronger the orange, the more the selected token looked at this one. |
| 16 | Selected token | White frame. The canvas, inspector and status bar show what the model did while processing it. Click any token to select it, or step with `[` and `]`; both pause playing. |
| 17 | Later tokens | Not tinted: a token can only look at itself and what came before. |
| 18 | **Predicted next** | The six tokens the model considered most likely to follow the selected token, with their probabilities. |

In token text, `·` stands for a space, `\n` for a line break and `∅` for an empty token.
Hover a tinted token for the exact share of attention it got:

![Tooltip of a token](docs/images/ui/35-token-tooltip.png)

While the model is still generating:

![Run panel while the model is generating](docs/images/ui/33-run-busy.png)

| # | Element | Meaning |
|---|---|---|
| 1 | **Run** greyed out | A run is in progress. |
| 2 | **Stop** | Ends generation after the current token. The tokens so far stay. |
| 3 | **Pause** | Playing is on: the selection follows along and waits at the newest token for the next one. |
| 4 | Spinner | The model is working. "Reading the tokenizer…" appears here for the first run on a model. |

### Attention head grid and the pin

At the right of the panel.

![The head grid with a tooltip, and the pin](docs/images/ui/34-head-grid.png)

| # | Element | Meaning |
|---|---|---|
| 1 | Grid | One cell per attention head. Columns are layers, first layer at the left; rows are heads. A bright cell is a head that put most of its attention on a single token; a dark cell is a head that spread it out. |
| 2 | Tooltip | For the cell under the pointer: its layer and head, the token it looked at most, and the share that token got. |
| 3 | Cell under the pointer | Click it to tint the tokens by that head alone; the Layer and Head boxes follow. Click it again to go back to all. |
| 4 | Pin | Blue: the panel stays open, which is how it starts. Click to unpin. |

Unpinned, the panel slides away when the pointer leaves it and leaves one line at the bottom
of the window. Point at that line to bring the panel back.

![The run panel slid away](docs/images/ui/36-run-strip.png)

### Exporting a video

**Export video…** asks for a file name and then records the walk through the tokens, at the
speed and with the cross-fade setting chosen. The video shows the window as it is (canvas, side
panels and run panel, without the menu and status bars), so set the zoom and the window size
first and leave them alone while it records. Every token is recorded once its picture is
complete. The status bar shows the progress and a **Cancel** button; `Esc` cancels too.

This needs [ffmpeg](https://ffmpeg.org) on the `PATH`.

### Exporting a turn of the 3D view

**File → Export a turn as video…** asks for a file name and then turns the 3D view once
around, from wherever it is turned to now, recording 30 frames a second. The video shows the 3D
view alone, at the size it has in the window, and ends one step short of where it started, so
it can be looped. **Turn takes**, below it in the menu, sets its length from 1 to 120 seconds.
The status bar shows "Recording video: frame N of M" and a **Cancel** button; `Esc` cancels
too. Afterwards the view is back where it was. The entry is greyed out in the flat view. From
the command line: `--turn turn.mp4`, with `--turn-seconds N` for the length.

With **GIF too** ticked, as it is at first, the turn is also saved as a GIF for a web page,
beside the video and under the same name: 640 pixels wide, 15 frames a second, playing over
and over. The status bar names both files when they are written. `--turn-no-gif` leaves it
out on the command line.

### What the canvas shows during a run

On the first token of a run, **Show** switches to *Contributions*. Weights never change while a
model runs; what changes is what flows through them. A matrix `W` turns an input `x` into
`W·x`, and cell `W[i][j]` adds `W[i][j] · x[j]` to output `i`. That product is drawn.

![The canvas in Contributions mode](docs/images/ui/37-canvas-contrib.png)

| # | Element | Meaning |
|---|---|---|
| 1 | A matrix | Strong cells are where an active input met a large weight. |
| 2 | Hatched tensor | Not multiplied by anything in this run (a norm gain). |
| 3 | Vertical stripes | Columns whose input was large for this token. They change from token to token. |

For the embedding table only the row of the selected token is kept. Zoomed out, contributions
are drawn from a sample of each tensor and the status bar says "Sampled preview"; from about
16 weights per pixel inwards every weight is read.

## Analysis window

*View → Analysis window* opens a window of charts that floats over the canvas. Drag its title
to move it, the triangle at the left folds it, and the cross closes it. Each tab works its
chart out on request.

### Logit lens

Needs a finished [run](#run-panel). It shows what the model would say next if it stopped after
each block.

![Logit lens](docs/images/ui/38-analysis-lens.png)

- A column is a token of the text; a row is a block, first block at the top.
- Each cell names the most likely next token at that point.
- The colour is the probability, at that point, of the token the model predicts in the end:
  dark where the model does not have its answer yet, bright where it does.
- The bottom line (`→·Paris`) is the final prediction for each column.
- Point at a cell for its details.

### Depth profile

One figure per block, from the first block on the left to the last on the right, with one line
per kind of tensor (`ffn_down`, `attn_q`, …; see the legend).

![Depth profile](docs/images/ui/39-analysis-profile.png)

| Button | The lines show |
|---|---|
| **Weight size** | The root mean square of the weights of each matrix. |
| **Outliers** | The largest weight of each matrix as a multiple of its root mean square. |
| **Change per block** | After a run: how much attention and the feed-forward network changed the selected token's vector. |
| **Difference** | While [comparing](#comparing-two-models): how much each matrix differs from the other model, relative to its size. |

### Neuron trace

One neuron of a block's feed-forward network: how strongly it fired for each token of the
text. Needs a finished run.

![Neuron trace](docs/images/ui/40-analysis-trace.png)

- **Block** and **Neuron** choose the neuron; drag the numbers or double-click to type.
- **Strongest for the selected token** picks the neuron of that block that fired most for the
  token selected in the run panel.
- Bars are red for a positive activation and blue for a negative one. The frame marks the
  selected token.
- On the canvas, press `N` with the pointer over a weight of `ffn_down`, `ffn_up` or `ffn_gate`
  to pick that weight's neuron.

### Rows and columns

The selected tensor in small, with the strength (root mean square) of every column along the
top and of every row down the left.

![Rows and columns](docs/images/ui/41-analysis-rows.png)

**Sort rows and columns by strength** puts the strongest first, which gathers what is spread
over the matrix into one corner. The line under the picture gives the range of strengths.

### Singular values

**Work out the singular values** computes them for the selected tensor; the chart then shows
them largest first, on a logarithmic scale.

![Singular values](docs/images/ui/42-analysis-singular.png)

A curve that falls away quickly means the matrix does most of its work in few directions. The
text under the chart gives the effective rank and how many values hold half, 90 % and 99 % of
the squared total. The smallest values are only accurate to about a ten-thousandth of the
largest.

### Embedding map

**Draw the map** places every token of the vocabulary as a point: its row of the embedding
table, seen along the two directions in which the rows differ most.

![Embedding map](docs/images/ui/43-analysis-map.png)

- **Find a token**: type a token to mark it on the map.
- The list at the right gives the tokens most like it, by the angle between their rows
  (1 is the same direction), and they are labelled on the map.
- The line above the list says how much of the differences between rows the two directions
  hold. It is little, so the map is a rough view.

## Comparing two models

*File → Compare with…* opens a second model. **Show** switches to *Difference*, and the window
title becomes `a − b`. The picture below is *File → Open sample comparison*.

![The canvas in Difference mode](docs/images/ui/44-compare.png)

| # | Element | Meaning |
|---|---|---|
| 1 | White tensor | Identical in both models: every difference is zero, drawn in the middle colour. |
| 2 | Coloured tensor | Changed throughout. Red where the open model is larger, blue where it is smaller. |
| 3 | Another changed tensor | With *Scale per: Tensor* each tensor has its own colour scale, which shows the pattern inside it. Switch to *Model* to see which tensors changed most. |
| 4 | Banded tensor | One band of rows changed differently from the rest of the tensor. |
| 5 | Thin red lines | A few changed rows in an otherwise identical tensor. |
| | Dots under a block | Its vectors, folded small. |

Tensors are matched by name and must have the same shape; the stored types may differ. A
tensor without a counterpart is hatched, with the reason written on it.

The model summary gains two rows:

![Model summary while comparing](docs/images/ui/45-compare-model.png)

| # | Field | Meaning |
|---|---|---|
| 1 | **Compared with** | The file name of the other model. |
| 2 | **Matched** | How many tensors of the open model have a counterpart in the other. |

And the tensor inspector describes the difference:

![Tensor inspector while comparing](docs/images/ui/46-compare-tensor.png)

| # | Field | Meaning |
|---|---|---|
| 1 | **Diff. RMS** | The typical size of the difference. |
| 2 | **Relative** | That size as a percentage of the typical size of the weights themselves. |
| 3 | Note | Mean, Std dev, Min and Max are of the difference. For an unchanged tensor it reads "Identical in both models."; for an unmatched one, "Not compared:" and the reason. |
| 4 | Histogram | Of the differences. |

**Type** reads `Q4_K − F16` when the two models store the tensor differently.

Set **Show** to *Weight values* to see the open model's own weights again without closing the
other model. The *Depth profile* tab of the [Analysis window](#analysis-window) plots the
difference block by block.
