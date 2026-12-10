# LLM Microscope

This is an application for visualising the weights of an LLM file. The goal is to be able to load and navigate any type of weights file (ggml/gguf, safetensors, etc including quantized files) and map their weights to an image. Each weight corresponds to a pixel when fully zoomed in. As you zoom out then groups of weights are averaged together to create a pixel. The value of each weight is mapped to a 0-255 grey level with other schemes such as grouping weights in threes to create a virtual RGB pixel.

A compilation of images: [https://josesimas.com/llm-art](https://josesimas.com/llm-art/)

## What the weight values look like

Most weights fall roughly between −0.1 and +0.1, in a bell-shaped spread around 0. Negative values are as common as positive ones.
Some tensors sit elsewhere. LayerNorm and RMSNorm gains are often near 1. Some models also have outlier weights with magnitudes of several units or more, and those outliers are a big reason quantization is hard.
Nothing in the math limits weights to 0–1. You may be thinking of probabilities or activations after a sigmoid or softmax. Those are outputs, not weights.

## How they're stored

Safetensors usually holds raw floats as fp32, fp16 or bf16. What's on disk is the actual signed value.
GGUF can hold floats too, but it usually holds quantized weights. Each block of weights (for example 32 of them) is stored as small integers, such as 4-bit codes from 0 to 15, plus a per-block scale and sometimes an offset. The real value is recovered as roughly scale × code + offset (in practice often scale × (code − 8)). The raw codes are non-negative integers, but they aren't fractions in 0–1, and the reconstructed weights are signed.

## Building and running

Needs a recent stable Rust toolchain.

```
cargo run --release                       # start with the welcome screen
cargo run --release -- path/to/model.gguf # open a file
cargo run --release -- --sample           # open a small synthetic model
```

Opening one part of a split model (`name-00001-of-00004.gguf` or `.safetensors`) opens all parts.
Files can also be dropped on the window. `--help` lists the remaining options, including
`--screenshot out.png`, which saves a picture of the window once the view has loaded and exits.

## Using it

Every tensor is a rectangle, `rows × cols`, one weight per unit. Tensors are grouped by block
(`blk.12`, `layers.12`, …) and the blocks are laid out left to right, wrapping into rows.
Vectors are folded into a block, and very tall matrices such as a token embedding are cut into
side-by-side bands so that they stay compact.

| Action | How |
|---|---|
| Zoom | mouse wheel or pinch; `+` / `-` |
| Pan | drag; arrow keys (Shift for bigger steps) |
| Fit the model, or the selected tensor | `F` |
| One weight per pixel | `1` |
| Select a tensor | click it, or pick it in the list on the left |
| Fit a tensor | double-click it |
| Clear the selection | `Esc` |

Click the name of a block (`blk.12`, `model`, …), which is shown above it while its tensors are
too small for names of their own, and a larger label opens that says what the block is for and
what each of its tensors does, in the order the model uses them. The name on a tensor
(`token_embd.weight · 130560 × 2048 · Q4_K`) does the same for that tensor. Click the name or
the label again to close it. The explanations are general descriptions of the transformer design,
matched to the tensors by their names.

Above about 56 pixels per weight the value of each weight is written in its cell. The status
bar shows the tensor, row, column and exact value under the pointer (and the raw code for
quantized tensors).

The *Display* panel controls the picture:

- **Show**: weight values or the raw quantization codes of quantized tensors (and differences or
  contributions, while comparing or after a run).
- **Zoomed out**: how the weights under one pixel are combined: mean, RMS, largest magnitude,
  minimum, maximum or range. RMS is the default: weights are centred on zero, so their mean
  flattens out quickly as you zoom out. At one weight per pixel the weight itself is always
  shown, with its sign.
- **Colours**, **Scale**, **Width**, **Centre**, **Curve**: the colour map and the range of values
  it spans. The default map is blue – white – red. The others are grey, two more with a light
  middle (purple – white – green, brown – white – teal), Spectral, Viridis, Inferno, Magma,
  Plasma, Cividis, Turbo and Hot. *RGB triples* is the odd one out: three
  consecutive weights of a row become the red, green and blue of one pixel, so every tensor is
  drawn a third as wide. It works with values, differences and contributions; codes stay grey.
  By default the range is ±3 standard deviations of what is on screen at the current
  zoom level, centred on zero (or on the mean, for tensors such as norm gains that sit far from
  zero).
- **Darkest** and **Brightness**: *Darkest* sets how bright the darkest point of the picture
  is, from black upwards; *Brightness* lightens or darkens the picture between that level and
  white. Both apply to the flat and the 3D view.
- **Scale per**: one colour scale per tensor, or one for the whole model.

NaN is drawn magenta and infinity cyan, at every zoom level.

Click a tensor to select it; the panel then shows its figures and the distribution of its
values. In that chart, scroll to zoom in on a part of the range, drag to move along it and
double-click to see it all again. Click a bar and the weights with those values turn yellow in
the picture while the rest of the tensor is dimmed; click the bar again, or *Clear*, to undo.
Zoomed out, a pixel turns yellow when the weights under it reach into the range, which is known
only from their smallest and largest value, so more lights up than at one weight per pixel.

*View → Background* swaps the dark background for white, or for a light grey that rises to
almost white.

## Arrangements

*Arrangement* in the *Display* panel (or *View → Arrangement*) chooses where the weights are
placed. Colours, zoom levels, the 3D view, comparing and running a prompt work the same in all
of them.

- **Logical** is the default described above: every tensor in its own shape, grouped by block.
- **Physical** is one rectangle of all weights in the order they have in the file, blocks
  ignored. Every tensor is laid out in rows as wide as the rectangle, one tensor under the
  other, so each starts on a new row and its last row is only partly filled. Tensors can still
  be pointed at, selected and named, and the status bar gives the row and column a weight has
  in its tensor.
- **Sorted by value** is one rectangle of all weights of the model from the smallest, top left,
  to the largest. It sorts what *Show* shows: weights, codes, differences, or the contributions
  for the selected token. The weights are no longer told apart by tensor, so there is nothing
  to select, and the status bar gives the rank of the weight under the pointer. Values are
  exact to within 0.05 %: the weights are counted into about a million narrow ranges of values
  instead of being kept in memory. *Zoomed out: Mean* shows the ramp best; with RMS both ends
  of the rectangle are strong and the middle, around zero, is weak.
- **Square spiral** is one square of all weights in the order they have in the file, wound into a
  spiral: the first weight is in the middle, the next one to its right, and the others go
  round anticlockwise, ring after ring, so each tensor is a square band and the last one in
  the file is the outermost. Pointing at a weight names its tensor and gives its row and
  column there, and a click selects that tensor. Tensor names and outlines are not drawn, RGB
  triples are not available, and tensors of a type that cannot be read are left out. Where
  *Show* has nothing for a tensor (no counterpart to compare with, or not used by the token)
  its weights are drawn as zero.
- **Round spiral** is the same on a disc: the first weight in the middle and the others round
  it in rings one weight thick, anticlockwise from the right, so each tensor is a round band.
  Everything said of the square spiral holds here too.
- **Square spiral, inverse** and **Round spiral, inverse** wind the file up from its end
  backwards: the last weight is in the middle and the first one outermost.
- **Stacked (3D)** stands the logical arrangement up, the way a network is usually drawn: every
  tensor keeps its shape and floats above the one before it, centred on one axis, with the
  embedding at the bottom, the blocks above it in order (the tensors of a block in the order
  of the file, blocks a little further apart) and the last normalization and the output head
  on top. It is only drawn in the 3D view. *Spacing* sets how far apart the tensors are:
  close together the stack looks like the usual picture, further apart you can look between
  them. Right-drag or Shift-drag moves up and down the stack, and double-clicking the
  background shows all of it again.
- **Square spiral (3D)** and **Round spiral (3D)** are the two spirals stood up, a bit like a
  helix: the spiral descends steadily as it winds outwards, so the first weight of the file is
  the top and the last tensor is the band at the foot. The square one is a stepped pyramid
  with the spiral as a ramp around it, the round one a cone. They are only drawn in the 3D
  view, from the same data as the flat spirals. *Spacing* sets how far one turn lies below
  the one before it, that is how steep the sides are. Right-drag or Shift-drag moves over the
  surface, pointing and clicking work as on the flat spirals, and double-clicking the
  background shows all of it again.
- **Helix (3D)** is the physical arrangement on one ribbon, coiled around a cylinder like a
  spring or a strip of film wound round a tube. The rectangle of all tensors is cut into
  bands, and each band follows the one above it along the ribbon, so the first weight of the
  file is at the top and the ribbon winds downwards to the last. Between one turn and the next
  there is space, through which the inside of the far side is seen, a little darker. It is
  only drawn in the 3D view, from the same data as the physical arrangement. *Spacing* sets
  how far apart the turns are. Dragging turns the helix around its axis, right-drag or
  Shift-drag moves around it and up and down, pointing and clicking work as in the physical
  arrangement, and double-clicking the background shows all of it again.
- **Sphere (3D)** is the physical arrangement wrapped around a sphere, like a map around a
  globe. The width of the rectangle of all tensors goes once around it and its rows go from
  pole to pole, so the first weight of the file is at the top pole, the last at the bottom
  one, and every tensor is a band around the sphere. Every weight has the same share of the
  surface, so towards the poles the weights get narrower and taller. It is only drawn in the
  3D view, from the same data as the physical arrangement, and *Spacing* has nothing to set
  here. Dragging turns the sphere about its middle, far enough to look at either pole,
  zooming goes up to its surface, pointing and clicking work as in the physical arrangement,
  and double-clicking the background shows all of it again.
- **Round spiral per block** keeps the groups of the logical arrangement, but draws each as
  one disc: all the weights of a block in the order of the file, wound into a round spiral
  from the middle, so each tensor is a ring of its block. The discs follow each other in rows,
  with the tensors outside the blocks (embedding, output) as the first, larger one. Pointing
  and clicking work as on the other spirals, and the name of a disc explains its block.

- **Plant** is the plant of *Plant (3D)* seen from above, drawn flat. The largest block is
  the base in the middle, a round spiral. Every other block is a stem that starts thin at the
  middle of the base, runs out to its own side and spreads at its end, and bends around the
  middle on the way, as the water of a turning sprinkler does: its round spiral drawn out along the stem, the first weights at the
  root and the last at the wide end. The stems are a golden angle apart, as the seeds of a
  sunflower are set, and all bend alike; they lie over the base, and the wide end of one lies
  over its neighbours where there is no room. Pointing
  and the names work as in *Round spiral per block*. The stems are only drawn in the window:
  an exported picture and *3D columns* show the blocks as discs at the ends of the stems.
- **Plant (3D)** grows the discs of *Round spiral per block* into a plant. The largest block
  is the base: its disc laid over a slice off the top of a sphere, the middle of the disc at
  the top and every weight with the same share of it. Every other block is a stem that starts
  at the top of the base: its round spiral is wound around the stem as a tight helix, one ring of the
  disc to a turn, so the first weight of the block is at the root and the last at the end,
  and each tensor is a band around its stem. A stem is thin at the root and widens towards
  its end like a trumpet, by as much as gives every weight the same share of its surface.
  The first stem stands almost upright and each next one bends over further, to another
  side, as the seeds of a sunflower are set. It is only drawn in the 3D view, and *Spacing*
  sets how long the stems are. Dragging turns the plant, right-drag or Shift-drag moves
  sideways and up and down, pointing and clicking work as on the discs, the name at the end
  of a stem explains its block, and double-clicking the background shows all of it again.

From the command line: `--arrangement physical`, `sorted`, `square`, `round`,
`square-inverse`, `round-inverse`, `stacked`, `square-3d`, `round-3d`, `helix`, `sphere`,
`block-spirals`, `plant-2d` or `plant`.

## Printing

*File → Export view as PNG* saves what the window shows, at the resolution of the window.
*File → Export large PNG for printing* draws the flat view again at a width of your choice, up
to 65,000 pixels, of either what the window shows or the whole picture. The window gives the
size in pixels and the size on paper at 300 dpi, which is also the resolution written into the
file. Only the weights are drawn, on the background of the view or on a transparent one: names,
outlines and written values are left out. Zoom levels that are not built yet are built first,
so the picture is exact rather than sampled; contributions of a prompt, which are never stored,
are sampled when zoomed out, as on screen. The picture is written strip by strip and needs
little memory whatever its size.

From the command line: `--export out.png`, with `--export-width 16000`, `--export-whole` and
`--export-transparent`.

## The 3D view

*View → 3D columns*, or *3D columns* in the *Display* panel, stands the picture up: every weight
is a column as high as its value, in the colour it has in the flat view. Positive weights rise
from the ground and negative ones sink below it. Zoomed out, a column stands for a group of
weights and its height is what *Zoomed out* makes of them, so RMS and the other magnitudes rise
from the low end of the colour scale. *Height* stretches or flattens the columns. *Drawn as:
Lines* replaces every column by a thin vertical line, one to two pixels wide in the middle of
the view. The lines of a tensor stand side by side without gaps, so there are sixteen times as
many as columns; a weight of zero has no line at all. Zoomed in beyond one weight per pixel a
line is as wide as its weight.

The light can be set in the same panel. *Light from* is the side it comes from and *Light
height* how high it stands, from level to straight above. *Light: In the scene* leaves it where
it is while the view is turned; *With the camera* turns it with the view, so that what faces
the camera is always lit the same way. *Shading* sets how strongly it shades the columns and
the shapes they stand on; at 0 every weight has exactly the colour of the flat view. From the
command line: `--light 120:60` for the two angles, `--light-follows` and `--shading 1.5`.

- Drag to turn the view and to look from higher or lower.
- Right-drag, middle-drag or Shift-drag to move over the ground; the arrow keys work too.
- Scroll to zoom. Columns stay a few pixels wide, so zooming in shows finer ones until each
  is a single weight.
- Point at a tensor for its details, click to select it, double-click to fit it.

Everything in the *Display* panel applies as in the flat view, and so do comparing two models,
running a prompt and exporting a video. Tensor names float above the tensors, and block names
while the tensors are too small for their own. The flat view's written values and minimap are not
drawn in 3D.

## Comparing two models

*File → Compare with…* opens a second model next to the one that is open, and the canvas then
shows the difference: each weight of the open model minus the same weight of the other. From
the command line: `llm-microscope a.gguf --compare b.gguf`. *File → Open sample comparison*
shows it on the synthetic model.

- Tensors are matched by name and must have the same shape. The stored types may differ, so a
  Q4_K_M file can be compared with the Q8_0 or F16 file of the same model to see the
  quantization error, or a fine-tune with its base.
- Identical weights are drawn in the middle colour (white on the default map). Tensors without
  a counterpart are hatched, with the reason.
- The inspector gives the size of the difference (RMS) and how large that is relative to the
  weights themselves; the status bar shows both values and their difference under the pointer.
- With *Scale per: Tensor* every tensor gets its own colour scale, which shows the pattern of
  change inside each tensor. Switch to *Model* to see which tensors changed most.
- *Show* switches between the difference and the open model's own weights; *File → Stop
  comparing* closes the second model.

The layout is that of the open model; tensors that exist only in the other model are not shown.

## Running a prompt

The *Run* panel under the canvas feeds a prompt through the model with a small built-in
forward pass, generates a few tokens (always the most likely one), and lists every token of the
prompt and the continuation. Click a token, or step with `[` and `]`, and the canvas switches to
*Contributions*: every weight multiplied by the activation that met it while the model
processed that token.

After *Run* the selection walks through the tokens by itself, from the first one of the prompt
to the newest one generated. The *Speed* slider sets the pace, from one token every ten seconds
to twenty a second; *Pause* stops the walk and *Play* resumes it, or starts it again from the
first token when it has reached the end. Clicking a token or pressing `[` or `]` also pauses.
With *Cross-fade* ticked, the canvas fades from one token's picture to the next instead of
swapping them at once.

*Export video…* saves that walk as an MP4 file, at the speed and with the cross-fade setting
chosen. The video shows the window as it is (canvas, side panels and run panel, without the menu
and status bars), so set the zoom and the window size first and leave them alone while it
records; Esc cancels. Every token is recorded once its picture is complete, so the video is
smooth however long the tiles take to load. This needs [ffmpeg](https://ffmpeg.org) on the
`PATH`. From the command line: `llm-microscope model.gguf --prompt "…" --video tokens.mp4`.

### A video of a turn in 3D

*File → Export a turn as video…* turns the 3D view once around, from wherever it is turned
to now, and saves that as an MP4 file. The video shows the 3D view alone, at the size it has
in the window, with the zoom, tilt and lighting as they are; it ends one step short of where
it started, so it loops without a jump. *Turn takes* below it sets how long the video is, 12
seconds unless changed. Leave the view alone while it records; Esc cancels, and the view is
back where it was afterwards. It works for every arrangement in 3D and for *3D columns*, and
needs ffmpeg as well. With *GIF too* ticked, as it is at first, the turn is also saved as a
GIF for a web page, beside the video and under the same name: 640 pixels wide, 15 frames a
second, playing over and over. From the command line:
`llm-microscope model.gguf --arrangement plant --turn turn.mp4 --turn-seconds 12`; add
`--turn-no-gif` for the video alone.

The pin at the right of the panel keeps it open, which is how it starts. Unpinned, the panel
slides away when the pointer leaves it, leaving a one-line strip at the bottom of the window;
point at the strip to bring it back.

Weights themselves never change while a model runs; what changes is what flows through them. A
matrix `W` turns an input vector `x` into `W·x`, and cell `W[i][j]` adds `W[i][j] · x[j]` to
output `i`. That product is what is drawn, so strong columns are the input features that were
active for the token, and strong cells are where an active feature met a large weight. For the
embedding table, only the row of the token is kept.

- Under the tokens, *Predicted next* lists what the model expected to follow the selected token.
- The tokens are tinted by attention: how much the selected token looked at each token up to
  itself, averaged over all layers and heads, or for the layer and head chosen above them.
- The grid at the right has one cell per attention head, layers left to right. A bright cell is a
  head that put most of its attention on a single token; hover to see which, click to tint the
  tokens by that head alone.
- The status bar shows the weight, its input and their product under the pointer.
- Zoomed out, contributions are drawn from a sample of each tensor ("Sampled preview"); from
  about 16 weights per pixel inwards every weight is read.
- Tensors that are not matrices in the forward pass (norm gains) are hatched.
- From the command line: `llm-microscope model.gguf --prompt "The capital of France is"`.
  `cargo run --release --example generate -- model.gguf "Prompt" 20` prints a continuation
  without the window.

This is for looking, not for speed. Weights are decoded from the file each time they are used,
so one token costs one pass over the whole file: about a quarter of a second for a 2B model on
a many-core machine, and proportionally longer for larger ones. Supported are GGUF models with
the `llama`, `qwen2`, `qwen3` or `qwen35` architecture and a byte-level BPE tokenizer. In Qwen 3.5
models (`qwen35`, which is also what Qwen 3.6 and later dense models use) three blocks out of
four have a gated delta net in place of attention: those blocks keep a memory instead of
looking back at earlier tokens, so they stay dark in the grid of attention heads. The
mixture-of-experts variants (`qwen35moe`) are not supported. Chat templates are
not applied; *Chat format* wraps the prompt as one ChatML user message for models that use
those tokens, and special tokens such as `<|im_start|>` can be typed into the prompt directly.
The tokenizer approximates each model's word-splitting rules, so unusual text may be split
differently from the reference implementation.

## How it stays fast

The model file is memory-mapped and never loaded. The 1:1 view and the first few zoom levels are
decoded straight from the file for the part on screen. Coarser levels are built once per tensor
in the background and kept in a cache (on Windows under `%LOCALAPPDATA%\llm-microscope`), which
takes roughly 3–4 % of the model's size; *Cache → Clear cache* removes it. Until a tensor has
been processed, the view is drawn from a sample of its weights and the status bar says
"Sampled preview".

## Formats

- safetensors: F64, F32, F16, BF16, signed and unsigned integers, BOOL.
- GGUF v1–v3: the same plain types plus Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, the K-quants (Q2_K to
  Q8_K), the IQ family (IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS)
  the ternary types TQ1_0 and TQ2_0, the one-bit Q1_0, and MXFP4 and NVFP4. Decoders are checked
  bit for bit against the `gguf` Python package, except Q1_0, MXFP4 and NVFP4, which follow
  llama.cpp's source and are checked by hand. Tensors of any other type (Q2_0, for example) are drawn as
  hatched placeholders.

Not supported yet: PyTorch pickle files, NumPy, ONNX and legacy GGML (pre-GGUF) files. See `docs/implementation-plan.md`.

## Analysis

**View → Analysis window** opens a window of charts that are worked out on request:

- **Logit lens** – after a run: a grid of tokens × blocks naming what the model would say next
  if it stopped after each block, coloured by the probability of its final answer.
- **Depth profile** – one point per block: weight size, outliers, how much attention and the
  feed-forward network changed the selected token's vector, or the difference from the model
  compared with.
- **Neuron trace** – one feed-forward neuron's activation for every token of the text. Press
  **N** over a weight of `ffn_down`, `ffn_up` or `ffn_gate` to pick that weight's neuron.
- **Rows and columns** – the selected tensor in small with the strength of every row and
  column along its edges, optionally with both sorted by strength.
- **Singular values** – the spectrum of the selected tensor and its effective rank.
- **Embedding map** – every token as a point along the two main directions of the embedding
  table; type a token to see where it lies and which tokens are most like it.

In the Run panel, **arcs** join the selected token to the tokens it looked at. In the Display
options, **Quantization steps** colours quantized tensors by the scale the quantizer chose for
each group of weights.

Command line: `--analysis lens|profile|trace|rows|singular|map`, `--find TEXT`,
`--neuron BLOCK:N`, `--display steps`.
