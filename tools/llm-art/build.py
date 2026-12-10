"""Writes llm-art/index.html from jobs.py and the pictures render.py made.

    python tools/llm-art/build.py
"""

import html
import os
import sys

from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from jobs import JOBS, MODELS  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SITE = os.path.join(ROOT, "llm-art")
# Every picture that exists, with its size.
DONE = {}
for _name in os.listdir(os.path.join(SITE, "img")):
    if _name.endswith(".webp"):
        with Image.open(os.path.join(SITE, "img", _name)) as _picture:
            DONE[_name[:-5]] = dict(width=_picture.width, height=_picture.height)

ARRANGEMENT = {
    "logical": "Logical", "physical": "Physical", "sorted": "Sorted by value", "square": "Square spiral",
    "round": "Round spiral", "square-inverse": "Square spiral, inverse", "round-inverse": "Round spiral, inverse",
    "stacked": "Stacked (3D)", "helix": "Helix (3D)", "sphere": "Sphere (3D)", "block-spirals": "Round spiral per block",
    "plant": "Plant (3D)", "plant-2d": "Plant",
}
DISPLAY = {"values": "Weight values", "rgb": "Weight values", "codes": "Quantization codes",
           "steps": "Quantization steps", "diff": "Difference"}
AGGREGATE = {"mean": "Mean", "rms": "RMS", "maxabs": "Max |w|", "min": "Min", "max": "Max",
             "range": "Range (max − min)"}
COLOURS = {
    "grey": "Grey", "bluered": "Blue – white – red", "purple": "Purple – white – green",
    "brown": "Brown – white – teal", "spectral": "Spectral", "viridis": "Viridis", "inferno": "Inferno",
    "magma": "Magma", "plasma": "Plasma", "cividis": "Cividis", "turbo": "Turbo", "hot": "Hot",
    "rgb": "RGB triples",
}
BACKGROUND = {"dark": "Dark", "white": "White", "sweep": "Sweep"}

# What each arrangement shows, in one sentence.
ABOUT = {
    "logical": "Every tensor is a rectangle, laid out block by block in the order the model uses them.",
    "physical": "The tensors in the order they are stored in the file.",
    "sorted": "Every weight of the model, sorted from the smallest to the largest.",
    "square": "All the weights in file order, wound outwards from the centre in a square spiral.",
    "round": "All the weights in file order, wound outwards from the centre in a round spiral.",
    "square-inverse": "A square spiral that starts at the end of the file and winds outwards towards its beginning.",
    "round-inverse": "A round spiral that starts at the end of the file and winds outwards towards its beginning.",
    "stacked": "The tensors stacked in the order the model uses them, one plate each.",
    "block-spirals": "One round spiral for each block of the model.",
    "plant-2d": "The largest block in the middle, and every other block a stem that bends out from it like the water of a turning sprinkler.",
    "plant": "The largest block as the base, and every other block a tight helix around a stem that grows from it.",
    "sphere": "Every weight in file order on the surface of a ball, the start of the file at the top pole.",
    "helix": "Every weight in file order on one ribbon, coiled round a cylinder from the top down.",
}

# The page, section by section: (title, Portuguese-style subtitle line, introduction, [(job id, note)]).
SECTIONS = [
    ("Reading a model", "Plain grey, one pixel per weight",
     "The plain views. Grey runs from the most negative weights, in black, to the most positive, in white. "
     "Nothing is rearranged, so what shows is the model's own structure: the repeating blocks, the long "
     "token tables, the rows and columns that carry more than their neighbours.",
     [
         ("minicpm-logical", "A whole small model at once. The two large slabs on the left are the token tables; "
                             "each cluster to the right and below is one block: attention above, feed-forward below."),
         ("minicpm-attention", "One matrix up close: the query weights of the first block's attention. The "
                               "horizontal bands are its heads."),
         ("minicpm-sorted", "The same model with every weight sorted. Most of the picture is close to white: "
                            "most weights are close to zero."),
         ("minicpm-stacked", "The same tensors as plates, in the order a token passes through them, with the "
                             "token tables at both ends."),
         ("minicpm-columns", "The attention matrix again, each weight a column as high as its value."),
         ("nemotron-physical", ""),
         ("embeddinggemma-logical", "A model that turns text into vectors rather than into more text."),
         ("qwen36-27b-logical", "Three blocks out of four in this model replace attention with a small memory; "
                                "the rhythm shows as every fourth cluster looking different."),
         ("gemma4-logical", ""),
         ("glm47-logical", "Zoomed out, each pixel here shows how far apart the weights under it are, "
                           "rather than their average."),
         ("qwen3-coder-logical", "A mixture-of-experts model: the feed-forward part of each block is a stack "
                                 "of many small experts."),
     ]),
    ("Spirals", "The whole file as one line, wound up",
     "Here the weights lose their rows and columns. They are read in file order as one long line and wound "
     "into a spiral, so each ring is a stretch of the file and each change of colour is the edge of a tensor. "
     "Zoomed out this far, every pixel stands for thousands of weights.",
     [
         ("qwen36-27b-blocks", "Sixty-four blocks and the token tables, a disc each."),
         ("qwen3-4b-round", ""),
         ("nemotron-square", ""),
         ("embeddinggemma-blocks", ""),
         ("gemma4-blocks", ""),
         ("amalia-round", ""),
         ("glm47-round-inverse", ""),
         ("qwen38-27b-round-hot", ""),
         ("minicpm-helix", ""),
         ("nemotron-helix", ""),
         ("minicpm-sphere", ""),
         ("nemotron-sphere", ""),
         ("minicpm-plant", ""),
         ("nemotron-plant", ""),
         ("qwen38-27b-square-hot", ""),
         ("qwen38-27b-square", ""),
         ("qwen35-35b-round", ""),
         ("qwen36-35b-round", ""),
         ("inkling-round", ""),
         ("qwen3-coder-square", ""),
     ]),
    ("Colour", "The same rectangles, other scales",
     "The logical layout again, with colour scales that spread the values further apart than grey can, and "
     "with other ways of combining the weights under one pixel: their strength (RMS), or the largest among them.",
     [
         ("qwen3-4b-logical", ""),
         ("amalia-logical", ""),
         ("bonsai-logical", "One bit per weight: every weight is plus or minus the scale of its block of 128, so what shows here is the scale."),
         ("muse-logical", ""),
         ("inkling-physical", ""),
         ("qwen4-logical", ""),
         ("mmproj-gemma4-logical", "Not a language model: the part that turns an image into vectors the "
                                   "language model can read."),
         ("mmproj-inkling-round", ""),
         ("mmproj-muse-square", ""),
     ]),
    ("What a fine-tune changes", "One model subtracted from another",
     "Two versions of the same model, weight by weight: the picture shows the difference. Blue is where the "
     "changed model is lower, red where it is higher, and white where nothing moved.",
     [
         ("qwen38-27b-diff", ""),
         ("qwen35-35b-diff", ""),
     ]),
    ("Adapters", "LoRA: a few million weights that steer a model",
     "A LoRA adapter does not replace a model's weights. It adds a pair of thin matrices beside some of them, "
     "small enough to train on one graphics card. Thin matrices make dull rectangles, so these are wound into "
     "spirals. Each ring is one of the matrices: in a freshly trained adapter half of them are still close to "
     "the zeros they started from.",
     [
         ("lora-08b-round", ""),
         ("lora-q25-05b-square", ""),
         ("lora-bio-blend-round", ""),
         ("lora-science-round", ""),
         ("lora-q25-15b-med-square", ""),
         ("lora-bio-know-round-inverse", ""),
         ("lora-medical-square", ""),
         ("lora-train-square", ""),
     ]),
    ("Giants", "A hundred gigabytes on one page",
     "The largest files here hold more than a hundred billion weights. At this size a single pixel covers "
     "millions of them, and what remains is the architecture: how many blocks, how wide, how many experts.",
     [
         ("glm45-logical", ""),
         ("glm45-physical", ""),
         ("qwen38-flash-logical", ""),
         ("qwen3-235b-logical", ""),
         ("deepseek-logical", ""),
         ("deepseek-bluered", ""),
     ]),
]

CSS = """
@font-face{font-family:"Cormorant Garamond";font-style:normal;font-weight:300 500;font-display:swap;src:url(fonts/cormorant-garamond.woff2) format("woff2")}
@font-face{font-family:"Cormorant Garamond Fallback";src:local("Times New Roman");ascent-override:95.27%;descent-override:29.59%;line-gap-override:0.00%;size-adjust:96.98%}
@font-face{font-family:"Inter";font-style:normal;font-weight:300 500;font-display:swap;src:url(fonts/inter.woff2) format("woff2")}
@font-face{font-family:"Inter Fallback";src:local("Arial");ascent-override:90.44%;descent-override:22.52%;line-gap-override:0.00%;size-adjust:107.12%}
:root{--paper:#f4f2ed;--paper-soft:#efece5;--ink:#26241f;--ink-soft:#5c574e;--ink-faint:#948d80;--line:#ddd8cd;--accent:#6b7264;--shadow:18px 18px 60px rgba(38,36,31,0.08);--font-display:"Cormorant Garamond","Cormorant Garamond Fallback",Georgia,serif;--font-sans:"Inter","Inter Fallback",system-ui,sans-serif;--maxw:1180px;--gutter:clamp(1.5rem,5vw,5rem)}
*{box-sizing:border-box}
html{-webkit-font-smoothing:antialiased;-moz-osx-font-smoothing:grayscale;scroll-behavior:smooth}
body{margin:0;background:var(--paper);color:var(--ink);font-family:var(--font-sans);font-weight:300;line-height:1.65;letter-spacing:.01em;font-size:16px}
img{display:block;max-width:100%}
a{color:inherit;text-decoration:none}
main{min-height:60vh}
.eyebrow{font-family:var(--font-sans);font-weight:400;font-size:.72rem;letter-spacing:.32em;text-transform:uppercase;color:var(--ink-faint);margin:0}
.site-header{position:-webkit-sticky;position:sticky;top:0;z-index:50;display:flex;align-items:center;justify-content:space-between;padding:1.4rem var(--gutter);background:color-mix(in srgb,var(--paper) 82%,transparent);-webkit-backdrop-filter:saturate(1.1) blur(10px);backdrop-filter:saturate(1.1) blur(10px);border-bottom:1px solid color-mix(in srgb,var(--line) 60%,transparent)}
.brand{font-family:var(--font-display);font-size:1.5rem;font-weight:400;letter-spacing:.02em;line-height:1;display:flex;align-items:baseline;gap:.6rem}
.brand-sub{font-family:var(--font-sans);font-size:.62rem;letter-spacing:.34em;color:var(--ink-faint)}
.brand-sub,.site-nav{text-transform:uppercase}
.site-nav{display:flex;gap:2rem;font-size:.78rem;letter-spacing:.18em}
.site-nav a{color:var(--ink-soft);padding-bottom:2px;border-bottom:1px solid transparent;transition:color .3s,border-color .3s}
.site-nav a:hover,.site-nav a[aria-current]{color:var(--ink);border-color:var(--ink-soft)}
.collection-hero{max-width:var(--maxw);margin:0 auto;padding:clamp(3rem,9vh,7rem) var(--gutter) clamp(2rem,5vh,4rem)}
.collection-hero .pt{font-family:var(--font-display);font-style:italic;font-size:1.2rem;color:var(--ink-faint);margin:0}
.collection-hero h1{font-family:var(--font-display);font-weight:300;font-size:clamp(2.6rem,6.5vw,5rem);margin:.4rem 0 1.2rem;line-height:1}
.collection-hero h1 em{font-style:italic;color:var(--ink-soft)}
.collection-hero p.lede{max-width:54ch;color:var(--ink-soft);font-size:1.05rem;line-height:1.8}
.hero-grid{display:grid;grid-template-columns:1fr 1fr;gap:clamp(2rem,6vw,5rem);align-items:start}
.hero-motion{margin:0}
.motion-frame{position:relative;background:var(--paper-soft);box-shadow:var(--shadow);overflow:hidden}
.motion-frame img{width:100%;height:auto}
.motion-frame noscript img{position:absolute;inset:0}
.hero-motion figcaption{margin-top:1.1rem}
.hero-motion h3{font-family:var(--font-display);font-weight:400;font-size:1.5rem;margin:0;line-height:1.15}
.hero-motion .format{font-size:.7rem;letter-spacing:.2em;text-transform:uppercase;color:var(--ink-faint);white-space:nowrap}
.hero-motion .note{margin:.55rem 0 0;color:var(--ink-soft);font-size:.92rem}
.collection-hero p.lede a{color:var(--ink);border-bottom:1px solid var(--ink-faint);transition:border-color .3s}
.collection-hero p.lede a:hover{border-color:var(--ink)}
.contents{display:flex;flex-wrap:wrap;gap:.6rem 2rem;margin-top:2.2rem;font-size:.78rem;letter-spacing:.18em;text-transform:uppercase}
.contents a{color:var(--ink-soft);padding-bottom:2px;border-bottom:1px solid var(--line);transition:color .3s,border-color .3s}
.contents a:hover{color:var(--ink);border-color:var(--ink-soft)}
.section{max-width:var(--maxw);margin:0 auto;padding:clamp(3rem,8vh,6rem) var(--gutter) 0}
.section-head{display:flex;align-items:flex-end;justify-content:space-between;gap:2rem;padding-bottom:2.4rem;margin-bottom:3rem;border-bottom:1px solid var(--line)}
.section-head h2{font-family:var(--font-display);font-weight:300;font-size:clamp(1.8rem,4vw,2.8rem);margin:.5rem 0 0;line-height:1.05}
.section-head p{margin:0;max-width:52ch;color:var(--ink-soft);font-size:.95rem}
.gallery{max-width:var(--maxw);margin:0 auto;padding:0 var(--gutter) clamp(2rem,5vh,4rem);display:grid;grid-template-columns:repeat(12,1fr);gap:clamp(2.4rem,5vw,4rem) clamp(1.2rem,3vw,2.6rem);align-items:start}
.plate{margin:0}
.span-6{grid-column:span 6}.span-12{grid-column:span 12}
.plate button{all:unset;display:block;cursor:zoom-in;width:100%;overflow:hidden;background:var(--paper-soft);box-shadow:var(--shadow)}
.plate button:focus-visible{outline:2px solid var(--accent);outline-offset:4px}
.plate img{width:100%;height:auto;transition:transform 1.6s cubic-bezier(.2,.8,.2,1)}
.plate button:hover img{transform:scale(1.02)}
.plate.light button{border:1px solid var(--line)}
.plate figcaption{margin-top:1.1rem}
.plate.span-12 figcaption{display:grid;grid-template-columns:1fr 1fr;gap:clamp(1.2rem,3vw,2.6rem);align-items:start}
.plate-head{display:flex;align-items:baseline;justify-content:space-between;gap:1rem}
.plate h3{font-family:var(--font-display);font-weight:400;font-size:1.5rem;margin:0;line-height:1.15}
.plate .format{font-size:.7rem;letter-spacing:.2em;text-transform:uppercase;color:var(--ink-faint);white-space:nowrap}
.plate .note{margin:.55rem 0 0;color:var(--ink-soft);font-size:.92rem;max-width:52ch}
.settings{margin:.9rem 0 0;padding-top:.8rem;border-top:1px solid var(--line);display:grid;grid-template-columns:max-content 1fr;gap:.25rem 1.2rem;font-size:.86rem}
.plate.span-12 .settings{margin-top:.2rem}
.settings dt{font-size:.66rem;letter-spacing:.22em;text-transform:uppercase;color:var(--ink-faint);padding-top:.22rem}
.settings dd{margin:0;color:var(--ink-soft)}
.colophon{max-width:var(--maxw);margin:0 auto;padding:clamp(3rem,8vh,6rem) var(--gutter) clamp(4rem,10vh,7rem)}
.colophon-inner{border-top:1px solid var(--line);padding-top:2.5rem;display:grid;grid-template-columns:.8fr 1.2fr;gap:clamp(2rem,6vw,5rem)}
.colophon h2{font-family:var(--font-display);font-weight:300;font-size:clamp(1.8rem,4vw,2.8rem);margin:.5rem 0 0;line-height:1.05}
.colophon p{margin:0 0 1rem;color:var(--ink-soft);font-size:.95rem;max-width:60ch}
.site-footer{border-top:1px solid var(--line);padding:clamp(3rem,7vh,5rem) var(--gutter) 2.5rem;background:var(--paper-soft)}
.footer-inner{max-width:var(--maxw);margin:0 auto;display:grid;grid-template-columns:repeat(3,1fr);gap:2.5rem}
.footer-col{display:flex;flex-direction:column;gap:.4rem;font-size:.92rem;color:var(--ink-soft)}
.footer-name{font-family:var(--font-display);font-size:1.4rem;color:var(--ink);margin:0 0 .3rem}
.footer-line{margin:0}
.footer-col a:hover{color:var(--accent)}
.footer-nav{gap:.55rem}
.footer-fine{max-width:var(--maxw);margin:3rem auto 0;font-size:.72rem;letter-spacing:.06em;color:var(--ink-faint)}
.lightbox{position:fixed;inset:0;z-index:100;background:color-mix(in srgb,#1c1b17 92%,transparent);display:flex;flex-direction:column;align-items:center;justify-content:center;padding:clamp(1rem,5vw,4rem);animation:fade .4s ease}
.lightbox[hidden]{display:none}
.lightbox img{max-width:100%;max-height:calc(100% - 3rem);object-fit:contain;box-shadow:0 30px 80px rgba(0,0,0,.4)}
.lightbox p{margin:1rem 0 0;color:rgba(244,242,237,.7);font-size:.74rem;letter-spacing:.22em;text-transform:uppercase;text-align:center}
.lightbox-arrow,.lightbox-close{position:absolute;background:none;border:none;color:rgba(244,242,237,.7);cursor:pointer;font-family:var(--font-sans);transition:color .3s}
.lightbox-arrow:hover,.lightbox-close:hover{color:#fff}
.lightbox-close{top:clamp(1rem,3vw,2rem);right:clamp(1rem,3vw,2.4rem);font-size:.74rem;letter-spacing:.22em;text-transform:uppercase}
.lightbox-arrow{top:50%;transform:translateY(-50%);font-size:2rem;line-height:1;padding:1rem;user-select:none}
.lightbox-arrow.prev{left:clamp(.5rem,2vw,2rem)}
.lightbox-arrow.next{right:clamp(.5rem,2vw,2rem)}
@keyframes fade{0%{opacity:0}to{opacity:1}}
.js .reveal{opacity:0;transform:translateY(18px);transition:opacity 1s ease,transform 1s cubic-bezier(.2,.8,.2,1)}
.js .reveal.is-visible{opacity:1;transform:none}
@media (prefers-reduced-motion:reduce){.js .reveal{opacity:1;transform:none;transition:none}html{scroll-behavior:auto}}
@media (max-width:820px){.hero-grid{grid-template-columns:1fr}.span-6{grid-column:span 12}.plate.span-12 figcaption{grid-template-columns:1fr;gap:0}.plate.span-12 .settings{margin-top:.9rem}.colophon-inner{grid-template-columns:1fr}.footer-inner{grid-template-columns:1fr;gap:2rem}}
@media (max-width:540px){.site-header{padding:1rem var(--gutter)}.brand{font-size:1.25rem}.site-nav{gap:1.2rem}.section-head{flex-direction:column;align-items:flex-start;gap:1rem}.plate-head{flex-direction:column;gap:.2rem}.plate .format{white-space:normal}}
"""

SCRIPT = """
document.documentElement.classList.add('js');
addEventListener('DOMContentLoaded', () => {
  const seen = new IntersectionObserver(entries => {
    for (const e of entries) if (e.isIntersecting) { e.target.classList.add('is-visible'); seen.unobserve(e.target); }
  }, { rootMargin: '0px 0px -8% 0px' });
  document.querySelectorAll('.reveal').forEach(el => seen.observe(el));

  // The animation is fetched once the page itself has loaded, and replaces its first frame.
  const still = document.querySelector('img[data-motion]');
  if (still && !matchMedia('(prefers-reduced-motion: reduce)').matches) {
    const start = () => {
      const moving = new Image();
      moving.onload = () => { still.src = moving.src; };
      moving.src = still.dataset.motion;
    };
    if (document.readyState === 'complete') start(); else addEventListener('load', start);
  }

  const plates = [...document.querySelectorAll('.plate')];
  const box = document.querySelector('.lightbox');
  const image = box.querySelector('img');
  const label = box.querySelector('p');
  let at = 0, opener = null;
  const show = i => {
    at = (i + plates.length) % plates.length;
    const img = plates[at].querySelector('img');
    image.src = img.src;
    image.alt = img.alt;
    label.textContent = img.alt;
  };
  const close = () => { box.hidden = true; document.body.style.overflow = ''; if (opener) opener.focus(); };
  plates.forEach((plate, i) => plate.querySelector('button').addEventListener('click', e => {
    opener = e.currentTarget;
    show(i);
    box.hidden = false;
    document.body.style.overflow = 'hidden';
    box.querySelector('.lightbox-close').focus();
  }));
  box.querySelector('.lightbox-close').addEventListener('click', close);
  box.querySelector('.prev').addEventListener('click', () => show(at - 1));
  box.querySelector('.next').addEventListener('click', () => show(at + 1));
  box.addEventListener('click', e => { if (e.target === box) close(); });
  addEventListener('keydown', e => {
    if (box.hidden) return;
    if (e.key === 'Escape') close();
    if (e.key === 'ArrowLeft') show(at - 1);
    if (e.key === 'ArrowRight') show(at + 1);
  });
});
"""

HEADER = """<header class="site-header"><a class="brand" href="/">José Simas<span class="brand-sub">Photography</span></a><nav class="site-nav" aria-label="Primary"><a href="/#collections">Collections</a><a href="/llm-art/" aria-current="page">LLM Art</a><a href="/about.html">About</a></nav></header>"""

FOOTER = """<footer class="site-footer" id="contact"><div class="footer-inner"><div class="footer-col"><p class="footer-name">José Simas</p><p class="footer-line">Capelo, Ilha do Faial — Açores, Portugal</p></div><div class="footer-col"><a href="mailto:josesimas@pm.me">josesimas@pm.me</a><a href="tel:+351917038196">+351 917 038 196</a></div><nav class="footer-col footer-nav" aria-label="Collections"><a href="/collections/postcards-from-faial.html">Postcards from Faial</a><a href="/collections/a-thousand-waves.html">A Thousand Waves</a><a href="/collections/beyond-the-green.html">Beyond the Green</a><a href="/collections/this-is-the-sea.html">This is the Sea</a></nav></div><p class="footer-fine">© 2026 José Simas. All rights reserved.</p></footer>"""

e = html.escape
BY_ID = {j["id"]: j for j in JOBS}


def slug(title):
    return "".join(c if c.isalnum() else "-" for c in title.lower()).strip("-")


def settings(job):
    rows = [("Arrangement", ARRANGEMENT[job["arrangement"]])]
    if job.get("columns"):
        rows.append(("View", "3D columns"))
    if job.get("select"):
        rows.append(("Tensor", job["select"] + ".weight"))
    rows.append(("Show", DISPLAY[job["display"]]))
    if job.get("compare"):
        rows.append(("Compared with", MODELS[job["compare"]][0]))
    rows += [("Zoomed out", AGGREGATE[job["aggregate"]]), ("Colours", COLOURS[job["colormap"]]),
             ("Background", BACKGROUND[job["background"]])]
    return "".join(f"<dt>{e(k)}</dt><dd>{e(v)}</dd>" for k, v in rows)


def plate(job, note, span, delay):
    info = DONE[job["id"]]
    name, kind, _ = MODELS[job["model"]]
    alt = f"{name} — {ARRANGEMENT[job['arrangement']]}, {COLOURS[job['colormap']].lower()}"
    text = " ".join(t for t in (ABOUT["stacked" if job["arrangement"] == "stacked" else job["arrangement"]]
                                if not job.get("select") else "", note) if t)
    light = " light" if job["background"] == "white" else ""
    return (
        f'<figure class="plate reveal span-{span}{light}" style="transition-delay:{delay}ms">'
        f'<button type="button" aria-label="View {e(alt)}">'
        f'<img alt="{e(alt)}" loading="lazy" decoding="async" width="{info["width"]}" height="{info["height"]}" '
        f'src="img/{job["id"]}.webp"/></button>'
        f'<figcaption><div><div class="plate-head"><h3>{e(name)}</h3><span class="format">{e(kind)}</span></div>'
        f'<p class="note">{e(text)}</p></div>'
        f'<dl class="settings">{settings(job)}</dl></figcaption></figure>'
    )


def gallery(items):
    """Square pictures go side by side, wide ones across the page."""
    items = [(BY_ID[i], note) for i, note in items if i in DONE and i in BY_ID]
    square = lambda j: DONE[j["id"]]["width"] / DONE[j["id"]]["height"] < 1.2  # noqa: E731
    # Pair the squares up: a square without a square after it takes the next one from further down.
    ordered, rest = [], list(items)
    while rest:
        first = rest.pop(0)
        ordered.append(first)
        if square(first[0]):
            mate = next((k for k, it in enumerate(rest) if square(it[0])), None)
            if mate is not None:
                ordered.append(rest.pop(mate))
    out, k = [], 0
    while k < len(ordered):
        job, note = ordered[k]
        paired = square(job) and k + 1 < len(ordered) and square(ordered[k + 1][0])
        if paired:
            out.append(plate(job, note, 6, 0))
            out.append(plate(*ordered[k + 1], 6, 120))
            k += 2
        else:
            out.append(plate(job, note, 12, 0))
            k += 1
    return "".join(out), len(ordered)


def motion():
    """The animation beside the title: its first frame at once, the GIF when it has loaded."""
    name = "minicpm-prompt"
    if not os.path.exists(os.path.join(SITE, "img", name + ".gif")):
        return ""
    with Image.open(os.path.join(SITE, "img", name + ".gif")) as gif:
        width, height = gif.size
    alt = "MiniCPM5 2B stacked in 3D while a prompt runs through it, token by token"
    rows = [("Arrangement", "Stacked (3D)"), ("Prompt", "The capital of France is"),
            ("Show", "Contributions"), ("Zoomed out", "RMS"), ("Colours", "Blue – white – red"),
            ("Scale", "± σ, width 2.2 σ, asinh curve"), ("Brightness", "1.30"), ("Background", "Sweep")]
    return (
        f'<figure class="hero-motion reveal" style="transition-delay:150ms">'
        f'<div class="motion-frame"><img alt="{e(alt)}" width="{width}" height="{height}" '
        f'src="img/{name}-poster.webp" data-motion="img/{name}.gif"/>'
        f'<noscript><img alt="{e(alt)}" width="{width}" height="{height}" src="img/{name}.gif"/></noscript></div>'
        f'<figcaption><div class="plate-head"><h3>MiniCPM5 2B</h3><span class="format">GGUF · Q4_K_M</span></div>'
        f'<p class="note">The model answering, one token at a time. For each token, every weight is coloured by '
        f'what it contributed for that token: red where it added, blue where it subtracted.</p>'
        f'<dl class="settings">{"".join(f"<dt>{e(k)}</dt><dd>{e(v)}</dd>" for k, v in rows)}</dl>'
        f'</figcaption></figure>'
    )


def main():
    body, links, total, models = [], [], 0, set()
    for title, sub, intro, items in SECTIONS:
        plates, count = gallery(items)
        if not count:
            continue
        total += count
        models.update(BY_ID[i]["model"] for i, _ in items if i in DONE)
        links.append(f'<a href="#{slug(title)}">{e(title)}</a>')
        body.append(
            f'<section class="section" id="{slug(title)}"><div class="reveal"><div class="section-head"><div>'
            f'<p class="eyebrow">{e(sub)}</p><h2>{e(title)}</h2></div><p>{e(intro)}</p></div></div></section>'
            f'<div class="gallery">{plates}</div>'
        )
    description = ("Pictures of the weights of large language models, one pixel per weight, made with "
                   "LLM Microscope. Each picture names its model and the settings used.")
    cover = "https://josesimas.com/llm-art/img/qwen36-27b-blocks.webp"
    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>LLM Art — José Simas</title>
<meta name="description" content="{e(description)}"/>
<meta property="og:title" content="LLM Art — José Simas"/>
<meta property="og:description" content="{e(description)}"/>
<meta property="og:image" content="{cover}"/>
<meta property="og:type" content="website"/>
<meta name="twitter:card" content="summary_large_image"/>
<meta name="twitter:title" content="LLM Art — José Simas"/>
<meta name="twitter:description" content="{e(description)}"/>
<meta name="twitter:image" content="{cover}"/>
<link rel="preload" href="fonts/cormorant-garamond.woff2" as="font" crossorigin="" type="font/woff2"/>
<link rel="preload" href="fonts/inter.woff2" as="font" crossorigin="" type="font/woff2"/>
<style>{CSS}</style>
<script>{SCRIPT}</script>
</head>
<body>
{HEADER}
<main>
<header class="collection-hero"><div class="hero-grid"><div class="reveal">
<p class="pt">Arte de pesos</p>
<h1>The weights,<br/>and the <em>patterns</em><br/>underneath.</h1>
<p class="lede">One thing I realised during the development of <a href="https://tinker.click/">Tinker.click</a> was how different models could be. They have different "personalities", some are chatty, others are serious and laconic and some are hands-on let's get the job done. This got me thinking if these traits are somehow visible or derived from their physical composition and ultimately led me to develop this idea of an LLM Microscope. I don't know if this is significant in scientific terms but the visual result is interesting and, at times, stunning. In this page you will find a number of images created with the <a href="https://github.com/josesimas/llm-microscope">LLM Microscope</a> which you can build from its Github repository (installer coming soon).</p>
<nav class="contents" aria-label="Sections">{"".join(links)}</nav>
</div>{motion()}</div></header>
{"".join(body)}
<section class="colophon"><div class="colophon-inner reveal"><div><p class="eyebrow">Colophon</p><h2>How these were made</h2></div><div>
<p>The pictures come straight out of LLM Microscope: the flat ones from <em>Export large PNG for printing</em>, 2400 pixels wide and reduced to 1600 for this page, the 3D ones and the three largest models from the window itself, which is why those show the names of the blocks and a small map in the corner. The settings listed beside each picture are the ones in the app's Display panel; everything not listed was left as the app starts.</p>
<p>The models are GGUF files as published for local use, most of them quantized to four or eight bits per weight, and the adapters are safetensors files. Where two files of the same model existed, only one is shown.</p>
</div></div></section>
</main>
{FOOTER}
<div class="lightbox" hidden role="dialog" aria-modal="true" aria-label="Picture"><button type="button" class="lightbox-close">Close</button><button type="button" class="lightbox-arrow prev" aria-label="Previous">‹</button><img alt=""/><p></p><button type="button" class="lightbox-arrow next" aria-label="Next">›</button></div>
</body>
</html>
"""
    open(os.path.join(SITE, "index.html"), "w", encoding="utf-8", newline="\n").write(page)
    placed = {i for _, _, _, items in SECTIONS for i, _ in items}
    print(f"{total} pictures of {len(models)} models")
    print("rendered but not on the page:", sorted(set(DONE) & set(BY_ID) - placed))
    print("on the page list but not rendered:", sorted(placed - set(DONE)))


if __name__ == "__main__":
    main()
