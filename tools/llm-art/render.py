"""Renders the pictures listed in jobs.py with LLM Microscope.

    python tools/llm-art/render.py [id ...]

Pictures that exist already are skipped. Full-size PNGs go to target/llm-art/, what the page
shows to llm-art/img/, and what was done to llm-art/img/done.json.
"""

import json
import os
import subprocess
import sys
import time

from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from jobs import JOBS, MODELS  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EXE = os.path.join(ROOT, "target", "debug", "llm-microscope.exe")
RAW = os.path.join(ROOT, "target", "llm-art")
IMG = os.path.join(ROOT, "llm-art", "img")
DONE = os.path.join(IMG, "done.json")
WIDTH = 2400
SHOWN = 1600
# Seconds one picture may take.
LIMIT = 70 * 60

Image.MAX_IMAGE_PIXELS = None


def command(job, png):
    args = [EXE, MODELS[job["model"]][2], "--arrangement", job["arrangement"], "--display", job["display"],
            "--colormap", job["colormap"], "--aggregate", job["aggregate"], "--background", job["background"]]
    if job.get("compare"):
        args += ["--compare", MODELS[job["compare"]][2]]
    if job.get("select"):
        args += ["--select", job["select"]]
    if job.get("columns"):
        args += ["--3d"]
    if job.get("screenshot"):
        # A plant is drawn from the discs of the blocks: the zoom levels of the tensors
        # themselves are not all asked for, so there is no waiting for them.
        args += ["--screenshot", png] + ([] if job["arrangement"] == "plant" else ["--wait-build"])
    else:
        args += ["--export", png, "--export-width", str(WIDTH)]
        if not job.get("window"):
            args += ["--export-whole"]
    return args


def main():
    os.makedirs(RAW, exist_ok=True)
    os.makedirs(IMG, exist_ok=True)
    done = json.load(open(DONE)) if os.path.exists(DONE) else {}
    wanted = set(sys.argv[1:])
    for job in JOBS:
        id = job["id"]
        if wanted and id not in wanted:
            continue
        png = os.path.join(RAW, id + ".png")
        webp = os.path.join(IMG, id + ".webp")
        if id in done and os.path.exists(webp) and not wanted:
            continue
        if os.path.exists(png):
            os.remove(png)
        start = time.time()
        try:
            # A run that takes this long is stuck; subprocess.run stops it.
            run = subprocess.run(command(job, png), capture_output=True, text=True, errors="replace", timeout=LIMIT)
            said = run.stdout + run.stderr
        except subprocess.TimeoutExpired:
            said = "gave up waiting"
        seconds = round(time.time() - start)
        try:
            picture = Image.open(png).convert("RGB")
        except Exception as error:  # no picture, or half of one
            tail = [l for l in said.splitlines() if "WARN" not in l and "registry" not in l]
            print(f"FAILED {id} after {seconds} s: {error} | {' | '.join(tail[-2:])}", flush=True)
            continue
        if job.get("screenshot"):
            # Only the view itself, without the panels around it.
            w, h = picture.size
            picture = picture.crop((round(w * 0.168), round(h * 0.014), round(w * 0.870), round(h * 0.925)))
        full = picture.size
        if picture.width > SHOWN:
            picture = picture.resize((SHOWN, round(picture.height * SHOWN / picture.width)), Image.LANCZOS)
        picture.save(webp, "WEBP", quality=82, method=6)
        done[id] = dict(width=picture.width, height=picture.height, full=full, seconds=seconds,
                        bytes=os.path.getsize(webp))
        # Another run may have added pictures meanwhile.
        if os.path.exists(DONE):
            done = {**json.load(open(DONE)), id: done[id]}
        json.dump(done, open(DONE, "w"), indent=1)
        print(f"ok {id} {full[0]}x{full[1]} in {seconds} s, {os.path.getsize(webp) // 1024} KB", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
