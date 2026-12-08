"""Records the animation at the top of the page: a prompt running through MiniCPM5 2B, stacked in 3D.

    python tools/llm-art/video.py

Needs ffmpeg. Writes llm-art/img/minicpm-prompt.gif and its first frame, shown while the GIF loads.
The app records with the settings it was last used with, apart from those given here.
"""

import os
import subprocess

from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EXE = os.path.join(ROOT, "target", "debug", "llm-microscope.exe")
MODEL = "D:/models/lmstudio/openbmb/MiniCPM5-2B-GGUF/MiniCPM5-2B-Q4_K_M.gguf"
MP4 = os.path.join(ROOT, "target", "llm-art", "minicpm-prompt.mp4")
GIF = os.path.join(ROOT, "llm-art", "img", "minicpm-prompt.gif")
WIDTH = 720
# The tower and, below it, the row of tokens, cut out of a 3840 x 1980 recording. Six frames a second.
FILTER = (
    f"[0:v]split=2[a][b];[a]crop=1700:1500:1160:170,scale={WIDTH}:-2:flags=lanczos[tower];"
    f"[b]crop=1270:52:645:1814,scale={WIDTH}:-2:flags=lanczos[strip];"
    "[tower][strip]vstack,setpts=N/6/TB,split[s0][s1];[s0]palettegen=max_colors=80:stats_mode=diff[p];"
    "[s1][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle"
)

os.makedirs(os.path.dirname(MP4), exist_ok=True)
subprocess.run([EXE, MODEL, "--arrangement", "stacked", "--colormap", "bluered", "--aggregate", "rms",
                "--background", "sweep", "--prompt", "The capital of France is", "--new-tokens", "10",
                "--video", MP4], check=True)
subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", MP4, "-filter_complex", FILTER, "-r", "6", GIF], check=True)
with Image.open(GIF) as gif:
    gif.seek(0)
    gif.convert("RGB").save(GIF[:-4] + "-poster.webp", "WEBP", quality=70, method=6)
print(os.path.getsize(GIF) // 1024, "KB")
