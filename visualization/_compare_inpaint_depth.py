"""Montaje enfocado: inpainting con prior meshdepth vs mesh (depth malla vs DA3), recortado al objeto.

Lee taco_out/results_depthcompare/<acc>/<seq>/frame_<F>/<setup>/result_<setup>_withprior_<g>_<s>.png
y la mascara del setup para recortar. Filas = frames; columnas = ego | meshdepth | mesh por strength.
"""
import argparse
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from visualization.viz_utils import load, bbox_of, crop_resize, labeled, placeholder, pad_h, pad_w

OUT = "taco_out"
RES = os.path.join(OUT, "results_depthcompare")
CELL_H = 250
PAD = 40
G = "7.5"


def main(a):
    rows = []
    for f in a.frames:
        rd = os.path.join(RES, a.acc, a.seq, f"frame_{f}")
        src = os.path.join(OUT, a.acc, a.seq, str(f))
        ego = load(os.path.join(src, f"ego_{f}.png"))
        mask = np.array(Image.open(os.path.join(src, f"ego_{f}_{a.obj}_meshdepth_mask.png")).convert("L"))
        bb = bbox_of(mask, pad=PAD)
        if bb is None:
            print(f"[skip] frame {f}: mascara vacia")
            continue
        cells = [labeled(crop_resize(ego, bb, CELL_H), f"f{f} ego", (0, 255, 255))]
        for s in a.strengths:
            for setup in ("meshdepth", "mesh"):
                p = os.path.join(rd, setup, f"result_{setup}_withprior_{G}_{s}.png")
                img = load(p)
                col = (0, 255, 0) if setup == "meshdepth" else (255, 200, 0)
                cell = crop_resize(img, bb, CELL_H) if img is not None else placeholder(CELL_H, 160)
                cells.append(labeled(cell, f"{setup} s{s}", col))
        rows.append(np.hstack(pad_h(cells)))
    if not rows:
        raise SystemExit("nada que montar")
    rows = pad_w(rows)
    out = os.path.join(RES, f"COMPARE_{a.seq}_{a.obj}.png")
    Image.fromarray(np.vstack(rows)).save(out)
    print(f"[OK] {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--acc", required=True)
    ap.add_argument("--seq", required=True)
    ap.add_argument("--obj", required=True)
    ap.add_argument("--frames", nargs="+", required=True)
    ap.add_argument("--strengths", nargs="+", default=["0.6", "0.9"])
    main(ap.parse_args())
