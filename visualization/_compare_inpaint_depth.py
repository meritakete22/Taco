"""Montaje enfocado: inpainting con prior meshdepth vs mesh (depth malla vs DA3), recortado al objeto.

Lee taco_out/results_depthcompare/<acc>/<seq>/frame_<F>/<setup>/result_<setup>_withprior_<g>_<s>.png
y la mascara del setup para recortar. Filas = frames; columnas = ego | meshdepth | mesh por strength.
"""
import argparse
import os
import sys

import numpy as np
import cv2
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = "taco_out"
RES = os.path.join(OUT, "results_depthcompare")
CELL_H = 250
PAD = 40
G = "7.5"


def load(p):
    return np.array(Image.open(p).convert("RGB")) if os.path.exists(p) else None


def crop(img, bb):
    y0, y1, x0, x1 = bb
    c = img[y0:y1, x0:x1]
    w = max(int(c.shape[1] * CELL_H / max(c.shape[0], 1)), 1)
    return cv2.resize(c, (w, CELL_H))


def lab(cell, text, color=(255, 255, 255)):
    bar = np.zeros((24, cell.shape[1], 3), np.uint8)
    cv2.putText(bar, text, (5, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)
    return np.vstack([bar, cell])


def padh(cells):
    h = max(c.shape[0] for c in cells)
    return [np.pad(c, ((0, h - c.shape[0]), (0, 0), (0, 0))) for c in cells]


def main(a):
    rows = []
    for f in a.frames:
        rd = os.path.join(RES, a.acc, a.seq, f"frame_{f}")
        src = os.path.join(OUT, a.acc, a.seq, str(f))
        ego = load(os.path.join(src, f"ego_{f}.png"))
        mask = np.array(Image.open(os.path.join(src, f"ego_{f}_{a.obj}_meshdepth_mask.png")).convert("L"))
        ys, xs = np.where(mask > 127)
        H, W = mask.shape
        bb = (max(ys.min() - PAD, 0), min(ys.max() + PAD, H), max(xs.min() - PAD, 0), min(xs.max() + PAD, W))
        cells = [lab(crop(ego, bb), f"f{f} ego", (0, 255, 255))]
        for s in a.strengths:
            for setup in ("meshdepth", "mesh"):
                p = os.path.join(rd, setup, f"result_{setup}_withprior_{G}_{s}.png")
                img = load(p)
                col = (0, 255, 0) if setup == "meshdepth" else (255, 200, 0)
                cells.append(lab(crop(img, bb) if img is not None else np.zeros((CELL_H, 160, 3), np.uint8),
                                 f"{setup} s{s}", col))
        rows.append(np.hstack(padh(cells)))
    Wmax = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, Wmax - r.shape[1]), (0, 0))) for r in rows]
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
