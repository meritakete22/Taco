"""Apila los overview_frame_<F>.png de varios frames en un unico PNG (etiqueta por frame).

Uso: python visualization/_combine_overviews.py --root "taco_out/results_mesh/(dust, brush, bowl)/20231005_191" --frames 30 60 90
"""
import argparse
from pathlib import Path

import numpy as np
import cv2
from PIL import Image


def banner(text, w, h=34):
    bar = np.zeros((h, w, 3), np.uint8)
    cv2.putText(bar, text, (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
    return bar


def main(a):
    root = Path(a.root)
    imgs = []
    for f in a.frames:
        p = root / f"frame_{f}" / f"overview_frame_{f}.png"
        if not p.exists():
            print(f"[skip] no existe {p}")
            continue
        imgs.append((f, np.array(Image.open(p).convert("RGB"))))
    if not imgs:
        raise SystemExit("[ERROR] no se encontro ningun overview")

    w = max(im.shape[1] for _, im in imgs)
    blocks = []
    for f, im in imgs:
        if im.shape[1] < w:
            im = np.pad(im, ((0, 0), (0, w - im.shape[1]), (0, 0)))
        blocks.append(banner(f"FRAME {f}", w))
        blocks.append(im)
        blocks.append(np.zeros((6, w, 3), np.uint8))  # separador

    out = Path(a.out) if a.out else root / "overview_all_frames.png"
    Image.fromarray(np.vstack(blocks)).save(out)
    print(f"[OK] {out}  ({np.vstack(blocks).shape[1]}x{np.vstack(blocks).shape[0]})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--frames", type=int, nargs="+", required=True)
    ap.add_argument("--out", default=None)
    main(ap.parse_args())
