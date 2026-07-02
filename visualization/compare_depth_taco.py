"""Compara el prior con profundidad de DA3 vs profundidad de malla (meshdepth).

Misma mascara (malla), solo cambia la PROFUNDIDAD usada para levantar el prior, asi que la
diferencia aisla el efecto de la depth. Por frame (recortado al objeto) muestra:
  ego | profundidad malla (ego) | prior DA3-depth (mesh) | prior mesh-depth | |diferencia|

Requiere haber generado antes (env da3):
  denseDA3_taco.py ... --depth-source mesh --setups meshdepth   (prior meshdepth)
  mesh_depth_taco.py ...                                         (mapa de profundidad)
y que exista el prior 'mesh' (DA3-depth) de corridas previas.

Uso (desde la raiz):
  python visualization/compare_depth_taco.py --acc "(brush, brush, box)" --seq 20230928_046 \
      --obj target_093 --frames 30 60 90
"""
import argparse
import os
import sys

import numpy as np
import cv2
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

OUT = "taco_out"
CELL_H = 240
PAD = 50


def load(p):
    return np.array(Image.open(p).convert("RGB")) if os.path.exists(p) else None


def bbox_of(mask, pad=PAD):
    ys, xs = np.where(mask > 127)
    if not len(ys):
        return None
    H, W = mask.shape
    return (max(ys.min() - pad, 0), min(ys.max() + pad, H),
            max(xs.min() - pad, 0), min(xs.max() + pad, W))


def crop_resize(img, bb):
    y0, y1, x0, x1 = bb
    c = img[y0:y1, x0:x1]
    w = max(int(c.shape[1] * CELL_H / max(c.shape[0], 1)), 1)
    return cv2.resize(c, (w, CELL_H))


def hbar(text, w, h=26, color=(255, 255, 255)):
    bar = np.zeros((h, w, 3), np.uint8)
    cv2.putText(bar, text, (6, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return bar


def labeled(cell, text, color=(255, 255, 255)):
    return np.vstack([hbar(text, cell.shape[1], color=color), cell])


def main(a):
    cols = ["ego original", "profundidad malla", "prior depth DA3", "prior depth malla", "|diferencia|"]
    rows = []
    stats = []
    for f in a.frames:
        d = os.path.join(OUT, a.acc, a.seq, str(f))
        base = f"ego_{f}_{a.obj}"
        ego = load(os.path.join(d, f"ego_{f}.png"))
        depth = load(os.path.join(d, f"ego_{f}_{a.obj}_meshdepth_vis.png"))
        prior_da3 = load(os.path.join(d, f"{base}_mesh_prior.png"))
        prior_mesh = load(os.path.join(d, f"{base}_meshdepth_prior.png"))
        mask = np.array(Image.open(os.path.join(d, f"{base}_meshdepth_mask.png")).convert("L"))
        if any(x is None for x in (ego, depth, prior_da3, prior_mesh)):
            print(f"[skip] frame {f}: falta algun fichero")
            continue

        # diferencia entre priors (solo donde difieren -> region del objeto)
        diff = np.abs(prior_da3.astype(np.int16) - prior_mesh.astype(np.int16)).mean(axis=2).astype(np.uint8)
        m = mask > 127
        mean_in = float(diff[m].mean()) if m.any() else 0.0
        stats.append((f, mean_in))
        diff_vis = cv2.applyColorMap((np.clip(diff * 3, 0, 255)).astype(np.uint8), cv2.COLORMAP_INFERNO)
        diff_vis = cv2.cvtColor(diff_vis, cv2.COLOR_BGR2RGB)

        bb = bbox_of(mask)
        cells = [ego, depth, prior_da3, prior_mesh, diff_vis]
        row = [labeled(crop_resize(c, bb), f"{cols[i]}" if not i else cols[i],
                       color=(0, 255, 255) if i == 0 else (255, 255, 255))
               for i, c in enumerate(cells)]
        # encabezado de fila con el frame
        row[0] = np.hstack([_vlabel(f"f{f}", row[0].shape[0]), row[0]])
        rows.append(np.hstack(_pad_h(row)))
        print(f"frame {f}: diff medio en mascara = {mean_in:.2f} / 255")

    if not rows:
        raise SystemExit("nada que montar")
    Wmax = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, Wmax - r.shape[1]), (0, 0))) for r in rows]
    grid = np.vstack(rows)
    out_dir = os.path.join(OUT, "_depth_compare")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"{a.seq}_{a.obj}_depthcompare.png")
    Image.fromarray(grid).save(out)
    print(f"[OK] {out}")
    print("resumen diff medio (DA3 vs malla):", {f: round(s, 1) for f, s in stats})


def _vlabel(text, h, w=28):
    bar = np.zeros((h, w, 3), np.uint8)
    cv2.putText(bar, text, (3, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
    return bar


def _pad_h(cells):
    h = max(c.shape[0] for c in cells)
    return [np.pad(c, ((0, h - c.shape[0]), (0, 0), (0, 0))) for c in cells]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--acc", required=True)
    ap.add_argument("--seq", required=True)
    ap.add_argument("--obj", required=True)
    ap.add_argument("--frames", type=int, nargs="+", required=True)
    main(ap.parse_args())
