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
from visualization.viz_utils import load, bbox_of, crop_resize, labeled, vlabel, pad_h, pad_w

OUT = "taco_out"
CELL_H = 240
PAD = 50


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
        bb = bbox_of(mask, pad=PAD)
        if bb is None:
            print(f"[skip] frame {f}: mascara vacia")
            continue

        # diferencia entre priors (solo donde difieren -> region del objeto)
        diff = np.abs(prior_da3.astype(np.int16) - prior_mesh.astype(np.int16)).mean(axis=2).astype(np.uint8)
        m = mask > 127
        mean_in = float(diff[m].mean()) if m.any() else 0.0
        stats.append((f, mean_in))
        diff_vis = cv2.applyColorMap((np.clip(diff * 3, 0, 255)).astype(np.uint8), cv2.COLORMAP_INFERNO)
        diff_vis = cv2.cvtColor(diff_vis, cv2.COLOR_BGR2RGB)

        cells = [ego, depth, prior_da3, prior_mesh, diff_vis]
        row = [labeled(crop_resize(c, bb, CELL_H), cols[i],
                       color=(0, 255, 255) if i == 0 else (255, 255, 255))
               for i, c in enumerate(cells)]
        # encabezado de fila con el frame
        row[0] = np.hstack([vlabel(f"f{f}", row[0].shape[0]), row[0]])
        rows.append(np.hstack(pad_h(row)))
        print(f"frame {f}: diff medio en mascara = {mean_in:.2f} / 255")

    if not rows:
        raise SystemExit("nada que montar")
    grid = np.vstack(pad_w(rows))
    out_dir = os.path.join(OUT, "_depth_compare")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"{a.seq}_{a.obj}_depthcompare.png")
    Image.fromarray(grid).save(out)
    print(f"[OK] {out}")
    print("resumen diff medio (DA3 vs malla):", {f: round(s, 1) for f, s in stats})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--acc", required=True)
    ap.add_argument("--seq", required=True)
    ap.add_argument("--obj", required=True)
    ap.add_argument("--frames", type=int, nargs="+", required=True)
    main(ap.parse_args())
