"""Compara los MAPAS DE PROFUNDIDAD exo del objeto: DA3 vs malla (meshdepth).

Requiere haber volcado ambos con denseDA3_taco.py --dump-depth (da3 y mesh):
  exo_<f>_<obj>_da3depth.npy / _vis.png   y   exo_<f>_<obj>_meshdepth.npy / _vis.png

Por frame (recortado al objeto en la exo) muestra:
  exo original | profundidad DA3 | profundidad malla | |diferencia| (mm)
Las dos profundidades se pintan con el MISMO rango (vmin/vmax compartido) para que los
colores sean comparables; la columna de diferencia es métrica (milímetros).

Uso (raiz):
  python visualization/compare_depth_maps_taco.py --acc "(brush, brush, box)" \
      --seq 20230928_046 --obj target_093 --frames 30 60 90
"""
import argparse
import os
import sys

import numpy as np
import cv2
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from visualization.viz_utils import bbox_of, crop_resize, labeled, vlabel, pad_h, pad_w

OUT = "taco_out"
CELL_H = 240
PAD = 40


def cmap_shared(depth, vmin, vmax):
    vis = np.zeros((*depth.shape, 3), np.uint8)
    m = depth > 0
    if m.any():
        norm = np.clip((depth - vmin) / max(vmax - vmin, 1e-6), 0, 1)
        cm = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        vis[m] = cv2.cvtColor(cm, cv2.COLOR_BGR2RGB)[m]
    return vis


def main(a):
    cols = ["exo original", "profundidad DA3", "profundidad malla", "|diferencia| mm"]
    rows = []
    stats = []
    for f in a.frames:
        d = os.path.join(OUT, a.acc, a.seq, str(f))
        base = f"exo_{f}_{a.obj}"
        exo = np.array(Image.open(os.path.join(d, f"exo_{a.cam}_{f}.png")).convert("RGB"))
        pda3 = os.path.join(d, f"{base}_da3depth.npy")
        pmesh = os.path.join(d, f"{base}_meshdepth.npy")
        if not (os.path.exists(pda3) and os.path.exists(pmesh)):
            print(f"[skip] frame {f}: faltan npy de profundidad")
            continue
        da3 = np.load(pda3)
        mesh = np.load(pmesh)
        # region comun para normalizar y comparar
        both = (da3 > 0) & (mesh > 0)
        if not both.any():
            print(f"[skip] frame {f}: sin solape de profundidad")
            continue
        vals = np.concatenate([da3[da3 > 0], mesh[mesh > 0]])
        vmin, vmax = np.percentile(vals, 2), np.percentile(vals, 98)

        diff = np.zeros_like(da3)
        diff[both] = np.abs(da3[both] - mesh[both]) * 1000.0   # mm
        mean_mm = float(diff[both].mean())
        med_mm = float(np.median(diff[both]))
        stats.append((f, mean_mm, med_mm))

        diff_norm = np.clip(diff / max(np.percentile(diff[both], 95), 1e-6), 0, 1)
        diff_vis = np.zeros((*diff.shape, 3), np.uint8)
        cm = cv2.applyColorMap((diff_norm * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        diff_vis[both] = cv2.cvtColor(cm, cv2.COLOR_BGR2RGB)[both]

        bb = bbox_of(da3 > 0, pad=PAD)
        cells = [exo, cmap_shared(da3, vmin, vmax), cmap_shared(mesh, vmin, vmax), diff_vis]
        row = [labeled(crop_resize(c, bb, CELL_H), cols[i], color=(0, 255, 255) if i == 0 else (255, 255, 255))
               for i, c in enumerate(cells)]
        row[0] = np.hstack([vlabel(f"f{f}", row[0].shape[0]), row[0]])
        rows.append(np.hstack(pad_h(row)))
        print(f"frame {f}: diff profundidad media={mean_mm:.1f}mm mediana={med_mm:.1f}mm "
              f"(rango comun {vmin:.3f}-{vmax:.3f} m)")

    if not rows:
        raise SystemExit("nada que montar")
    rows = pad_w(rows)
    out_dir = os.path.join(OUT, "_depth_compare")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"{a.seq}_{a.obj}_DEPTHMAPS.png")
    Image.fromarray(np.vstack(rows)).save(out)
    print(f"[OK] {out}")
    print("resumen diff (mm):", {f: (round(me, 1), round(md, 1)) for f, me, md in stats})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--acc", required=True)
    ap.add_argument("--seq", required=True)
    ap.add_argument("--obj", required=True)
    ap.add_argument("--cam", default="21218078")
    ap.add_argument("--frames", type=int, nargs="+", required=True)
    main(ap.parse_args())
