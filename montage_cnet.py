"""Montaje 4-paneles: BASE (sin ControlNet) | ControlNet meshdepth | ControlNet da3 | ego original.

Todos con la misma mascara (meshdepth) y el mismo prior; aisla el efecto del ControlNet-depth
y de la fuente de depth (GT vs DA3). Recorta al objeto con la bbox de la mascara meshdepth.

Lee:
  BASE   : taco_out/results_cnet_base/<acc>/<seq>/frame_<F>/meshdepth/result_meshdepth_withprior_<g>_<s>.png
  cnet GT: taco_out/pruebas_cnet/result_cnetdepth_<seq>_f<F>_meshdepth_ctrlmesh_prior_<g>_<s>.png
  cnet da3: taco_out/pruebas_cnet/result_cnetdepth_<seq>_f<F>_meshdepth_ctrlda3_prior_<g>_<s>.png
  ego    : taco_out/<acc>/<seq>/<F>/ego_<F>.png
Uso:
  python montage_cnet.py --acc "(brush, brush, box)" --seq 20230927_029 --frame 60 \
      --obj target_136 --guidance 7.5 --strength 0.6
"""
import argparse, os
import numpy as np, cv2
from PIL import Image

OUT = "taco_out"
CELL_H = 320
PAD = 50


def load(p):
    return np.array(Image.open(p).convert("RGB")) if os.path.exists(p) else None


def crop(img, bb):
    if img is None:
        return None
    y0, y1, x0, x1 = bb
    c = img[y0:y1, x0:x1]
    w = max(int(c.shape[1] * CELL_H / max(c.shape[0], 1)), 1)
    return cv2.resize(c, (w, CELL_H))


def lab(cell, text, color=(255, 255, 255)):
    if cell is None:
        cell = np.zeros((CELL_H, 240, 3), np.uint8)
        cv2.putText(cell, "FALTA", (10, CELL_H // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    bar = np.zeros((28, cell.shape[1], 3), np.uint8)
    cv2.putText(bar, text, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return np.vstack([bar, cell])


def main(a):
    d = os.path.join(OUT, a.acc, a.seq, str(a.frame))
    g, s = a.guidance, a.strength
    mask = np.array(Image.open(os.path.join(d, f"ego_{a.frame}_{a.obj}_meshdepth_mask.png")).convert("L"))
    ys, xs = np.where(mask > 127); H, W = mask.shape
    bb = (max(ys.min() - PAD, 0), min(ys.max() + PAD, H),
          max(xs.min() - PAD, 0), min(xs.max() + PAD, W))

    ego = load(os.path.join(d, f"ego_{a.frame}.png"))
    base = load(os.path.join(OUT, "results_cnet_base", a.acc, a.seq, f"frame_{a.frame}",
                             "meshdepth", f"result_meshdepth_withprior_{g}_{s}.png"))
    cm = load(os.path.join(OUT, "pruebas_cnet",
              f"result_cnetdepth_{a.seq}_f{a.frame}_meshdepth_ctrlmesh_prior_{g}_{s}.png"))
    cd = load(os.path.join(OUT, "pruebas_cnet",
              f"result_cnetdepth_{a.seq}_f{a.frame}_meshdepth_ctrlda3_prior_{g}_{s}.png"))

    cells = [lab(crop(base, bb), "BASE (mesh mask + prior)", (0, 255, 0)),
             lab(crop(cm, bb),   "ControlNet meshdepth (GT)", (0, 255, 0)),
             lab(crop(cd, bb),   "ControlNet da3 depth",      (255, 200, 0)),
             lab(crop(ego, bb),  "ego original",              (0, 255, 255))]
    h = max(c.shape[0] for c in cells)
    cells = [np.pad(c, ((0, h - c.shape[0]), (0, 0), (0, 0))) for c in cells]

    outdir = os.path.join(OUT, "pruebas_cnet")
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, f"montage_{a.seq}_f{a.frame}_{a.obj}_g{g}_s{s}.png")
    Image.fromarray(np.hstack(cells)).save(out)
    print("[OK]", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--acc", required=True); ap.add_argument("--seq", required=True)
    ap.add_argument("--frame", type=int, required=True); ap.add_argument("--obj", required=True)
    ap.add_argument("--guidance", default="7.5"); ap.add_argument("--strength", default="0.6")
    main(ap.parse_args())
