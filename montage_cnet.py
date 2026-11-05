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
import numpy as np
from PIL import Image

from visualization.viz_utils import load, bbox_of, crop_resize, labeled, placeholder, pad_h

# raiz de salida; export TACO_OUT=... para aislar cada camara en su propio arbol
OUT = os.environ.get("TACO_OUT", "taco_out")
CELL_H = 320
PAD = 50


def lab(img, bb, text, color=(255, 255, 255)):
    cell = crop_resize(img, bb, CELL_H) if img is not None else placeholder(CELL_H)
    return labeled(cell, text, color)


def main(a):
    d = os.path.join(OUT, a.acc, a.seq, str(a.frame))
    g, s = a.guidance, a.strength
    mask = np.array(Image.open(os.path.join(d, f"ego_{a.frame}_{a.obj}_meshdepth_mask.png")).convert("L"))
    bb = bbox_of(mask, pad=PAD)
    if bb is None:
        raise SystemExit(f"[!] mascara meshdepth vacia para f{a.frame} {a.obj}: nada que montar")

    ego = load(os.path.join(d, f"ego_{a.frame}.png"))
    base = load(os.path.join(OUT, "results_cnet_base", a.acc, a.seq, f"frame_{a.frame}",
                             "meshdepth", f"result_meshdepth_withprior_{g}_{s}.png"))
    cm = load(os.path.join(OUT, "pruebas_cnet",
              f"result_cnetdepth_{a.seq}_f{a.frame}_meshdepth_ctrlmesh_prior_{g}_{s}.png"))
    cd = load(os.path.join(OUT, "pruebas_cnet",
              f"result_cnetdepth_{a.seq}_f{a.frame}_meshdepth_ctrlda3_prior_{g}_{s}.png"))

    cells = [lab(base, bb, "BASE (mesh mask + prior)", (0, 255, 0)),
             lab(cm, bb,   "ControlNet meshdepth (GT)", (0, 255, 0)),
             lab(cd, bb,   "ControlNet da3 depth",      (255, 200, 0)),
             lab(ego, bb,  "ego original",              (0, 255, 255))]

    outdir = os.path.join(OUT, "pruebas_cnet")
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, f"montage_{a.seq}_f{a.frame}_{a.obj}_g{g}_s{s}.png")
    Image.fromarray(np.hstack(pad_h(cells))).save(out)
    print("[OK]", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--acc", required=True); ap.add_argument("--seq", required=True)
    ap.add_argument("--frame", type=int, required=True); ap.add_argument("--obj", required=True)
    ap.add_argument("--guidance", default="7.5"); ap.add_argument("--strength", default="0.6")
    main(ap.parse_args())
