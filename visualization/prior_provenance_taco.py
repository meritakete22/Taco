"""Montaje de PROCEDENCIA del prior: de donde sale el objeto que se inserta antes del inpainting.

Compone en una sola imagen, para un (seq, frame, obj, setup):
  [EXO + contorno objeto] -> [COND (ref IP-Adapter)] -> [EGO void] -> [EGO mask] -> [EGO prior].
El objeto exo es la silueta de la malla (meshmask) salvo si se uso el label GT.

Out: ego_<F>_<obj>_<setup>_provenance.png
Uso: python visualization/prior_provenance_taco.py --seq <S> --frame <F> --obj <O> --setup da3
"""
import os
import argparse
import numpy as np
import cv2

OUT_ROOT = "taco_out"
H = 380  # alto comun de cada panel


def load(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    return img


def to_panel(img, title, h=H):
    if img is None:
        img = np.zeros((h, h, 3), np.uint8)
    scale = h / img.shape[0]
    img = cv2.resize(img, (max(1, int(img.shape[1] * scale)), h))
    bar = np.zeros((34, img.shape[1], 3), np.uint8)
    cv2.putText(bar, title, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return np.vstack([bar, img])


def main(seq, cam, frame, obj, setup):
    d = os.path.join(OUT_ROOT, seq, str(frame))
    is_mesh = "mesh" in setup
    exo_obj_mask = os.path.join(d, f"exo_{cam}_{frame}_{obj}_" + ("meshmask.png" if is_mesh else "mask.png"))

    exo = load(os.path.join(d, f"exo_{cam}_{frame}.png"))
    if exo is not None and os.path.exists(exo_obj_mask):
        m = cv2.imread(exo_obj_mask, cv2.IMREAD_GRAYSCALE)
        cnts, _ = cv2.findContours((m > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(exo, cnts, -1, (0, 0, 255), 4)

    cond = load(os.path.join(d, f"exo_{cam}_{frame}_{obj}_cond.png"))
    void = load(os.path.join(d, f"ego_{frame}_{obj}_{setup}_void.png"))
    mask = load(os.path.join(d, f"ego_{frame}_{obj}_{setup}_mask.png"))
    prior = load(os.path.join(d, f"ego_{frame}_{obj}_{setup}_prior.png"))

    panels = [
        to_panel(exo, "1. EXO + objeto (rojo)"),
        to_panel(cond, "2. COND (ref IP-Adapter)"),
        to_panel(void, "3. EGO void (entrada s/prior)"),
        to_panel(mask, "4. EGO mask"),
        to_panel(prior, "5. EGO PRIOR (entrada inpaint)"),
    ]
    hmax = max(p.shape[0] for p in panels)
    panels = [np.pad(p, ((0, hmax - p.shape[0]), (0, 0), (0, 0))) for p in panels]
    out = np.hstack(panels)
    out_path = os.path.join(d, f"ego_{frame}_{obj}_{setup}_provenance.png")
    cv2.imwrite(out_path, out)
    print(f"[OK] {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--cam", default="21218078")
    ap.add_argument("--frame", type=int, required=True)
    ap.add_argument("--obj", required=True)
    ap.add_argument("--setup", default="da3")
    a = ap.parse_args()
    main(a.seq, a.cam, a.frame, a.obj, a.setup)
