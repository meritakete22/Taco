"""Extrae el PRIOR del objeto AISLADO (el objeto reproyectado/recoloreado que genera el metodo),
sin la escena ego: prior ∩ mascara -> objeto sobre fondo negro. NO es la imagen que entra al
inpainting (esa es la ego completa con el objeto insertado); esta es solo el prior generado.

Out: ego_<F>_<obj>_<setup>_priorobj.png
Uso: python visualization/prior_object_taco.py --seq <S> --frame <F> --obj <O> --setup da3
"""
import os
import argparse
import cv2

OUT_ROOT = "taco_out"


def main(seq, cam, frame, obj, setup):
    d = os.path.join(OUT_ROOT, seq, str(frame))
    prior = cv2.imread(os.path.join(d, f"ego_{frame}_{obj}_{setup}_prior.png"))
    mask = cv2.imread(os.path.join(d, f"ego_{frame}_{obj}_{setup}_mask.png"), cv2.IMREAD_GRAYSCALE)
    if prior is None or mask is None:
        raise FileNotFoundError(f"faltan prior/mask de setup '{setup}' en {d}")
    obj_only = prior.copy()
    obj_only[mask <= 127] = 0
    out = os.path.join(d, f"ego_{frame}_{obj}_{setup}_priorobj.png")
    cv2.imwrite(out, obj_only)
    print(f"[OK] {out}  (px objeto={(mask>127).sum()})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--cam", default="21218078")
    ap.add_argument("--frame", type=int, required=True)
    ap.add_argument("--obj", required=True)
    ap.add_argument("--setup", default="da3")
    a = ap.parse_args()
    main(a.seq, a.cam, a.frame, a.obj, a.setup)
