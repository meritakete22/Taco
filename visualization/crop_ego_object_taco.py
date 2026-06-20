"""Recorta (aisla) el objeto en la imagen EGO usando las mascaras mesh y da3.

Para cada frame de taco_out/<acc>/<seq>/<frame>/ (excepto los acc 'cut'), aplica cada
mascara ego (mesh, da3) sobre la ego y guarda el objeto sobre fondo negro, a resolucion
ego completa (queda registrado con ego/mascara/prior).

In:  ego_<frame>.png + ego_<frame>_<obj>_<setup>_mask.png  (setup in {mesh, da3})
Out: ego_<frame>_<obj>_<setup>_objcrop.png   (mismo frame dir)
Uso: python visualization/crop_ego_object_taco.py [--setups mesh da3]
"""
import argparse
import re
from pathlib import Path

import numpy as np
import cv2
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
TACO_OUT = ROOT / "taco_out"
MASK_PAT = re.compile(r"^ego_(\d+)_((?:target|tool)_\d+)_(mesh|da3)_mask\.png$")


def main(a):
    accs = [d for d in TACO_OUT.iterdir()
            if d.is_dir() and d.name.startswith("(") and "cut" not in d.name.lower()]
    n_ok, n_skip = 0, 0
    for acc in sorted(accs):
        for mask_path in sorted(acc.rglob("ego_*_*_mask.png")):
            m = MASK_PAT.match(mask_path.name)
            if not m or m.group(3) not in a.setups:
                continue
            frame, obj, setup = m.group(1), m.group(2), m.group(3)
            d = mask_path.parent
            ego_path = d / f"ego_{frame}.png"
            if not ego_path.exists():
                print(f"[skip] sin ego: {ego_path}")
                n_skip += 1
                continue
            ego = np.array(Image.open(ego_path).convert("RGB"))
            mask = np.array(Image.open(mask_path).convert("L"))
            if mask.shape[:2] != ego.shape[:2]:
                mask = cv2.resize(mask, (ego.shape[1], ego.shape[0]),
                                  interpolation=cv2.INTER_NEAREST)
            obj_img = ego.copy()
            obj_img[mask <= 127] = 0          # fondo a negro, objeto = pixeles ego reales
            out = d / f"ego_{frame}_{obj}_{setup}_objcrop.png"
            Image.fromarray(obj_img).save(out)
            n_ok += 1
            print(f"[ok] {out.relative_to(TACO_OUT)}")
    print(f"\nDONE  generados={n_ok}  saltados={n_skip}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--setups", nargs="+", default=["mesh", "da3"])
    main(ap.parse_args())
