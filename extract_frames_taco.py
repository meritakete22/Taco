"""FASE A — Extrae frames TACO alineados (exo RAW + ego crudo) y sus intrinsecos K.

No des-distorsiona: la distCoeff de TACO tiene un k3~-19 patologico (el undistort de pantalla
completa da un ojo-de-pez); la RAW ya es ~rectilinea (~0.1px en el centro) -> se usa RAW + K raw.

In:  video exo/ego + calibracion (calibration.json, egocentric_intrinsic.txt).
Out: exo_<cam>_<frame>.png + _calib.txt, ego_<frame>.png + _calib.txt.
Uso (da3): python extract_frames_taco.py --acc <A> --seq <S> --frame <F>
"""
import os
import argparse
from pathlib import Path
import numpy as np
import cv2
from PIL import Image

import taco_io

# raiz de salida; export TACO_OUT=... para aislar cada camara en su propio arbol
OUT = os.environ.get('TACO_OUT') or str(Path(__file__).parent / 'taco_out')


def extract(acc, seq, cam, frame, out_root=OUT, base=taco_io.BASE_DEFAULT, save=True):
    p = taco_io.paths(acc, seq, base)
    out_dir = os.path.join(out_root, acc, seq, str(frame))   # agrupado por acc
    os.makedirs(out_dir, exist_ok=True)

    # --- EXO: leer raw (tratado como pinhole con K raw) ---
    calib = taco_io.load_exo_calib(acc, seq, cam, base)
    exo_img = taco_io.read_frame(p['exo_video'](cam), frame, rgb=True)
    K_exo = calib['K']

    # --- EGO: leer raw (ya pinhole, sin rotacion) ---
    K_ego, _ = taco_io.load_ego_calib(acc, seq, base)
    ego_img = taco_io.read_frame(p['ego_video'], frame, rgb=True)

    if save:
        Image.fromarray(exo_img).save(os.path.join(out_dir, f'exo_{cam}_{frame}.png'))
        np.savetxt(os.path.join(out_dir, f'exo_{cam}_{frame}_calib.txt'), K_exo)
        Image.fromarray(ego_img).save(os.path.join(out_dir, f'ego_{frame}.png'))
        np.savetxt(os.path.join(out_dir, f'ego_{frame}_calib.txt'), K_ego)
        print(f'[FASE A] guardado en {out_dir}')
        print(f'  exo {exo_img.shape}  K_exo=\n{K_exo}')
        print(f'  ego {ego_img.shape}  K_ego=\n{K_ego}')

    return {
        'exo_img': exo_img, 'K_exo': K_exo, 'calib': calib,
        'ego_img': ego_img, 'K_ego': K_ego, 'out_dir': out_dir,
    }


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--acc', default='(brush, brush, bowl)')
    ap.add_argument('--seq', default='20230919_036')
    ap.add_argument('--cam', default='21218078')
    ap.add_argument('--frame', type=int, default=100)
    a = ap.parse_args()
    extract(a.acc, a.seq, a.cam, a.frame)
    print('end')
