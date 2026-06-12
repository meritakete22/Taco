"""FASE B — Mascara del objeto en la exo (del labelmap GT).

Carga el labelmap exo (1024x750), extrae la binaria del label del objeto y la sube a la
resolucion RAW (2048x1500) con NEAREST. Llama a FASE A. No des-distorsiona (espacio RAW).
El recorte cond (referencia IP-Adapter) NO se genera aqui: lo produce denseDA3_taco desde
la silueta de la malla (el recorte del label era poco fiable y quedaba sobrescrito).

In:  <cam>_masks.npy + exo PNG (FASE A).
Out: exo_..._mask.png (binaria), exo_..._overlay.png (validacion visual).
Uso (da3): python load_mask_taco.py --acc <A> --seq <S> --frame <F> --label 4 --obj <O>
"""
import os
import argparse
import numpy as np
from PIL import Image

import taco_io
from extract_frames_taco import extract


def build_mask(acc, seq, cam, frame, label, obj,
               base=taco_io.BASE_DEFAULT, faseA=None, save=True):
    if faseA is None:
        faseA = extract(acc, seq, cam, frame, base=base, save=False)
    exo_img = faseA['exo_img']
    calib = faseA['calib']
    out_dir = faseA['out_dir']

    mask_idx = taco_io.frame_to_maskidx(frame)
    # binaria del label, reescalada (NEAREST) a la resolucion RAW exo (w,h)
    mask = taco_io.load_exo_mask_label(acc, seq, cam, mask_idx, label,
                                       target_size=calib['size'], base=base)
    active = int((mask > 127).sum())

    if save:
        os.makedirs(out_dir, exist_ok=True)
        Image.fromarray(mask).save(os.path.join(out_dir, f'exo_{cam}_{frame}_{obj}_mask.png'))
        ov = exo_img.copy()
        green = np.zeros_like(ov); green[:, :, 1] = 255
        m = (mask > 127)[..., None]
        ov = np.where(m, (0.5 * ov + 0.5 * green).astype(np.uint8), ov)
        Image.fromarray(ov).save(os.path.join(out_dir, f'exo_{cam}_{frame}_{obj}_overlay.png'))
        print(f'[FASE B] obj={obj} label={label} mask_idx={mask_idx} active_px={active}')
        print(f'  guardado en {out_dir}')

    return {'mask': mask, 'active_px': active, 'out_dir': out_dir}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--acc', default='(brush, brush, bowl)')
    ap.add_argument('--seq', default='20230919_036')
    ap.add_argument('--cam', default='21218078')
    ap.add_argument('--frame', type=int, default=100)
    ap.add_argument('--label', type=int, default=4)
    ap.add_argument('--obj', default='target_024')
    a = ap.parse_args()
    fa = extract(a.acc, a.seq, a.cam, a.frame, save=True)
    build_mask(a.acc, a.seq, a.cam, a.frame, a.label, a.obj, faseA=fa, save=True)
    print('end')
