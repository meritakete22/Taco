"""FASE D (comparativa) — inpainting prior-vs-negro por setup.

Por (frame, setup) corre el inpainting en 2 variantes: prior (lienzo = ego_..._<setup>_prior.png)
y negro (region del objeto en negro = void, SIN prior), barriendo strength x guidance y cargando
SDXL una sola vez. Devuelve a resolucion NATIVA, guarda el INPUT (pre) y un overview por frame.

In:  ego_..._<setup>_{prior,void,mask}.png + cond (de denseDA3_taco / project_mesh / load_mask).
Out: taco_out/<outdir>/<seq>/frame_<F>/<setup>/result_<setup>_{withprior,negro}_<g>_<s>.png
     + _input.png + overview_frame_<F>.png.
Uso (tfm): python visualization/compare_taco.py --frames 10 65 --setups da3 mesh \
     --strengths 0.6 0.9 --guidances 7.5 --steps 30
"""
import argparse
import shutil
from pathlib import Path

import numpy as np
import cv2
from PIL import Image

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # raiz del repo (script en subcarpeta)
from AutoInpainting_taco import cargar_pipeline, ejecutar_inpainting, TACO_OUT

CELL_H = 230
PAD = 60


# --------------------------------------------------------------------------- viz
def object_bbox(mask_path, pad=PAD):
    m = np.array(Image.open(mask_path).convert("L")) > 127
    Hn, Wn = m.shape
    ys, xs = np.where(m)
    return (max(ys.min() - pad, 0), min(ys.max() + pad, Hn),
            max(xs.min() - pad, 0), min(xs.max() + pad, Wn), Hn, Wn)


def crop_cell(path, bbox):
    by0, by1, bx0, bx1, Hn, Wn = bbox
    if not path or not Path(path).exists():
        return None
    img = np.array(Image.open(path).convert("RGB"))
    h, w = img.shape[:2]
    sx, sy = w / Wn, h / Hn
    c = img[int(by0 * sy):int(by1 * sy), int(bx0 * sx):int(bx1 * sx)]
    cw = max(int(c.shape[1] * CELL_H / max(c.shape[0], 1)), 1)
    return cv2.resize(c, (cw, CELL_H))


def label_bar(text, w, h=24, color=(255, 255, 255)):
    bar = np.zeros((h, w, 3), np.uint8)
    cv2.putText(bar, text, (5, h - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return bar


def labeled(cell, text, w_ref, color=(255, 255, 255)):
    if cell is None:
        cell = np.zeros((CELL_H, w_ref, 3), np.uint8)
    return np.vstack([label_bar(text, cell.shape[1], color=color), cell])


def _pad_row(cells):
    h = max(c.shape[0] for c in cells)
    return [np.pad(c, ((0, h - c.shape[0]), (0, 0), (0, 0))) for c in cells]


def build_overview(frame_dir, ego_path, bbox, rows_spec, combos, file_for):
    """rows_spec = lista de (mode, variant, tag). file_for(mode,variant,tag,g,s)->path.
    Layout: cabecera fina de etiquetas (cols: PRE + cada (g,s)); fila superior = ego original
    REPETIDA en cada columna (referencia, sin distorsion); debajo una fila por (modo,variante)."""
    hh = 26
    ncol = 1 + len(combos)
    ego_crop = crop_cell(ego_path, bbox)

    rows_cells = []
    # fila superior: ego original repetida (sin distorsion, mismo crop en cada columna)
    rows_cells.append([labeled(ego_crop, "ego original", 160, color=(0, 255, 255))
                       for _ in range(ncol)])
    # filas de resultados
    for mode, variant, tag in rows_spec:
        pre = file_for(mode, variant, tag, None, None)
        cells = [labeled(crop_cell(pre, bbox), f"{mode}/{variant} PRE", 160, color=(0, 255, 0))]
        for g, s in combos:
            cells.append(labeled(crop_cell(file_for(mode, variant, tag, g, s), bbox),
                                 f"{mode}/{variant}", 160))
        rows_cells.append(cells)

    col_w = [max(rc[i].shape[1] for rc in rows_cells) for i in range(ncol)]
    hdr = [label_bar("PRE (input)", col_w[0], hh, (0, 255, 255))]
    for j, (g, s) in enumerate(combos):
        hdr.append(label_bar(f"g{g} s{s}", col_w[j + 1], hh))
    rows = [np.hstack(hdr)]
    for rc in rows_cells:
        rc = _pad_row([np.pad(c, ((0, 0), (0, col_w[i] - c.shape[1]), (0, 0)))
                       for i, c in enumerate(rc)])
        rows.append(np.hstack(rc))

    out = frame_dir / f"overview_frame_{frame_dir.name.split('_')[-1]}.png"
    Image.fromarray(np.vstack(rows)).save(out)
    print(f"[overview] {out}")


# --------------------------------------------------------------------------- run
VARIANTS = [("prior", "_withprior"), ("negro", "_negro")]


def main(a):
    results_root = TACO_OUT / a.outdir
    pipeline = None if a.no_run else cargar_pipeline(ip_adapter_scale=a.scale)
    combos = [(g, s) for g in a.guidances for s in a.strengths]
    print(f"[plan] frames={a.frames} setups={a.setups} combos(g,s)={combos} -> "
          f"{len(a.frames)*len(a.setups)*len(VARIANTS)*len(combos)} inpaintings")

    for frame in a.frames:
        d = TACO_OUT / a.acc / a.seq / str(frame)
        ego_path = d / f"ego_{frame}.png"
        cond_path = d / f"exo_{a.cam}_{frame}_{a.obj}_cond.png"
        frame_dir = results_root / a.acc / a.seq / f"frame_{frame}"
        # bbox del overview = UNION de las mascaras de todos los setups disponibles
        # (con la de un solo setup el recorte podia cortar el objeto del otro)
        bbox = None
        for m in a.setups:
            mp = d / f"ego_{frame}_{a.obj}_{m}_mask.png"
            if mp.exists():
                b = object_bbox(mp)
                bbox = b if bbox is None else (min(bbox[0], b[0]), max(bbox[1], b[1]),
                                               min(bbox[2], b[2]), max(bbox[3], b[3]), b[4], b[5])

        def file_for(mode, variant, tag, g, s, _fr=frame):
            # el nombre lo distingue el sufijo tag (_withprior/_negro), no el nombre de variante
            vdir = results_root / a.acc / a.seq / f"frame_{_fr}" / mode
            base = f"result_{mode}{tag}"
            return vdir / (f"{base}_input.png" if g is None else f"{base}_{g}_{s}.png")

        for mode in a.setups:
            mask_path = d / f"ego_{frame}_{a.obj}_{mode}_mask.png"
            prior_path = d / f"ego_{frame}_{a.obj}_{mode}_prior.png"
            miss = [p.name for p in (ego_path, cond_path, mask_path, prior_path) if not p.exists()]
            if miss:
                print(f"[frame {frame}/{mode}] FALTAN {miss} -> salto (corre denseDA3_taco.py)")
                continue
            out_dir = frame_dir / mode
            out_dir.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(mask_path, out_dir / f"{mode}_mask.png")
            shutil.copyfile(prior_path, out_dir / f"{mode}_prior.png")

            if a.no_run:
                continue                       # solo reconstruir overview desde PNGs ya hechos
            for variant, tag in VARIANTS:
                # prior -> lienzo = prior; negro -> sin prior (lienzo = ego enmascarada = void)
                pp = prior_path if variant == "prior" else None
                tag_base = f"result_{mode}"   # el sufijo _withprior/_negro distingue la variante
                for g, s in combos:
                    print(f"\n== frame {frame} | {mode}/{variant} | g{g} s{s} steps {a.steps} ==")
                    try:
                        ejecutar_inpainting(
                            pipeline, ego_path, mask_path, cond_path, out_dir, tag_base,
                            prior_path=pp, strength=s, guidance=g,
                            seed=a.seed, steps=a.steps, out_size=a.size)
                    except Exception as e:
                        print(f"[frame {frame}/{mode}/{variant}/g{g}/s{s}] ERROR: {e}")

        if bbox is not None:
            rows_spec = [(m, v, t) for m in a.setups for v, t in VARIANTS]
            build_overview(frame_dir, ego_path, bbox, rows_spec, combos, file_for)

    print(f"\n[OK] resultados en {results_root}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--acc", default="(brush, brush, bowl)")
    ap.add_argument("--seq", default="20230919_036")
    ap.add_argument("--cam", default="21218078")
    ap.add_argument("--obj", default="target_024")
    ap.add_argument("--frames", type=int, nargs="+", default=[10, 50])
    ap.add_argument("--setups", nargs="+", default=["da3", "mesh"],
                    help="setups de denseDA3_taco.py: da3 (mascara proyeccion) | mesh (mascara malla)")
    ap.add_argument("--strengths", type=float, nargs="+", default=[0.6, 0.9])
    ap.add_argument("--guidances", type=float, nargs="+", default=[5.0, 7.5])
    ap.add_argument("--scale", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--no-run", action="store_true",
                    help="no re-inpaint; solo reconstruir overview desde los PNGs ya generados")
    a = ap.parse_args()
    main(a)
