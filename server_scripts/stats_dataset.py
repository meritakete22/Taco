"""Hechos verificados de TACO para la Tabla 3.1 de la memoria (capitulo 3).

Recorre TODO el dataset y reporta cifras a nivel de conjunto, no de una secuencia suelta:
resoluciones por camara (del campo imgSize de calibration.json, que cubre las 12 aunque solo
tengas extraida una), numero de frames exo/ego, acuerdo entre ambos, numero de mascaras y
verificacion de la regla n_mascaras = ceil(n_frames/stride), y naturaleza del labelmap.

Lo que no encuentra lo dice; no inventa nada. Funciona con extraccion parcial: cada bloque
reporta sobre cuantas secuencias ha podido medir.

Uso:
    python server_scripts/stats_dataset.py                      # TACO_DATASET o ruta por defecto
    python server_scripts/stats_dataset.py --base /ruta/al/TacoDataset --cam 21218078
"""
import argparse
import collections
import glob
import math
import os

import numpy as np

BASE_DEFAULT = os.environ.get(
    "TACO_DATASET", r"C:\Users\Luis\Documents\TFM\Data\TacoDataset")
STRIDE = 5


def seq_key(path, root):
    """(acc, seq) a partir de una ruta <root>/<acc>/<seq>/..."""
    rel = os.path.relpath(path, root)
    parts = rel.split(os.sep)
    return (parts[0], parts[1]) if len(parts) >= 2 else None


def video_meta(path):
    """(w, h, fps, n_frames) leyendo solo la cabecera, sin decodificar."""
    import cv2
    c = cv2.VideoCapture(path)
    if not c.isOpened():
        return None
    meta = (int(c.get(cv2.CAP_PROP_FRAME_WIDTH)), int(c.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            round(c.get(cv2.CAP_PROP_FPS), 3), int(c.get(cv2.CAP_PROP_FRAME_COUNT)))
    c.release()
    return meta


def main(a):
    B = a.base
    line = "-" * 78

    # ---------------------------------------------------------------- calibracion / camaras
    print(line); print("CAMARAS ALOCENTRICAS (calibration.json)"); print(line)
    calibs = sorted(glob.glob(os.path.join(B, "Allocentric_Camera_Parameters", "*", "*", "calibration.json")))
    print(f"calibration.json encontrados: {len(calibs)}")
    import json
    camsets = collections.Counter()
    imgsize = collections.defaultdict(collections.Counter)
    k3 = collections.defaultdict(list)
    for f in calibs:
        d = json.load(open(f))
        camsets[tuple(sorted(d.keys()))] += 1
        for cam, c in d.items():
            if "imgSize" in c:
                imgsize[cam][tuple(int(x) for x in np.array(c["imgSize"]).ravel())] += 1
            if "distCoeff" in c:
                dc = np.array(c["distCoeff"]).ravel()
                if dc.size >= 5:
                    k3[cam].append(float(dc[4]))
    for cams, n in camsets.most_common():
        print(f"  {n} secuencias -> {len(cams)} camaras: {', '.join(cams)}")
    print("\n  resolucion declarada (imgSize) y k3 por camara:")
    for cam in sorted(imgsize):
        sizes = ", ".join(f"{w}x{h} ({n} seqs)" for (w, h), n in imgsize[cam].most_common())
        ks = np.array(k3[cam]) if k3[cam] else np.array([np.nan])
        print(f"    {cam}: {sizes}   k3 medio={np.nanmean(ks):+.2f}")

    # ---------------------------------------------------------------- frames exo
    print(); print(line); print("FRAMES Y RESOLUCION"); print(line)
    exo_vids = sorted(glob.glob(os.path.join(B, "Allocentric_RGB_Videos", "*", "*", f"{a.cam}.mp4")))
    exo_n, exo_res, exo_fps = {}, collections.Counter(), collections.Counter()
    for v in exo_vids:
        k = seq_key(v, os.path.join(B, "Allocentric_RGB_Videos"))
        m = video_meta(v)
        if m is None or k is None:
            continue
        w, h, fps, n = m
        exo_n[k] = n; exo_res[f"{w}x{h}"] += 1; exo_fps[fps] += 1
    print(f"exo (cam {a.cam}): {len(exo_n)} videos")
    print(f"  resolucion: {dict(exo_res)}")
    print(f"  fps       : {dict(exo_fps)}")
    if exo_n:
        v = np.array(list(exo_n.values()))
        print(f"  frames/seq: min={v.min()} max={v.max()} mediana={int(np.median(v))} media={v.mean():.1f}")
        print(f"  frames totales: {int(v.sum())}")

    # ---------------------------------------------------------------- frames ego
    ego_vids = sorted(glob.glob(os.path.join(B, "Egocentric_RGB_Videos", "*", "*", "color.mp4")))
    ego_n, ego_res, ego_fps = {}, collections.Counter(), collections.Counter()
    for v in ego_vids:
        k = seq_key(v, os.path.join(B, "Egocentric_RGB_Videos"))
        m = video_meta(v)
        if m is None or k is None:
            continue
        w, h, fps, n = m
        ego_n[k] = n; ego_res[f"{w}x{h}"] += 1; ego_fps[fps] += 1
    print(f"\nego: {len(ego_n)} videos")
    print(f"  resolucion: {dict(ego_res)}")
    print(f"  fps       : {dict(ego_fps)}")
    if ego_n:
        v = np.array(list(ego_n.values()))
        print(f"  frames/seq: min={v.min()} max={v.max()} mediana={int(np.median(v))}")

    # extrinsecos ego: (N,4,4) por secuencia, disponibles aunque no este el video
    ext_n = {}
    for f in sorted(glob.glob(os.path.join(B, "Egocentric_Camera_Parameters", "*", "*", "egocentric_frame_extrinsic.npy"))):
        k = seq_key(f, os.path.join(B, "Egocentric_Camera_Parameters"))
        if k:
            ext_n[k] = int(np.load(f, mmap_mode="r").shape[0])
    print(f"\nextrinsecos ego (N,4,4): {len(ext_n)} secuencias")
    if ext_n:
        v = np.array(list(ext_n.values()))
        print(f"  N/seq: min={v.min()} max={v.max()} mediana={int(np.median(v))} total={int(v.sum())}")

    # ---------------------------------------------------------------- acuerdo exo/ego
    print(); print(line); print("ACUERDO ENTRE MODALIDADES"); print(line)
    for name, a_map, b_map in [("exo video vs extrinsecos ego", exo_n, ext_n),
                               ("ego video vs extrinsecos ego", ego_n, ext_n),
                               ("exo video vs ego video", exo_n, ego_n)]:
        common = sorted(set(a_map) & set(b_map))
        if not common:
            print(f"  {name}: sin secuencias en comun"); continue
        diff = collections.Counter(a_map[k] - b_map[k] for k in common)
        eq = diff.get(0, 0)
        print(f"  {name}: {eq}/{len(common)} iguales ({100*eq/len(common):.1f}%)")
        for d, n in sorted(diff.items(), key=lambda x: -x[1])[:5]:
            if d != 0:
                ej = next(k for k in common if a_map[k] - b_map[k] == d)
                print(f"      diferencia {d:+d}: {n} seqs (p.ej. {ej[0]}/{ej[1]})")

    # ---------------------------------------------------------------- mascaras
    print(); print(line); print("MASCARAS 2D"); print(line)
    segs = sorted(glob.glob(os.path.join(B, "2D_Segmentation", "*", "*", f"{a.cam}_masks.npy")))
    shapes, dtypes, nmask = collections.Counter(), collections.Counter(), {}
    vals = set()
    for i, f in enumerate(segs):
        k = seq_key(f, os.path.join(B, "2D_Segmentation"))
        arr = np.load(f, mmap_mode="r")
        shapes[f"{arr.shape[2]}x{arr.shape[1]}"] += 1
        dtypes[str(arr.dtype)] += 1
        if k:
            nmask[k] = int(arr.shape[0])
        if i < a.value_sample:                      # leer valores es caro: solo unas pocas
            vals |= set(np.unique(np.asarray(arr)).tolist())
    print(f"labelmaps (cam {a.cam}): {len(segs)}")
    print(f"  resolucion: {dict(shapes)}")
    print(f"  dtype     : {dict(dtypes)}")
    print(f"  valores distintos (en {min(a.value_sample, len(segs))} seqs): {sorted(vals)}")
    common = sorted(set(nmask) & set(exo_n))
    if common:
        ok = sum(1 for k in common if nmask[k] == math.ceil(exo_n[k] / STRIDE))
        print(f"  regla n_mascaras == ceil(n_frames_exo/{STRIDE}): {ok}/{len(common)} secuencias")
        for k in common:
            if nmask[k] != math.ceil(exo_n[k] / STRIDE):
                print(f"      incumple: {k[0]}/{k[1]}  frames={exo_n[k]} mascaras={nmask[k]}")

    # ---------------------------------------------------------------- objetos y tripletes
    print(); print(line); print("OBJETOS Y TRIPLETES"); print(line)
    accs = [d for d in os.listdir(os.path.join(B, "Object_Poses"))
            if os.path.isdir(os.path.join(B, "Object_Poses", d))]
    poses = glob.glob(os.path.join(B, "Object_Poses", "*", "*", "*.npy"))
    objs = {os.path.basename(p)[:-4] for p in poses}
    meshes = glob.glob(os.path.join(B, "object_models_released", "*.obj"))
    print(f"  carpetas de triplete (acc): {len(accs)}")
    print(f"  secuencias con poses      : {len(glob.glob(os.path.join(B, 'Object_Poses', '*', '*')))}")
    print(f"  nombres de objeto distintos: {len(objs)}  "
          f"(targets={sum(1 for o in objs if o.startswith('target'))}, "
          f"tools={sum(1 for o in objs if o.startswith('tool'))})")
    print(f"  mallas .obj: {len(meshes)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE_DEFAULT, help="raiz de TacoDataset")
    ap.add_argument("--cam", default="21218078", help="camara alocentrica de referencia")
    ap.add_argument("--value-sample", type=int, default=20,
                    help="cuantos labelmaps leer enteros para listar los valores del mapa")
    main(ap.parse_args())
