"""Genera la imagen de profundidad de control (ControlNet-depth) en la vista EGO.

Tres fuentes (--source):
  mesh     : profundidad GT metrica de la malla por raycast (solo el objeto, fondo negro).
  da3      : DA3 sobre la imagen ego -> profundidad estimada de toda la escena (estilo MiDaS).
  meshfull : escena completa de DA3 con el objeto sustituido por la GT de la malla (escala de
             DA3 anclada a la malla en el objeto). Mismo formato full-frame que da3, asi que
             meshfull vs da3 SI aisla la fuente de depth del objeto (mesh, objeto-sobre-negro,
             esta fuera de distribucion del ControlNet entrenado con depth de escena completa).
Convencion de salida: gris, cerca=claro (255) / lejos=oscuro, como espera controlnet-depth-sdxl.

Entorno: da3 (necesita Open3D para mesh, DepthAnything3 para da3).
Salida: taco_out/<acc>/<seq>/<frame>/ego_<frame>_<obj>_depthctrl_<source>.png
Uso:
  python make_depth_control.py --acc "(brush, brush, box)" --seq 20230927_029 \
      --frame 60 --obj target_136 --source mesh
"""
import argparse, os, sys
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import taco_io

OUT = "taco_out"


def depth_mesh(a, ego, K_ego, Tego):
    from mesh_depth_taco import mesh_world_vertices, rasterize_mesh_depth
    V, F = mesh_world_vertices(a.acc, a.seq, a.frame, a.obj)
    R, T = Tego[:3, :3], Tego[:3, 3]
    H, W = ego.shape[:2]
    d = rasterize_mesh_depth(V, F, R, T, K_ego, H, W)
    return d, d > 0


def depth_da3(a, ego, K_ego):
    import torch
    from denseDA3_taco import letterbox_to_square, unpad, DA3_PROCESS_RES
    from depth_anything_3.api import DepthAnything3
    sq, Kpad, meta = letterbox_to_square(ego, K_ego); s = meta[4]
    model = DepthAnything3.from_pretrained(os.environ.get("DA3_MODEL", ""))
    model = model.to("cuda" if torch.cuda.is_available() else "cpu")
    pred = model.inference([sq], process_res=DA3_PROCESS_RES)
    dsq = np.array(Image.fromarray(pred.depth[0]).resize((s, s)))
    d = unpad(dsq, meta)
    return d, d > 0


def depth_meshfull(a, ego, K_ego, Tego):
    dm, mm = depth_mesh(a, ego, K_ego, Tego)
    dd, md = depth_da3(a, ego, K_ego)
    both = mm & md
    if both.any():
        s = float(np.median(dm[both] / dd[both]))   # ancla la escala DA3 a la malla en el objeto
    else:
        s = 1.0
        print("[warn] sin solape malla/DA3: escala DA3 sin anclar (s=1.0)")
    d = dd * s
    d[mm] = dm[mm]
    return d, md | mm


def main(a):
    K_ego, ego_ext = taco_io.load_ego_calib(a.acc, a.seq)
    Tego = ego_ext[a.frame]
    vid = taco_io.paths(a.acc, a.seq, taco_io.BASE_DEFAULT)["ego_video"]
    ego = taco_io.read_frame(vid, a.frame, rgb=True); H, W = ego.shape[:2]
    if a.source == "mesh":
        d, m = depth_mesh(a, ego, K_ego, Tego)
    elif a.source == "da3":
        d, m = depth_da3(a, ego, K_ego)
    else:
        d, m = depth_meshfull(a, ego, K_ego, Tego)
    ctrl = np.zeros((H, W), np.uint8)
    if m.any():
        dd = d[m]; norm = (dd - dd.min()) / max(dd.max() - dd.min(), 1e-6)
        ctrl[m] = (255 * (1.0 - norm)).astype(np.uint8)   # cerca = claro
    out = os.path.join(OUT, a.acc, a.seq, str(a.frame), f"ego_{a.frame}_{a.obj}_depthctrl_{a.source}.png")
    Image.fromarray(np.stack([ctrl] * 3, -1)).save(out)
    print("[OK]", out, " px:", int(m.sum()), " source:", a.source)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--acc", required=True); ap.add_argument("--seq", required=True)
    ap.add_argument("--frame", type=int, required=True); ap.add_argument("--obj", required=True)
    ap.add_argument("--source", choices=["mesh", "da3", "meshfull"], default="mesh")
    main(ap.parse_args())
