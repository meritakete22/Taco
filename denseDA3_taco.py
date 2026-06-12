"""FASE C — Prior ego con el 3D de DA3, por "setups" comparables (mascara malla vs DA3).

DA3 ve [exo(t), ego(t)] y de ahi se construyen mascara ego + prior. Dos metodos (NINGUNO es
ground-truth; nombran COMO se reconstruye el objeto, es la comparacion central del proyecto):
  da3  -> SPLAT: objeto exo levantado con la depth de DA3 y proyectado (forward, "a puntos") a la ego.
  mesh -> GATHER: mascara de la malla (project_mesh, silueta solida) + relleno denso color exo.
Ambos usan camaras GT + escala anclada a la z GT (en TACO usar las camaras de DA3 cambia ~4% y
pasar intrinsecos a DA3 es irrelevante). Objeto exo: --exo-source mesh (silueta malla, def.) | label.

In:  exo/ego(t), calibracion GT, mascara malla (para 'mesh' y el objeto), pose del objeto.
Out: ego_..._<setup>_{mask,prior,void,check}.png  [+ ego_..._da3.glb con --export-glb].
Uso (da3): python denseDA3_taco.py --frame 10 --setups da3 mesh   # 'mesh' requiere project_mesh
"""
from __future__ import annotations

import os
import argparse
import shutil

import cv2
import numpy as np
import torch
from PIL import Image
from depth_anything_3.api import DepthAnything3

import taco_io

OUT_ROOT = "taco_out"
DA3_MODEL = "C:/Users/Luis/Documents/TFM/depth-anything-3/DA3NESTED-GANT-LARGE"
DA3_PROCESS_RES = 504
EXO_I, EGO_I = 0, 1


# --------------------------------------------------------------------------- #
# Auxiliares geometricos
# --------------------------------------------------------------------------- #
def to_4x4(E):
    E = np.asarray(E, dtype=np.float64)
    if E.shape == (4, 4):
        return E
    M = np.eye(4); M[:3, :4] = E; return M


def rt_to_4x4(R, t):
    M = np.eye(4); M[:3, :3] = R; M[:3, 3] = np.asarray(t).reshape(3); return M


def letterbox_to_square(img, K):
    """Rellena a cuadrado SxS (preserva aspecto) y ajusta cx,cy. -> (sq, K_pad, meta)."""
    h, w = img.shape[:2]
    s = max(h, w)
    top, left = (s - h) // 2, (s - w) // 2
    sq = np.zeros((s, s, 3), dtype=img.dtype)
    sq[top:top + h, left:left + w] = img
    K_pad = np.asarray(K, dtype=np.float64).copy()
    K_pad[0, 2] += left; K_pad[1, 2] += top
    return sq, K_pad, (top, left, h, w, s)


def pad_mask_to_square(mask, meta):
    top, left, h, w, s = meta
    out = np.zeros((s, s), dtype=mask.dtype)
    out[top:top + h, left:left + w] = mask
    return out


def unpad(img_sq, meta):
    top, left, h, w, s = meta
    return img_sq[top:top + h, left:left + w]


def scale_K(K_proc, proc_hw, s):
    ph, pw = proc_hw
    K = np.asarray(K_proc, dtype=np.float64).copy()
    K[0, :] *= s / float(pw); K[1, :] *= s / float(ph)
    return K


def lift_and_project(depth_src_sq, K_src, E_src, K_dst, E_dst, src_idx):
    """Levanta src_idx (indices del cuadrado src) a 3D con su depth y proyecta a la camara dst.
    E_* son world->cam (4x4). Devuelve (u_dst, v_dst) float."""
    s = depth_src_sq.shape[0]
    v = (src_idx // s).astype(np.float64)
    u = (src_idx % s).astype(np.float64)
    z = depth_src_sq.reshape(-1)[src_idx]
    rays = np.linalg.inv(K_src) @ np.vstack([u, v, np.ones_like(u)])
    Xc_h = np.vstack([rays * z, np.ones_like(z)])
    Xd = E_dst @ (np.linalg.inv(E_src) @ Xc_h)
    proj = K_dst @ Xd[:3]
    proj = proj / proj[2]
    return proj[0], proj[1]


def solidify_mask(mask, close_k=15):
    """Convierte una mascara dispersa/moteada (splat, o malla de objeto hueco con triangulos
    finos) en un BLOB BLANCO SOLIDO homogeneo: cierre morfologico para unir el moteado +
    relleno del contorno externo (rellena el interior) + descarte de motas sueltas."""
    m = (np.asarray(mask) > 127).astype(np.uint8) * 255
    if m.sum() == 0:
        return m
    if close_k > 1:
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ker)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return m
    amax = max(cv2.contourArea(c) for c in cnts)
    keep = [c for c in cnts if cv2.contourArea(c) >= 0.05 * amax]  # quita motas aisladas
    out = np.zeros_like(m)
    cv2.drawContours(out, keep, -1, 255, thickness=cv2.FILLED)
    return out


def densify(prior_sq, mask_sq):
    """Rellena los pinholes (negros dentro de la mascara) con cv2.inpaint."""
    holes = ((mask_sq > 0) & (prior_sq.sum(axis=2) == 0)).astype(np.uint8)
    if holes.any():
        prior_sq = cv2.inpaint(prior_sq, holes, 3, cv2.INPAINT_TELEA)
    return prior_sq


# --------------------------------------------------------------------------- #
# Construccion del prior (splat exo->ego  /  gather ego->exo)
# --------------------------------------------------------------------------- #
def build_splat(ego_sq, exo_sq, depth_exo_sq, exo_mask_sq, cams, close_k):
    """MASCARA por proyeccion del objeto exo a la ego (forward). Sparse -> cierre morfologico."""
    s_ego = ego_sq.shape[0]
    exo_idx = np.where(exo_mask_sq.reshape(-1) > 0)[0]
    eu, ev = lift_and_project(depth_exo_sq, cams["K_exo"], cams["E_exo"],
                              cams["K_ego"], cams["E_ego"], exo_idx)
    eu_i, ev_i = np.floor(eu), np.floor(ev)
    valid = (eu_i >= 0) & (eu_i < s_ego) & (ev_i >= 0) & (ev_i < s_ego)
    ego_flat = (ev_i[valid] * s_ego + eu_i[valid]).astype(np.int64)
    colors = exo_sq.reshape(-1, 3)[exo_idx[valid]]

    mask_sq = np.zeros(s_ego * s_ego, np.uint8)
    mask_sq[ego_flat] = 255
    mask_sq = solidify_mask(mask_sq.reshape(s_ego, s_ego), close_k)  # blob solido homogeneo
    void_sq = ego_sq.copy(); void_sq[mask_sq > 0] = 0
    prior = void_sq.copy().reshape(-1, 3); prior[ego_flat] = colors
    prior = densify(prior.reshape(s_ego, s_ego, 3), mask_sq)
    cov = 100.0 * int(valid.sum()) / max(exo_idx.size, 1)
    return mask_sq, prior, void_sq, cov


def build_gather(ego_sq, exo_sq, depth_ego_sq, mask_sq, cams):
    """MASCARA dada (mesh, silueta solida). Prior por gather: para cada pixel ego de la mascara,
    levanta con la depth ego, proyecta a la exo y muestrea color exo -> prior DENSO (forma completa)."""
    s_ego, s_exo = ego_sq.shape[0], exo_sq.shape[0]
    ego_idx = np.where(mask_sq.reshape(-1) > 0)[0]
    xu, xv = lift_and_project(depth_ego_sq, cams["K_ego"], cams["E_ego"],
                              cams["K_exo"], cams["E_exo"], ego_idx)
    xu_i, xv_i = np.floor(xu), np.floor(xv)
    valid = (xu_i >= 0) & (xu_i < s_exo) & (xv_i >= 0) & (xv_i < s_exo)
    exo_flat = (xv_i[valid] * s_exo + xu_i[valid]).astype(np.int64)
    colors = exo_sq.reshape(-1, 3)[exo_flat]

    void_sq = ego_sq.copy(); void_sq[mask_sq > 0] = 0
    prior = void_sq.copy().reshape(-1, 3)
    prior[ego_idx[valid]] = colors
    prior = densify(prior.reshape(s_ego, s_ego, 3), mask_sq)
    cov = 100.0 * int(valid.sum()) / max(ego_idx.size, 1)
    return mask_sq.astype(np.uint8), prior, void_sq, cov


def resolve_setup(tag):
    """Traduce un tag de setup a su configuracion (metodo de mascara, camaras, intrinsecos).

    Dos metodos canonicos, ambos con camaras GT + escala anclada (ver docstring del modulo):
        'da3'  -> splat:  objeto exo levantado con el 3D de DA3 y proyectado a la ego.
        'mesh' -> gather: mascara de la malla + muestreo denso ego->exo.

    Args:
        tag (str): 'da3' o 'mesh' (cualquier tag con 'mesh' usa el metodo gather).

    Returns:
        dict(mesh: bool, cams: str, k: bool).
    """
    mesh = "mesh" in tag
    return dict(mesh=mesh, cams="gt", k=False)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(acc, seq, cam, frame, obj, setups, export_glb=False, glb_max_points=400_000,
         close_k=15, exo_source="mesh", base=taco_io.BASE_DEFAULT):
    out_dir = os.path.join(OUT_ROOT, seq, str(frame))
    os.makedirs(out_dir, exist_ok=True)
    p = taco_io.paths(acc, seq, base)

    ego_img = taco_io.read_frame(p["ego_video"], frame, rgb=True)
    exo_img = taco_io.read_frame(p["exo_video"](cam), frame, rgb=True)
    # Objeto en la exo: por defecto la silueta de la MALLA proyectada (project_mesh), NO el
    # labelmap GT (en muchas seqs el label es diminuto/la mano; la malla SI localiza el objeto).
    #   --exo-source label -> usa el labelmap GT (exp. "que tan bueno es el GT en su mejor frame")
    #   --exo-source mesh  -> silueta de la malla (default, robusto). solidify -> blob homogeneo.
    if exo_source == "label":
        exo_src_path = os.path.join(out_dir, f"exo_{cam}_{frame}_{obj}_mask.png")
        if not os.path.exists(exo_src_path):
            raise FileNotFoundError(f"falta {exo_src_path} -> ejecuta load_mask_taco.py antes (--exo-source label)")
        print(f"[denseDA3] objeto EXO = LABEL GT ({os.path.basename(exo_src_path)})")
    else:
        exo_src_path = os.path.join(out_dir, f"exo_{cam}_{frame}_{obj}_meshmask.png")
        if not os.path.exists(exo_src_path):
            raise FileNotFoundError(f"falta {exo_src_path} -> ejecuta project_mesh_taco.py antes")
        print(f"[denseDA3] objeto EXO = silueta MALLA ({os.path.basename(exo_src_path)})")
    exo_mask = solidify_mask(np.array(Image.open(exo_src_path).convert("L")), close_k)
    # cond crop (referencia IP-Adapter) desde la malla, no desde el label GT (evita la mano)
    ys, xs = np.where(exo_mask > 0)
    if xs.size:
        y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
        Image.fromarray(exo_img[y0:y1 + 1, x0:x1 + 1]).save(
            os.path.join(out_dir, f"exo_{cam}_{frame}_{obj}_cond.png"))

    calib = taco_io.load_exo_calib(acc, seq, cam, base)
    K_exo_gt, E_exo_gt = calib["K"], rt_to_4x4(calib["R"], calib["T"])
    K_ego_gt, ego_ext = taco_io.load_ego_calib(acc, seq, base)
    E_ego_gt = ego_ext[frame]

    exo_sq, K_exo_gt_pad, exo_meta = letterbox_to_square(exo_img, K_exo_gt)
    ego_sq, K_ego_gt_pad, ego_meta = letterbox_to_square(ego_img, K_ego_gt)
    exo_mask_sq = pad_mask_to_square(exo_mask, exo_meta)
    s_exo, s_ego = exo_meta[4], ego_meta[4]

    obj_center_world = np.load(p["obj_pose"](obj))[frame][:3, 3]
    z_obj_exo_gt = float((E_exo_gt[:3, :3] @ obj_center_world + E_exo_gt[:3, 3])[2])
    z_obj_ego_gt = float((E_ego_gt[:3, :3] @ obj_center_world + E_ego_gt[:3, 3])[2])

    # --- DA3: inferencia con / sin intrinsecos segun lo que pidan los setups ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DepthAnything3.from_pretrained(DA3_MODEL).to(device=device)
    cfgs = {t: resolve_setup(t) for t in setups}
    need_k = any(c["k"] for c in cfgs.values())
    need_nok = any(not c["k"] for c in cfgs.values())
    preds = {}

    def run_da3(pass_k, do_glb):
        kw = {}
        if pass_k:
            kw["intrinsics"] = np.stack([K_exo_gt_pad, K_ego_gt_pad]).astype(np.float64)
        if do_glb:
            gdir = os.path.join(out_dir, "da3glb")
            kw.update(export_dir=gdir, export_format="glb", num_max_points=glb_max_points,
                      export_kwargs={"glb": {"filter_black_bg": True}})
        pr = model.inference([exo_sq, ego_sq], process_res=DA3_PROCESS_RES, **kw)
        if do_glb:
            src = os.path.join(gdir, "scene.glb")
            if os.path.exists(src):
                shutil.copyfile(src, os.path.join(out_dir, f"ego_{frame}_{obj}_da3.glb"))
        return pr

    if need_nok:
        preds[False] = run_da3(False, export_glb)
    if need_k:
        preds[True] = run_da3(True, export_glb and not need_nok)

    def depths(pr):
        de = cv2.resize(np.asarray(pr.depth[EXO_I], np.float64), (s_exo, s_exo), cv2.INTER_LINEAR)
        dg = cv2.resize(np.asarray(pr.depth[EGO_I], np.float64), (s_ego, s_ego), cv2.INTER_LINEAR)
        return de, dg

    # --- mascara mesh (si algun setup la usa) ---
    mesh_mask_sq = None
    if any(c["mesh"] for c in cfgs.values()):
        mesh_path = os.path.join(out_dir, f"ego_{frame}_{obj}_mask.png")
        if not os.path.exists(mesh_path):
            raise FileNotFoundError(f"falta {mesh_path} -> ejecuta project_mesh_taco.py para usar mesh_*")
        # la malla del objeto hueco rasteriza moteada -> solidificar a blob homogeneo
        mesh_mask_sq = solidify_mask(
            pad_mask_to_square(np.array(Image.open(mesh_path).convert("L")), ego_meta), close_k)

    for tag in setups:
        c = cfgs[tag]
        pr = preds[c["k"]]
        d_exo, d_ego = depths(pr)
        if c["cams"] == "da3":
            cams = dict(K_exo=scale_K(pr.intrinsics[EXO_I], pr.depth[EXO_I].shape, s_exo),
                        E_exo=to_4x4(pr.extrinsics[EXO_I]),
                        K_ego=scale_K(pr.intrinsics[EGO_I], pr.depth[EGO_I].shape, s_ego),
                        E_ego=to_4x4(pr.extrinsics[EGO_I]))
        else:
            cams = dict(K_exo=K_exo_gt_pad, E_exo=E_exo_gt, K_ego=K_ego_gt_pad, E_ego=E_ego_gt)

        if c["mesh"]:
            d_ego_use = d_ego
            if c["cams"] == "gt":
                dd = d_ego[mesh_mask_sq > 0]; dd = dd[np.isfinite(dd) & (dd > 0)]
                sc = z_obj_ego_gt / float(np.median(dd)) if dd.size else 1.0
                d_ego_use = d_ego * sc
                print(f"[denseDA3-{tag}] z_obj_ego_GT={z_obj_ego_gt:.4f} scale={sc:.4f}")
            mask_sq, prior_sq, void_sq, cov = build_gather(ego_sq, exo_sq, d_ego_use, mesh_mask_sq, cams)
        else:
            d_exo_use = d_exo
            if c["cams"] == "gt":
                dd = d_exo[exo_mask_sq > 0]; dd = dd[np.isfinite(dd) & (dd > 0)]
                sc = z_obj_exo_gt / float(np.median(dd)) if dd.size else 1.0
                d_exo_use = d_exo * sc
                print(f"[denseDA3-{tag}] z_obj_exo_GT={z_obj_exo_gt:.4f} scale={sc:.4f}")
            mask_sq, prior_sq, void_sq, cov = build_splat(ego_sq, exo_sq, d_exo_use, exo_mask_sq, cams, close_k)

        print(f"[denseDA3-{tag}] cobertura={cov:.1f}%  mask_px={(mask_sq>0).sum()}")

        mask, prior, void = unpad(mask_sq, ego_meta), unpad(prior_sq, ego_meta), unpad(void_sq, ego_meta)
        base_n = f"ego_{frame}_{obj}_{tag}"
        Image.fromarray(mask).save(os.path.join(out_dir, f"{base_n}_mask.png"))
        Image.fromarray(prior).save(os.path.join(out_dir, f"{base_n}_prior.png"))
        Image.fromarray(void).save(os.path.join(out_dir, f"{base_n}_void.png"))
        check = ego_img.copy()
        green = np.zeros_like(check); green[:, :, 1] = 255
        mm = (mask > 0)[..., None]
        check = np.where(mm, (0.5 * check + 0.5 * green).astype(np.uint8), check)
        cnts, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(check, cnts, -1, (255, 0, 0), 2)
        Image.fromarray(check).save(os.path.join(out_dir, f"{base_n}_check.png"))

    print(f"[denseDA3] guardado en {out_dir}  setups={setups}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Prior ego por setups (mascara malla vs DA3)")
    ap.add_argument("--acc", default="(brush, brush, bowl)")
    ap.add_argument("--seq", default="20230919_036")
    ap.add_argument("--cam", default="21218078")
    ap.add_argument("--frame", type=int, default=10)
    ap.add_argument("--obj", default="target_024")
    ap.add_argument("--setups", nargs="+", default=["da3", "mesh"],
                    help="da3 (splat, 3D de DA3) | mesh (gather sobre la malla); ambos camaras GT")
    ap.add_argument("--close-kernel", type=int, default=15)
    ap.add_argument("--exo-source", choices=["mesh", "label"], default="mesh",
                    help="fuente del objeto EXO: mesh (silueta malla, default) o label (labelmap GT)")
    ap.add_argument("--export-glb", action="store_true")
    ap.add_argument("--glb-maxpoints", type=int, default=400_000)
    a = ap.parse_args()
    main(a.acc, a.seq, a.cam, a.frame, a.obj, a.setups,
         export_glb=a.export_glb, glb_max_points=a.glb_maxpoints, close_k=a.close_kernel,
         exo_source=a.exo_source)
