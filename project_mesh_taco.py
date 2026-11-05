"""FASE C1 — Proyecta la malla 3D GT del objeto a mascara 2D (exo: IoU de validacion; ego: prior).

Proyecta los vertices de la malla (con su pose object->world) a cada camara y rasteriza la silueta
como union de TRIANGULOS (fillPoly). En exo se compara con la mascara GT (IoU = auto-validacion de
la geometria malla+pose+calib); en ego da la mascara densa del objeto, que TACO no trae anotada.

In:  malla .obj (cm) + pose object->world + calibracion exo/ego (world->cam).
Out: exo_..._mesh_iou.png (TP/FP/FN), exo_..._meshmask.png (objeto exo para denseDA3),
     exo_..._cond.png (recorte RGB del objeto a la bbox de la silueta, para IP-Adapter; --cond-from),
     ego_..._mask.png (mascara ego CANONICA) + ego_..._meshmask_overlay.png (viz).
Conv: pose en m, malla en cm (V/100); extrinsecos world->cam; exo RAW sin undistort.
Uso (da3): python project_mesh_taco.py --seq <S> --frame <F> --obj <O> --label 4 --cam 21218078
"""
import os
import argparse
import numpy as np
import cv2
from PIL import Image

import taco_io

# raiz de salida; export TACO_OUT=... para aislar cada camara en su propio arbol
OUT = os.environ.get("TACO_OUT", "taco_out")


def load_obj_vertices_faces(path):
    """Carga un modelo .obj (formato Meshlab) y devuelve sus vertices y caras.

    Interpreta solo lineas 'v x y z' (vertices) y 'f a//na b//nb c//nc' (caras
    triangulares); ignora normales y coordenadas de textura. Los indices de cara
    del .obj son 1-based y se convierten a 0-based.

    Args:
        path: ruta al .obj (vertices en cm; ver `obj_to_mesh_file`).

    Returns:
        V (np.ndarray (N,3) float64): coordenadas de los vertices.
        F (np.ndarray (M,3) int64):   indices 0-based de cada triangulo.
    """
    V, F = [], []
    with open(path) as fh:
        for ln in fh:
            if ln.startswith("v "):
                V.append([float(x) for x in ln.split()[1:4]])
            elif ln.startswith("f "):
                idx = [int(tok.split("//")[0].split("/")[0]) for tok in ln.split()[1:4]]
                F.append(idx)
    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64) - 1  # OBJ es 1-based
    return V, F


def obj_to_mesh_file(obj, base):
    """Resuelve la ruta del modelo .obj asociado a un objeto del dataset.

    El numero tras el guion bajo nombra el fichero con 3 digitos:
    'target_024' -> '<base>/object_models_released/024_cm.obj'.

    Args:
        obj:  identificador del objeto (p.ej. 'target_024', 'tool_035').
        base: raiz del dataset TACO.

    Returns:
        str: ruta al fichero .obj (vertices en cm).
    """
    num = int(obj.split("_")[-1])
    return os.path.join(base, "object_models_released", f"{num:03d}_cm.obj")


def project(X_world, R, T, K):
    """Proyecta puntos 3D del mundo al plano imagen de una camara pinhole.

    Modelo world->cam->pixel:  Xc = R·X_world + T ;  uv = (K·Xc) / Xc_z.
    Los extrinsecos siguen la convencion world->cam de TACO.

    Args:
        X_world (np.ndarray (3,N)): puntos en coordenadas de mundo (m).
        R (np.ndarray (3,3)): rotacion world->cam.
        T (np.ndarray (3,)):  traslacion world->cam (m).
        K (np.ndarray (3,3)): intrinsecos de la camara.

    Returns:
        uv (np.ndarray (N,2) float): coordenadas de pixel.
        z  (np.ndarray (N,)):        profundidad en la camara (m); z>0 = delante.
    """
    Xc = R @ X_world + T.reshape(3, 1)        # (3,N)
    z = Xc[2, :]
    x = K @ Xc
    uv = (x[:2, :] / x[2, :]).T               # (N,2)
    return uv, z


def rasterize_silhouette(uv, z, F, H, W):
    """Rasteriza la silueta del objeto como union de sus triangulos visibles.

    Descarta los triangulos con algun vertice detras de la camara (z<=0) y rellena
    el resto con cv2.fillPoly. La union de las caras da la silueta SOLIDA del objeto
    COMPLETO (no recortada por oclusiones de mano/escena, a diferencia del GT 2D).

    Args:
        uv (np.ndarray (N,2)): proyeccion 2D de los vertices.
        z  (np.ndarray (N,)):  profundidad de cada vertice.
        F  (np.ndarray (M,3)): triangulos (indices a uv/z).
        H, W: alto y ancho de la imagen de salida.

    Returns:
        np.ndarray (H,W) uint8: mascara binaria (0/255).
    """
    mask = np.zeros((H, W), np.uint8)
    front = z > 1e-6
    tri_ok = front[F].all(axis=1)             # (m,) triangulos totalmente delante
    polys = uv[F[tri_ok]]                      # (k,3,2)
    polys = np.round(polys).astype(np.int32)
    cv2.fillPoly(mask, list(polys), 255)       # union de triangulos
    return mask


def iou(a, b):
    """Intersection-over-Union entre dos mascaras binarias.

    Args:
        a, b (np.ndarray (H,W)): mascaras; se binarizan con umbral 127.

    Returns:
        float: |a∩b| / |a∪b|, o 0.0 si la union es vacia.
    """
    a = a > 127; b = b > 127
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter) / float(union) if union else 0.0


def overlap_viz(pred, gt, base_img):
    """Pinta la comparacion prediccion-vs-GT sobre una imagen, para inspeccion visual.

    Codigo de color (mezcla al 50% sobre base_img):
        verde = TP (pred ∩ GT), rojo = FP (pred y no GT), azul = FN (GT y no pred).

    Args:
        pred (np.ndarray (H,W)):     mascara predicha (malla).
        gt   (np.ndarray (H,W)):     mascara de referencia (GT exo).
        base_img (np.ndarray (H,W,3)): imagen RGB de fondo.

    Returns:
        np.ndarray (H,W,3) uint8: imagen con el solape pintado.
    """
    p = pred > 127; g = gt > 127
    ov = base_img.copy()
    tp = p & g; fp = p & ~g; fn = ~p & g
    ov[tp] = (0.5 * ov[tp] + 0.5 * np.array([0, 255, 0])).astype(np.uint8)
    ov[fp] = (0.5 * ov[fp] + 0.5 * np.array([255, 0, 0])).astype(np.uint8)
    ov[fn] = (0.5 * ov[fn] + 0.5 * np.array([0, 0, 255])).astype(np.uint8)
    return ov


def draw_label(img, text):
    """Escribe un texto sobre una caja negra en la esquina superior izquierda (in-place).

    El tamano de fuente escala con el ancho de la imagen para que sea legible a
    cualquier resolucion.

    Args:
        img (np.ndarray (H,W,3)): imagen a anotar (se modifica in-place).
        text (str): cadena a escribir.

    Returns:
        np.ndarray: la misma imagen, ya anotada.
    """
    w = img.shape[1]
    fs = max(0.9, w / 1400.0)
    th = max(2, int(round(fs * 2)))
    (tw, tht), bl = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
    pad = int(round(10 * fs))
    cv2.rectangle(img, (0, 0), (tw + 2 * pad, tht + bl + 2 * pad), (0, 0, 0), -1)
    cv2.putText(img, text, (pad, tht + pad), cv2.FONT_HERSHEY_SIMPLEX, fs,
                (255, 255, 255), th, cv2.LINE_AA)
    return img


def main(acc, seq, cam, frame, label, obj, base=taco_io.BASE_DEFAULT, cond_from='mesh'):
    """Proyecta la malla del objeto a EXO (valida con IoU) y a EGO (mascara prior).

    Pasos:
        1. Carga la malla (cm->m) y la pose object->world del frame.
        2. Lleva los vertices a mundo y los proyecta a la EXO; rasteriza la silueta
           y calcula el IoU contra la mascara exo GT (auto-validacion geometrica).
        3. Repite la proyeccion hacia la EGO -> mascara ego densa (no hay GT ego).

    Args:
        acc, seq, cam: identificadores de la secuencia y de la camara exo.
        frame (int): indice de frame (multiplo de 5: hay mascara exo GT).
        label (int): etiqueta del objeto en el labelmap exo (solo para el IoU).
        obj (str):   identificador del objeto (p.ej. 'target_024').
        base (str):  raiz del dataset TACO.

    Returns:
        dict: metricas del frame (iou_exo, pred/gt px, ratio, ego_px, ego_pct, out_dir).

    Efectos:
        guarda en taco_out/<seq>/<frame>/ las imagenes descritas en el docstring del
        modulo (mesh_iou, meshmask exo, mascara ego canonica y overlay).
    """
    np.set_printoptions(precision=4, suppress=True, linewidth=200)
    out_dir = os.path.join(OUT, acc, seq, str(frame))   # agrupado por acc
    os.makedirs(out_dir, exist_ok=True)

    # ---------- malla en frame del objeto (cm -> m) ----------
    mesh_path = obj_to_mesh_file(obj, base)
    V_cm, F = load_obj_vertices_faces(mesh_path)
    V_obj = V_cm / 100.0                        # cm -> m
    print(f"[malla] {os.path.basename(mesh_path)}  V={len(V_obj)}  F={len(F)}  "
          f"extent(m)={(V_obj.max(0)-V_obj.min(0))}")

    # ---------- pose objeto (object->world) ----------
    pose = np.load(taco_io.paths(acc, seq, base)["obj_pose"](obj))[frame]
    Rp, tp = pose[:3, :3], pose[:3, 3]
    X_world = (Rp @ V_obj.T + tp.reshape(3, 1))  # (3,N)

    # ---------- calibraciones ----------
    calib = taco_io.load_exo_calib(acc, seq, cam, base)
    K_exo, R_exo, T_exo = calib["K"], calib["R"], calib["T"]
    Wx, Hx = calib["size"]
    K_ego, ego_ext = taco_io.load_ego_calib(acc, seq, base)
    Tego = ego_ext[frame]
    R_ego, T_ego = Tego[:3, :3], Tego[:3, 3]

    # ================= EXO: proyectar + IoU contra mascara GT =================
    uv_x, z_x = project(X_world, R_exo, T_exo, K_exo)
    pred_exo = rasterize_silhouette(uv_x, z_x, F, Hx, Wx)

    gt_exo = taco_io.load_exo_mask_label(
        acc, seq, cam, taco_io.frame_to_maskidx(frame), label,
        target_size=(Wx, Hx), base=base)

    iou_exo = iou(pred_exo, gt_exo)
    pred_a = (pred_exo > 127).sum(); gt_a = (gt_exo > 127).sum()
    print(f"\n[EXO] pred_px={pred_a}  gt_px={gt_a}  ratio={pred_a/max(gt_a,1):.3f}")
    print(f"[EXO] IoU(pred_malla, GT_exo) = {iou_exo:.4f}")

    # ---------- guardar exo (mascara + viz de solape sobre la imagen exo) ----------
    Image.fromarray(pred_exo).save(os.path.join(out_dir, f"exo_{cam}_{frame}_{obj}_meshmask.png"))
    exo_img = taco_io.read_frame(taco_io.paths(acc, seq, base)["exo_video"](cam), frame, rgb=True)
    viz_exo = overlap_viz(pred_exo, gt_exo, exo_img)
    draw_label(viz_exo, f"frame {frame}  IoU {iou_exo:.3f}")
    Image.fromarray(viz_exo).save(
        os.path.join(out_dir, f"exo_{cam}_{frame}_{obj}_mesh_iou.png"))

    # cond crop (referencia IP-Adapter): recorte RGB de la exo a la bbox de la SILUETA de la malla
    # (07/09/2026: antes a la de la anotacion 2D, que no es una de las cuatro entradas de la
    # tarea; --cond-from label recupera lo anterior, que es lo que llevan los lotes del cap. 5)
    ys, xs = np.where((pred_exo if cond_from == 'mesh' else gt_exo) > 127)
    if xs.size:
        Image.fromarray(exo_img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]).save(
            os.path.join(out_dir, f"exo_{cam}_{frame}_{obj}_cond.png"))

    # ================= EGO: misma proyeccion -> mascara ego (prior) =================
    ego_img = taco_io.read_frame(taco_io.paths(acc, seq, base)["ego_video"], frame, rgb=True)
    He, We = ego_img.shape[:2]
    uv_e, z_e = project(X_world, R_ego, T_ego, K_ego)
    pred_ego = rasterize_silhouette(uv_e, z_e, F, He, We)
    ego_a = (pred_ego > 127).sum()
    print(f"[EGO] mascara ego px={ego_a}  ({100*ego_a/(He*We):.2f}% del frame)")

    # mascara ego canonica (la consumen denseDA3_taco y la FASE D)
    Image.fromarray(pred_ego).save(os.path.join(out_dir, f"ego_{frame}_{obj}_mask.png"))
    green = np.zeros_like(ego_img); green[:, :, 1] = 255
    mm = (pred_ego > 0)[..., None]
    ov_ego = np.where(mm, (0.5 * ego_img + 0.5 * green).astype(np.uint8), ego_img)
    draw_label(ov_ego, f"frame {frame}  IoU(exo) {iou_exo:.3f}  ego {100*ego_a/(He*We):.1f}%")
    Image.fromarray(ov_ego).save(os.path.join(out_dir, f"ego_{frame}_{obj}_meshmask_overlay.png"))

    print(f"\n[OK] guardado en {out_dir}")
    return {
        "frame": int(frame),
        "iou_exo": float(iou_exo),
        "pred_exo_px": int(pred_a),
        "gt_exo_px": int(gt_a),
        "ratio": float(pred_a / max(gt_a, 1)),
        "ego_px": int(ego_a),
        "ego_pct": float(100 * ego_a / (He * We)),
        "out_dir": out_dir,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Proyeccion malla 3D GT -> mascara exo (IoU) + ego")
    ap.add_argument("--acc", default="(brush, brush, bowl)")
    ap.add_argument("--seq", default="20230919_036")
    ap.add_argument("--cam", default="21218078")
    ap.add_argument("--frame", type=int, default=10)
    ap.add_argument("--label", type=int, default=4)
    ap.add_argument("--cond-from", choices=["mesh", "label"], default="mesh", dest="cond_from",
                    help="bbox del recorte de referencia: silueta de la malla (def.) o anotacion 2D (lotes antiguos)")
    ap.add_argument("--obj", default="target_024")
    a = ap.parse_args()
    main(a.acc, a.seq, a.cam, a.frame, a.label, a.obj, cond_from=a.cond_from)
