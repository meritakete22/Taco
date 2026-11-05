"""Profundidad del objeto por rasterizado de la malla 3D (z-buffer via ray casting Open3D).

A diferencia de DA3 (depth estimada, hasta-escala) la malla da la profundidad GT y metrica del
objeto. El ray casting devuelve la superficie MAS CERCANA por pixel -> resuelve la auto-oclusion
(exactamente la "distancia rayo-punto" que se usa para test de visibilidad). Esta depth alimenta
el prior 'meshdepth' de denseDA3_taco.py (sustituye a depth_DA3_exo).

Convencion (identica a depth_2_pointcloud de denseDA3): para el pixel (u,v) el rayo parte del
origen de la camara con direccion dir = K^-1 [u,v,1] (componente z = 1); el parametro de impacto
t_hit coincide entonces con la profundidad z en el frame de la camara.

Uso suelto (env da3):
    python mesh_depth_taco.py --acc "(brush, brush, bowl)" --seq 20231005_186 --frame 30 \
        --obj target_022 --cam 21218078
"""
import argparse
import os

import numpy as np
import open3d as o3d
from PIL import Image

import taco_io
from project_mesh_taco import load_obj_vertices_faces, obj_to_mesh_file

# raiz de salida; export TACO_OUT=... para aislar cada camara en su propio arbol
OUT = os.environ.get("TACO_OUT", "taco_out")


def rasterize_mesh_depth(V_world, F, R, T, K, H, W):
    """Mapa de profundidad (z en camara) del objeto, rasterizando la malla por ray casting.

    Args:
        V_world (np.ndarray (N,3)): vertices en mundo (m).
        F (np.ndarray (M,3) int):   triangulos (indices 0-based).
        R (np.ndarray (3,3)):       rotacion world->cam.
        T (np.ndarray (3,)):        traslacion world->cam (m).
        K (np.ndarray (3,3)):       intrinsecos.
        H, W (int):                 alto/ancho de la imagen de salida.

    Returns:
        np.ndarray (H,W) float32: profundidad z (m); 0 donde el rayo no toca la malla.
                                  Por ser la 1a interseccion, ya es la superficie visible
                                  (auto-oclusion resuelta).
    """
    V_cam = (R @ V_world.T + np.asarray(T).reshape(3, 1)).T          # (N,3) frame camara
    mesh = o3d.t.geometry.TriangleMesh()
    mesh.vertex.positions = o3d.core.Tensor(V_cam.astype(np.float32))
    mesh.triangle.indices = o3d.core.Tensor(F.astype(np.uint32))
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(mesh)

    Kinv = np.linalg.inv(K)
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    pix = np.stack([u.ravel(), v.ravel(), np.ones(u.size)], 0)        # (3,P)
    dirs = (Kinv @ pix).T.astype(np.float32)                          # (P,3), z-comp = 1
    origins = np.zeros_like(dirs)
    rays = o3d.core.Tensor(np.hstack([origins, dirs]), dtype=o3d.core.Dtype.Float32)
    t = scene.cast_rays(rays)["t_hit"].numpy().reshape(H, W)          # t = z (dir_z = 1)
    depth = np.where(np.isfinite(t), t, 0.0).astype(np.float32)
    depth[depth < 0] = 0.0
    return depth


def depth_colormap(depth):
    """Visualizacion en color de un mapa de profundidad (0 = fondo en negro)."""
    import cv2
    valid = depth > 0
    vis = np.zeros((*depth.shape, 3), np.uint8)
    if valid.any():
        d = depth[valid]
        norm = ((d - d.min()) / max(d.max() - d.min(), 1e-6) * 255).astype(np.uint8)
        cm = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO).reshape(-1, 3)
        vis[valid] = cm
    return vis


def mesh_world_vertices(acc, seq, frame, obj, base=taco_io.BASE_DEFAULT):
    """Vertices de la malla del objeto en coordenadas de MUNDO (m) para el frame dado."""
    V_cm, F = load_obj_vertices_faces(obj_to_mesh_file(obj, base))
    V_obj = V_cm / 100.0
    pose = np.load(taco_io.paths(acc, seq, base)["obj_pose"](obj))[frame]
    Rp, tp = pose[:3, :3], pose[:3, 3]
    V_world = (Rp @ V_obj.T + tp.reshape(3, 1)).T                     # (N,3)
    return V_world, F


def main(acc, seq, cam, frame, obj, base=taco_io.BASE_DEFAULT):
    out_dir = os.path.join(OUT, acc, seq, str(frame))
    os.makedirs(out_dir, exist_ok=True)
    V_world, F = mesh_world_vertices(acc, seq, frame, obj, base)

    calib = taco_io.load_exo_calib(acc, seq, cam, base)
    K_exo, R_exo, T_exo = calib["K"], calib["R"], calib["T"]
    Wx, Hx = calib["size"]
    K_ego, ego_ext = taco_io.load_ego_calib(acc, seq, base)
    Tego = ego_ext[frame]
    R_ego, T_ego = Tego[:3, :3], Tego[:3, 3]

    d_exo = rasterize_mesh_depth(V_world, F, R_exo, T_exo, K_exo, Hx, Wx)
    ego_img = taco_io.read_frame(taco_io.paths(acc, seq, base)["ego_video"], frame, rgb=True)
    He, We = ego_img.shape[:2]
    d_ego = rasterize_mesh_depth(V_world, F, R_ego, T_ego, K_ego, He, We)

    for tag, d in [("exo", d_exo), ("ego", d_ego)]:
        px = int((d > 0).sum())
        rng = (float(d[d > 0].min()), float(d[d > 0].max())) if px else (0.0, 0.0)
        print(f"[{tag}] obj_px={px}  z(m) min/max={rng[0]:.3f}/{rng[1]:.3f}")
        Image.fromarray(depth_colormap(d)).save(
            os.path.join(out_dir, f"{tag}_{frame}_{obj}_meshdepth_vis.png"))
        np.save(os.path.join(out_dir, f"{tag}_{frame}_{obj}_meshdepth.npy"), d)
    print(f"[OK] guardado en {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Mapa de profundidad del objeto por rasterizado de malla")
    ap.add_argument("--acc", default="(brush, brush, bowl)")
    ap.add_argument("--seq", default="20230919_036")
    ap.add_argument("--cam", default="21218078")
    ap.add_argument("--frame", type=int, default=10)
    ap.add_argument("--obj", default="target_024")
    a = ap.parse_args()
    main(a.acc, a.seq, a.cam, a.frame, a.obj)
