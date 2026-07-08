"""FASE C — Prior ego por transferencia densa de color exo->ego con DA3 (estilo
denseDA3ModelExtractor_masked_args.py de egoexo4d, adaptado a TACO).

Flujo: DA3 ve [exo(t), ego(t)] (letterbox a cuadrado) -> depth exo anclada a metros con la
z GT del objeto -> nube densa del objeto exo (depth_2_pointcloud + mascara) -> exo->world->ego
con las camaras GT -> proyeccion por indices (real_coord_2_index) -> recoloreo del lienzo ego.

Dos setups (la MISMA proyeccion y color; solo cambia la MASCARA ego del inpainting):
  da3  -> mascara = huella de la propia proyeccion, solidificada (metodo egoexo4d puro).
  mesh -> mascara = silueta de la malla 3D (project_mesh_taco.py), "forma completa".

El objeto exo sale de la silueta de la malla (--exo-source mesh, def.) o del labelmap GT (label).
La unica validacion IoU del pipeline es la de project_mesh (malla->exo vs GT exo).

Uso (env da3):
    python denseDA3_taco.py --acc "(brush, brush, bowl)" --seq 20230919_036 --frame 50 \
        --obj target_024 --cam 21218078 --setups da3 mesh --export-glb
"""
import os
import argparse
import shutil

import numpy as np
import cv2
import torch
from PIL import Image
from depth_anything_3.api import DepthAnything3

import taco_io
from mesh_depth_taco import rasterize_mesh_depth, mesh_world_vertices

OUT_ROOT = 'taco_out'
DA3_PROCESS_RES = 504


def real_coord_2_index(x, y, width, height):
    x = np.floor(x)
    y = np.floor(y)
    bin_valid = np.bitwise_and(np.bitwise_and(x >= 0, x < width), np.bitwise_and(y >= 0, y < height))
    index = coord_2_index(x[bin_valid], y[bin_valid], width)
    return index, bin_valid


def coord_2_index(x, y, width):
    return y * width + x


def index_2_coord(index, width):
    x = index % width
    y = index // width
    return x, y


def depth_2_pointcloud(img, depth_img, K_c):
    m_rows, n_columns = depth_img.shape
    n_pixels = m_rows * n_columns
    depth_map_v = depth_img.reshape(n_pixels)
    u, v = np.meshgrid(np.arange(0, n_columns), np.arange(0, m_rows))
    x = np.vstack((u.reshape(1, n_pixels), v.reshape(1, n_pixels), np.ones((1, n_pixels))))
    K_c_inv = np.linalg.inv(K_c)
    X3D_dense = (K_c_inv @ x) * depth_map_v
    colors = img.reshape((n_pixels, 3))
    return X3D_dense, colors


def rt_to_4x4(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t).reshape(3)
    return T


def letterbox_to_square(img, K):
    """Rellena a cuadrado SxS (preserva aspecto) y ajusta cx,cy en K. TACO tiene tamanos
    distintos por camara y DA3 hace center-crop si el batch no es uniforme."""
    h, w = img.shape[:2]
    s = max(h, w)
    top, left = (s - h) // 2, (s - w) // 2
    square = np.zeros((s, s, 3), dtype=img.dtype)
    square[top:top + h, left:left + w] = img
    K_pad = np.asarray(K, dtype=np.float64).copy()
    K_pad[0, 2] += left
    K_pad[1, 2] += top
    return square, K_pad, (top, left, h, w, s)


def pad_mask_to_square(mask, meta):
    top, left, h, w, s = meta
    out = np.zeros((s, s), dtype=mask.dtype)
    out[top:top + h, left:left + w] = mask
    return out


def unpad(img_sq, meta):
    top, left, h, w, s = meta
    return img_sq[top:top + h, left:left + w]


def solidify_mask(mask, close_k=15):
    """Mascara dispersa/moteada -> BLOB solido: cierre morfologico + relleno del contorno
    externo + descarte de motas pequenas."""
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
    keep = [c for c in cnts if cv2.contourArea(c) >= 0.05 * amax]
    out = np.zeros_like(m)
    cv2.drawContours(out, keep, -1, 255, thickness=cv2.FILLED)
    return out


def densify(prior, mask):
    """Rellena los huecos negros dentro de la mascara con cv2.inpaint."""
    holes = ((mask > 0) & (prior.sum(axis=2) == 0)).astype(np.uint8)
    if holes.any():
        prior = cv2.inpaint(prior, holes, 3, cv2.INPAINT_TELEA)
    return prior


def parse_args():
    parser = argparse.ArgumentParser(description='DA3 dense exo->ego color transfer (TACO)')
    parser.add_argument('--acc', default='(brush, brush, bowl)')
    parser.add_argument('--seq', default='20230919_036')
    parser.add_argument('--cam', default='21218078')
    parser.add_argument('--frame', type=int, default=10)
    parser.add_argument('--obj', default='target_024')
    parser.add_argument('--setups', nargs='+', default=['da3', 'mesh'],
                        help='da3 (mascara = huella de la proyeccion) | mesh (mascara = malla) | '
                             'meshdepth (con --depth-source mesh)')
    parser.add_argument('--exo-source', choices=['mesh', 'label'], default='mesh',
                        help='fuente del objeto EXO: silueta de la malla (def.) o labelmap GT')
    parser.add_argument('--depth-source', choices=['da3', 'mesh'], default='da3',
                        help='profundidad para levantar el prior: da3 (estimada, anclada a escala GT) '
                             '| mesh (rasterizado de la malla, GT metrica, con oclusion rayo-punto)')
    parser.add_argument('--occ-eps', type=float, default=0.01,
                        help='tolerancia (m) del test de oclusion ego cuando --depth-source mesh')
    parser.add_argument('--dump-depth', action='store_true',
                        help='guarda el mapa de profundidad EXO del objeto (colormap + npy) para comparar da3 vs malla')
    parser.add_argument('--close-kernel', type=int, default=15)
    parser.add_argument('--model_path',
                        default=os.environ.get('DA3_MODEL',
                                               'C:/Users/Luis/Documents/TFM/depth-anything-3/DA3NESTED-GANT-LARGE'),
                        help='ruta local del modelo DA3')
    parser.add_argument('--export-glb', action='store_true')
    parser.add_argument('--glb-maxpoints', type=int, default=400_000)
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    np.set_printoptions(precision=4, linewidth=1024, suppress=True)

    out_dir = os.path.join(OUT_ROOT, args.acc, args.seq, str(args.frame))   # agrupado por acc
    os.makedirs(out_dir, exist_ok=True)
    paths = taco_io.paths(args.acc, args.seq)

    # ------------------------------------------------------------------ imagenes nativas
    ego_img = taco_io.read_frame(paths['ego_video'], args.frame, rgb=True)
    exo_img = taco_io.read_frame(paths['exo_video'](args.cam), args.frame, rgb=True)

    # ------------------------------------------------------------------ objeto en la exo
    # Por defecto la silueta de la MALLA (project_mesh); el labelmap GT suele marcar solo un
    # fragmento diminuto del objeto (a menudo la mano).
    if args.exo_source == 'label':
        exo_src_path = os.path.join(out_dir, f'exo_{args.cam}_{args.frame}_{args.obj}_mask.png')
        src_msg = 'LABEL GT'
    else:
        exo_src_path = os.path.join(out_dir, f'exo_{args.cam}_{args.frame}_{args.obj}_meshmask.png')
        src_msg = 'silueta MALLA'
    if not os.path.exists(exo_src_path):
        raise FileNotFoundError(f'falta {exo_src_path} -> ejecuta antes '
                                f"{'load_mask' if args.exo_source == 'label' else 'project_mesh'}_taco.py")
    print(f'objeto EXO = {src_msg} ({os.path.basename(exo_src_path)})')
    exo_mask = solidify_mask(np.array(Image.open(exo_src_path).convert('L')), args.close_kernel)
    # (el cond crop para IP-Adapter lo genera project_mesh_taco.py, FASE C1)

    # ------------------------------------------------------------------ calibracion GT (world->cam)
    calib = taco_io.load_exo_calib(args.acc, args.seq, args.cam)
    K_exo = calib['K']
    T_exo_abs = rt_to_4x4(calib['R'], calib['T'])
    K_ego, ego_ext = taco_io.load_ego_calib(args.acc, args.seq)
    T_ego_abs = ego_ext[args.frame]

    # letterbox a cuadrado por camara (ajusta cx,cy)
    exo_sq, K_exo_pad, exo_meta = letterbox_to_square(exo_img, K_exo)
    ego_sq, K_ego_pad, ego_meta = letterbox_to_square(ego_img, K_ego)
    exo_mask_sq = pad_mask_to_square(exo_mask, exo_meta)
    s_exo, s_ego = exo_meta[4], ego_meta[4]

    depth_ego_mesh = None
    if args.depth_source == 'da3':
        # ------------------------------------------------------------------ modelo DA3
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = DepthAnything3.from_pretrained(args.model_path)
        model = model.to(device=device)

        # exo primero, ego al final (indices 0 y 1)
        images_rgb = [exo_sq, ego_sq]
        exo_idx, ego_idx = 0, 1

        export_kw = {}
        if args.export_glb:
            glb_dir = os.path.join(out_dir, 'da3glb')
            export_kw = dict(export_dir=glb_dir, export_format='glb', num_max_points=args.glb_maxpoints,
                             export_kwargs={'glb': {'filter_black_bg': True}})
        prediction = model.inference(images_rgb, process_res=DA3_PROCESS_RES, **export_kw)
        if args.export_glb:
            src = os.path.join(glb_dir, 'scene.glb')
            if os.path.exists(src):
                shutil.copyfile(src, os.path.join(out_dir, f'ego_{args.frame}_{args.obj}_da3.glb'))

        # ---------- depth exo a escala metrica ----------
        # DA3 da depth hasta escala; se ancla con la profundidad GT del objeto en la exo
        # (Object_Poses es object->world; su centro se lleva a la camara con T world->cam).
        depth_exo_rs = np.array(Image.fromarray(prediction.depth[exo_idx]).resize((s_exo, s_exo)))
        pose_obj = np.load(paths['obj_pose'](args.obj))[args.frame]
        z_obj_exo = float((T_exo_abs[:3, :3] @ pose_obj[:3, 3] + T_exo_abs[:3, 3])[2])
        d = depth_exo_rs[exo_mask_sq > 0]
        d = d[np.isfinite(d) & (d > 0)]
        scale = z_obj_exo / float(np.median(d)) if d.size else 1.0
        depth_exo_rs = depth_exo_rs * scale
        print(f'z_obj_exo_GT={z_obj_exo:.4f}  scale={scale:.4f}')
    else:
        # ------------------------------------------------------------------ depth por rasterizado de malla
        # GT y metrica: no necesita DA3 ni anclaje de escala. La 1a interseccion del rayo da la
        # superficie visible -> auto-oclusion resuelta. Se rasteriza en el frame CUADRADO (K_pad).
        V_world, F_mesh = mesh_world_vertices(args.acc, args.seq, args.frame, args.obj)
        depth_exo_rs = rasterize_mesh_depth(V_world, F_mesh, calib['R'], calib['T'], K_exo_pad, s_exo, s_exo)
        depth_ego_mesh = rasterize_mesh_depth(V_world, F_mesh, T_ego_abs[:3, :3], T_ego_abs[:3, 3],
                                              K_ego_pad, s_ego, s_ego)
        exo_mask_sq = (depth_exo_rs > 0).astype(np.uint8) * 255   # objeto EXO = superficie raycast
        print(f'[meshdepth] exo_px={int((depth_exo_rs>0).sum())}  ego_px={int((depth_ego_mesh>0).sum())}')

    # ------------------------------------------------------------------ volcado de profundidad (comparar da3 vs malla)
    if args.dump_depth:
        from mesh_depth_taco import depth_colormap
        d_obj = depth_exo_rs.copy()
        d_obj[exo_mask_sq == 0] = 0                       # solo el objeto
        d_nat = unpad(d_obj, exo_meta)
        dd = d_nat[d_nat > 0]
        if dd.size:
            Image.fromarray(depth_colormap(d_nat)).save(
                os.path.join(out_dir, f'exo_{args.frame}_{args.obj}_{args.depth_source}depth_vis.png'))
            np.save(os.path.join(out_dir, f'exo_{args.frame}_{args.obj}_{args.depth_source}depth.npy'), d_nat)
            print(f'[dump-depth {args.depth_source}] exo z(m) min/max={dd.min():.3f}/{dd.max():.3f}')
        else:
            print(f'[dump-depth {args.depth_source}] objeto sin profundidad en la exo: no se guarda')

    # ------------------------------------------------------------------ nube densa exo -> objeto
    X3D_dense, colors = depth_2_pointcloud(exo_sq, depth_exo_rs, K_exo_pad)
    bin_mask_exo = exo_mask_sq.reshape(-1) > 0
    X3D_obj = X3D_dense[:, bin_mask_exo]
    colors_obj = colors[bin_mask_exo, :]

    # ------------------------------------------------------------------ exo -> world -> ego
    T_exo_to_ego = T_ego_abs @ np.linalg.inv(T_exo_abs)
    X3D_obj_h = np.vstack((X3D_obj, np.ones((1, X3D_obj.shape[1]))))
    X3D_obj_in_ego = T_exo_to_ego @ X3D_obj_h

    # proyectar en la ego y construir indices
    x_obj = K_ego_pad @ np.eye(3, 4) @ X3D_obj_in_ego
    x_obj = x_obj / x_obj[2, :]
    indices, bin_valid = real_coord_2_index(x_obj[0, :], x_obj[1, :], s_ego, s_ego)
    indices = np.int32(indices)
    colors_valid = colors_obj[bin_valid, :]
    print(f'proyeccion exo->ego: {indices.size}/{bin_mask_exo.sum()} puntos dentro de la ego')

    # ------------------------------------------------------------------ oclusion ego (rayo-punto)
    # con depth de malla: un punto exo proyectado solo es valido si NO queda DETRAS de la
    # superficie ego mas cercana (z_punto <= z_malla_ego en ese pixel + eps). Evita que la cara
    # del objeto vista en exo pero oculta en ego "atraviese" la superficie ego frontal.
    if args.depth_source == 'mesh' and depth_ego_mesh is not None:
        z_pt = X3D_obj_in_ego[2, bin_valid]
        d_front = depth_ego_mesh.reshape(-1)[indices]
        visible = (d_front > 0) & (z_pt <= d_front + args.occ_eps)
        n0 = indices.size
        indices = indices[visible]
        colors_valid = colors_valid[visible]
        print(f'[oclusion ego] {indices.size}/{n0} puntos visibles (eps={args.occ_eps} m)')

    # ------------------------------------------------------------------ mascaras ego por setup
    # da3 = huella de la propia proyeccion (solidificada); mesh = silueta de la malla
    masc = np.zeros(s_ego * s_ego)
    masc[indices] = 1
    mask_da3_sq = solidify_mask((masc.reshape(s_ego, s_ego) * 255).astype(np.uint8), args.close_kernel)

    mask_mesh_sq = None
    if args.depth_source == 'mesh':
        # silueta ego = superficie raycast de la malla (no depende de project_mesh)
        mask_mesh_sq = solidify_mask((depth_ego_mesh > 0).astype(np.uint8) * 255, args.close_kernel)
    elif any('mesh' in s for s in args.setups):
        mesh_path = os.path.join(out_dir, f'ego_{args.frame}_{args.obj}_mask.png')
        if not os.path.exists(mesh_path):
            raise FileNotFoundError(f'falta {mesh_path} -> ejecuta project_mesh_taco.py antes')
        mask_mesh_sq = solidify_mask(
            pad_mask_to_square(np.array(Image.open(mesh_path).convert('L')), ego_meta), args.close_kernel)

    # ------------------------------------------------------------------ recoloreo por setup
    colors_ego = ego_sq.reshape(-1, 3)
    for setup in args.setups:
        mask_sq = mask_mesh_sq if 'mesh' in setup else mask_da3_sq
        bin_mask_ego = mask_sq.reshape(-1) > 0

        out = colors_ego.copy()
        out[bin_mask_ego] = 0                                   # void: objeto a negro
        void_sq = out.reshape(s_ego, s_ego, 3).copy()

        inside = bin_mask_ego[indices]                          # no pintar fuera de la mascara
        out[indices[inside]] = colors_valid[inside]
        prior_sq = densify(out.reshape(s_ego, s_ego, 3), mask_sq)
        cov = 100.0 * np.unique(indices[inside]).size / max(int(bin_mask_ego.sum()), 1)
        print(f'[{setup}] mask_px={int(bin_mask_ego.sum())}  cobertura_directa={cov:.1f}% '
              f'(resto rellenado con inpaint)')

        # guardar (recortando el pad del letterbox)
        mask = unpad(mask_sq, ego_meta)
        prior = unpad(prior_sq, ego_meta)
        void = unpad(void_sq, ego_meta)
        base_n = f'ego_{args.frame}_{args.obj}_{setup}'
        Image.fromarray(mask).save(os.path.join(out_dir, f'{base_n}_mask.png'))
        Image.fromarray(prior).save(os.path.join(out_dir, f'{base_n}_prior.png'))
        Image.fromarray(void).save(os.path.join(out_dir, f'{base_n}_void.png'))

        check = ego_img.copy()
        green = np.zeros_like(check)
        green[:, :, 1] = 255
        mm = (mask > 0)[..., None]
        check = np.where(mm, (0.5 * check + 0.5 * green).astype(np.uint8), check)
        cnts, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(check, cnts, -1, (255, 0, 0), 2)
        Image.fromarray(check).save(os.path.join(out_dir, f'{base_n}_check.png'))

    print(f'guardado en {out_dir}  setups={args.setups}')
    print('end')
