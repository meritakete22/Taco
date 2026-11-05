"""FASE C — Prior ego por transferencia densa de color exo->ego con DA3 (estilo
denseDA3ModelExtractor_masked_args.py de egoexo4d, adaptado a TACO).

Flujo: DA3 ve [exo(t), ego(t)] (letterbox a cuadrado) -> depth exo anclada a metros con la
z GT del objeto -> nube densa del objeto exo (depth_2_pointcloud + mascara) -> exo->world->ego
con las camaras GT -> proyeccion por indices (real_coord_2_index) -> recoloreo del lienzo ego.

Dos setups (la MISMA proyeccion y color; solo cambia la MASCARA ego del inpainting):
  da3  -> mascara = huella de la propia proyeccion, solidificada (metodo egoexo4d puro).
  mesh -> mascara = silueta de la malla 3D (project_mesh_taco.py), "forma completa".

--depth-source bench (07/09/2026): el METODO con las entradas que propone el benchmark Exo-to-Ego
de Ego-Exo4D. DA3 ve [exo(s), ego SIN el objeto (void)] y de el salen la depth de cada vista, las
poses relativas y las intrinsecas (--poses est); no se usa ni Object_Poses ni la malla ni la
calibracion. La malla solo pone las dos mascaras (construccion del dataset). Ademas del prior
guarda el z-buffer del objeto proyectado en la ego (objdepth.npy) y la depth de la escena ego del
void (scenedepth.npy), en la misma escala: make_depth_control.py --source bench los compone en el
mapa de control. --poses gt pasa la calibracion de TACO a DA3 (escala por Umeyama, sin
Object_Poses): es la cota superior "con pose" del benchmark, solo para ablacion. --cams anade
vistas exo a DA3 (multivista); el objeto se levanta desde todas y se funde por z-buffer.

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

# raiz de salida; export TACO_OUT=... para aislar cada camara en su propio arbol
OUT_ROOT = os.environ.get('TACO_OUT', 'taco_out')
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


def scale_K(K, f):
    """Reescala una intrinseca (fx, fy, cx, cy) por f, p.ej. de la resolucion de proceso de DA3
    a la del cuadrado nativo."""
    K = np.asarray(K, dtype=np.float64).copy()
    K[0, 0] *= f; K[1, 1] *= f; K[0, 2] *= f; K[1, 2] *= f
    return K


def to44(T):
    T = np.asarray(T, dtype=np.float64)
    if T.shape == (4, 4):
        return T
    out = np.eye(4)
    out[:3, :4] = T[:3, :4]
    return out


def pose_error(T_rel_est, T_rel_gt):
    """Error de una pose relativa exo->ego estimada frente a la GT: rotacion (grados), angulo
    entre las direcciones de traslacion (grados, libre de escala) y ratio |t_est|/|t_gt|."""
    R_e, t_e = T_rel_est[:3, :3], T_rel_est[:3, 3]
    R_g, t_g = T_rel_gt[:3, :3], T_rel_gt[:3, 3]
    cosr = (np.trace(R_e.T @ R_g) - 1.0) / 2.0
    ne, ng = float(np.linalg.norm(t_e)), float(np.linalg.norm(t_g))
    cost = float(t_e @ t_g) / max(ne * ng, 1e-9)
    return dict(rot_deg=float(np.degrees(np.arccos(np.clip(cosr, -1, 1)))),
                tdir_deg=float(np.degrees(np.arccos(np.clip(cost, -1, 1)))),
                scale=ne / max(ng, 1e-9))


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
    parser.add_argument('--depth-source', choices=['da3', 'mesh', 'bench'], default='da3',
                        help='profundidad para levantar el prior: da3 (estimada, anclada a escala GT) '
                             '| mesh (rasterizado de la malla, GT metrica, con oclusion rayo-punto) '
                             '| bench (entradas del benchmark: DA3 sobre [exo, ego void], poses estimadas)')
    parser.add_argument('--poses', choices=['est', 'gt'], default='est',
                        help='(solo bench) poses exo<->ego: estimadas por DA3 (def.) o calibracion GT '
                             'pasada a DA3 (ablacion "con pose"; escala por Umeyama, sin Object_Poses)')
    parser.add_argument('--cams', nargs='+', default=None,
                        help='(solo bench) vistas exo ADICIONALES para DA3 multivista; --cam sigue siendo '
                             'la principal y da nombre a los ficheros')
    parser.add_argument('--ref', choices=['exo', 'ego'], default='exo',
                        help='(solo bench) vista de referencia de DA3: la exo principal (def.) o la ego '
                             'void (todas las poses exo->ego salen directas, sin encadenar por la exo)')
    parser.add_argument('--lift', choices=['all', 'first', 'auto'], default='all',
                        help='(solo bench multivista) de que vistas se levanta la nube: todas (def.), '
                             'solo la principal (las extra solo ayudan a DA3 a estimar) o auto '
                             '(descarta las vistas cuya huella no encaja con la silueta ego)')
    parser.add_argument('--lift-min-inside', type=float, default=0.5, dest='lift_min_inside',
                        help='(--lift auto) fraccion minima de puntos dentro de la mascara ego para '
                             'aceptar una vista')
    parser.add_argument('--name', default=None,
                        help='(solo bench) nombre del setup de salida (def. bench); p.ej. bench3 con 3 vistas')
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
    def exo_obj_mask(cam):
        if args.exo_source == 'label':
            p = os.path.join(out_dir, f'exo_{cam}_{args.frame}_{args.obj}_mask.png'); msg = 'LABEL GT'
        else:
            p = os.path.join(out_dir, f'exo_{cam}_{args.frame}_{args.obj}_meshmask.png'); msg = 'silueta MALLA'
        if not os.path.exists(p):
            phase = 'load_mask' if args.exo_source == 'label' else 'project_mesh'
            extra = '' if cam == args.cam else f' con --cam {cam}'
            raise FileNotFoundError(f'falta {p} -> ejecuta antes {phase}_taco.py{extra}')
        return solidify_mask(np.array(Image.open(p).convert('L')), args.close_kernel), msg, p

    exo_mask, src_msg, exo_src_path = exo_obj_mask(args.cam)
    print(f'objeto EXO = {src_msg} ({os.path.basename(exo_src_path)})')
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

    bench = args.depth_source == 'bench'
    if bench:
        args.setups = [args.name or 'bench']
    depth_ego_mesh = None        # superficie ego de la malla (solo --depth-source mesh)
    depth_ego_scene_sq = None    # depth DA3 de la escena ego vista en el void (solo bench)
    mask_mesh_sq = None
    pose_info = None
    views = []                   # vistas exo desde las que se levanta el objeto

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
        views = [dict(cam=args.cam, sq=exo_sq, depth=depth_exo_rs, mask=exo_mask_sq, K=K_exo_pad, T=T_exo_abs)]
    elif args.depth_source == 'mesh':
        # ------------------------------------------------------------------ depth por rasterizado de malla
        # GT y metrica: no necesita DA3 ni anclaje de escala. La 1a interseccion del rayo da la
        # superficie visible -> auto-oclusion resuelta. Se rasteriza en el frame CUADRADO (K_pad).
        V_world, F_mesh = mesh_world_vertices(args.acc, args.seq, args.frame, args.obj)
        depth_exo_rs = rasterize_mesh_depth(V_world, F_mesh, calib['R'], calib['T'], K_exo_pad, s_exo, s_exo)
        depth_ego_mesh = rasterize_mesh_depth(V_world, F_mesh, T_ego_abs[:3, :3], T_ego_abs[:3, 3],
                                              K_ego_pad, s_ego, s_ego)
        exo_mask_sq = (depth_exo_rs > 0).astype(np.uint8) * 255   # objeto EXO = superficie raycast
        print(f'[meshdepth] exo_px={int((depth_exo_rs>0).sum())}  ego_px={int((depth_ego_mesh>0).sum())}')
        views = [dict(cam=args.cam, sq=exo_sq, depth=depth_exo_rs, mask=exo_mask_sq, K=K_exo_pad, T=T_exo_abs)]
    else:
        # ------------------------------------------------------------------ bench: entradas del benchmark
        # Lo que ve DA3 es lo que da la tarea: la(s) vista(s) exo y la ego CON EL OBJETO QUITADO
        # (void). La mascara ego (malla, construccion del dataset) hace el hueco. De DA3 salen la
        # depth de cada vista, las poses relativas y las intrinsecas, todo en UNA escala comun:
        # con eso se levanta el objeto desde la exo y se proyecta a la ego sin calibracion ni
        # Object_Poses. La depth del void (escena ego) sale en esa misma escala y es la base del
        # mapa de control (make_depth_control.py --source bench).
        mesh_path = os.path.join(out_dir, f'ego_{args.frame}_{args.obj}_mask.png')
        if not os.path.exists(mesh_path):
            raise FileNotFoundError(f'falta {mesh_path} -> ejecuta project_mesh_taco.py antes')
        mask_mesh_sq = solidify_mask(
            pad_mask_to_square(np.array(Image.open(mesh_path).convert('L')), ego_meta), args.close_kernel)
        void_sq = ego_sq.copy()
        void_sq[mask_mesh_sq > 0] = 0

        cams = [args.cam] + [c for c in (args.cams or []) if c != args.cam]
        for c in cams:
            if c == args.cam:
                views.append(dict(cam=c, sq=exo_sq, mask=exo_mask_sq, K=K_exo_pad, T=T_exo_abs, meta=exo_meta))
                continue
            img = taco_io.read_frame(paths['exo_video'](c), args.frame, rgb=True)
            m, _, _ = exo_obj_mask(c)
            cc = taco_io.load_exo_calib(args.acc, args.seq, c)
            sq, Kp, meta = letterbox_to_square(img, cc['K'])
            views.append(dict(cam=c, sq=sq, mask=pad_mask_to_square(m, meta), K=Kp,
                              T=rt_to_4x4(cc['R'], cc['T']), meta=meta))
        # orden de las imagenes: con --ref ego la void va PRIMERA y es la referencia de DA3, asi
        # cada pose exo->ego es directa (con la exo de referencia, exo_i->ego encadena dos
        # estimaciones: exo_i->exo_1->ego). off = desplazamiento de las vistas exo en prediction.
        if args.ref == 'ego':
            images_rgb = [void_sq] + [v['sq'] for v in views]
            ego_idx, off = 0, 1
        else:
            images_rgb = [v['sq'] for v in views] + [void_sq]
            ego_idx, off = len(views), 0

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = DepthAnything3.from_pretrained(args.model_path).to(device=device)
        # Siempre SIN poses de entrada: con dos vistas el Umeyama interno de DA3 (evo) degenera
        # ("Degenerate covariance rank"). ref_view_strategy='first': la exo principal es la
        # referencia y DA3 no reordena las vistas.
        prediction = model.inference(images_rgb, process_res=DA3_PROCESS_RES, ref_view_strategy='first')
        Hp, Wp = prediction.depth[0].shape[:2]
        print(f'[bench] DA3 sobre {len(views)} vista(s) exo + ego void  proc={Wp}x{Hp}  poses={args.poses}  '
              f'ref={args.ref}  is_metric={getattr(prediction, "is_metric", "?")}')

        T_gt = {v['cam']: v['T'] for v in views}          # calibracion GT: diagnostico y --poses gt
        T_ego_gt, K_ego_pad_gt = T_ego_abs, K_ego_pad
        for i, v in enumerate(views):
            sv = v['meta'][4]
            v['depth'] = np.array(Image.fromarray(prediction.depth[i + off]).resize((sv, sv)))
            v['K_est'] = scale_K(prediction.intrinsics[i + off], sv / Wp)
            v['T_est'] = to44(prediction.extrinsics[i + off])
        depth_ego_scene_sq = np.array(Image.fromarray(prediction.depth[ego_idx]).resize((s_ego, s_ego)))
        K_ego_est = scale_K(prediction.intrinsics[ego_idx], s_ego / Wp)
        T_ego_est = to44(prediction.extrinsics[ego_idx])

        # diagnostico: pose relativa exo->ego estimada frente a la GT (rot, direccion de t, escala)
        pose_info = {}
        for v in views:
            pe = pose_error(T_ego_est @ np.linalg.inv(v['T_est']), T_ego_gt @ np.linalg.inv(T_gt[v['cam']]))
            pose_info[v['cam']] = pe
            print(f"[bench] pose exo {v['cam']} -> ego: rot_err={pe['rot_deg']:.2f} deg  "
                  f"tdir_err={pe['tdir_deg']:.2f} deg  |t_est|/|t_gt|={pe['scale']:.3f}")
        pose_info['ego_fx_est_over_gt'] = float(K_ego_est[0, 0] / K_ego_pad_gt[0, 0])
        print(f"[bench] fx ego est/GT = {pose_info['ego_fx_est_over_gt']:.3f}")

        if args.poses == 'est':
            for v in views:
                v['K'], v['T'] = v['K_est'], v['T_est']
            K_ego_pad, T_ego_abs = K_ego_est, T_ego_est
        else:
            # ablacion "con pose": la depth de DA3 pasa a metros con el cociente de baselines
            # |t_gt|/|t_est| (mediana entre vistas) y se proyecta con la calibracion de TACO.
            # Es el Umeyama de dos camaras hecho a mano. Sigue sin usarse Object_Poses.
            s_metric = float(np.median([1.0 / pose_info[v['cam']]['scale'] for v in views]))
            for v in views:
                v['depth'] = v['depth'] * s_metric
            depth_ego_scene_sq = depth_ego_scene_sq * s_metric
            pose_info['scale_to_metric'] = s_metric
            print(f'[bench] poses GT: depth DA3 x {s_metric:.3f} (cociente de baselines)')

    # ------------------------------------------------------------------ volcado de profundidad (comparar da3 vs malla)
    if args.dump_depth:
        from mesh_depth_taco import depth_colormap
        d_obj = views[0]['depth'].copy()
        d_obj[views[0]['mask'] == 0] = 0                  # solo el objeto
        d_nat = unpad(d_obj, exo_meta)
        dd = d_nat[d_nat > 0]
        if dd.size:
            Image.fromarray(depth_colormap(d_nat)).save(
                os.path.join(out_dir, f'exo_{args.frame}_{args.obj}_{args.depth_source}depth_vis.png'))
            np.save(os.path.join(out_dir, f'exo_{args.frame}_{args.obj}_{args.depth_source}depth.npy'), d_nat)
            print(f'[dump-depth {args.depth_source}] exo z min/max={dd.min():.3f}/{dd.max():.3f}')
        else:
            print(f'[dump-depth {args.depth_source}] objeto sin profundidad en la exo: no se guarda')

    # ------------------------------------------------------------------ nube densa exo -> objeto -> ego
    # Cada vista se levanta con SU depth e intrinseca y se lleva a la ego con SU pose; en
    # multivista (bench --cams) las nubes se concatenan y las resuelve el z-buffer de abajo.
    pts_ego, cols, vids, n_src = [], [], [], 0
    for vi, v in enumerate(views):
        X3D_dense, colors = depth_2_pointcloud(v['sq'], v['depth'], v['K'])
        bm = v['mask'].reshape(-1) > 0
        n_src += int(bm.sum())
        X_obj = X3D_dense[:, bm]
        T_v_to_ego = T_ego_abs @ np.linalg.inv(v['T'])
        pts_ego.append(T_v_to_ego @ np.vstack((X_obj, np.ones((1, X_obj.shape[1])))))
        cols.append(colors[bm, :])
        vids.append(np.full(X_obj.shape[1], vi, dtype=np.int16))   # de que vista sale cada punto
    X3D_obj_in_ego = np.hstack(pts_ego)
    colors_obj = np.vstack(cols)
    view_id = np.concatenate(vids)

    # proyectar en la ego y construir indices
    x_obj = K_ego_pad @ np.eye(3, 4) @ X3D_obj_in_ego
    x_obj = x_obj / x_obj[2, :]
    indices, bin_valid = real_coord_2_index(x_obj[0, :], x_obj[1, :], s_ego, s_ego)
    indices = np.int32(indices)
    colors_valid = colors_obj[bin_valid, :]
    z_pt = X3D_obj_in_ego[2, bin_valid]
    view_id = view_id[bin_valid]
    print(f'proyeccion exo->ego: {indices.size}/{n_src} puntos dentro de la ego')

    # ------------------------------------------------------------------ seleccion de vistas (bench)
    # Separa "cuantas vistas ve DA3" de "de cuantas se levanta la nube". Ver el docstring de
    # scratchpad/patch_lift.py: en multivista las vistas no principales caen fuera de la mascara.
    lift_info = None
    if args.depth_source == 'bench' and len(views) > 1 and args.lift != 'all':
        bm_sel = mask_mesh_sq.reshape(-1) > 0
        ins_v = bm_sel[indices]
        fr = [float(ins_v[view_id == vi].mean()) if bool((view_id == vi).any()) else 0.0
              for vi in range(len(views))]
        if args.lift == 'first':
            keep_v = [0]
        else:
            keep_v = [vi for vi, f in enumerate(fr) if f >= args.lift_min_inside] or [int(np.argmax(fr))]
        sel = np.isin(view_id, keep_v)
        lift_info = dict(mode=args.lift, min_inside=args.lift_min_inside,
                         frac={views[vi]['cam']: fr[vi] for vi in range(len(views))},
                         kept=[views[vi]['cam'] for vi in keep_v])
        print('[bench] huella por vista antes de levantar: '
              + '  '.join(f"{views[vi]['cam']}={fr[vi]:.3f}" for vi in range(len(views)))
              + f"  -> se levanta de {lift_info['kept']} ({args.lift})")
        indices, colors_valid, z_pt, view_id = indices[sel], colors_valid[sel], z_pt[sel], view_id[sel]
        print(f'[bench] tras la seleccion: {indices.size} puntos')

    # ------------------------------------------------------------------ oclusion ego (rayo-punto)
    # con depth de malla: un punto exo proyectado solo es valido si NO queda DETRAS de la
    # superficie ego mas cercana (z_punto <= z_malla_ego en ese pixel + eps). Evita que la cara
    # del objeto vista en exo pero oculta en ego "atraviese" la superficie ego frontal.
    if args.depth_source == 'mesh' and depth_ego_mesh is not None:
        d_front = depth_ego_mesh.reshape(-1)[indices]
        visible = (d_front > 0) & (z_pt <= d_front + args.occ_eps)
        n0 = indices.size
        indices, colors_valid, z_pt, view_id = indices[visible], colors_valid[visible], z_pt[visible], view_id[visible]
        print(f'[oclusion ego] {indices.size}/{n0} puntos visibles (eps={args.occ_eps} m)')

    # z-buffer: se pinta de lejos a cerca, asi el ultimo escrito en cada pixel es el punto mas
    # proximo a la camara ego (antes mandaba el orden de barrido de la exo).
    order = np.argsort(-z_pt, kind='stable')
    indices, colors_valid, z_pt, view_id = indices[order], colors_valid[order], z_pt[order], view_id[order]

    # ------------------------------------------------------------------ mascaras ego por setup
    # da3 = huella de la propia proyeccion (solidificada); el resto = silueta de la malla
    masc = np.zeros(s_ego * s_ego)
    masc[indices] = 1
    mask_da3_sq = solidify_mask((masc.reshape(s_ego, s_ego) * 255).astype(np.uint8), args.close_kernel)

    if args.depth_source == 'mesh':
        # silueta ego = superficie raycast de la malla (no depende de project_mesh)
        mask_mesh_sq = solidify_mask((depth_ego_mesh > 0).astype(np.uint8) * 255, args.close_kernel)
    elif mask_mesh_sq is None and any(s != 'da3' for s in args.setups):
        mesh_path = os.path.join(out_dir, f'ego_{args.frame}_{args.obj}_mask.png')
        if not os.path.exists(mesh_path):
            raise FileNotFoundError(f'falta {mesh_path} -> ejecuta project_mesh_taco.py antes')
        mask_mesh_sq = solidify_mask(
            pad_mask_to_square(np.array(Image.open(mesh_path).convert('L')), ego_meta), args.close_kernel)

    # ------------------------------------------------------------------ recoloreo por setup
    colors_ego = ego_sq.reshape(-1, 3)
    for setup in args.setups:
        mask_sq = mask_da3_sq if setup == 'da3' else mask_mesh_sq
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

        if bench:
            # z-buffer del objeto proyectado (CRUDO: toda la huella, sin recortar a la mascara,
            # para poder medir donde cae) y depth de la escena ego del void, misma escala.
            import json
            from mesh_depth_taco import depth_colormap
            zb = np.full(s_ego * s_ego, np.inf)
            np.minimum.at(zb, indices, z_pt)
            zb[~np.isfinite(zb)] = 0
            objdepth = unpad(zb.reshape(s_ego, s_ego), ego_meta).astype(np.float32)
            scenedepth = unpad(depth_ego_scene_sq, ego_meta).astype(np.float32)
            np.save(os.path.join(out_dir, f'{base_n}_objdepth.npy'), objdepth)
            np.save(os.path.join(out_dir, f'{base_n}_scenedepth.npy'), scenedepth)
            Image.fromarray(depth_colormap(objdepth)).save(os.path.join(out_dir, f'{base_n}_objdepth_vis.png'))
            Image.fromarray(depth_colormap(scenedepth)).save(os.path.join(out_dir, f'{base_n}_scenedepth_vis.png'))
            # La huella cruda es DISPERSA (pocos puntos exo para muchos px ego), asi que su IoU
            # con la mascara mide sobre todo el muestreo. Lo que mide la POSE es (a) que fraccion
            # de los puntos cae dentro de la mascara y (b) el IoU de la huella SOLIDIFICADA (la
            # mascara del setup da3) contra la mascara de la malla.
            fp = objdepth > 0
            mk = mask > 0
            ms = unpad(mask_da3_sq, ego_meta) > 0
            fpi = dict(px=int(fp.sum()), inside_frac=float(inside.mean()) if inside.size else 0.0,
                       iou_raw=float((fp & mk).sum() / max((fp | mk).sum(), 1)),
                       iou_solid=float((ms & mk).sum() / max((ms | mk).sum(), 1)))
            # (08/09/2026) la misma huella POR VISTA: en multivista la fraccion global la dominan
            # las camaras que ven el objeto mas grande, y una pose mala en una de ellas hunde el
            # total aunque la principal coloque bien. Aqui se ve cual falla.
            fpi['views'] = {}
            for vi, v in enumerate(views):
                sel = view_id == vi
                if not sel.any():
                    fpi['views'][v['cam']] = dict(n_pts=0, inside_frac=0.0, iou_solid=0.0)
                    continue
                mv = np.zeros(s_ego * s_ego)
                mv[indices[sel]] = 1
                msv = unpad(solidify_mask((mv.reshape(s_ego, s_ego) * 255).astype(np.uint8), args.close_kernel), ego_meta) > 0
                fpi['views'][v['cam']] = dict(n_pts=int(sel.sum()), inside_frac=float(inside[sel].mean()),
                                              iou_solid=float((msv & mk).sum() / max((msv | mk).sum(), 1)))
            pose_info['footprint'] = fpi
            print(f"[bench] huella: {fpi['px']} px  dentro de la mascara={100 * fpi['inside_frac']:.1f}%  "
                  f"IoU cruda={fpi['iou_raw']:.3f}  IoU solidificada={fpi['iou_solid']:.3f}")
            for c, fv in fpi['views'].items():
                print(f"[bench]   vista {c}: {fv['n_pts']} pts  dentro={100 * fv['inside_frac']:.1f}%  IoU solid={fv['iou_solid']:.3f}")
            with open(os.path.join(out_dir, f'{base_n}_pose.json'), 'w') as fh:
                json.dump(dict(poses=args.poses, ref=args.ref, lift=args.lift, lift_info=lift_info,
                               cams=[v['cam'] for v in views], **pose_info), fh, indent=1)

    print(f'guardado en {out_dir}  setups={args.setups}')
    print('end')
