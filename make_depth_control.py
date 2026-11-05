"""Genera la imagen de profundidad de control (ControlNet-depth) en la vista EGO.

Tres fuentes (--source):
  mesh     : profundidad GT metrica de la malla por raycast (solo el objeto, fondo negro).
  da3      : DA3 sobre la imagen ego -> profundidad estimada de toda la escena (estilo MiDaS).
  meshfull : escena completa de DA3 con el objeto sustituido por la GT de la malla (escala de
             DA3 anclada a la malla en el objeto). Mismo formato full-frame que da3, asi que
             meshfull vs da3 SI aisla la fuente de depth del objeto (mesh, objeto-sobre-negro,
             esta fuera de distribucion del ControlNet entrenado con depth de escena completa).
  bench*   : (07/09/2026) el METODO con las entradas del benchmark. Escena ego que DA3 estima del
             VOID (ego sin el objeto) con el hueco rellenado por el objeto reproyectado desde la(s)
             vista(s) exo (z-buffer), ambas en la misma escala. Lee los .npy que deja
             denseDA3_taco.py --depth-source bench [--name X]; el nombre de la fuente ES el del
             setup (bench, bench_est, bench3...). Ni malla, ni calibracion, ni la ego con el objeto.

  prior*   : (09/09/2026) DA3 sobre el PRIOR ego del setup <X> (ego_<F>_<obj>_<X>_prior.png), o sea
             el lienzo con el objeto ya repintado desde la(s) exo. Da un mapa full-frame de UNA
             sola pasada, coherente consigo mismo como el oracle pero legal: el prior se construye
             solo con entradas del benchmark. Nombre: prior<setup> (p.ej. priorbench3lift1).

  rob<X>   : (09/09/2026) la fuente X con normalizacion ROBUSTA (recorte a p1-p99 antes de pasar a
             gris). Existe porque el mapa compuesto del metodo tiene una cola de fondo lejano que
             se come el rango y llega al ControlNet casi plano (p1=153 de 255 frente a p1=9 del
             oracle). La normalizacion por defecto se queda como estaba: las fuentes del cap. 5
             no cambian.

⚠ da3 y meshfull son ABLACIONES: da3 pasa DA3 por la ego CON el objeto (fuga: lleva la depth real
del objeto que hay que reconstruir) y mesh/meshfull usan la malla GT.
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

# raiz de salida; export TACO_OUT=... para aislar cada camara en su propio arbol
OUT = os.environ.get("TACO_OUT", "taco_out")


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


def depth_prior(a, K_ego):
    """DA3 sobre el prior ego del setup: mismo camino que depth_da3 pero con el lienzo del metodo
    en vez de la ego real. --source prior<setup>."""
    setup = a.source[len("prior"):]
    if not setup:
        raise SystemExit("--source prior<setup>: falta el nombre del setup (p.ej. priorbench3lift1)")
    p_prior = os.path.join(OUT, a.acc, a.seq, str(a.frame),
                           f"ego_{a.frame}_{a.obj}_{setup}_prior.png")
    if not os.path.exists(p_prior):
        raise SystemExit(f"falta {p_prior} -> corre antes denseDA3_taco.py --setups {setup}")
    img = np.array(Image.open(p_prior).convert("RGB"))
    print(f"[prior] DA3 sobre {os.path.basename(p_prior)} ({img.shape[1]}x{img.shape[0]})")
    return depth_da3(a, img, K_ego)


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


def depth_bench(a, ego):
    """Objeto reproyectado desde la(s) exo sobre la escena ego estimada del void (misma escala,
    ambas de denseDA3 --depth-source bench). Dentro de la mascara ego manda el objeto; los
    huecos que deja el splatting se rellenan con el valor del punto proyectado MAS CERCANO
    (distance transform con etiquetas) y se suavizan, usando solo puntos del objeto para que no
    se cuele el fondo. Fuera de la mascara la escena queda tal cual."""
    import cv2
    d = os.path.join(OUT, a.acc, a.seq, str(a.frame))
    b = os.path.join(d, f"ego_{a.frame}_{a.obj}_{a.source}")
    for suf in ("_objdepth.npy", "_scenedepth.npy", "_mask.png"):
        if not os.path.exists(b + suf):
            raise FileNotFoundError(f"falta {b + suf} -> denseDA3_taco.py --depth-source bench --name {a.source}")
    obj = np.load(b + "_objdepth.npy").astype(np.float32)
    scene = np.load(b + "_scenedepth.npy").astype(np.float32)
    mask = np.array(Image.open(b + "_mask.png").convert("L")) > 127
    dd, n_direct = fill_object(obj, scene, mask)
    if n_direct:
        print(f"[bench] objeto: {n_direct} px directos ({100.0 * n_direct / max(mask.sum(), 1):.1f}% de la mascara), "
              "resto por vecino mas cercano")
    else:
        print("[warn] la reproyeccion no cae dentro de la mascara: el hueco se queda con la depth del void")
    return dd, dd > 0


def fill_object(obj, scene, mask, sigma=3.0):
    """Compone el objeto reproyectado (z-buffer disperso `obj`, 0 = sin punto) sobre `scene`
    dentro de `mask`. Los px de la mascara sin punto toman el del punto proyectado MAS CERCANO
    (distance transform con etiquetas; solo puntos del objeto, asi no se cuela el fondo) y el
    resultado se suaviza con una gaussiana. Devuelve (depth compuesta, n px directos).
    Tambien la usa eval_depthctrl.py para medir exactamente lo que ve el ControlNet."""
    import cv2
    have = (obj > 0) & mask
    dd = scene.copy()
    if not have.any():
        return dd, 0
    _, lab = cv2.distanceTransformWithLabels((~have).astype(np.uint8), cv2.DIST_L2, 5,
                                             labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(have)
    # etiqueta k -> pixel (ys[k-1], xs[k-1]) en el orden de barrido de nonzero
    filled = obj[ys, xs][np.clip(lab - 1, 0, len(ys) - 1)]
    if sigma > 0:
        filled = cv2.GaussianBlur(filled.astype(np.float32), (0, 0), sigma)
    dd[mask] = filled[mask]
    return dd, int(have.sum())


def main(a):
    K_ego, ego_ext = taco_io.load_ego_calib(a.acc, a.seq)
    Tego = ego_ext[a.frame]
    vid = taco_io.paths(a.acc, a.seq, taco_io.BASE_DEFAULT)["ego_video"]
    ego = taco_io.read_frame(vid, a.frame, rgb=True); H, W = ego.shape[:2]
    # `rob<X>` = la fuente X con normalizacion robusta; el nombre COMPLETO (con el prefijo) es el
    # que da nombre al fichero, asi que aguas abajo es una fuente mas.
    robust = a.source.startswith("rob")
    core = a.source[3:] if robust else a.source
    if not core:
        raise SystemExit("--source rob<fuente>: falta la fuente (p.ej. robbench3lift1)")
    ac = argparse.Namespace(**{**vars(a), "source": core})
    if core == "mesh":
        d, m = depth_mesh(ac, ego, K_ego, Tego)
    elif core == "da3":
        d, m = depth_da3(ac, ego, K_ego)
    elif core == "meshfull":
        d, m = depth_meshfull(ac, ego, K_ego, Tego)
    elif core.startswith("bench"):
        d, m = depth_bench(ac, ego)
    elif core.startswith("prior"):
        d, m = depth_prior(ac, K_ego)
    else:
        raise SystemExit(f"--source desconocida: {a.source} "
                         "(mesh | da3 | meshfull | bench* | prior<setup> | rob<fuente>)")
    ctrl = np.zeros((H, W), np.uint8)
    if m.any():
        dd = d[m]
        lo, hi = (np.percentile(dd, [1, 99]) if robust else (dd.min(), dd.max()))
        norm = np.clip((dd - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        ctrl[m] = (255 * (1.0 - norm)).astype(np.uint8)   # cerca = claro
        print(f"[norm] {'robusta p1-p99' if robust else 'min-max'}: {lo:.3f}..{hi:.3f} m")
    out = os.path.join(OUT, a.acc, a.seq, str(a.frame), f"ego_{a.frame}_{a.obj}_depthctrl_{a.source}.png")
    Image.fromarray(np.stack([ctrl] * 3, -1)).save(out)
    print("[OK]", out, " px:", int(m.sum()), " source:", a.source)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--acc", required=True); ap.add_argument("--seq", required=True)
    ap.add_argument("--frame", type=int, required=True); ap.add_argument("--obj", required=True)
    ap.add_argument("--source", default="mesh",
                    help="mesh | da3 | meshfull | bench* (setup de denseDA3 --depth-source bench) | "
                         "prior<setup> (DA3 sobre el prior ego de ese setup) | "
                         "rob<fuente> (la misma fuente con normalizacion p1-p99)")
    main(ap.parse_args())
