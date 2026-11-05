"""Mide cuanto difiere la geometria ESTIMADA del setup bench (denseDA3_taco.py --depth-source bench)
de la GT de la malla, en la vista ego. Es la pregunta del director (07/09/2026): ya tenemos el mapa
de control GT; ver cuanto se aleja el que sale SOLO de las entradas del benchmark, con una vista
exo y luego con varias.

Por (ejemplo, frame, setup) escribe:
  pose     rot_deg, tdir_deg, tscale, fx_ratio   pose relativa exo->ego estimada vs GT (de <setup>_pose.json)
  huella   inside_frac, iou_solid                donde cae la reproyeccion respecto a la mascara ego
  objeto   n_ov, s_align, absrel, d125, rmse_log z-buffer crudo vs raycast GT en la interseccion,
                                                 alineado por mediana (forma del objeto, sin la escala)
  control  bias_m, mae_m, ctrl_mae               el mapa COMPUESTO, tal como lo ve el ControlNet (objeto
                                                 rellenado sobre la escena del void, pasado a metros con el
                                                 cociente de baselines) frente a la misma escena con el
                                                 objeto GT. bias_m>0 = el objeto estimado queda mas LEJOS.
                                                 ctrl_mae en niveles de gris 0-255 tras la normalizacion
                                                 full-frame de make_depth_control.py.
La GT del objeto se rasteriza aqui (raycast), asi que no hace falta depthctrl_mesh/meshfull.

Entorno: da3 (Open3D). Salida: TSV + medias y medianas por setup.
Uso:
  python eval_depthctrl.py --examples taco_out/examples_cam2.txt --frames 15 45 75 105 --setups bench1 bench3
  python eval_depthctrl.py --local --setups bench_est bench_gt      # todo lo que haya en el arbol
"""
import argparse
import csv
import glob
import json
import os
import re
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import taco_io
from mesh_depth_taco import mesh_world_vertices, rasterize_mesh_depth
from make_depth_control import fill_object

# raiz de salida; export TACO_OUT=... para aislar cada camara en su propio arbol
OUT = os.environ.get("TACO_OUT", "taco_out")

COLS = ["acc", "seq", "frame", "obj", "setup", "poses", "ncams",
        "rot_deg", "tdir_deg", "tscale", "fx_ratio", "inside_frac", "iou_solid", "cov_direct",
        "n_ov", "s_metric", "s_align", "absrel", "d125", "rmse_log", "bias_m", "mae_m", "ctrl_mae",
        # (08/09/2026) la PEOR vista en multivista: rot_deg/tdir_deg/inside_frac son solo de la
        # camara principal, y en bench3 el total lo hunden las extra. inside_min/iou_min = la
        # vista que peor coloca; inside_main = solo la principal (comparable con bench1).
        "rot_max", "tdir_max", "inside_main", "inside_min", "iou_min", "ref", "lift", "nlift",
        # (14/09/2026) s_metric es 1/mediana de la escala de TODAS las camaras, tambien las que no se
        # levantan: al cambiar el numero de vistas cambia el factor y bias_m/mae_m/ctrl_mae dejan de
        # ser comparables entre setups. *_main pasa a metros con la escala de la principal sola (de
        # la que sale el objeto con --lift first). Con 1 vista coinciden con las de siempre.
        "s_main", "bias_main", "mae_main", "ctrl_main"]
# lo que se resume al final (nombre, mejor=)
SUMMARY = [("rot_deg", "min"), ("tdir_deg", "min"), ("tscale", "1"), ("fx_ratio", "1"),
           ("inside_frac", "max"), ("iou_solid", "max"), ("cov_direct", "max"),
           ("rot_max", "min"), ("tdir_max", "min"), ("inside_main", "max"), ("inside_min", "max"), ("iou_min", "max"),
           ("absrel", "min"), ("d125", "max"), ("rmse_log", "min"),
           ("bias_m", "0"), ("mae_m", "min"), ("ctrl_mae", "min"),
           ("bias_main", "0"), ("mae_main", "min"), ("ctrl_main", "min")]


def ctrl8(d):
    """Misma normalizacion que make_depth_control.py: gris, cerca = claro, sobre los px validos."""
    m = d > 0
    c = np.zeros(d.shape, np.float32)
    if m.any():
        dd = d[m]
        c[m] = 255.0 * (1.0 - (dd - dd.min()) / max(dd.max() - dd.min(), 1e-6))
    return c


def one(acc, seq, frame, obj, setup):
    d = os.path.join(OUT, acc, seq, str(frame))
    b = os.path.join(d, f"ego_{frame}_{obj}_{setup}")
    need = [b + s for s in ("_objdepth.npy", "_scenedepth.npy", "_mask.png", "_pose.json")]
    if not all(os.path.exists(p) for p in need):
        return None
    with open(need[3]) as fh:
        pj = json.load(fh)
    cams = pj["cams"]
    pc = pj[cams[0]]
    obj_d = np.load(need[0]).astype(np.float64)
    scene = np.load(need[1]).astype(np.float64)
    mask = np.array(Image.open(need[2]).convert("L")) > 127
    H, W = mask.shape

    # ---- GT: raycast de la malla con la calibracion ego (solo para MEDIR)
    K_ego, ego_ext = taco_io.load_ego_calib(acc, seq)
    T = ego_ext[frame]
    V, F = mesh_world_vertices(acc, seq, frame, obj)
    d_gt = rasterize_mesh_depth(V, F, T[:3, :3], T[:3, 3], K_ego, H, W).astype(np.float64)
    mgt = d_gt > 0

    r = dict(acc=acc, seq=seq, frame=frame, obj=obj, setup=setup, poses=pj["poses"], ncams=len(cams),
             rot_deg=pc["rot_deg"], tdir_deg=pc["tdir_deg"], tscale=pc["scale"],
             fx_ratio=pj.get("ego_fx_est_over_gt", np.nan),
             inside_frac=pj["footprint"]["inside_frac"], iou_solid=pj["footprint"]["iou_solid"])
    li = pj.get("lift_info") or {}
    r.update(rot_max=max(pj[c]["rot_deg"] for c in cams), tdir_max=max(pj[c]["tdir_deg"] for c in cams),
             ref=pj.get("ref", "exo"), lift=pj.get("lift", "all"),
             nlift=len(li.get("kept", cams)))
    fv = pj["footprint"].get("views")            # solo los json escritos desde el 08/09/2026
    if fv:
        # solo las vistas de las que SE LEVANTO: con --lift first/auto las descartadas quedan a
        # n_pts=0 y hundirian el minimo a 0 sin significar nada.
        used = [x for x in fv.values() if x.get("n_pts", 0) > 0] or list(fv.values())
        r.update(inside_main=fv[cams[0]]["inside_frac"], inside_min=min(x["inside_frac"] for x in used),
                 iou_min=min(x["iou_solid"] for x in used))
    else:
        r.update(inside_main=np.nan, inside_min=np.nan, iou_min=np.nan)

    # ---- a metros: si el lote ya escalo (poses gt) vale 1; si no, 1/mediana(|t_est|/|t_gt|)
    s_metric = 1.0 if "scale_to_metric" in pj else 1.0 / float(np.median([pj[c]["scale"] for c in cams]))
    r["s_metric"] = s_metric

    # ---- forma del objeto: z-buffer crudo vs GT donde ambos tienen dato, alineado por mediana
    ov = (obj_d > 0) & mgt
    r["n_ov"] = int(ov.sum())
    if ov.sum() >= 50:
        s_al = float(np.median(d_gt[ov] / obj_d[ov]))
        e, g = obj_d[ov] * s_al, d_gt[ov]
        ratio = np.maximum(e / g, g / e)
        r.update(s_align=s_al, absrel=float(np.mean(np.abs(e - g) / g)), d125=float(np.mean(ratio < 1.25)),
                 rmse_log=float(np.sqrt(np.mean((np.log(e) - np.log(g)) ** 2))))
    else:
        r.update(s_align=np.nan, absrel=np.nan, d125=np.nan, rmse_log=np.nan)

    # ---- mapa compuesto (lo que ve el ControlNet) vs la misma escena con el objeto GT
    est0, n_direct = fill_object(obj_d.astype(np.float32), scene.astype(np.float32), mask)
    est0 = est0.astype(np.float64)
    reg = mask & mgt
    r["cov_direct"] = n_direct / max(int(mask.sum()), 1)
    s_main = 1.0 if "scale_to_metric" in pj else 1.0 / float(pc["scale"])
    r["s_main"] = s_main
    for s, kb, km, kc in ((s_metric, "bias_m", "mae_m", "ctrl_mae"), (s_main, "bias_main", "mae_main", "ctrl_main")):
        est = est0 * s
        ref = scene * s
        ref[mgt] = d_gt[mgt]
        if n_direct and reg.sum() >= 50:
            diff = est[reg] - ref[reg]
            r.update({kb: float(diff.mean()), km: float(np.abs(diff).mean()),
                      kc: float(np.abs(ctrl8(est)[reg] - ctrl8(ref)[reg]).mean())})
        else:
            r.update({kb: np.nan, km: np.nan, kc: np.nan})
    return r


def discover(setups):
    """Todos los (acc, seq, frame, obj) del arbol que tengan <setup>_pose.json."""
    found = set()
    for setup in setups:
        for p in glob.glob(os.path.join(OUT, "*", "*", "*", f"ego_*_{setup}_pose.json")):
            fr_dir = os.path.dirname(p)
            m = re.match(rf"ego_(\d+)_(.+)_{re.escape(setup)}_pose\.json$", os.path.basename(p))
            if not m:
                continue
            seq_dir = os.path.dirname(fr_dir)
            found.add((os.path.basename(os.path.dirname(seq_dir)), os.path.basename(seq_dir),
                       int(m.group(1)), m.group(2)))
    return sorted(found)


def main(a):
    if a.local:
        jobs = discover(a.setups)
    else:
        jobs = []
        with open(a.examples, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                acc, seq, obj = line.split("|")[:3]
                jobs += [(acc, seq, F, obj) for F in a.frames]
    print(f"[TACO_OUT] {os.path.abspath(OUT)}")
    rows = []
    for acc, seq, F, obj in jobs:
        for setup in a.setups:
            r = one(acc, seq, F, obj, setup)
            if r is None:
                print(f"[skip] {acc}/{seq} f{F} {setup}: faltan ficheros")
                continue
            rows.append(r)
            print(f"{acc}/{seq} f{F} {setup:10s} rot={r['rot_deg']:5.2f} tdir={r['tdir_deg']:5.2f} "
                  f"in={r['inside_frac']:.2f} iouS={r['iou_solid']:.3f} absrel={r['absrel']:.3f} "
                  f"d125={r['d125']:.2f} bias={r['bias_m']:+.3f}m mae={r['mae_m']:.3f}m ctrl={r['ctrl_mae']:.1f}")
    # ---- pareado: solo los ejemplos que existen en TODOS los setups pedidos
    if rows and a.paired and len(a.setups) > 1:
        key = lambda r: (r["acc"], r["seq"], r["frame"], r["obj"])
        per = {st: {key(r) for r in rows if r["setup"] == st} for st in a.setups}
        common = set.intersection(*per.values()) if all(per.values()) else set()
        drop = {st: len(per[st]) - len(common) for st in a.setups}
        print(f"\n[pareado] {len(common)} ejemplos en los {len(a.setups)} setups; "
              + "  ".join(f"{st}: -{drop[st]}" for st in a.setups)
              + ("   (--no-paired para medir cada setup sobre todo lo que tenga)" if any(drop.values()) else ""))
        rows = [r for r in rows if key(r) in common]
        if not rows:
            print("  ningun ejemplo comun: los setups no comparten frames")

    if not rows:
        print(f"sin filas: ningun ejemplo tiene <setup>_pose.json bajo {os.path.abspath(OUT)}\n"
              f"  si el lote corrio en un arbol aislado, exporta la raiz:  "
              f"TACO_OUT=$PWD/taco_out_<cam>_d<dia> {os.path.basename(sys.argv[0])} ...")
        return
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS, delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    print(f"\n[TSV] {a.out}  ({len(rows)} filas)")

    # ---- resumen por setup: media +- std | mediana
    for setup in a.setups:
        rs = [r for r in rows if r["setup"] == setup]
        if not rs:
            continue
        print(f"\n=== {setup}  n={len(rs)}  (poses={rs[0]['poses']}, vistas exo={rs[0]['ncams']}, "
              f"ref={rs[0]['ref']}, lift={rs[0]['lift']} de "
              f"{np.mean([r['nlift'] for r in rs]):.1f} vistas de media) ===")
        print(f"{'metrica':12s} {'media':>9s} {'std':>8s} {'mediana':>9s}  mejor")
        for k, best in SUMMARY:
            v = np.array([r[k] for r in rs], dtype=float)
            v = v[np.isfinite(v)]
            if v.size == 0:
                continue
            print(f"{k:12s} {v.mean():9.3f} {v.std():8.3f} {np.median(v):9.3f}  {best}")

    # ---- tabla comparativa: una fila por metrica, una columna por setup (medias)
    sts = [st for st in a.setups if any(r["setup"] == st for r in rows)]
    if len(sts) > 1:
        n0 = len({(r["acc"], r["seq"], r["frame"], r["obj"]) for r in rows if r["setup"] == sts[0]})
        print(f"\n=== comparativa de medias  (n={n0}{' pareado' if a.paired else ' SIN parear'}) ===")
        print(f"{'metrica':12s}" + "".join(f"{st:>13s}" for st in sts) + "  mejor")
        for k, best in SUMMARY:
            cel = []
            for st in sts:
                v = np.array([r[k] for r in rows if r["setup"] == st], dtype=float)
                v = v[np.isfinite(v)]
                cel.append(f"{v.mean():13.3f}" if v.size else f"{'-':>13s}")
            print(f"{k:12s}" + "".join(cel) + f"  {best}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--examples", default="taco_out/examples_ok.txt", help="lineas acc|seq|obj")
    ap.add_argument("--frames", type=int, nargs="+", default=[15, 45, 75, 105])
    ap.add_argument("--setups", nargs="+", default=["bench"],
                    help="setups de denseDA3 --depth-source bench a medir (p.ej. bench_est bench_gt bench3)")
    ap.add_argument("--no-paired", dest="paired", action="store_false",
                    help="mide cada setup sobre todo lo que tenga, aunque no compartan ejemplos "
                         "(por defecto se cruza a la interseccion de los setups)")
    ap.add_argument("--local", action="store_true", help="ignora --examples y mide todo lo que haya en TACO_OUT")
    ap.add_argument("--out", default=None, help="TSV de salida (def. <TACO_OUT>/eval_depthctrl_<setups>.tsv)")
    a = ap.parse_args()
    if a.out is None:
        a.out = os.path.join(OUT, "eval_depthctrl_" + "_".join(a.setups) + ".tsv")
    main(a)
