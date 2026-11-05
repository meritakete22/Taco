"""(08/09/2026) Pose estimada de CADA vista exo en los <setup>_pose.json del setup bench, sin GPU.

Existe porque eval_depthctrl.py solo resume la pose de la camara principal (cams[0]) y en bench3
la fraccion de puntos dentro de la mascara cayo de 0.83 a 0.23: las dos camaras extra son planos
cerrados de la mesa, aportan muchos mas puntos del objeto que la principal y dominan el total.
Sus errores de pose ya estaban en los json; aqui se sacan. Si el json es posterior al 08/09/2026
trae ademas la huella por vista (footprint.views) y se muestra.

Uso (servidor, con TACO_OUT apuntando al arbol):
  TACO_OUT=$PWD/taco_out_22139908_d20231020 python bench_views.py --setups bench1 bench3
Solo lectura. Escribe <TACO_OUT>/bench_views_<setups>.tsv con una fila por (ejemplo, frame, setup, cam).
"""
import argparse
import csv
import glob
import json
import os
import re

import numpy as np

OUT = os.environ.get("TACO_OUT", "taco_out")


def stats(v):
    v = np.array(v, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return "   -"
    return f"{v.mean():8.3f} {v.std():7.3f} {np.median(v):8.3f}  n={v.size}"


def main(a):
    print(f"[TACO_OUT] {os.path.abspath(OUT)}")
    rows = []
    for setup in a.setups:
        for p in sorted(glob.glob(os.path.join(OUT, "*", "*", "*", f"ego_*_{setup}_pose.json"))):
            m = re.search(r"ego_(\d+)_(.+?)_" + re.escape(setup) + r"_pose\.json$", os.path.basename(p))
            if not m:
                continue
            parts = p.replace("\\", "/").split("/")
            acc, seq = parts[-4], parts[-3]
            with open(p) as fh:
                pj = json.load(fh)
            fv = pj.get("footprint", {}).get("views", {})
            for i, c in enumerate(pj["cams"]):
                pc = pj[c]
                v = fv.get(c, {})
                rows.append(dict(acc=acc, seq=seq, frame=int(m.group(1)), setup=setup, ref=pj.get("ref", "exo"),
                                 lift=pj.get("lift", "all"),
                                 idx=i, cam=c, rot_deg=pc["rot_deg"], tdir_deg=pc["tdir_deg"], tscale=pc["scale"],
                                 n_pts=v.get("n_pts", np.nan), inside_frac=v.get("inside_frac", np.nan),
                                 iou_solid=v.get("iou_solid", np.nan),
                                 inside_all=pj.get("footprint", {}).get("inside_frac", np.nan)))
    if not rows:
        print(f"sin json en {os.path.abspath(OUT)} para {a.setups}\n"
              f"  si el lote corrio en un arbol aislado:  TACO_OUT=$PWD/taco_out_<cam>_d<dia> python bench_views.py ...")
        return
    out = os.path.join(OUT, "bench_views_" + "_".join(a.setups) + ".tsv")
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    print(f"[TSV] {out}  ({len(rows)} filas)\n")

    for setup in a.setups:
        rs = [r for r in rows if r["setup"] == setup]
        if not rs:
            continue
        cams = []
        for r in rs:
            if r["cam"] not in cams:
                cams.append(r["cam"])
        print(f"=== {setup}  ref={rs[0]['ref']}  lift={rs[0]['lift']}  "
              f"ejemplos={len({(r['acc'], r['seq'], r['frame']) for r in rs})} ===")
        print(f"{'cam':10s} {'idx':>3s} {'metrica':12s} {'media':>8s} {'std':>7s} {'mediana':>8s}")
        for c in cams:
            rc = [r for r in rs if r["cam"] == c]
            for k in ("rot_deg", "tdir_deg", "tscale", "n_pts", "inside_frac", "iou_solid"):
                print(f"{c:10s} {rc[0]['idx']:3d} {k:12s} {stats([r[k] for r in rc])}")
            print()
        # cuantos frames tienen alguna vista con tdir > umbral, y quien es
        bad = {}
        for r in rs:
            if r["tdir_deg"] > a.thr:
                bad[r["cam"]] = bad.get(r["cam"], 0) + 1
        print(f"frames con tdir_deg > {a.thr}: " + ", ".join(f"{c}={n}" for c, n in bad.items()) if bad
              else f"ninguna vista con tdir_deg > {a.thr}")
        print()

    # la camara principal en los dos setups, frame a frame: cambia su pose al anadir vistas?
    if len(a.setups) >= 2:
        s1, s2 = a.setups[0], a.setups[1]
        key = lambda r: (r["acc"], r["seq"], r["frame"])
        m1 = {key(r): r for r in rows if r["setup"] == s1 and r["idx"] == 0}
        m2 = {key(r): r for r in rows if r["setup"] == s2 and r["idx"] == 0}
        common = sorted(set(m1) & set(m2))
        if common:
            print(f"=== camara principal, {s1} -> {s2}, {len(common)} frames pareados ===")
            for k in ("rot_deg", "tdir_deg", "tscale", "inside_all"):
                d = [m2[c][k] - m1[c][k] for c in common]
                print(f"  {k:12s} {s1}={np.nanmean([m1[c][k] for c in common]):7.3f}  "
                      f"{s2}={np.nanmean([m2[c][k] for c in common]):7.3f}  delta media={np.nanmean(d):+7.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--setups", nargs="+", default=["bench1", "bench3"])
    ap.add_argument("--thr", type=float, default=8.0, help="umbral de tdir_deg para contar vistas malas")
    main(ap.parse_args())
