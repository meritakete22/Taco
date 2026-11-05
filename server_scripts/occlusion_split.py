#!/usr/bin/env python
"""Ventaja del oracle separada por OCLUSION de la mascara ego (15/09/2026). Solo CPU, solo lectura.

HIPOTESIS QUE SE PONE A PRUEBA (no comprobada)
  La mascara ego es la silueta COMPLETA de la malla: project_mesh_taco.py no la recorta por la mano.
  Cuando algo tapa el objeto, la imagen objetivo tiene la mano DENTRO de la mascara, el void la borra
  y solo el mapa oracle (DA3 sobre la ego REAL) la ve. Si eso explica la ventaja del oracle, su
  ganancia sobre un mapa con la geometria exacta del objeto (cnet_da3 frente a cnet_meshfull: mismo
  pipeline, mismo lienzo, mismo peso, la escena de los dos sale de la ego real) se concentra en los
  frames ocluidos y crece al bajar la visibilidad.

OCLUSION, de las columnas EGO de diag_ego_sam.py (SAM sobre la ego frente a la mascara proyectada;
no dependen de la camara exo, asi que vale el diagnostico de cualquier camara del mismo dia):
  contain     = |SAM ∩ proy| / |SAM|
  iou_sam     = IoU(SAM, proy)
  visibilidad = |SAM ∩ proy| / |proy| = 1 / (1/iou - 1/contain + 1)  (fraccion de la silueta que se ve)
Grupos con los MISMOS umbrales que la cascada del diagnostico:
  desplazada  contain < 0.30, cdist > 0.40 o SAM sin mascara -> FUERA: ahi la oclusion no se puede medir
  ocluida     contain >= 0.60 e iou_sam < 0.55
  visible     contain >= 0.60 e iou_sam >= 0.55
  dudosa      el resto (0.30 <= contain < 0.60)

CRITERIO DE LECTURA (fijado antes de ver los numeros)
  Apoya la hipotesis si, en LPIPS y en los dos strengths, (1) la ganancia de cnet_da3 sobre
  cnet_meshfull es mayor en `ocluida` que en `visible` con Mann-Whitney p < 0.05, y (2) la correlacion
  de Spearman visibilidad x ganancia es negativa a nivel de SECUENCIA. Si las ganancias de los dos
  grupos son parecidas, la oclusion no explica la ventaja del oracle.
  Cuidado: los frames ocluidos son mas dificiles para TODAS las variantes. Por eso se imprimen tambien
  las medias absolutas por grupo y la ganancia relativa (ganancia / media de la segunda variante).
  Nivel de ejemplo: los 4 frames de una secuencia no son independientes; el Spearman por secuencia es
  el conservador.

Uso (servidor, en tacoScripts):
  "$TACO_PY_DA3" occlusion_split.py \\
      --eval taco_out_22139908_d20231020/eval_cnet_r256_void_22139908.tsv \\
      --diag taco_out/diag_ego_sam_cam22070938_20231020.tsv \\
      --out  taco_out_22139908_d20231020/occlusion_split_22139908.txt
"""
import argparse
import csv
import math
from collections import defaultdict

import numpy as np

try:
    from scipy import stats as sst
except ImportError:  # sin scipy: medias y victorias, sin p-valores
    sst = None

METRICS = ["PSNR", "SSIM", "LPIPS", "DISTS", "CLIP"]
LOWER = {"LPIPS", "DISTS"}
GROUPS = ["visible", "dudosa", "ocluida"]
VIS_BINS = [(0.0, 0.5), (0.5, 0.7), (0.7, 0.85), (0.85, 1.0001)]
DEF_PAIRS = ["cnet_da3:cnet_meshfull", "cnet_da3:cnet_mesh", "cnet_da3:base", "base:void"]

LINES = []


def say(s=""):
    print(s, flush=True)
    LINES.append(s)


def fnum(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return float("nan")
    return v


def load_eval(paths):
    got, dup = defaultdict(dict), 0
    for p in paths:
        with open(p, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                k = (r["acc"], r["seq"], str(int(float(r["frame"]))), r["obj"], f"{float(r['strength']):g}")
                if r["variant"] in got[k]:
                    dup += 1
                    continue
                got[k][r["variant"]] = {m: fnum(r.get(m)) for m in METRICS}
    return got, dup


def load_diag(paths):
    d = {}
    for p in paths:
        with open(p, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                k = (r["acc"], r["seq"], str(int(float(r["frame"]))), r["obj"])
                if k in d:
                    continue
                iou, con, cd = fnum(r.get("iou_sam")), fnum(r.get("contain")), fnum(r.get("cdist"))
                if not all(math.isfinite(v) for v in (iou, con, cd)):
                    continue
                d[k] = (iou, con, cd, r.get("metodo", ""))
    return d


def classify(iou, con, cd, metodo):
    if metodo == "none" or con < 0.30 or cd > 0.40:
        return "desplazada", float("nan")
    vis = 1.0 / (1.0 / iou - 1.0 / con + 1.0) if iou > 0 and con > 0 else 0.0
    if con >= 0.60:
        return ("ocluida" if iou < 0.55 else "visible"), vis
    return "dudosa", vis


def p_wil(x):
    if sst is None or len(x) < 10 or np.allclose(x, 0):
        return float("nan")
    try:
        return float(sst.wilcoxon(x).pvalue)
    except ValueError:
        return float("nan")


def p_mw(a, b):
    if sst is None or len(a) < 10 or len(b) < 10:
        return float("nan")
    return float(sst.mannwhitneyu(a, b, alternative="two-sided").pvalue)


def spear(x, y):
    if sst is None or len(x) < 10:
        return float("nan"), float("nan")
    r = sst.spearmanr(x, y)
    return float(r.correlation), float(r.pvalue)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", nargs="+", required=True, help="TSV de eval_cnet.py (si una variante sale en dos, manda el primero)")
    ap.add_argument("--diag", nargs="+", required=True, help="TSV de diag_ego_sam.py del mismo dia")
    ap.add_argument("--pairs", nargs="+", default=DEF_PAIRS, help="A:B; ganancia > 0 = gana A")
    ap.add_argument("--metrics", nargs="+", default=["LPIPS", "DISTS"], choices=METRICS)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    ev, dup = load_eval(a.eval)
    dg = load_diag(a.diag)
    say(f"eval: {len(ev)} (ejemplo, strength) de {a.eval}" + (f"  [{dup} filas repetidas ignoradas]" if dup else ""))
    say(f"diag: {len(dg)} (ejemplo) de {a.diag}")
    if sst is None:
        say("AVISO: sin scipy, no hay p-valores")

    # ---- cruce eval x diag
    info, miss = {}, []
    for k in ev:
        dk = k[:4]
        if dk in dg:
            info[dk] = classify(*dg[dk])
        elif dk not in miss:
            miss.append(dk)
    say(f"cruzados: {len(info)} ejemplos; sin diagnostico: {len(miss)}")
    for dk in miss[:3]:
        say(f"   p.ej. {dk!r}")
    if not info:
        say("nada que cruzar: revisa que --diag sea del mismo dia que --eval")
        return

    cnt = defaultdict(int)
    for g, _ in info.values():
        cnt[g] += 1
    say("grupos (ejemplos): " + "  ".join(f"{g}={cnt[g]}" for g in GROUPS + ["desplazada"]))

    strengths = sorted({k[4] for k in ev}, key=float)
    for s in strengths:
        keys = [k for k in ev if k[4] == s and k[:4] in info]
        variants = sorted({v for k in keys for v in ev[k]})
        say(f"\n{'=' * 100}\nSTRENGTH {s}   variantes: {' '.join(variants)}")

        # ---- medias absolutas por grupo
        for m in a.metrics:
            say(f"\n  {m} medio por grupo ({'menor' if m in LOWER else 'mayor'} = mejor)")
            say("  " + f"{'variante':18s}" + "".join(f"{g:>22s}" for g in GROUPS))
            for v in variants:
                cel = []
                for g in GROUPS:
                    x = np.array([ev[k][v][m] for k in keys if info[k[:4]][0] == g and v in ev[k]])
                    x = x[np.isfinite(x)]
                    cel.append(f"{x.mean():12.4f} (n={x.size:3d})" if x.size else f"{'-':>22s}")
                say("  " + f"{v:18s}" + "".join(f"{c:>22s}" for c in cel))

        # ---- ganancia de A sobre B por grupo
        for pr in a.pairs:
            A, B = pr.split(":")
            pk = [k for k in keys if A in ev[k] and B in ev[k]]
            if not pk:
                say(f"\n  [{A} vs {B}] falta alguna variante: se salta")
                continue
            for m in a.metrics:
                say(f"\n  [{A} vs {B}]  {m}   ganancia > 0 = gana {A}")
                say(f"  {'grupo':12s}{'n':>6s}{'ganancia':>11s}{'relativa':>10s}{'gana A':>9s}{'p Wilcoxon':>12s}")
                gains = {}
                for g in GROUPS:
                    rows = [(ev[k][A][m], ev[k][B][m]) for k in pk if info[k[:4]][0] == g]
                    rows = [(x, y) for x, y in rows if math.isfinite(x) and math.isfinite(y)]
                    if not rows:
                        continue
                    xa, xb = np.array(rows).T
                    d = (xb - xa) if m in LOWER else (xa - xb)
                    gains[g] = d
                    rel = d.mean() / abs(xb.mean()) if xb.mean() else float("nan")
                    say(f"  {g:12s}{d.size:6d}{d.mean():+11.4f}{100 * rel:+9.1f}%{100 * (d > 0).mean():8.0f}%{p_wil(d):12.2g}")
                if "ocluida" in gains and "visible" in gains:
                    say(f"  ocluida vs visible: dif. de ganancias {gains['ocluida'].mean() - gains['visible'].mean():+.4f}"
                        f"   Mann-Whitney p={p_mw(gains['ocluida'], gains['visible']):.2g}")

                # visibilidad continua (sin desplazadas)
                vx, dx, per_seq = [], [], defaultdict(list)
                for k in pk:
                    g, vis = info[k[:4]]
                    x, y = ev[k][A][m], ev[k][B][m]
                    if g == "desplazada" or not (math.isfinite(x) and math.isfinite(y) and math.isfinite(vis)):
                        continue
                    d = (y - x) if m in LOWER else (x - y)
                    vx.append(vis)
                    dx.append(d)
                    per_seq[k[:2] + (k[3],)].append((vis, d))
                r, p = spear(vx, dx)
                sv = [np.mean([t[0] for t in v]) for v in per_seq.values()]
                sd = [np.mean([t[1] for t in v]) for v in per_seq.values()]
                rs, ps = spear(sv, sd)
                say(f"  Spearman visibilidad x ganancia: ejemplo r={r:+.3f} (p={p:.2g}, n={len(vx)})"
                    f"   secuencia r={rs:+.3f} (p={ps:.2g}, n={len(sv)})")
                bins = []
                for lo, hi in VIS_BINS:
                    d = np.array([g for v, g in zip(vx, dx) if lo <= v < hi])
                    bins.append(f"[{lo:.2f},{min(hi, 1):.2f}) n={d.size} {d.mean():+.4f}" if d.size else f"[{lo:.2f},{min(hi, 1):.2f}) n=0")
                say("  por visibilidad: " + " | ".join(bins))

    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            fh.write("\n".join(LINES) + "\n")
        print(f"\n-> {a.out}")


if __name__ == "__main__":
    main()
