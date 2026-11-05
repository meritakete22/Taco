"""Contraste estadistico de las comparaciones del capitulo 5.

Responde a la objecion de "medias sin test": para cada par de variantes, cada metrica y cada
strength calcula el test sobre las DIFERENCIAS PAREADAS, que es lo que corresponde a un diseno
donde todas las variantes ven exactamente los mismos ejemplos.

Que calcula y por que:

  - Wilcoxon de rangos con signo (bilateral) como test principal. No asume normalidad, y las
    diferencias de LPIPS no tienen por que serlo. Se reporta ademas el t-test pareado y el
    p-valor de Shapiro-Wilk sobre las diferencias, para que se vea si coinciden.
  - Tamano del efecto: d_z de Cohen (media/desviacion de las DIFERENCIAS, no de los valores) y
    correlacion biserial de rangos, que es el tamano del efecto que acompana a Wilcoxon.
  - Tasa de victorias: en que fraccion de ejemplos gana A. Un p-valor diminuto con una tasa del
    52% significa algo muy distinto de uno con el 80%.
  - Correccion de Holm dentro de cada familia (un TSV x un strength x las metricas y pares que
    se reportan juntos), porque se hacen muchos contrastes a la vez.

  - DOS NIVELES DE AGREGACION. A nivel de ejemplo (seq, frame) los 4 frames de una secuencia no
    son independientes, asi que el n efectivo esta inflado. El nivel de SECUENCIA promedia
    primero las diferencias dentro de cada secuencia y contrasta entre secuencias: n mas pequeno
    y sin dependencia intra-secuencia. Es el analisis conservador. Si el resultado aguanta ahi,
    aguanta.

Uso (cualquier env con numpy y scipy):
    python server_scripts/stats_cap5.py                      # todos los eval_*.tsv de taco_out
    python server_scripts/stats_cap5.py --tsv taco_out/eval_cnet.tsv --variants base cnet_mesh cnet_da3
    python server_scripts/stats_cap5.py --out taco_out/stats_cap5.txt
    # pares a mano (12/09/2026), p.ej. las dos formas del mapa de control al mismo peso:
    python server_scripts/stats_cap5.py --tsv <tsv> --pairs cnet_priorbench3lift1c0.2:cnet_bench3lift1c0.2
"""
import argparse
import csv
import glob
import os
from collections import defaultdict

import numpy as np
from scipy import stats

# DISTS solo esta en los TSV generados despues de anadirla; los antiguos se leen igual porque
# load() coge las columnas que existan y diffs() salta la metrica que falte.
METRICS = ["PSNR", "SSIM", "LPIPS", "DISTS", "CLIP"]
HIGHER_IS_BETTER = {"PSNR": True, "SSIM": True, "LPIPS": False, "DISTS": False, "CLIP": True}
STRENGTHS = ["0.6", "0.9"]


def load(path, keep=None):
    """(acc,seq,frame,obj,strength) -> {variante: {metrica: valor}}, solo ejemplos pareados."""
    with open(path) as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    variants = sorted({r["variant"] for r in rows})
    if keep:
        variants = [v for v in variants if v in keep]
    got = defaultdict(dict)
    for r in rows:
        if r["variant"] not in variants:
            continue
        key = (r["acc"], r["seq"], r["frame"], r["obj"], r["strength"])
        got[key][r["variant"]] = {m: float(r[m]) for m in METRICS
                                  if r.get(m) not in (None, "", "nan")}
    paired = {k: v for k, v in got.items() if len(v) == len(variants)}
    return paired, variants


def diffs(paired, s, a, b, metric, by_sequence=False):
    """Diferencias pareadas A-B orientadas a 'positivo = A mejor'."""
    sign = 1.0 if HIGHER_IS_BETTER[metric] else -1.0
    per_seq = defaultdict(list)
    out = []
    for (acc, seq, fr, obj, st), d in paired.items():
        if st != s:
            continue
        if metric not in d[a] or metric not in d[b]:
            continue                      # metrica ausente en este TSV (p.ej. DISTS en los viejos)
        v = sign * (d[a][metric] - d[b][metric])
        out.append(v)
        per_seq[(acc, seq)].append(v)
    if by_sequence:
        return np.array([np.mean(v) for v in per_seq.values()])
    return np.array(out)


def contrast(x):
    """Bateria de contrastes sobre un vector de diferencias pareadas."""
    n = len(x)
    if n < 3 or np.allclose(x, 0):
        return None
    res = {"n": n, "mean": float(np.mean(x)), "median": float(np.median(x)),
           "sd": float(np.std(x, ddof=1)), "win": float(np.mean(x > 0))}
    res["dz"] = res["mean"] / res["sd"] if res["sd"] > 0 else float("inf")
    try:
        w, pw = stats.wilcoxon(x, alternative="two-sided")
        res["p_wilcoxon"] = float(pw)
        # correlacion biserial de rangos: efecto que acompana a Wilcoxon
        nz = x[x != 0]
        r = stats.rankdata(np.abs(nz))
        rp, rm = r[nz > 0].sum(), r[nz < 0].sum()
        res["rbc"] = float((rp - rm) / (rp + rm)) if (rp + rm) > 0 else 0.0
    except ValueError:
        res["p_wilcoxon"], res["rbc"] = float("nan"), float("nan")
    res["p_ttest"] = float(stats.ttest_rel(x, np.zeros_like(x)).pvalue)
    sample = x if n <= 5000 else np.random.default_rng(0).choice(x, 5000, replace=False)
    res["p_shapiro"] = float(stats.shapiro(sample).pvalue)
    return res


def holm(pvals):
    """Holm-Bonferroni. Devuelve los p ajustados en el orden de entrada."""
    idx = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    prev = 0.0
    for rank, i in enumerate(idx):
        val = (m - rank) * pvals[i]
        prev = max(prev, min(val, 1.0))
        adj[i] = prev
    return adj


def fmt_p(p):
    if p != p:
        return "   n/a"
    if p < 1e-12:
        return "<1e-12"
    if p < 1e-4:
        return f"{p:.1e}"
    return f"{p:.4f}"


def analyse(path, pairs, keep, fh, by_sequence, extra=()):
    paired, variants = load(path, keep)
    if not paired:
        fh.write(f"\n### {os.path.basename(path)}: sin ejemplos pareados\n")
        return
    use = [(a, b) for a, b in pairs if a in variants and b in variants]
    # (12/09/2026) Las fuentes de control del metodo llevan la fuente Y el peso en el nombre
    # (cnet_priorbench3lift1c0.2), asi que no caben en la lista fija de arriba y cambian cada vez
    # que se prueba un peso. Cualquier cnet_* que no este ya emparejada se contrasta contra base
    # (aporta el condicionamiento?) y contra void (aporta la cadena entera?).
    cubiertas = {a for a, _ in use} | {b for _, b in use}
    for v in variants:
        if v.startswith("cnet_") and v not in cubiertas:
            use += [(v, r) for r in ("base", "void") if r in variants]
    # (12/09/2026) Pares pedidos a mano con --pairs A:B: se anaden DESPUES del emparejado
    # automatico, asi A y B siguen contrastandose tambien contra base y void.
    use += [(x, y) for x, y in extra if x in variants and y in variants and (x, y) not in use]
    for x, y in extra:
        if x not in variants or y not in variants:
            print(f"[aviso] --pairs {x}:{y}: alguna de las dos no esta en {os.path.basename(path)}")
    if not use:
        return
    nivel = "SECUENCIA (conservador)" if by_sequence else "EJEMPLO (seq, frame)"
    fh.write(f"\n{'='*100}\n### {os.path.basename(path)}   variantes: {', '.join(variants)}\n")
    fh.write(f"    nivel de agregacion: {nivel}\n{'='*100}\n")

    # los strengths salen de los DATOS y no de la constante: eval_prior.py escribe un solo
    # bloque etiquetado 'prior' (un prior no tiene strength) y asi tambien se analiza
    for s in (sorted({k[4] for k in paired}) or STRENGTHS):
        rows, ps = [], []
        for a, b in use:
            for m in METRICS:
                x = diffs(paired, s, a, b, m, by_sequence)
                r = contrast(x)
                if r is None:
                    continue
                rows.append((f"{a} vs {b}", m, r))
                ps.append(r["p_wilcoxon"])
        if not rows:
            continue
        adj = holm(np.array(ps))
        fh.write(f"\n-- strength {s}   (n={rows[0][2]['n']}, familia de {len(rows)} contrastes)\n")
        fh.write(f"{'comparacion':52s}{'metrica':8s}{'dif.media':>11s}{'d_z':>7s}"
                 f"{'gana':>7s}{'p Wilcoxon':>12s}{'p Holm':>9s}{'p t-test':>10s}{'Shapiro':>9s}\n")
        for (comp, m, r), pa in zip(rows, adj):
            fh.write(f"{comp:52s}{m:8s}{r['mean']:+11.4f}{r['dz']:+7.2f}"
                     f"{100*r['win']:6.0f}%{fmt_p(r['p_wilcoxon']):>12s}"
                     f"{fmt_p(pa):>9s}{fmt_p(r['p_ttest']):>10s}{fmt_p(r['p_shapiro']):>9s}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsv", nargs="*", default=None)
    ap.add_argument("--variants", nargs="*", default=None,
                    help="restringe el emparejado a estas variantes (sube la n)")
    ap.add_argument("--out", default="taco_out/stats_cap5.txt")
    ap.add_argument("--pairs", nargs="*", default=None,
                    help="pares extra A:B (positivo = gana A), p.ej. "
                         "cnet_priorbench3lift1c0.2:cnet_bench3lift1c0.2")
    a = ap.parse_args()
    extra = []
    for q in (a.pairs or []):
        x, _, y = q.partition(":")
        if not x or not y:
            raise SystemExit(f"--pairs: '{q}' no tiene la forma A:B")
        extra.append((x, y))

    tsvs = a.tsv or sorted(glob.glob("taco_out/eval_*.tsv"))
    # Los dos primeros son la ABLACION DEL PRIOR (5.2): void = lienzo negro, sin prior. El resto
    # son las comparaciones entre fuentes de profundidad (5.3). Un par se salta solo si alguna de
    # sus dos variantes no esta en el TSV, asi que la misma lista vale para los TSV de 3, 4 y 5
    # variantes sin tocar nada.
    pairs = [("base", "void"), ("cnet_da3", "void"),
             ("cnet_da3", "base"), ("cnet_mesh", "base"), ("cnet_da3", "cnet_mesh"),
             ("cnet_meshfull", "base"), ("cnet_da3", "cnet_meshfull"),
             ("cnet_meshfull", "cnet_mesh"),
             # las dos formas de construir el PRIOR (eval_prior.py). Nada que ver con las
             # fuentes de la depth de control de arriba, aunque los nombres se parezcan.
             ("meshdepth", "mesh"),
             # las mismas dos formas, pero medidas DESPUES del generador: TSV fundido por
             # merge_priors.py a partir de dos lotes que solo cambian el prior. Positivo = gana
             # el de malla. El par del void deberia desaparecer de la salida, porque sus
             # diferencias son todas cero y contrast() descarta ese caso; que desaparezca es la
             # confirmacion de que los dos lotes miden los mismos ejemplos.
             ("base_raycast", "base_estimated"),
             ("cnet_da3_raycast", "cnet_da3_estimated"),
             ("cnet_mesh_raycast", "cnet_mesh_estimated"),
             ("void_raycast", "void_estimated")]

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as fh:
        fh.write("CONTRASTES DEL CAPITULO 5\n")
        fh.write("Diferencias pareadas orientadas: positivo = la primera variante es MEJOR.\n")
        fh.write("d_z = media/desv. de las DIFERENCIAS. 'gana' = % de ejemplos donde gana la 1a.\n")
        fh.write("Holm aplicado dentro de cada bloque (un TSV, un strength).\n")
        for path in tsvs:
            for by_seq in (False, True):
                analyse(path, pairs, a.variants, fh, by_seq, extra)
    print(f"escrito {a.out}")
    print(open(a.out).read())


if __name__ == "__main__":
    main()
