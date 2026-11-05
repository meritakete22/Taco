"""Tablas del apartado de generalizacion: por (camara, dia) y la MEDIA de todas.

Lee los eval_cnet*.tsv que se le pasen, saca la camara de la columna `cam` y el dia del nombre de
la secuencia (YYYYMMDD_NNN), y produce dos cosas:

  1) una fila por (camara, dia, strength, variante) con las medias PAREADAS de ese bloque
  2) la media de todas las cámaras y dias, ponderando IGUAL a cada bloque (no por numero de
     ejemplos): con 704 ejemplos en todos da lo mismo, pero si un dia trae menos secuencias no
     queremos que el dia grande se coma al pequeno.

Pareado DENTRO de cada bloque: un ejemplo solo cuenta si existen todas las --variants en ese
(camara, dia, strength). Asi ninguna variante sale favorecida por haber fallado en los casos
dificiles, que es la misma regla de eval_cnet.py.

NO MEZCLA PROTOCOLOS. Los TSV sin la columna DISTS se midieron en resolucion nativa, antes de
fijar el protocolo, y sus LPIPS/SSIM no son comparables con los de 256x256. El script los separa
en dos grupos y avisa; para la tabla que se compara con Ego-Exo4D hay que usar solo los `_r256`.

Uso (cualquier env con numpy):
    python tabla_cap5.py taco_out_*/eval_cnet_r256_*.tsv
    python tabla_cap5.py taco_out_*/eval_cnet_r256_*.tsv --variants base cnet_da3 --latex
"""
import argparse
import csv
import glob
import os
import re
from collections import defaultdict

import numpy as np

METRICAS = ["PSNR", "SSIM", "LPIPS", "DISTS", "CLIP"]
MAYOR_MEJOR = {"PSNR": True, "SSIM": True, "LPIPS": False, "DISTS": False, "CLIP": True}
# tabla 5 del paper de Ego-Exo4D (ego clip generation, crop 256x256). Su CLIP ya va en 0-100.
EGOEXO = {"pix2pix-pix": dict(PSNR=16.4, SSIM=0.42, LPIPS=0.50, DISTS=0.36, CLIP=79.8),
          "DiT-pix":     dict(PSNR=16.1, SSIM=0.59, LPIPS=0.46, DISTS=0.31, CLIP=81.9)}


def dia_de(seq):
    m = re.match(r"(\d{8})_", seq)
    return m.group(1) if m else "?"


def lee(path, variantes):
    """-> {(cam, dia, strength): {variante: {metrica: media}}} con emparejado dentro del bloque.

    Se empareja sobre las variantes pedidas que ESTE fichero tiene. Exigir las que no estan
    dejaria el fichero fuera entero, que es lo que pasaba antes y se reportaba como '[vacio]'."""
    with open(path) as fh:
        filas = list(csv.DictReader(fh, delimiter="\t"))
    if not filas:
        return {}, set(), set()
    presentes = [m for m in METRICAS if m in filas[0]]
    cam = filas[0].get("cam") or os.path.basename(path)

    hay = {r["variant"] for r in filas}
    variantes = {v for v in variantes if v in hay}
    faltan = set()
    if len(variantes) < 2:
        return {}, set(presentes), faltan

    por_caso = defaultdict(dict)
    for r in filas:
        if r["variant"] not in variantes:
            continue
        bloque = (cam, dia_de(r["seq"]), r["strength"])
        clave = (r["acc"], r["seq"], r["frame"], r["obj"])
        vals = {m: float(r[m]) for m in presentes if r.get(m) not in (None, "", "nan")}
        por_caso[(bloque, clave)][r["variant"]] = vals

    acum = defaultdict(lambda: defaultdict(list))
    n_par = defaultdict(int)
    for (bloque, _), d in por_caso.items():
        if len(d) != len(variantes):
            continue
        n_par[bloque] += 1
        for v, vals in d.items():
            acum[bloque][v].append(vals)

    out = {}
    for bloque, porv in acum.items():
        out[bloque] = {"n": n_par[bloque], "vars": {}}
        for v, lst in porv.items():
            out[bloque]["vars"][v] = {m: float(np.mean([x[m] for x in lst if m in x]))
                                      for m in presentes if any(m in x for x in lst)}
    return out, set(presentes), variantes


def fmt(m, x):
    if x != x:
        return "   n/a"
    if m == "PSNR":
        return f"{x:6.2f}"
    if m == "CLIP":
        return f"{100 * x:6.1f}" if x <= 1.5 else f"{x:6.1f}"   # el nuestro va 0-1, el suyo 0-100
    return f"{x:6.3f}"


def main(a):
    paths = []
    for pat in a.tsv:
        # el shell ya expande los patrones; si no lo hizo, se expande aqui
        paths.extend(sorted(glob.glob(pat)) if any(c in pat for c in "*?[") else [pat])
    paths = [p for p in paths if os.path.exists(p)]
    if not paths:
        raise SystemExit("sin TSV que exista: revisa las rutas")

    bloques, protocolos = {}, defaultdict(list)
    for p in paths:
        b, presentes, usadas = lee(p, set(a.variants))
        if not b:
            print(f"[sin pares] {os.path.basename(p)}: no tiene al menos dos de las variantes "
                  f"pedidas")
            continue
        ausentes = sorted(set(a.variants) - usadas)
        if ausentes:
            print(f"[parcial] {os.path.basename(p)}: sin {', '.join(ausentes)}; "
                  f"se empareja sobre {', '.join(sorted(usadas))}")
        protocolos["r256+DISTS" if "DISTS" in presentes else "nativo, sin DISTS"].append(p)
        for k, v in b.items():
            # dos ficheros pueden cubrir el mismo (camara, dia, strength): se queda el que traiga
            # mas variantes, y se avisa, porque si no el ultimo leido pisa al otro en silencio
            if k in bloques:
                print(f"[duplicado] {k[0]} {k[1]} s{k[2]}: dos ficheros lo cubren; se queda el de "
                      f"mas variantes")
                if len(bloques[k]["vars"]) >= len(v["vars"]):
                    continue
            bloques[k] = v

    if len(protocolos) > 1:
        print("\n*** AVISO: hay DOS protocolos de medida y NO se pueden mezclar en una tabla ***")
        for k, v in protocolos.items():
            print(f"    {k}: {len(v)} tsv")
            for p in v:
                print(f"        {os.path.basename(p)}")
        print()

    cols = [m for m in METRICAS if any(m in d["vars"][v] for d in bloques.values()
                                       for v in d["vars"])]
    cab = "  ".join(f"{m + (' ^' if MAYOR_MEJOR[m] else ' v'):>8s}" for m in cols)
    print(f"{'camara':12s} {'dia':10s} {'s':4s} {'variante':14s} {cab}   (n)")
    for (cam, dia, s) in sorted(bloques):
        d = bloques[(cam, dia, s)]
        for v in a.variants:
            if v not in d["vars"]:
                continue
            fila = "  ".join(fmt(m, d["vars"][v].get(m, float('nan'))) for m in cols)
            print(f"{cam:12s} {dia:10s} {s:4s} {v:14s} {fila}   ({d['n']})")

    # ---- media de bloques, peso igual por (camara, dia) ----
    print("\n" + "=" * 78)
    print("MEDIA de todas las camaras y dias (peso igual por bloque)")
    print("=" * 78)
    porsv = defaultdict(lambda: defaultdict(list))
    cuenta = defaultdict(set)
    for (cam, dia, s), d in bloques.items():
        for v, vals in d["vars"].items():
            porsv[(s, v)][0].append(vals)
            cuenta[(s, v)].add((cam, dia))
    print(f"{'s':4s} {'variante':14s} {cab}   (bloques)")
    for (s, v) in sorted(porsv):
        lst = porsv[(s, v)][0]
        fila = "  ".join(fmt(m, float(np.mean([x[m] for x in lst if m in x]))) for m in cols)
        print(f"{s:4s} {v:14s} {fila}   ({len(cuenta[(s, v)])})")

    if a.egoexo:
        print("\nreferencia publicada (Ego-Exo4D, ego clip generation, crop 256x256):")
        for nombre, d in EGOEXO.items():
            fila = "  ".join(fmt(m, d.get(m, float('nan'))) for m in cols)
            print(f"{'':4s} {nombre:14s} {fila}")

    if a.latex:
        print("\n% filas listas para la tabla (CLIP ya x100)")
        for (s, v) in sorted(porsv):
            lst = porsv[(s, v)][0]
            celdas = " & ".join(fmt(m, float(np.mean([x[m] for x in lst if m in x]))).strip()
                                for m in cols)
            print(f"${s}$ & \\texttt{{{v}}} & {celdas} \\\\")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tsv", nargs="+", help="rutas o patrones de eval_cnet*.tsv")
    ap.add_argument("--variants", nargs="+",
                    default=["void", "base", "cnet_mesh", "cnet_meshfull", "cnet_da3"])
    ap.add_argument("--egoexo", action="store_true", default=True,
                    help="anade las filas publicadas de Ego-Exo4D")
    ap.add_argument("--latex", action="store_true", help="imprime las filas en LaTeX")
    main(ap.parse_args())
