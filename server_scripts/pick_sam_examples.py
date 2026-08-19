"""Selecciona los ejemplos SAM mas ilustrativos (mascara mas desplazada/mal) para la reunion.

Para cada veredicto malo ordena por 'contain' (solape SAM-proyeccion; menor = mas desplazada)
y copia los N peores a reunion/ejemplos_sam/, con nombre  <veredicto>_<rank>_contain<c>_<seq>_f<F>.png.
Para los EXO_* usa 'contain_exo' (el fallo esta en la vista exo, no en la ego).

Lee las tablas de diag SAM y busca la imagen ya generada en taco_out/reunion_diag/ (casa por
seq+frame con glob, robusto a los nombres corruptos '.png_...').

Uso (servidor, cualquier env con python):  python pick_sam_examples.py [--n 4]
"""
import argparse, csv, glob, os, shutil
from collections import defaultdict

SRC = "taco_out/reunion_diag"
DST = "reunion/ejemplos_sam"
TSVS = ["taco_out/diag_ego_sam.tsv", "taco_out/diag_ego_sam_noncut.tsv"]
BAD = {"EGO_DESPLAZADA", "EXO_CALIB_MALA", "EXO/POSE_MALA", "EXO-POSE_MALA"}


def main(n):
    rows = []
    for tsv in TSVS:
        try:
            rows += list(csv.DictReader(open(tsv), delimiter="\t"))
        except FileNotFoundError:
            pass
    if not rows:
        raise SystemExit("[!] no encuentro las tablas diag_ego_sam*.tsv")
    vc = "veredicto" if "veredicto" in rows[0] else "veredicto_ego"

    byv = defaultdict(list)
    for r in rows:
        v = r[vc]
        if v not in BAD:
            continue
        metric = "contain_exo" if v.startswith("EXO") else "contain"
        try:
            c = float(r.get(metric) or 1.0)
        except ValueError:
            c = 1.0
        byv[v].append((c, r["seq"], r["frame"]))

    os.makedirs(DST, exist_ok=True)
    copied = 0
    for v, items in sorted(byv.items()):
        items.sort()                       # menor contain primero = mas desplazada
        vtag = v.replace("/", "-")
        for i, (c, seq, fr) in enumerate(items[:n], 1):
            m = glob.glob(f"{SRC}/*{seq}*f{fr}*")
            if not m:
                print(f"[falta img] {seq} f{fr} ({v})")
                continue
            dst = os.path.join(DST, f"{vtag}_{i}_contain{c:.2f}_{seq}_f{fr}.png")
            shutil.copy(m[0], dst)
            copied += 1
            print(f"OK  {dst}")
    print(f"\ncopiados: {copied}  ->  {DST}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4, help="ejemplos por veredicto (def. 4)")
    main(ap.parse_args().n)
