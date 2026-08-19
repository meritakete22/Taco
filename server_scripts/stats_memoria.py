"""Resume el alcance real de los experimentos para la memoria (capitulos 3 y 7).

Lee las tablas de eval_cnet ya generadas y reporta, por cada una: numero de accs, secuencias,
objetos distintos, frames, strengths y variantes, mas los ejemplos pareados por strength.
Si la tabla no trae columna 'acc', la deduce de examples.txt / examples_cam2.txt cuando existan.

Uso (servidor, desde tacoScripts/):
    python server_scripts/stats_memoria.py
    python server_scripts/stats_memoria.py --tsv taco_out/eval_cnet_cam2.tsv
"""
import argparse
import csv
import glob
import os
from collections import Counter, defaultdict

TSV_DEFECTO = ["taco_out/eval_cnet.tsv", "taco_out/eval_cnet_object.tsv",
               "taco_out/eval_cnet_cam2.tsv", "taco_out/eval_cnet_cam2_object.tsv"]
EXAMPLES = ["examples.txt", "examples_cam2.txt", "taco_out/examples.txt",
            "taco_out/examples_cam2.txt"]


def mapa_seq_acc():
    """{seq: acc} a partir de los ficheros de ejemplos (lineas 'acc<TAB o |>seq ...')."""
    m = {}
    for f in EXAMPLES:
        if not os.path.exists(f):
            continue
        for linea in open(f, encoding="utf-8"):
            partes = [p.strip() for p in linea.replace("|", "\t").split("\t") if p.strip()]
            acc = next((p for p in partes if p.startswith("(")), None)
            seq = next((p for p in partes if p[:8].isdigit()), None)
            if acc and seq:
                m[seq] = acc
    return m


def resumen(tsv, seq2acc):
    filas = list(csv.DictReader(open(tsv, encoding="utf-8"), delimiter="\t"))
    if not filas:
        print(f"  [vacio] {tsv}")
        return

    col = filas[0].keys()
    seqs = {f["seq"] for f in filas if f.get("seq")}
    objs = {f["obj"] for f in filas if f.get("obj")}
    accs = ({f["acc"] for f in filas if f.get("acc")} if "acc" in col
            else {seq2acc[s] for s in seqs if s in seq2acc})
    frames = sorted({f["frame"] for f in filas if f.get("frame")}, key=lambda x: int(x))
    strengths = sorted({f["strength"] for f in filas if f.get("strength")})
    variantes = Counter(f["variant"] for f in filas if f.get("variant"))

    # pareados: (seq, frame, strength) con TODAS las variantes presentes
    combo = defaultdict(set)
    for f in filas:
        combo[(f.get("seq"), f.get("frame"), f.get("strength"))].add(f.get("variant"))
    completos = Counter(s for (_, _, s), v in combo.items() if len(v) == len(variantes))

    print(f"\n=== {tsv} ===")
    print(f"  filas          {len(filas)}")
    print(f"  accs           {len(accs)}" + ("" if accs else "  (sin columna acc ni examples.txt)"))
    print(f"  secuencias     {len(seqs)}")
    print(f"  objetos        {len(objs)}   {sorted(objs)[:8]}{' ...' if len(objs) > 8 else ''}")
    print(f"  frames         {frames}")
    print(f"  strengths      {strengths}")
    print(f"  variantes      {dict(variantes)}")
    print(f"  pareados/str   {dict(completos)}")
    if accs:
        print(f"  accs usadas    {sorted(accs)}")


def main(a):
    seq2acc = mapa_seq_acc()
    tsvs = [a.tsv] if a.tsv else [t for t in TSV_DEFECTO if os.path.exists(t)]
    if not tsvs:
        tsvs = sorted(glob.glob("taco_out/eval_cnet*.tsv"))
    if not tsvs:
        raise SystemExit("[!] no encuentro ninguna tabla taco_out/eval_cnet*.tsv")
    print(f"mapa seq->acc: {len(seq2acc)} entradas")
    for t in tsvs:
        resumen(t, seq2acc)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsv", help="tabla concreta; por defecto todas las que existan")
    main(ap.parse_args())
