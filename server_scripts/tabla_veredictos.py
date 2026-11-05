"""Resumen de veredictos del diagnostico, listo para la tabla del apartado 4.4.3 de la memoria.

Lee uno o varios TSV de diag_ego_sam.py y, por cada uno, cuenta:
  - frames diagnosticados por veredicto
  - secuencias seleccionadas / descartadas con la regla del batch (>= --min-good frames buenos,
    donde bueno = OK / OCLUIDO / DUDOSO), y por que veredicto se descarta cada una

Es solo lectura: no toca taco_out ni relanza nada.

Uso (cualquier env con python3, no necesita torch ni cv2):
    python server_scripts/tabla_veredictos.py taco_out/diag_ego_sam*.tsv
    python server_scripts/tabla_veredictos.py --min-good 2 taco_out/diag_ego_sam.tsv
"""
import argparse
import csv
import os
from collections import Counter, defaultdict

GOOD = {"OK", "OCLUIDO", "DUDOSO"}


def pct(n, tot):
    return f"{100.0 * n / tot:5.1f}%" if tot else "    -"


def resumen(path, min_good):
    with open(path) as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    if not rows:
        print(f"\n### {os.path.basename(path)}: VACIO")
        return
    col = "veredicto" if "veredicto" in rows[0] else "veredicto_ego"

    print(f"\n### {os.path.basename(path)}")
    print(f"filas (frames diagnosticados): {len(rows)}")

    # ---- por frame ----
    cf = Counter(r[col] for r in rows)
    print("\n-- frames por veredicto --")
    for v, n in cf.most_common():
        print(f"  {v:20s} {n:5d}  {pct(n, len(rows))}")

    # ---- por secuencia ----
    grupos = defaultdict(list)
    for r in rows:
        grupos[(r["acc"], r["seq"])].append(r[col])

    sel, rej = [], []
    for k, vers in grupos.items():
        (sel if sum(v in GOOD for v in vers) >= min_good else rej).append((k, vers))

    tot = len(grupos)
    print(f"\n-- secuencias (regla: >= {min_good} frames buenos de {len(rows)/max(tot,1):.1f} medios) --")
    print(f"  diagnosticadas {tot:5d}")
    print(f"  seleccionadas  {len(sel):5d}  {pct(len(sel), tot)}")
    print(f"  descartadas    {len(rej):5d}  {pct(len(rej), tot)}")

    # causa del descarte: el veredicto malo mas repetido de esa secuencia
    causa = Counter()
    for _, vers in rej:
        malos = [v for v in vers if v not in GOOD]
        causa[Counter(malos).most_common(1)[0][0] if malos else "sin frames"] += 1
    if causa:
        print("\n-- descartadas por causa dominante --")
        for v, n in causa.most_common():
            print(f"  {v:20s} {n:5d}  {pct(n, tot)} del total")

    # dias y tripletes cubiertos, que es lo que se cita en el capitulo 5
    dias = sorted({s.split("_")[0] for (_, s) in grupos})
    accs_sel = {a for (a, _), _ in sel}
    print(f"\n-- cobertura --")
    print(f"  dias: {len(dias)}  ({dias[0]} -> {dias[-1]})")
    print(f"  tripletes distintos entre las seleccionadas: {len(accs_sel)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tsv", nargs="+", help="uno o varios taco_out/diag_ego_sam*.tsv")
    ap.add_argument("--min-good", type=int, default=2, dest="min_good",
                    help="frames buenos minimos para quedarse la seq (el batch uso 2)")
    a = ap.parse_args()
    for p in a.tsv:
        resumen(p, a.min_good)
