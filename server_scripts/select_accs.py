"""Selecciona las (acc,seq) aptas para el batch a partir de taco_out/diag_ego_sam.tsv.

Regla: una seq entra si tiene >= --min-good frames (def. 2) con veredicto bueno
(OK / OCLUIDO / DUDOSO). Si entra, el batch procesa TODOS sus frames (los malos
individuales fallaran/saltaran solos en el pipeline; el prior de los buenos manda).
Escribe taco_out/examples_ok.txt con lineas  acc|seq|obj  (input de batch_cnet_full.sh).
"""
import argparse, csv, os
from collections import defaultdict

OUT = "taco_out"
GOOD = {"OK", "OCLUIDO", "DUDOSO"}

ap = argparse.ArgumentParser()
ap.add_argument("--min-good", type=int, default=2, dest="min_good",
                help="minimo de frames buenos para incluir la seq (def. 2)")
ap.add_argument("--out", default=os.path.join(OUT, "examples_ok.txt"),
                help="fichero de salida (usa otro nombre para no pisar una lista en uso)")
ap.add_argument("--in", dest="in_tsv", default=os.path.join(OUT, "diag_ego_sam.tsv"),
                help="tsv de diagnostico de entrada (de diag_ego_sam.py)")
a = ap.parse_args()

rows = list(csv.DictReader(open(a.in_tsv), delimiter="\t"))
if not rows:
    raise SystemExit("[!] diag_ego_sam.tsv esta vacio: el diagnostico previo no produjo filas "
                     "(mira diag_mask.tsv: si todo es NA, fallo load_mask/project_mesh)")
ver_col = "veredicto" if "veredicto" in rows[0] else "veredicto_ego"

groups = defaultdict(list)
for r in rows:
    groups[(r["acc"], r["seq"], r["obj"])].append(r[ver_col])

sel, rej = [], []
for (acc, seq, obj), vers in sorted(groups.items()):
    n_good = sum(v in GOOD for v in vers)
    if n_good >= a.min_good:
        sel.append((acc, seq, obj, n_good, len(vers)))
    else:
        rej.append((acc, seq, n_good, len(vers), sorted(set(vers))))

with open(a.out, "w") as fh:
    for acc, seq, obj, _, _ in sel:
        fh.write(f"{acc}|{seq}|{obj}\n")

print(f"seleccionadas: {len(sel)}  descartadas: {len(rej)}  (de {len(groups)}, regla: >={a.min_good} frames buenos)")
for acc, seq, ng, nt, vs in rej:
    print(f"  [descartada {ng}/{nt} buenos] {acc}/{seq}: {vs}")
print(f"\nLISTA -> {a.out}")
