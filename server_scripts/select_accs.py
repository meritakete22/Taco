"""Selecciona las (acc,seq) aptas para el batch a partir de taco_out/diag_ego_sam.tsv.

Regla: una seq entra si tiene >= --min-good frames (def. 2) con veredicto bueno
(OK / OCLUIDO / DUDOSO). Si entra, el batch procesa TODOS sus frames (los malos
individuales fallaran/saltaran solos en el pipeline; el prior de los buenos manda).
Escribe taco_out/examples_ok.txt con lineas  acc|seq|obj  (input de batch_cnet_full.sh).

--geo + --iou-guard (27/09/2026): guarda de IoU. Un frame marcado EXO_CALIB_MALA cuyo IoU exo
(malla vs mascara anotada, de diag_align_*.tsv) es >= el umbral cuenta como BUENO: es el artefacto
del juez SAM (se engancha a otra instancia de la categoria en planos generales; firma: objetivos
plate/pan). Sin --iou-guard la regla es la de siempre.
Ademas cuenta los EXO/POSE_MALA sin recall (la cascada confunde "sin dato" con "pose mala").
"""
import argparse, csv, os
from collections import defaultdict

# raiz de salida; export TACO_OUT=... para aislar cada camara en su propio arbol
OUT = os.environ.get("TACO_OUT", "taco_out")
GOOD = {"OK", "OCLUIDO", "DUDOSO"}

ap = argparse.ArgumentParser()
ap.add_argument("--min-good", type=int, default=2, dest="min_good",
                help="minimo de frames buenos para incluir la seq (def. 2)")
ap.add_argument("--out", default=os.path.join(OUT, "examples_ok.txt"),
                help="fichero de salida (usa otro nombre para no pisar una lista en uso)")
ap.add_argument("--in", dest="in_tsv", default=os.path.join(OUT, "diag_ego_sam.tsv"),
                help="tsv de diagnostico de entrada (de diag_ego_sam.py)")
ap.add_argument("--geo", default=None,
                help="diag_align_cam<cam>_<dia>.tsv (iou_exo, recall por seq y frame)")
ap.add_argument("--iou-guard", type=float, default=None, dest="iou_guard",
                help="EXO_CALIB_MALA con iou_exo >= este valor cuenta como bueno (p.ej. 0.6)")
a = ap.parse_args()
if a.iou_guard is not None and not a.geo:
    raise SystemExit("--iou-guard necesita --geo")


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


geo = {}
if a.geo:
    for r in csv.DictReader(open(a.geo, newline="", encoding="utf-8", errors="replace"), delimiter="	"):
        r = {(k or "").strip(): (v or "").strip() for k, v in r.items()}
        geo[(r["seq"], r["frame"])] = (num(r.get("iou_exo")), num(r.get("recall")))

rows = list(csv.DictReader(open(a.in_tsv), delimiter="\t"))
if not rows:
    raise SystemExit("[!] diag_ego_sam.tsv esta vacio: el diagnostico previo no produjo filas "
                     "(mira diag_mask.tsv: si todo es NA, fallo load_mask/project_mesh)")
ver_col = "veredicto" if "veredicto" in rows[0] else "veredicto_ego"

groups = defaultdict(list)
rescatados = sin_recall = pose_mala = 0
for r in rows:
    v = r[ver_col].strip()
    iou, rec = geo.get((r["seq"].strip(), r["frame"].strip()), (None, None))
    if v.startswith("EXO/POSE_MALA"):
        pose_mala += 1
        sin_recall += rec is None
    if a.iou_guard is not None and v.startswith("EXO_CALIB_MALA") and iou is not None and iou >= a.iou_guard:
        v = "OK(guarda_iou)"
        rescatados += 1
    groups[(r["acc"], r["seq"], r["obj"])].append(v)
GOOD.add("OK(guarda_iou)")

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

if a.geo:
    print(f"EXO/POSE_MALA: {pose_mala} frames, {sin_recall} sin recall en {os.path.basename(a.geo)} (= sin dato, no pose mala)")
if a.iou_guard is not None:
    print(f"guarda de IoU >= {a.iou_guard}: {rescatados} frames EXO_CALIB_MALA pasan a buenos")
print(f"seleccionadas: {len(sel)}  descartadas: {len(rej)}  (de {len(groups)}, regla: >={a.min_good} frames buenos)")
for acc, seq, ng, nt, vs in rej:
    print(f"  [descartada {ng}/{nt} buenos] {acc}/{seq}: {vs}")
print(f"\nLISTA -> {a.out}")
