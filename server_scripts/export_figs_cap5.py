"""Exporta TODO lo que falta para las figuras y tablas del capitulo 5 de la memoria.

Hace tres cosas y no toca nada de taco_out (solo lee y escribe en --outdir):

  1) METRICAS. Recalcula las medias PAREADAS (media +- desviacion, con n) directamente de los
     eval_cnet*.tsv que encuentre. Sirve para poner el +- en las tablas del capitulo y para
     rellenar el hueco de la camara 22139906. Detecta solas las variantes de cada TSV.

  2) FIGURAS 5.2 y 5.3. Recorta a la bbox de la mascara (PAD=20, el mismo recorte con el que se
     midio) el ego, la mascara, el prior y los tres resultados (base / ctrlmesh / ctrlda3),
     compositados sobre la ego igual que hace eval_cnet.py. Los ejemplos NO se eligen a mano:
     para la 5.3 se coge el caso cuya mejora esta mas cerca de la MEDIANA del conjunto, para que
     la figura sea representativa y se pueda decir en el pie.

  3) FIGURA 5.6 (casos de fallo). Saca candidatos de los tres modos de fallo, cruzando el TSV del
     diagnostico con el de metricas: OCLUIDO, EGO_DESPLAZADA (en seqs que SI se ejecutaron) y los
     peores LPIPS entre los frames que el diagnostico da por buenos. Se eligen a ojo despues.

Entorno: el de las metricas (tfm), porque usa visualization/viz_utils (numpy, cv2, PIL).
Se lanza DESDE LA RAIZ del repo, como eval_cnet.py:

    cd /ruta/al/repo
    "$TACO_PY_TFM" server_scripts/export_figs_cap5.py

    # o apuntando a otros TSV:
    "$TACO_PY_TFM" server_scripts/export_figs_cap5.py \
        --eval-tsv taco_out/eval_cnet.tsv --diag-tsv taco_out/diag_ego_sam_noncut.tsv

Al terminar deja taco_out/figs_cap5/ listo para comprimir y bajar (pesa pocos MB: todo va
recortado a la region del objeto).
"""
import argparse
import csv
import glob
import os
import statistics as st
import sys
from collections import defaultdict

import numpy as np
from PIL import Image

# el script vive en server_scripts/ pero viz_utils cuelga de la raiz del repo
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from visualization.viz_utils import load, bbox_of

OUT = "taco_out"
G = "7.5"
PAD = 20                      # el mismo de eval_cnet.py
STRENGTHS = ["0.6", "0.9"]
METRICS = ["PSNR", "SSIM", "LPIPS", "CLIP"]
GOOD = {"OK", "OCLUIDO", "DUDOSO"}


# --------------------------------------------------------------------------- rutas

RES = OUT      # raiz de results_cnet_base y pruebas_cnet; --results-root la cambia


def variant_path(acc, seq, fr, name, s):
    """Mismas rutas que eval_cnet.py: si esto cambia alli, cambiarlo aqui.

    Van bajo RES y no bajo OUT porque esas dos carpetas se respaldan al reejecutar con otra
    camara (los nombres de fichero no codifican la camara), y entonces los resultados del batch
    principal viven en la copia, no en taco_out.
    """
    if name == "base":
        return os.path.join(RES, "results_cnet_base", acc, seq, f"frame_{fr}", "meshdepth",
                            f"result_meshdepth_withprior_{G}_{s}.png")
    ctrl = name.replace("cnet_", "")
    return os.path.join(RES, "pruebas_cnet",
                        f"result_cnetdepth_{seq}_f{fr}_meshdepth_ctrl{ctrl}_prior_{G}_{s}.png")


def frame_dir(acc, seq, fr):
    return os.path.join(OUT, acc, seq, str(fr))


def target_cat(acc):
    """'(brush, brush, bowl)' -> 'bowl'. El triplete es (accion, tool, target)."""
    try:
        return acc.strip("()").split(",")[-1].strip()
    except Exception:
        return "?"


# --------------------------------------------------------------------------- 1) metricas

def paired_means(path):
    """Medias pareadas por (strength, variante). Un ejemplo cuenta solo si tiene TODAS."""
    with open(path) as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    if not rows:
        return None, []
    variants = sorted({r["variant"] for r in rows})

    got = defaultdict(dict)
    for r in rows:
        key = (r["acc"], r["seq"], r["frame"], r["obj"], r["strength"])
        got[key][r["variant"]] = {m: float(r[m]) for m in METRICS}

    agg = defaultdict(lambda: defaultdict(list))
    for (_, _, _, _, s), d in got.items():
        if len(d) == len(variants):
            for v, vals in d.items():
                for m in METRICS:
                    agg[(s, v)][m].append(vals[m])
    return agg, variants


def print_metrics(fh, path):
    agg, variants = paired_means(path)
    fh.write(f"\n### {path}\n")
    if not agg:
        fh.write("  (vacio o sin ejemplos pareados)\n")
        return
    for s in STRENGTHS:
        if not any((s, v) in agg for v in variants):
            continue
        n = len(agg[(s, variants[0])][METRICS[0]])
        fh.write(f"\n-- strength {s}   (n={n} pareados, variantes: {', '.join(variants)})\n")
        fh.write(f"{'variant':16s}" + "".join(f"{m:>18s}" for m in METRICS) + "\n")
        for v in variants:
            if (s, v) not in agg:
                continue
            line = f"{v:16s}"
            for m in METRICS:
                xs = agg[(s, v)][m]
                sd = st.stdev(xs) if len(xs) > 1 else 0.0
                line += f"{st.mean(xs):11.4f}+-{sd:5.3f}"
            fh.write(line + "\n")


# --------------------------------------------------------------------------- 2) recortes

def export_case(acc, seq, fr, obj, s, dst, variants=("base", "cnet_mesh", "cnet_da3")):
    """Recorta ego / mask / prior / resultados a la bbox y los deja en dst. True si salio algo."""
    d = frame_dir(acc, seq, fr)
    ego = load(os.path.join(d, f"ego_{fr}.png"))
    mpath = os.path.join(d, f"ego_{fr}_{obj}_meshdepth_mask.png")
    if ego is None or not os.path.exists(mpath):
        print(f"  [skip] {acc}/{seq} f{fr}: falta ego o mascara")
        return False
    mask = np.array(Image.open(mpath).convert("L"))
    bb = bbox_of(mask, pad=PAD)
    if bb is None:
        print(f"  [skip] {acc}/{seq} f{fr}: mascara vacia")
        return False
    y0, y1, x0, x1 = bb
    mbin = mask > 127
    m3 = mbin[..., None]

    os.makedirs(dst, exist_ok=True)
    Image.fromarray(ego[y0:y1, x0:x1]).save(os.path.join(dst, "ego.png"))
    Image.fromarray((mbin[y0:y1, x0:x1] * 255).astype(np.uint8)).save(os.path.join(dst, "mask.png"))

    prior = load(os.path.join(d, f"ego_{fr}_{obj}_meshdepth_prior.png"))
    if prior is not None:
        Image.fromarray(prior[y0:y1, x0:x1]).save(os.path.join(dst, "prior.png"))

    faltan = []
    for name in variants:
        p = variant_path(acc, seq, fr, name, s)
        img = load(p)
        if img is None:
            faltan.append(p)                  # antes se saltaba en silencio; hay que verlo
            continue
        if img.shape[:2] != ego.shape[:2]:
            img = np.array(Image.fromarray(img).resize((ego.shape[1], ego.shape[0])))
        img = np.where(m3, img, ego)          # compositado, igual que en la medida
        Image.fromarray(img[y0:y1, x0:x1]).save(os.path.join(dst, f"{name}.png"))
    if faltan:
        print(f"  [FALTAN {len(faltan)}/{len(variants)} resultados] {seq} f{fr}")
        for p in faltan:
            print(f"      no existe: {p}")

    with open(os.path.join(dst, "info.txt"), "w") as fh:
        fh.write(f"acc={acc}\nseq={seq}\nframe={fr}\nobj={obj}\nstrength={s}\n"
                 f"target={target_cat(acc)}\nbbox={tuple(int(v) for v in bb)}\n")
        if faltan:
            fh.write("faltan=" + ";".join(faltan) + "\n")
    return True


# --------------------------------------------------------------------------- seleccion

def load_eval(path):
    with open(path) as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def lpips_by_case(rows, s):
    """(acc,seq,frame,obj) -> {variante: LPIPS} para un strength."""
    out = defaultdict(dict)
    for r in rows:
        if r["strength"] == s:
            out[(r["acc"], r["seq"], r["frame"], r["obj"])][r["variant"]] = float(r["LPIPS"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-tsv", default=f"{OUT}/eval_cnet.tsv")
    ap.add_argument("--diag-tsv", default=f"{OUT}/diag_ego_sam_noncut.tsv")
    ap.add_argument("--outdir", default=f"{OUT}/figs_cap5")
    ap.add_argument("--strength", default="0.9", help="strength de las figuras (por defecto 0.9)")
    ap.add_argument("--n-fallos", type=int, default=4, help="candidatos por modo de fallo")
    ap.add_argument("--results-root", default=OUT,
                    help="raiz donde estan results_cnet_base y pruebas_cnet, si se respaldaron "
                         "al reejecutar con otra camara (por defecto taco_out)")
    a = ap.parse_args()

    global RES
    RES = a.results_root
    for sub in ("results_cnet_base", "pruebas_cnet"):
        p = os.path.join(RES, sub)
        print(f"[rutas] {p}: {'existe' if os.path.isdir(p) else 'NO EXISTE'}")

    os.makedirs(a.outdir, exist_ok=True)

    # ---------- 1) metricas de todos los eval TSV que haya ----------
    tsvs = sorted(glob.glob(f"{OUT}/eval_*.tsv"))
    mpath = os.path.join(a.outdir, "metricas_pareadas.txt")
    with open(mpath, "w") as fh:
        fh.write("MEDIAS PAREADAS recalculadas de los TSV (media +- desviacion tipica)\n")
        fh.write("Un ejemplo cuenta solo si existen TODAS las variantes de ese TSV.\n")
        for t in tsvs:
            print_metrics(fh, t)
    print(f"[1/3] metricas -> {mpath}   ({len(tsvs)} TSV encontrados)")
    for t in tsvs:
        print(f"      {t}")

    if not os.path.exists(a.eval_tsv):
        print(f"[aviso] no existe {a.eval_tsv}: me salto las figuras")
        return
    rows = load_eval(a.eval_tsv)
    byc = lpips_by_case(rows, a.strength)

    # el diagnostico, si esta, sirve para no ilustrar el metodo con frames que el ya rechaza
    verdicto = {}
    if os.path.exists(a.diag_tsv):
        with open(a.diag_tsv) as fh:
            dd = list(csv.DictReader(fh, delimiter="\t"))
        c = "veredicto" if dd and "veredicto" in dd[0] else "veredicto_ego"
        verdicto = {(r["acc"], r["seq"], r["frame"], r["obj"]): r[c] for r in dd}

    # ---------- 2) figura 5.2: el prior en tres targets distintos ----------
    print("[2/3] figura 5.2 (prior en tres secuencias)")
    # OJO: el frame es texto en el TSV, asi que hay que ordenarlo como numero. Ordenando como
    # cadena, "105" < "15" y los tres casos salian siempre del ultimo frame de la secuencia.
    def orden(k):
        acc, seq, fr, obj = k
        return (verdicto.get(k, "ZZ") != "OK", int(fr), acc, seq)

    vistos, elegidos = set(), []
    for k in sorted(byc, key=orden):
        cat = target_cat(k[0])
        if cat in vistos:
            continue
        vistos.add(cat)
        elegidos.append(k)
        if len(elegidos) == 3:
            break
    for i, (acc, seq, fr, obj) in enumerate(elegidos, 1):
        dst = os.path.join(a.outdir, "fig52_priors", f"{i}_{target_cat(acc)}")
        if export_case(acc, seq, fr, obj, a.strength, dst):
            print(f"      {target_cat(acc):10s} {seq} f{fr}")

    # ---------- 3) figura 5.3: el caso MEDIANO, no el mejor ----------
    print("[3/3] figura 5.3 (caso representativo) y 5.6 (candidatos de fallo)")
    deltas = []
    for k, d in byc.items():
        if "base" in d and "cnet_da3" in d:
            deltas.append((d["cnet_da3"] - d["base"], k))
    if deltas:
        deltas.sort()
        med = deltas[len(deltas) // 2]
        acc, seq, fr, obj = med[1]
        dst = os.path.join(a.outdir, "fig53_montaje")
        if export_case(acc, seq, fr, obj, a.strength, dst):
            print(f"      mediana dLPIPS={med[0]:+.3f}  {acc} {seq} f{fr}")
        with open(os.path.join(dst, "porque.txt"), "w") as fh:
            fh.write(f"Caso con la mejora mas cercana a la MEDIANA del conjunto (n={len(deltas)}).\n")
            fh.write(f"dLPIPS(cnet_da3 - base) = {med[0]:+.4f} a strength {a.strength}\n")
            fh.write("Elegido asi para que la figura no sea el mejor caso.\n")

    # ---------- 4) figura 5.6: candidatos de fallo ----------
    if not os.path.exists(a.diag_tsv):
        print(f"      [aviso] no existe {a.diag_tsv}: sin candidatos de fallo")
        return
    with open(a.diag_tsv) as fh:
        diag = list(csv.DictReader(fh, delimiter="\t"))
    col = "veredicto" if diag and "veredicto" in diag[0] else "veredicto_ego"

    ejecutadas = {(r["acc"], r["seq"]) for r in rows}
    cand = defaultdict(list)
    for r in diag:
        key = (r["acc"], r["seq"], r["frame"], r["obj"])
        if (r["acc"], r["seq"]) not in ejecutadas or key not in byc:
            continue
        v = r[col]
        if v in ("OCLUIDO", "EGO_DESPLAZADA"):
            cand[v].append((float(r.get("iou_sam") or 0), key))

    peores = sorted(((d["cnet_da3"], k) for k, d in byc.items() if "cnet_da3" in d), reverse=True)
    cand["PEOR_LPIPS"] = [(v, k) for v, k in peores[:a.n_fallos]]
    cand["OCLUIDO"] = sorted(cand["OCLUIDO"])[:a.n_fallos]
    cand["EGO_DESPLAZADA"] = sorted(cand["EGO_DESPLAZADA"])[:a.n_fallos]

    lines = []
    for modo, items in cand.items():
        for j, (val, (acc, seq, fr, obj)) in enumerate(items, 1):
            dst = os.path.join(a.outdir, "fig56_fallos", f"{modo}_{j}")
            if export_case(acc, seq, fr, obj, a.strength, dst):
                d = byc[(acc, seq, fr, obj)]
                lines.append(f"{modo:15s} {j}  {acc} {seq} f{fr} {obj}  "
                             f"criterio={val:.3f}  LPIPS base={d.get('base', float('nan')):.3f} "
                             f"da3={d.get('cnet_da3', float('nan')):.3f}")
                print(f"      {modo:15s} {seq} f{fr}")
    with open(os.path.join(a.outdir, "fig56_fallos", "candidatos.txt"), "w") as fh:
        fh.write("Candidatos por modo de fallo. 'criterio' = iou_sam (OCLUIDO/EGO_DESPLAZADA)\n")
        fh.write("o LPIPS de cnet_da3 (PEOR_LPIPS). Se eligen tres a ojo.\n\n")
        fh.write("\n".join(lines) + "\n")

    print(f"\nListo. Comprime y bajate:  tar czf figs_cap5.tgz -C {OUT} figs_cap5")


if __name__ == "__main__":
    main()
