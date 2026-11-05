"""Inventario de los RESULTADOS de inpainting, por arbol de salida.

Antes de escribir una tabla del capitulo 5 hay que saber que imagenes existen de verdad y de que
ejecucion salen. Este script no genera ni borra nada: mira que hay y dice que falta.

  Por que hace falta: ningun nombre de fichero de resultado codifica la camara exo ni el dia. Si
  dos ejecuciones comparten arbol de salida, la segunda pisa a la primera sin avisar y despues no
  hay forma de saber de cual son las imagenes que quedaron. La solucion es un arbol por (camara,
  dia) --lo que hace run_camara.sh con TACO_OUT=taco_out_<cam>_<tag>-- y este script comprueba
  que cada arbol este completo.

Por cada raiz informa, por variante y strength, cuantos resultados hay de los que se esperan, y
escribe la lista de lo que falta. Lee ademas los TSV de metricas que haya dentro, con sus filas y
las camaras que declaran, para cazar el caso peligroso: un TSV que dice una camara dentro de un
arbol que se llama de otra.

Uso (cualquier env con python3, no necesita torch ni cv2):
  python check_results.py --roots taco_out_22070938_d20231020 taco_out_22139905_d20231020
  python check_results.py --roots taco_out --examples taco_out/examples_cam2.txt
  python check_results.py --roots taco_out_* --variants base cnet_mesh cnet_da3 cnet_meshfull
"""
import argparse
import csv
import glob
import os
from collections import Counter

G = "7.5"
# variantes que NO pasan por el ControlNet; las escribe compare_taco.py en la etapa 2
SIN_CNET = {"base": "withprior", "void": "negro"}


def ruta_variante(root, acc, seq, fr, variante, s):
    """Misma convencion de nombres que eval_cnet.variant_path: si cambia alli, cambia aqui."""
    if variante in SIN_CNET:
        return os.path.join(root, "results_cnet_base", acc, seq, f"frame_{fr}", "meshdepth",
                            f"result_meshdepth_{SIN_CNET[variante]}_{G}_{s}.png")
    ctrl = variante.replace("cnet_", "")
    return os.path.join(root, "pruebas_cnet",
                        f"result_cnetdepth_{seq}_f{fr}_meshdepth_ctrl{ctrl}_prior_{G}_{s}.png")


def lee_examples(root, dado):
    """La lista de secuencias: la que se pase, o la que run_camara.sh copio dentro del arbol."""
    if dado:
        return dado
    for nombre in ("examples_cam2.txt", "examples_all.txt", "examples_ok.txt"):
        p = os.path.join(root, nombre)
        if os.path.exists(p):
            return p
    cand = sorted(glob.glob(os.path.join(root, "examples*.txt")))
    return cand[0] if cand else None


def tsvs(root):
    """Los TSV de metricas del arbol, con filas y camaras declaradas."""
    out = []
    for p in sorted(glob.glob(os.path.join(root, "eval_*.tsv"))):
        cams, n = Counter(), 0
        try:
            with open(p, newline="") as fh:
                for r in csv.DictReader(fh, delimiter="\t"):
                    n += 1
                    cams[r.get("cam", "") or "(sin columna)"] += 1
        except Exception as e:
            out.append((os.path.basename(p), -1, f"ilegible: {e}"))
            continue
        out.append((os.path.basename(p), n, ", ".join(f"{k}:{v}" for k, v in cams.most_common())))
    return out


def revisa(root, a):
    print("\n" + "=" * 78)
    print(f"RAIZ  {root}")
    if not os.path.isdir(root):
        print("  no existe")
        return
    ex = lee_examples(root, a.examples)
    if not ex or not os.path.exists(ex):
        print("  sin lista de ejemplos: pasa --examples")
        return

    seqs = []
    for linea in open(ex):
        linea = linea.strip()
        if linea:
            acc, seq, obj = linea.split("|")
            seqs.append((acc, seq, obj))
    esperados = len(seqs) * len(a.frames)
    print(f"  lista     : {ex}  ({len(seqs)} secuencias x {len(a.frames)} frames = {esperados})")

    hay = {(v, s): 0 for v in a.variants for s in a.strengths}
    faltan, completos = [], 0
    for acc, seq, obj in seqs:
        for fr in a.frames:
            n_ok = 0
            for v in a.variants:
                for s in a.strengths:
                    if os.path.exists(ruta_variante(root, acc, seq, fr, v, s)):
                        hay[(v, s)] += 1
                        n_ok += 1
            if n_ok == len(a.variants) * len(a.strengths):
                completos += 1
            elif n_ok == 0:
                faltan.append(f"{acc}|{seq}|{obj}|{fr}|TODO")
            else:
                faltan.append(f"{acc}|{seq}|{obj}|{fr}|PARCIAL({n_ok})")

    print(f"\n  {'variante':14s} " + " ".join(f"{'s' + s:>12s}" for s in a.strengths))
    for v in a.variants:
        fila = " ".join(f"{hay[(v, s)]:6d}/{esperados:<5d}" for s in a.strengths)
        print(f"  {v:14s} {fila}")
    pct = 100.0 * completos / esperados if esperados else 0.0
    print(f"\n  ejemplos con TODAS las variantes y strengths: {completos}/{esperados}  ({pct:.1f}%)")

    # ficheros sueltos en pruebas_cnet: si hay mas de los que corresponden a esta lista, el arbol
    # esta mezclado con otra ejecucion y las medias no son de una sola camara
    pc = glob.glob(os.path.join(root, "pruebas_cnet", "result_cnetdepth_*.png"))
    n_ctrl = len([v for v in a.variants if v != "base"])
    prev = esperados * n_ctrl * len(a.strengths)
    if pc:
        marca = "  <-- SOBRAN, arbol mezclado" if len(pc) > prev else ""
        print(f"  ficheros en pruebas_cnet: {len(pc)} (para esta lista corresponderian {prev}){marca}")

    tt = tsvs(root)
    print("\n  TSV de metricas:")
    if not tt:
        print("    (ninguno)")
    for nombre, n, cams in tt:
        print(f"    {nombre:44s} {n:6d} filas   cam= {cams}")

    if faltan and a.escribe:
        p = os.path.join(root, "todo_resultados.txt")
        with open(p, "w") as fh:
            fh.write("\n".join(faltan) + "\n")
        print(f"\n  -> falta por generar: {len(faltan)} ejemplos, lista en {p}")
    elif not faltan:
        print("\n  -> arbol completo")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", default=["taco_out"],
                    help="arboles de salida a revisar (los taco_out_<cam>_<dia>)")
    ap.add_argument("--examples", default="", help="lista acc|seq|obj; por defecto la del arbol")
    ap.add_argument("--frames", type=int, nargs="+", default=[15, 45, 75, 105])
    ap.add_argument("--variants", nargs="+",
                    default=["base", "cnet_mesh", "cnet_da3", "cnet_meshfull"])
    ap.add_argument("--strengths", nargs="+", default=["0.6", "0.9"])
    ap.add_argument("--no-escribe", dest="escribe", action="store_false",
                    help="no escribir todo_resultados.txt")
    a = ap.parse_args()
    for r in a.roots:
        revisa(r.rstrip("/\\"), a)
