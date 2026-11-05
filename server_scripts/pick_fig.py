#!/usr/bin/env python3
"""Elige con una regla fija la secuencia de las figuras de un solo ejemplo (4.6, 4.7 y miniaturas).

Regla (fijada antes de mirar imagenes, para que la eleccion no sea interesada):
  1. un dia de test, frame 45, strength 0.9;
  2. solo ejemplos VISIBLES segun el juez ego (contain >= 0.60, iou_sam >= 0.55, cdist <= 0.40),
     los mismos umbrales que occlusion_split.py: la figura explica el metodo, no un caso de oclusion;
  3. con las cinco variantes de la tabla medidas;
  4. el de LPIPS del metodo mas cercano a la MEDIANA de esos ejemplos (un caso tipico, ni el mejor
     ni el peor).
Ademas lista el caso ocluido mediano, por si hace falta una figura de fallo en el 5.6.

Uso (servidor, tacoScripts):
  "$TACO_PY_DA3" pick_fig.py --day 20231031 > figs/pick_20231031.txt
Escribe en la ultima linea  PICK<TAB>acc|seq|obj  para leerla desde bash.
"""
import argparse, csv, statistics

S = "bench6lift1"
VARS = {"sin prior": f"cnetvoidpold_prior{S}c0", "CN 0": f"cnetpold_prior{S}c0",
        "metodo CN 0.2": f"cnetpold_prior{S}c0.2", "CN 0.7": f"cnetpold_prior{S}",
        "oracle 0.7": "cnetpold_da3"}
METODO = VARS["metodo CN 0.2"]


def fnum(x):
    try:
        v = float(x)
        return v if v == v else None
    except (TypeError, ValueError):
        return None


def grupo(iou, con, cd):
    if con is None or iou is None or con < 0.30 or (cd is not None and cd > 0.40):
        return "desplazada"
    if con < 0.60:
        return "dudosa"
    return "visible" if iou >= 0.55 else "ocluida"


def main(a):
    ev = f"taco_out_metodo_22139908_d{a.day}/eval_cnet_r256_tabla6_22139908.tsv"
    dg = f"taco_out_22139908_d{a.day}/diag_ego_sam_cam22139908_{a.day}.tsv"
    lp = {}
    with open(ev, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if int(float(r["frame"])) != a.frame or abs(float(r["strength"]) - 0.9) > 1e-9:
                continue
            lp.setdefault((r["acc"], r["seq"], r["obj"]), {})[r["variant"]] = float(r["LPIPS"])
    gr = {}
    with open(dg, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if int(float(r["frame"])) != a.frame:
                continue
            gr[(r["acc"], r["seq"], r["obj"])] = grupo(fnum(r.get("iou_sam")), fnum(r.get("contain")),
                                                        fnum(r.get("cdist")))
    completos = {k: v for k, v in lp.items() if all(x in v for x in VARS.values())}
    print(f"dia {a.day} f{a.frame}: {len(completos)} ejemplos con las 5 variantes")
    if a.list:                             # todos los candidatos, para elegir a mano
        print(f"\n{'grupo':9s} {'acc|seq|obj':58s} " + " ".join(f"{n[:9]:>9s}" for n in VARS))
        filas = sorted((v[METODO], gr.get(k, "sin diag"), k) for k, v in completos.items()
                       if a.list == "all" or gr.get(k) == a.list)
        for _, g, k in filas:
            print(f"{g:9s} {'|'.join(k):58s} " + " ".join(f"{completos[k][x]:9.3f}" for x in VARS.values()))
        print(f"({len(filas)} filas, ordenadas por el LPIPS del metodo: arriba los mejores)")
        return
    pick = None
    for g in ("visible", "ocluida"):
        cand = sorted((v[METODO], k) for k, v in completos.items() if gr.get(k) == g)
        if not cand:
            print(f"  {g}: ninguno")
            continue
        med = statistics.median(x for x, _ in cand)
        x, k = min(cand, key=lambda c: abs(c[0] - med))
        print(f"\n  {g}: n={len(cand)}, LPIPS del metodo mediana {med:.3f}; elegido {k[0]}/{k[1]} ({k[2]})")
        for nom, var in VARS.items():
            print(f"     {nom:14s} {completos[k][var]:.3f}")
        if g == "visible":
            pick = k
    if pick:
        print(f"PICK\t{pick[0]}|{pick[1]}|{pick[2]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", required=True)
    ap.add_argument("--frame", type=int, default=45)
    ap.add_argument("--list", choices=["visible", "ocluida", "dudosa", "all"],
                    help="lista todos los candidatos de ese grupo (para elegir a mano) en vez de elegir")
    main(ap.parse_args())
