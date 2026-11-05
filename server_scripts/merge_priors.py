# -*- coding: utf-8 -*-
"""Funde los TSV de dos lotes que solo se diferencian en la VARIANTE DEL PRIOR.

Para que sirve
--------------
eval_cnet.py empareja variantes DENTRO de una ejecucion, y stats_cap5.py contrasta pares de
variantes DENTRO de un TSV. Ninguno de los dos sabe comparar el mismo `base` de dos lotes
distintos, que es justo lo que hace falta para responder si la profundidad de la malla
(`raycast`) construye un prior mejor que la estimada (`estimated`).

La solucion no toca esos scripts: se funden los dos TSV en uno solo, poniendo un sufijo a la
columna `variant` de cada lote. Asi `base` pasa a ser `base_raycast` y `base_estimated`, y el
contraste pareado que ya esta probado en stats_cap5.py hace el trabajo sin cambios de logica.

Condiciones para que la comparacion sea limpia
----------------------------------------------
Los dos lotes tienen que ser la misma camara, el mismo dia y la misma lista de ejemplos, y el
lote nuevo tiene que haberse lanzado con GEOM_FROM apuntando al arbol del viejo, para que la
mascara (y por tanto la region medida) sea identica. La comprobacion de que se cumplio es el
`void`: como el lienzo negro no usa la vista alocentrica ni la profundidad, sus imagenes tienen
que ser las mismas y sus metricas identicas. Este script lo verifica y lo dice.

Uso
---
    python merge_priors.py \
        --raycast   taco_out_22139908_d20231020/eval_cnet_r256_22139908.tsv \
        --estimated taco_out_22139908_d20231020_est/eval_cnet_r256_mesh_22139908.tsv \
        --out       taco_out/eval_priors_22139908.tsv

    python stats_cap5.py --tsv taco_out/eval_priors_22139908.tsv \
        --out taco_out/stats_priors_22139908.txt

El orden importa: en stats_cap5.py una diferencia POSITIVA significa que gana la primera
variante del par, y los pares estan escritos como (`*_raycast`, `*_estimated`).
"""
import argparse
import csv
import os
import sys

CLAVE = ("acc", "seq", "frame", "obj", "strength")
METRICAS = ["PSNR", "SSIM", "LPIPS", "DISTS", "CLIP"]
CABECERA = list(CLAVE) + ["variant"] + METRICAS + ["cam"]


def leer(path, sufijo):
    """Filas del TSV con la variante renombrada. Devuelve (filas, indice, variantes)."""
    if not os.path.exists(path):
        sys.exit("no existe %s" % path)
    with open(path, newline="", encoding="utf-8", errors="replace") as fh:
        filas = list(csv.DictReader(fh, delimiter="\t"))
    if not filas:
        sys.exit("%s esta vacio" % path)
    idx, vistas = {}, set()
    for r in filas:
        base = (r.get("variant") or "").strip()
        vistas.add(base)
        r["variant"] = "%s_%s" % (base, sufijo)
        idx[tuple((r.get(k) or "").strip() for k in CLAVE) + (base,)] = r
    return filas, idx, sorted(vistas)


def control_void(ia, ib):
    """El void tiene que salir identico en los dos lotes. Devuelve la maxima discrepancia."""
    peor = {}
    n = 0
    for k, ra in ia.items():
        if k[-1] != "void":
            continue
        rb = ib.get(k)
        if rb is None:
            continue
        n += 1
        for m in METRICAS:
            try:
                d = abs(float(ra[m]) - float(rb[m]))
            except (KeyError, ValueError, TypeError):
                continue
            if d > peor.get(m, 0.0):
                peor[m] = d
    return n, peor


def main(a):
    fa, ia, va = leer(a.raycast, "raycast")
    fb, ib, vb = leer(a.estimated, "estimated")
    print("raycast   : %-58s variantes: %s" % (os.path.basename(a.raycast), ", ".join(va)))
    print("estimated : %-58s variantes: %s" % (os.path.basename(a.estimated), ", ".join(vb)))

    comunes = sorted(set(va) & set(vb))
    if not comunes:
        sys.exit("los dos TSV no comparten ninguna variante")
    solo = sorted((set(va) ^ set(vb)))
    if solo:
        print("[aviso] variantes en un solo lote, se descartan: %s" % ", ".join(solo))

    # solo se escriben las variantes que existen en los DOS lotes, y solo los ejemplos que
    # existen en los dos: si sobrevive una fila suelta, stats_cap5.py la descarta igualmente al
    # exigir todas las variantes, pero asi el recuento que se imprime aqui ya es el bueno
    claves_a = {k[:-1] for k in ia if k[-1] in comunes}
    claves_b = {k[:-1] for k in ib if k[-1] in comunes}
    ejemplos = claves_a & claves_b
    print("ejemplos (seq, frame, strength) en ambos lotes: %d" % len(ejemplos))
    if claves_a - ejemplos or claves_b - ejemplos:
        print("[aviso] solo en raycast: %d   solo en estimated: %d"
              % (len(claves_a - ejemplos), len(claves_b - ejemplos)))

    nv, peor = control_void(ia, ib)
    if nv == 0:
        print("[aviso] no hay variante 'void': no se puede comprobar que la region sea la misma")
    else:
        maxd = max(peor.values()) if peor else 0.0
        estado = "OK" if maxd < 5e-4 else "DISCREPA"
        print("control del void sobre %d ejemplos: %s (maxima diferencia %.4f)" % (nv, estado, maxd))
        for m in METRICAS:
            if m in peor:
                print("    %-6s %.4f" % (m, peor[m]))
        if estado != "OK":
            print("    El void no usa la vista alocentrica ni la profundidad del prior, asi que")
            print("    deberia ser identico. Si no lo es, los dos lotes NO miden la misma region")
            print("    (probablemente falto GEOM_FROM) y la comparacion no es pareada.")

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    n = 0
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=CABECERA, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for filas, idx in ((fa, ia), (fb, ib)):
            for k, r in idx.items():
                if k[-1] in comunes and k[:-1] in ejemplos:
                    w.writerow(r)
                    n += 1
    print("escrito %s (%d filas, %d variantes)" % (a.out, n, 2 * len(comunes)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raycast", required=True, help="TSV del lote con el prior de malla")
    ap.add_argument("--estimated", required=True, help="TSV del lote con el prior estimado")
    ap.add_argument("--out", default="taco_out/eval_priors.tsv")
    main(ap.parse_args())
