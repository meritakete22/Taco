"""Media de los dias de test POR EJEMPLO (25/10/2026, TODO 2c de la reunion del 05/10).

Junta las filas de los eval_cnet_r256_tabla6_22139908.tsv de los cuatro dias de test y da, por
variante, la media de cada metrica sobre todos los ejemplos (cada ejemplo pesa lo mismo; la tabla
de la memoria da la media de las medias diarias, donde cada dia pesa lo mismo). Solo lectura.

  python media_ejemplos.py taco_out_metodo_22139908_d2023{0927,1005,1027,1031}/eval_cnet_r256_tabla6_22139908.tsv
"""
import csv
import sys
from collections import defaultdict

VARIANTES = [("no prior", "cnetvoidpold_priorbench6lift1c0"),
             ("prior, no depth conditioning", "cnetpold_priorbench6lift1c0"),
             ("method, conditioning scale 0.2", "cnetpold_priorbench6lift1c0.2"),
             ("conditioning scale 0.7", "cnetpold_priorbench6lift1"),
             ("oracle, conditioning scale 0.7", "cnetpold_da3")]
METRICAS = ["SSIM", "PSNR", "DISTS", "LPIPS", "CLIP"]

suma = defaultdict(lambda: defaultdict(float))
n = defaultdict(int)
claves = defaultdict(set)
for tsv in sys.argv[1:]:
    with open(tsv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if abs(float(r["strength"]) - 0.9) > 1e-9:
                continue
            v = r["variant"]
            n[v] += 1
            claves[v].add((tsv, r["acc"], r["seq"], r["frame"]))
            for m in METRICAS:
                suma[v][m] += float(r[m])

comun = set.intersection(*(claves[v] for _, v in VARIANTES))
print(f"ejemplos comunes a las cinco variantes: {len(comun)}")
print("variante\tn\t" + "\t".join(METRICAS))
for nombre, v in VARIANTES:
    if n[v] != len(comun):
        print(f"[!] {v}: {n[v]} filas, no {len(comun)}: la media no es pareada")
    fila = [f"{suma[v][m] / n[v]:.5f}" for m in METRICAS]
    fila[-1] = f"{100 * suma[v]['CLIP'] / n[v]:.2f}"          # CLIP x100, como en la memoria
    print(f"{nombre}\t{n[v]}\t" + "\t".join(fila))
