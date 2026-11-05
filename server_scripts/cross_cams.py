"""Compara metricas entre CAMARAS exo sobre exactamente los mismos ejemplos.

eval_cnet.py empareja variantes DENTRO de una ejecucion; esto empareja ENTRE ejecuciones.
Un (seq, frame, strength, variante) solo cuenta si existe en TODAS las camaras comparadas, asi
que las diferencias vienen solo de la vista de la que se levanta el prior: mismos frames ego,
mismo objeto, misma mascara.

Uso (servidor):
  python cross_cams.py --tsv cam2=taco_out/eval_cnet_cam2.tsv \
                             cam4=taco_out/eval_cnet_cam22139906.tsv
  # solo una variante:  --variants cnet_da3
"""
import argparse, csv, os
from collections import defaultdict

METRICAS = ["PSNR", "SSIM", "LPIPS", "CLIP"]
FLECHA = {"PSNR": "^", "SSIM": "^", "LPIPS": "v", "CLIP": "^"}


def leer(path):
    """{(seq, frame, strength, variant): {metrica: float}}"""
    d = {}
    with open(path, newline="", encoding="utf-8", errors="replace") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            r = {(k or "").strip(): (v or "").strip() for k, v in r.items()}
            try:
                vals = {m: float(r[m]) for m in METRICAS}
            except (KeyError, ValueError):
                continue
            d[(r["seq"], r["frame"], r["strength"], r["variant"])] = vals
    return d


def media(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def main(a):
    fuentes = {}
    for spec in a.tsv:
        if "=" not in spec:
            raise SystemExit(f"[!] formato esperado etiqueta=ruta, recibido: {spec}")
        etq, path = spec.split("=", 1)
        if not os.path.exists(path):
            raise SystemExit(f"[!] no existe {path}")
        fuentes[etq] = leer(path)
        print(f"  {etq:<12} {path}  ({len(fuentes[etq])} filas)")
    if len(fuentes) < 2:
        raise SystemExit("[!] hacen falta al menos dos --tsv para comparar")

    comunes = set.intersection(*(set(d) for d in fuentes.values()))
    print(f"\nclaves presentes en todas las camaras: {len(comunes)}")

    grupos = defaultdict(list)
    for k in comunes:
        grupos[(k[3], k[2])].append(k)          # (variante, strength)

    for (var, s) in sorted(grupos):
        if a.variants and var not in a.variants:
            continue
        claves = grupos[(var, s)]
        print(f"\n=== {var}  strength {s}   n={len(claves)} (pareado entre camaras)")
        print("  " + f"{'camara':<12}" + "".join(f"{m + FLECHA[m]:>12}" for m in METRICAS))
        base = None
        for etq, d in fuentes.items():
            vals = [media([d[k][m] for k in claves]) for m in METRICAS]
            if base is None:
                base = vals
                extra = ""
            else:
                extra = "   (delta: " + ", ".join(
                    f"{m}{v - b:+.3f}" for m, v, b in zip(METRICAS, vals, base)) + ")"
            print("  " + f"{etq:<12}" + "".join(f"{v:12.3f}" for v in vals) + extra)

    print("\n  delta = respecto a la primera camara indicada. LPIPS mejor bajo; el resto, alto.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsv", nargs="+", required=True, help="etiqueta=ruta (dos o mas)")
    ap.add_argument("--variants", nargs="*", help="filtra variantes (base, cnet_mesh, cnet_da3...)")
    main(ap.parse_args())
