"""Relaciona la precision de la proyeccion exo (IoU) con la calidad del inpainting (LPIPS).

Contrasta la hipotesis "un prior mejor alineado da un resultado mejor" sobre cientos de pares
(seq, frame) en lugar de sobre unas pocas medias por camara. Cruza el diagnostico geometrico con
el tsv de metricas y da la correlacion de Pearson mas las medias por tramos de IoU.

Uso (servidor):
  python iou_vs_quality.py --geo taco_out/diag_align_cam22139906_20231020.tsv \
      --eval taco_out/eval_cnet_cam22139906.tsv --variant base --strength 0.6
  # comparar el efecto con y sin ControlNet:  --variant cnet_da3
"""
import argparse, csv

TRAMOS = [(0.0, 0.4), (0.4, 0.6), (0.6, 0.75), (0.75, 0.85), (0.85, 1.01)]


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def pearson(xs, ys):
    n = len(xs)
    if n < 3:
        return float("nan")
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    return sxy / (sxx * syy) ** 0.5 if sxx and syy else float("nan")


def main(a):
    iou = {}
    for r in csv.DictReader(open(a.geo, newline="", encoding="utf-8", errors="replace"),
                            delimiter="\t"):
        v = num((r.get("iou_exo") or "").strip())
        if v is not None:
            iou[((r["seq"] or "").strip(), (r["frame"] or "").strip())] = v

    pares = []
    for r in csv.DictReader(open(a.eval, newline="", encoding="utf-8", errors="replace"),
                            delimiter="\t"):
        r = {(k or "").strip(): (v or "").strip() for k, v in r.items()}
        if r.get("variant") != a.variant or r.get("strength") != a.strength:
            continue
        k, m = (r["seq"], r["frame"]), num(r.get(a.metric))
        if k in iou and m is not None:
            pares.append((iou[k], m))

    if not pares:
        raise SystemExit("[!] sin pares: revisa --variant / --strength / los ficheros")
    xs, ys = zip(*pares)
    print(f"variante {a.variant}  strength {a.strength}  metrica {a.metric}  n={len(pares)}")
    print(f"correlacion de Pearson IoU vs {a.metric}: {pearson(list(xs), list(ys)):+.3f}"
          f"   (negativa = mejor proyeccion -> mejor resultado, si la metrica es LPIPS)\n")
    print(f"  {'tramo de IoU':<16} {'n':>5} {'IoU medio':>10} {a.metric + ' medio':>14}")
    for lo, hi in TRAMOS:
        sel = [(x, y) for x, y in pares if lo <= x < hi]
        if not sel:
            continue
        mx = sum(x for x, _ in sel) / len(sel)
        my = sum(y for _, y in sel) / len(sel)
        print(f"  [{lo:.2f}, {hi:.2f})     {len(sel):>5} {mx:>10.3f} {my:>14.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--geo", required=True, help="tsv de diag_day (lleva iou_exo)")
    ap.add_argument("--eval", required=True, help="tsv de eval_cnet")
    ap.add_argument("--variant", default="base")
    ap.add_argument("--strength", default="0.6")
    ap.add_argument("--metric", default="LPIPS", choices=["LPIPS", "PSNR", "SSIM", "CLIP"])
    main(ap.parse_args())
