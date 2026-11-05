"""Cruza el diagnostico geometrico con el de SAM y separa fallos reales de artefactos del juez.

El check SAM-exo tiene un modo de fallo propio: si la camara es un plano general con varios
objetos de la misma categoria, el prompt de texto se engancha a otra instancia y contain_exo se
desploma aunque la malla caiga bien. Se distingue por la firma:
    IoU alto  +  contain_exo ~0   ->  ARTEFACTO del juez (la proyeccion es correcta)
    IoU bajo  +  contain_exo ~0   ->  fallo REAL de calibracion/pose exo

Uso (servidor):
  python cross_diag.py --day 20231020 --cams 21218078 22070938 22139905 22139906
"""
import argparse, csv, os

# raiz de salida; export TACO_OUT=... para aislar cada camara en su propio arbol
OUT = os.environ.get("TACO_OUT", "taco_out")


def leer(path, clave_cols, campos):
    """Lee un tsv (limpiando \r) -> {clave: {campo: valor}}. None si no existe."""
    if not os.path.exists(path):
        return None
    d = {}
    with open(path, newline="", encoding="utf-8", errors="replace") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            r = {(k or "").strip(): (v or "").strip() for k, v in r.items()}
            d[tuple(r[c] for c in clave_cols)] = {c: r.get(c, "") for c in campos}
    return d


def num(x, defecto=None):
    try:
        return float(x)
    except (TypeError, ValueError):
        return defecto


def main(a):
    print(f"dia {a.day}   umbral de IoU para considerar la proyeccion correcta: {a.iou_ok}\n")
    print(f"  {'camara':<11} {'IoU medio':>9} {'<0.4':>6} {'0.4-0.6':>8} {'>=0.6':>7} "
          f"{'CALIB_MALA':>11} {'artefacto':>10} {'real':>6} {'sin cruce':>10}")
    for cam in a.cams:
        geo = leer(os.path.join(OUT, f"diag_align_cam{cam}_{a.day}.tsv"),
                   ["seq", "frame"], ["iou_exo", "recall"])
        sam_path = os.path.join(OUT, f"diag_ego_sam_cam{cam}_{a.day}.tsv")
        sam = leer(sam_path, ["seq", "frame"], ["veredicto", "contain_exo"])
        if geo is None or sam is None:
            print(f"  {cam:<11} falta {'geo' if geo is None else 'sam'}")
            continue

        ious = [v for v in (num(r["iou_exo"]) for r in geo.values()) if v is not None]
        bajo = sum(1 for v in ious if v < 0.4)
        medio = sum(1 for v in ious if 0.4 <= v < 0.6)
        alto = len(ious) - bajo - medio
        media = sum(ious) / len(ious) if ious else 0.0

        mala = [k for k, r in sam.items() if r["veredicto"].startswith("EXO_CALIB_MALA")]
        art = sin = 0
        for k in mala:
            v = num(geo.get(k, {}).get("iou_exo"))
            if v is None:
                sin += 1
            elif v >= a.iou_ok:
                art += 1
        print(f"  {cam:<11} {media:9.3f} {bajo:6d} {medio:8d} {alto:7d} "
              f"{len(mala):11d} {art:10d} {len(mala)-art-sin:6d} {sin:10d}")

    print("\n  artefacto = marcado EXO_CALIB_MALA pero con IoU alto -> falla el juez, no la camara")
    print("  real      = marcado EXO_CALIB_MALA y ademas IoU bajo  -> las dos senales coinciden")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", default="20231020")
    ap.add_argument("--cams", nargs="+", required=True)
    ap.add_argument("--iou-ok", type=float, default=0.6, dest="iou_ok")
    main(ap.parse_args())
