"""Exporta los recortes de la figura del apartado 5.2: que aporta el prior.

La figura compara, sobre el MISMO frame, los dos lienzos de partida (el prior, y el void que es
la ego con el objeto en negro), los dos resultados que salen de ellos, y el frame ego real. Es
el contraste limpio del capitulo: void y base salen del mismo script, la misma llamada y la
misma semilla, y solo cambia el lienzo de partida.

LOS CASOS NO SE ELIGEN A MANO. Se ordenan los ejemplos por la mejora de LPIPS que aporta el prior
(void - base) y se cogen tres cuantiles, por defecto el 25, el 50 y el 75. Asi la figura ensena el
rango real y en el pie se puede decir de donde sale cada columna, en vez de escoger el caso bonito.

Recorta con la MISMA bbox con la que se midio (mascara meshdepth + PAD) y COMPOSITA los resultados
sobre la ego con la mascara, igual que eval_cnet.py, para que lo que se ve sea lo que se midio.

Solo lee; escribe unicamente en --outdir.

Uso (env tfm, DESDE LA RAIZ del repo):
    TACO_OUT=$PWD/taco_out_22139908_d20231020 "$TACO_PY_TFM" server_scripts/export_fig_52.py \\
        --tsv taco_out_22139908_d20231020/eval_cnet_r256_void_22139908.tsv

    # otro strength, mas casos, otra carpeta
    ... --strength 0.9 --quantiles 0.1 0.5 0.9 --outdir mi_carpeta
"""
import argparse
import csv
import os
import sys
from collections import defaultdict

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from visualization.viz_utils import load, bbox_of   # noqa: E402

OUT = os.environ.get("TACO_OUT", "taco_out")
G = "7.5"
PAD = 20
SIN_CNET = {"base": "withprior", "void": "negro"}   # igual que en eval_cnet.py


def ruta(acc, seq, fr, variante, s):
    return os.path.join(OUT, "results_cnet_base", acc, seq, f"frame_{fr}", "meshdepth",
                        f"result_meshdepth_{SIN_CNET[variante]}_{G}_{s}.png")


def target_cat(acc):
    """El tercer elemento del triplete del nombre de la carpeta es el objeto objetivo."""
    try:
        return acc.strip("()").split(",")[-1].strip().replace(" ", "_")
    except Exception:
        return "obj"


def mejoras(tsv, strength):
    """(acc,seq,frame,obj) -> LPIPS(void) - LPIPS(base). Solo los ejemplos con las dos."""
    por_caso = defaultdict(dict)
    with open(tsv) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if r["strength"] != strength or r["variant"] not in ("void", "base"):
                continue
            k = (r["acc"], r["seq"], r["frame"], r["obj"])
            por_caso[k][r["variant"]] = float(r["LPIPS"])
    return {k: v["void"] - v["base"] for k, v in por_caso.items() if len(v) == 2}


def export_caso(acc, seq, fr, obj, s, dst):
    d = os.path.join(OUT, acc, seq, str(fr))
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
    # el LIENZO void: la ego con la region del objeto en negro, que es lo que recibe el generador
    # cuando no hay prior. No es lo mismo que void.png, que es el RESULTADO de partir de el.
    Image.fromarray(np.where(m3, 0, ego).astype(np.uint8)[y0:y1, x0:x1]).save(
        os.path.join(dst, "void_canvas.png"))

    prior = load(os.path.join(d, f"ego_{fr}_{obj}_meshdepth_prior.png"))
    if prior is not None:
        Image.fromarray(prior[y0:y1, x0:x1]).save(os.path.join(dst, "prior.png"))

    faltan = []
    for v in ("void", "base"):
        img = load(ruta(acc, seq, fr, v, s))
        if img is None:
            faltan.append(ruta(acc, seq, fr, v, s))
            continue
        if img.shape[:2] != ego.shape[:2]:
            img = np.array(Image.fromarray(img).resize((ego.shape[1], ego.shape[0])))
        img = np.where(m3, img, ego)          # compositado, igual que en la medida
        Image.fromarray(img[y0:y1, x0:x1]).save(os.path.join(dst, f"{v}.png"))
    for p in faltan:
        print(f"  [FALTA] {p}")
    return not faltan


def main(a):
    d = mejoras(a.tsv, a.strength)
    if not d:
        sys.exit(f"sin ejemplos con void y base a strength {a.strength} en {a.tsv}")
    orden = sorted(d.items(), key=lambda kv: kv[1])
    vals = np.array([v for _, v in orden])
    print(f"{len(orden)} ejemplos pareados  |  mejora de LPIPS del prior: "
          f"media {vals.mean():+.4f}, mediana {np.median(vals):+.4f}, "
          f"peor {vals.min():+.4f}, mejor {vals.max():+.4f}")
    print(f"el prior mejora en el {100.0 * (vals > 0).mean():.1f}% de los ejemplos\n")

    for q in a.quantiles:
        i = min(int(round(q * (len(orden) - 1))), len(orden) - 1)
        (acc, seq, fr, obj), mejora = orden[i]
        etiqueta = f"q{int(round(q * 100)):02d}"
        dst = os.path.join(a.outdir, f"{etiqueta}_{target_cat(acc)}")
        print(f"[{etiqueta}] {acc}/{seq} f{fr}  mejora LPIPS = {mejora:+.4f}")
        ok = export_caso(acc, seq, int(fr), obj, a.strength, dst)
        with open(os.path.join(dst, "info.txt"), "w") as fh:
            fh.write(f"acc={acc}\nseq={seq}\nframe={fr}\nobj={obj}\nstrength={a.strength}\n"
                     f"target={target_cat(acc)}\nquantile={q}\ndelta_lpips={mejora:.4f}\n"
                     f"n_pareados={len(orden)}\ncompleto={ok}\n")

    print(f"\nlisto -> {a.outdir}   (comprime esa carpeta y bajatela)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsv", required=True, help="tsv de metricas que contenga void y base")
    ap.add_argument("--strength", default="0.6")
    ap.add_argument("--quantiles", type=float, nargs="+", default=[0.25, 0.5, 0.75],
                    help="cuantiles de la mejora del prior de los que sacar los casos")
    ap.add_argument("--outdir", default=os.path.join(OUT, "figs_52"))
    main(ap.parse_args())
