"""Metricas del PRIOR (no del inpainting): mesh vs meshdepth, apartado 5.2 de la memoria.

Mide cuanto se parece cada prior al frame ego REAL en la region del objeto. Responde el objetivo
especifico 1 ("comparar las dos formas de construir el prior") sin pasar por el generador, que es
mas limpio: aisla la calidad del prior del ruido que anade la difusion, y no cuesta GPU de SDXL.

  OJO, esto NO mide cual de los dos priors produce mejor inpainting. Es otra pregunta, y para
  contestarla haria falta el lote completo con --setups mesh. Hay que declararlo en el texto.

REGION DE MEDIDA. Los dos setups no tienen exactamente la misma mascara ego: 'mesh' la saca de
rasterizar las caras (fillPoly de project_mesh) y 'meshdepth' de la huella del raycast. Son casi
iguales, pero no identicas, y eso sesga la comparacion: donde un prior no pinto, la imagen es la
ego original y saca metrica perfecta. Por eso se mide por defecto en la INTERSECCION de las dos
mascaras, que es la unica region donde los dos han pintado de verdad. Se reporta ademas el IoU
entre las dos mascaras para poder decir en la memoria cuanto se parecen.

Metricas y protocolo identicos a eval_cnet.py: se importan de alli, asi que cualquier cambio en
la definicion de una metrica afecta a los dos sitios a la vez y no pueden divergir.

Uso (env tfm):
  python eval_prior.py --examples taco_out/examples_cam2.txt --cam 22070938
  python eval_prior.py --examples ... --setups bench1 bench3lift1 bench6lift1 --tag vistas
"""
import argparse
import csv
import os

import numpy as np
from PIL import Image

import eval_cnet as E          # carga los modelos de metrica una sola vez
from visualization.viz_utils import load, bbox_of

# raiz de salida; export TACO_OUT=... para aislar cada camara en su propio arbol
OUT = os.environ.get("TACO_OUT", "taco_out")


def main(a):
    E.REGION = a.region        # metrics() de eval_cnet lee estas globales
    E.RESIZE = a.resize
    VARIANTS = a.setups
    rows, agg, ious = [], {}, []

    for linea in open(a.examples):
        linea = linea.strip()
        if not linea:
            continue
        acc, seq, obj = linea.split("|")
        for fr in a.frames:
            d = os.path.join(OUT, acc, seq, str(fr))
            ego = load(os.path.join(d, f"ego_{fr}.png"))
            if ego is None:
                continue

            m = {}
            for v in VARIANTS:
                p = os.path.join(d, f"ego_{fr}_{obj}_{v}_mask.png")
                m[v] = np.array(Image.open(p).convert("L")) > 127 if os.path.exists(p) else None
            if any(x is None for x in m.values()):
                print(f"[falta mascara] {acc}/{seq} f{fr}"); continue

            inter = np.logical_and.reduce([m[v] for v in VARIANTS])
            union = np.logical_or.reduce([m[v] for v in VARIANTS])
            iou = inter.sum() / max(union.sum(), 1)
            ious.append(iou)

            # con mascaras identicas (caso bench*) inter == own y da lo mismo
            reg = inter if a.mask == "inter" else m[VARIANTS[-1]]
            bb = bbox_of((reg * 255).astype(np.uint8), pad=E.PAD)
            if bb is None or reg.sum() < 50:
                print(f"[region vacia] {acc}/{seq} f{fr}"); continue
            r3 = reg[..., None]
            egoc = E.crop(ego, bb)
            regc = E.crop(reg, bb)

            got = {}
            for v in VARIANTS:
                p = os.path.join(d, f"ego_{fr}_{obj}_{v}_prior.png")
                pr = load(p)
                if pr is None:
                    print(f"[falta prior] {v}: {p}"); continue
                if pr.shape[:2] != ego.shape[:2]:
                    pr = np.array(Image.fromarray(pr).resize((ego.shape[1], ego.shape[0])))
                # misma region para los dos: fuera de ella ambos son la ego original
                img = np.where(r3, pr, ego)
                P, S, L, C, D = E.metrics(E.crop(img, bb), egoc, regc)
                rows.append([acc, seq, fr, obj, "prior", v, P, S, L, D, C, iou])
                got[v] = (P, S, L, D, C)
                print(f"  {acc[:20]:20s} f{fr} {v:10s} PSNR={P:5.2f} SSIM={S:.3f} "
                      f"LPIPS={L:.3f} DISTS={D:.3f} CLIP={C:.3f}  (IoU mascaras {iou:.3f})")

            if len(got) == len(VARIANTS):
                for v, val in got.items():
                    agg.setdefault(v, []).append(val)

    sufijo = (("" if a.region == "crop" else f"_{a.region}")
              + (f"_r{a.resize}" if a.resize else "")
              + (f"_{a.tag}" if a.tag else "") + (f"_{a.cam}" if a.cam else ""))
    tsv = a.out or os.path.join(OUT, f"eval_prior{sufijo}.tsv")
    with open(tsv, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        # 'strength' va con el valor fijo 'prior' para que stats_cap5.py lo trate como un bloque
        w.writerow(["acc", "seq", "frame", "obj", "strength", "variant",
                    "PSNR", "SSIM", "LPIPS", "DISTS", "CLIP", "mask_iou", "cam"])
        for r in rows:
            w.writerow(r[:6] + [f"{x:.4f}" for x in r[6:]] + [a.cam])

    print(f"\n====== MEDIAS pareadas del PRIOR [region={a.region}, medido en "
          f"{'la interseccion' if a.mask == 'inter' else 'la mascara de ' + VARIANTS[-1]}] ======")
    print(f"{'variant':16s} {'PSNR^':>12s} {'SSIM^':>13s} {'LPIPS v':>13s} "
          f"{'DISTS v':>13s} {'CLIP^':>13s}  (n)")
    for v in VARIANTS:
        x = np.array(agg.get(v, []))
        if not len(x):
            continue
        print(f"{v:16s} {x[:,0].mean():6.2f}+-{x[:,0].std():4.2f} "
              f"{x[:,1].mean():7.3f}+-{x[:,1].std():5.3f} {x[:,2].mean():7.3f}+-{x[:,2].std():5.3f} "
              f"{np.nanmean(x[:,3]):7.3f}+-{np.nanstd(x[:,3]):5.3f} "
              f"{np.nanmean(x[:,4]):7.3f}+-{np.nanstd(x[:,4]):5.3f}  ({len(x)})")
    if ious:
        print(f"\nacuerdo entre las dos mascaras ego: IoU medio {np.mean(ious):.3f} "
              f"(min {np.min(ious):.3f}, n={len(ious)})")
    print(f"\nTABLA -> {tsv}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--examples", default=os.path.join(OUT, "examples_ok.txt"))
    ap.add_argument("--frames", type=int, nargs="+", default=[15, 45, 75, 105])
    ap.add_argument("--region", choices=["crop", "object"], default="crop",
                    help="igual que en eval_cnet: crop = bbox+PAD, object = solo la mascara")
    ap.add_argument("--setups", nargs="+", default=["mesh", "meshdepth"],
                    help="setups a comparar; lee ego_<F>_<obj>_<setup>_{mask,prior}.png")
    ap.add_argument("--mask", choices=["inter", "own"], default="inter",
                    help="donde se mide: interseccion de todas las mascaras (justo) o la del "
                         "ultimo setup (solo si son identicas)")
    ap.add_argument("--tag", default="", help="sufijo extra para el nombre del TSV")
    ap.add_argument("--cam", default="", help="camara exo: columna del tsv y sufijo del nombre")
    ap.add_argument("--resize", type=int, default=256,
                    help="lleva el recorte a NxN antes de medir (def. 256, protocolo Ego-Exo4D); "
                         "0 = resolucion nativa del recorte")
    ap.add_argument("--out", default="")
    main(ap.parse_args())
