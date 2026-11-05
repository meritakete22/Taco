"""Visualiza el diagnostico SAM de un frame: proyeccion de la malla (verde) vs SAM (contorno
amarillo), en EGO y EXO lado a lado. Es la imagen del "juez independiente" para los casos malos.

Lee del diag los ficheros ya generados (mascaras/frames en taco_out/<acc>/<seq>/<F>/) y corre
SAM-texto en ambas vistas. Guarda en taco_out/reunion_diag/diag_<seq>_f<F>_<veredicto>.png.

Entorno: tfm (Sam3). Env: SAM3_DIR, TACO_DATASET.
Uso:
  python diag_viz.py --acc "(cut, knife, bowl)" --seq 20231020_254 --frame 15 \
      --obj target_022 [--tag EXO_CALIB_MALA]
"""
import argparse, os, sys
import numpy as np, torch, cv2
from PIL import Image
from transformers import Sam3Model, Sam3Processor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import taco_io

# raiz de salida; export TACO_OUT=... para aislar cada camara en su propio arbol
OUT = os.environ.get("TACO_OUT", "taco_out")
SAM3_DIR = os.environ.get("SAM3_DIR", "/mnt/HHD8TB/shared_HHD/datasets_luis/Sam3")
CAM = os.environ.get("CAM", "21218078")


def iou(a, b):
    a = a > 0; b = b > 0; u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum()) / float(u) if u else 0.0


def half(inp):
    for k in ("pixel_values", "input_boxes"):
        if k in inp and inp[k].is_floating_point():
            inp[k] = inp[k].half()
    return inp


def sam_text(proc, model, dev, img, text, proj):
    H, W = img.shape[:2]
    inputs = proc(images=Image.fromarray(img), text=text, return_tensors="pt").to(dev)
    with torch.no_grad():
        out = model(**half(inputs))
    res = proc.post_process_instance_segmentation(out, threshold=0.15, mask_threshold=0.5,
                                                  target_sizes=[(H, W)])[0]
    masks = np.asarray(res["masks"].cpu()) > 0
    if len(masks) == 0:
        return None
    return masks[int(np.argmax([iou(m, proj) for m in masks]))]


def panel(img, proj, sam, title):
    """proyeccion en verde translucido + contorno SAM amarillo grueso + barra de titulo."""
    viz = img.copy()
    g = np.zeros_like(viz); g[:, :, 1] = 255
    viz = np.where(proj[..., None], (0.45 * viz + 0.55 * g).astype(np.uint8), viz)
    contain = 0.0
    if sam is not None:
        cnts, _ = cv2.findContours(sam.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(viz, cnts, -1, (255, 255, 0), 6)
        contain = float((sam & proj).sum()) / max(float(sam.sum()), 1)
    bar = np.zeros((60, viz.shape[1], 3), np.uint8)
    cv2.putText(bar, f"{title}  contain={contain:.2f}" + ("  (SAM no detecta)" if sam is None else ""),
                (12, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3, cv2.LINE_AA)
    return np.vstack([bar, viz]), contain


def main(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    proc = Sam3Processor.from_pretrained(SAM3_DIR)
    model = Sam3Model.from_pretrained(SAM3_DIR, dtype=torch.float16).to(dev).eval()
    d = os.path.join(OUT, a.acc, a.seq, str(a.frame))
    text = [p.strip() for p in a.acc.strip("()").split(",")][-1]

    # EGO: frame + mascara ego proyectada
    ego = np.array(Image.open(os.path.join(d, f"ego_{a.frame}.png")).convert("RGB"))
    proj_e = np.array(Image.open(os.path.join(d, f"ego_{a.frame}_{a.obj}_mask.png")).convert("L")) > 127
    sam_e = sam_text(proc, model, dev, ego, text, proj_e)
    pe, ce = panel(ego, proj_e, sam_e, f"EGO  proyeccion(verde) vs SAM '{text}'(amarillo)")

    # EXO: frame + silueta de la malla
    exo = np.array(Image.open(os.path.join(d, f"exo_{CAM}_{a.frame}.png")).convert("RGB"))
    proj_x = np.array(Image.open(os.path.join(d, f"exo_{CAM}_{a.frame}_{a.obj}_meshmask.png")).convert("L")) > 127
    sam_x = sam_text(proc, model, dev, exo, text, proj_x)
    px, cx = panel(exo, proj_x, sam_x, f"EXO  malla(verde) vs SAM '{text}'(amarillo)")

    # apilar (mismo ancho)
    w = max(pe.shape[1], px.shape[1])
    pe = np.pad(pe, ((0, 0), (0, w - pe.shape[1]), (0, 0)))
    px = np.pad(px, ((0, 0), (0, w - px.shape[1]), (0, 0)))
    grid = np.vstack([pe, np.zeros((8, w, 3), np.uint8), px])

    os.makedirs(os.path.join(OUT, "reunion_diag"), exist_ok=True)
    tag = f"_{a.tag}" if a.tag else ""
    out = os.path.join(OUT, "reunion_diag", f"diag_{a.seq}_f{a.frame}{tag}.png")
    Image.fromarray(grid).save(out)
    print(f"[OK] {out}  contain_ego={ce:.2f} contain_exo={cx:.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--acc", required=True); ap.add_argument("--seq", required=True)
    ap.add_argument("--frame", type=int, required=True); ap.add_argument("--obj", required=True)
    ap.add_argument("--tag", default="", help="sufijo para el nombre (p.ej. el veredicto)")
    main(ap.parse_args())
