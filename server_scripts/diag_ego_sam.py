"""Veredicto por (acc,seq,frame) cruzando la proyeccion de la malla con SAM3 en EGO y en EXO.

EGO (no hay GT): SAM-texto (categoria del acc) vs mascara ego proyectada; `contain` separa
oclusion (SAM dentro de la proyeccion) de desplazamiento (SAM en otro sitio). Fallback a
prompt de caja si el texto no devuelve nada.
EXO (nuevo): SAM-texto sobre la imagen exo vs la silueta de la malla exo (meshmask). Detecta la
calib exo mala tipo cut-20231020, que el IoU vs GT NO detecta (la GT se renderiza con la misma
calib mala y se desplazan juntas; SAM es independiente).

Lee taco_out/diag_align.tsv (de diag_align.py). Escribe taco_out/diag_ego_sam.tsv.
Entorno: tfm (Sam3Model). Env: SAM3_DIR, TACO_DATASET.
"""
import argparse, csv, os, sys, math
import numpy as np, torch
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


def _post(proc, out, H, W, thr):
    res = proc.post_process_instance_segmentation(out, threshold=thr, mask_threshold=0.5,
                                                  target_sizes=[(H, W)])[0]
    return np.asarray(res["masks"].cpu()) > 0, np.asarray(res["scores"].cpu())


def sam_text(proc, model, dev, pil, text, proj, H, W):
    inputs = proc(images=pil, text=text, return_tensors="pt").to(dev)
    with torch.no_grad():
        out = model(**half(inputs))
    masks, _ = _post(proc, out, H, W, 0.15)
    if len(masks) == 0:
        return None
    return masks[int(np.argmax([iou(m, proj) for m in masks]))]


def sam_box(proc, model, dev, pil, box, H, W):
    inputs = proc(images=pil, input_boxes=[[box]], input_boxes_labels=[[1]], return_tensors="pt").to(dev)
    with torch.no_grad():
        out = model(**half(inputs))
    masks, sc = _post(proc, out, H, W, 0.3)
    if len(masks) == 0:
        return None
    return masks[int(np.argmax(sc))]


def centroid(m):
    ys, xs = np.where(m)
    return (xs.mean(), ys.mean()) if xs.size else (None, None)


def stats(m, proj):
    """(iou, contain, cdist) de la mascara SAM m contra la proyeccion proj."""
    isam = iou(m, proj)
    contain = float((m & proj).sum()) / float(m.sum()) if m.sum() else 0.0
    (cxg, cyg), (cxp, cyp) = centroid(proj), centroid(m)
    cdist = math.hypot(cxp - cxg, cyp - cyg) / math.sqrt(max(proj.sum(), 1))
    return isam, contain, cdist


def target_text(acc):
    parts = [p.strip() for p in acc.strip("()").split(",")]
    return parts[-1] if parts else ""


def main(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    proc = Sam3Processor.from_pretrained(SAM3_DIR)
    model = Sam3Model.from_pretrained(SAM3_DIR, dtype=torch.float16).to(dev).eval()
    print(f"[SAM3] {dev}  dir={SAM3_DIR}")
    rows = list(csv.DictReader(open(a.in_tsv), delimiter="\t"))
    if a.limit:
        rows = rows[:a.limit]
    fh = open(a.out_tsv, "w", newline="")
    w = csv.writer(fh, delimiter="\t")
    w.writerow(["acc", "seq", "obj", "frame", "recall_exo", "iou_sam", "contain", "cdist",
                "metodo", "contain_exo", "veredicto"])
    res = []
    for r in rows:
        acc, seq, obj, F = r["acc"], r["seq"], r["obj"], r["frame"]
        rec = r.get("recall", "NA")
        recall = float(rec) if rec not in ("NA", "") else None
        d = os.path.join(OUT, acc, seq, F)
        mpng = os.path.join(d, f"ego_{F}_{obj}_mask.png")
        if not os.path.exists(mpng):
            continue
        proj = np.array(Image.open(mpng).convert("L")) > 127
        if proj.sum() == 0:
            continue
        text = target_text(acc)

        # ---------- EGO ----------
        vid = taco_io.paths(acc, seq, taco_io.BASE_DEFAULT)["ego_video"]
        img = taco_io.read_frame(vid, int(F), rgb=True)
        H, W = img.shape[:2]
        pil = Image.fromarray(img)
        m = sam_text(proc, model, dev, pil, text, proj, H, W)
        method = "text"
        if m is None:
            ys, xs = np.where(proj)
            m = sam_box(proc, model, dev, pil, [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())], H, W)
            method = "box" if m is not None else "none"
        isam, contain, cdist = stats(m, proj) if m is not None else (0.0, 0.0, 9.99)

        # ---------- EXO (calib check, independiente de la GT) ----------
        contain_exo = float("nan")
        exo_png = os.path.join(d, f"exo_{CAM}_{F}.png")
        mm_png = os.path.join(d, f"exo_{CAM}_{F}_{obj}_meshmask.png")
        if os.path.exists(exo_png) and os.path.exists(mm_png):
            exo = np.array(Image.open(exo_png).convert("RGB"))
            meshm = np.array(Image.open(mm_png).convert("L")) > 127
            if meshm.sum() > 0:
                me = sam_text(proc, model, dev, Image.fromarray(exo), text, meshm, *exo.shape[:2])
                if me is not None:
                    _, contain_exo, _ = stats(me, meshm)

        # ---------- veredicto ----------
        if recall is None or recall < 0.50:            ver = "EXO/POSE_MALA"
        elif not math.isnan(contain_exo) and contain_exo < 0.30:
            ver = "EXO_CALIB_MALA"                     # SAM exo no cae en la meshmask (tipo cut-20231020)
        elif method == "none":                         ver = "SAM_NULO"
        elif contain >= 0.60:                          ver = "OK" if isam >= 0.55 else "OCLUIDO"
        elif contain < 0.30 or cdist > 0.40:           ver = "EGO_DESPLAZADA"
        else:                                          ver = "DUDOSO"
        rs = f"{recall:.3f}" if recall is not None else "NA"
        ce = f"{contain_exo:.3f}" if not math.isnan(contain_exo) else "NA"
        w.writerow([acc, seq, obj, F, rs, f"{isam:.3f}", f"{contain:.3f}", f"{cdist:.3f}", method, ce, ver])
        res.append(ver)
        print(f"  {acc[:24]:24s} f{F:>3} rec={rs} sam={isam:.2f} cont={contain:.2f} contExo={ce} [{method}] {ver}")
        fh.flush()
    fh.close()
    from collections import Counter
    print("\nveredictos:", dict(Counter(res)))
    print(f"TABLA -> {a.out_tsv}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--in", dest="in_tsv", default=os.path.join(OUT, "diag_align.tsv"),
                    help="tsv de entrada (acc,seq,obj,frame,recall)")
    ap.add_argument("--out", dest="out_tsv", default=os.path.join(OUT, "diag_ego_sam.tsv"),
                    help="tsv de salida (usa otro nombre para no pisar el diag existente)")
    main(ap.parse_args())
