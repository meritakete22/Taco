"""Sanity check de la mascara ego contra SAM3 (TACO no trae GT ego).

Valida la mascara proyectada de la malla (project_mesh) comparandola con una segmentacion
INDEPENDIENTE de SAM3 sobre el RGB ego: prompt 'box' (bbox de la proyeccion, mide extension) y
'text' (concepto, p.ej. "bowl"). IoU alto = la proyeccion ego cae sobre el objeto real.

In:  ego_<frame>_<obj>_mask.png (mascara malla canonica, de project_mesh/batch_mesh) + RGB ego.
Out: ego_<frame>_<obj>_sam_sanity.png + sam_sanity_<obj>_f<a>-<b>.json.
Uso (tfm): python validation/sanity_sam_ego.py --start 10 --step 5 --count 10 --text bowl
"""
import os
import json
import argparse
import numpy as np
import cv2
import torch
from PIL import Image
from transformers import Sam3Model, Sam3Processor

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # raiz del repo (script en subcarpeta)
import taco_io
from project_mesh_taco import draw_label, OUT

SAM3_DIR = os.environ.get("SAM3_DIR", r"C:\Users\Luis\Documents\TFM\Sam3")


def iou(a, b):
    a = a > 0; b = b > 0
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum()) / float(u) if u else 0.0


def to_half_inputs(inputs):
    for k in ("pixel_values", "input_boxes"):
        if k in inputs and inputs[k].is_floating_point():
            inputs[k] = inputs[k].half()
    return inputs


def sam_box(proc, model, dev, pil, box, H, W):
    """SAM3 con exemplar box -> (mask bool HxW, score) de la mejor instancia, o (None,0)."""
    inputs = proc(images=pil, input_boxes=[[box]], input_boxes_labels=[[1]],
                  return_tensors="pt").to(dev)
    with torch.no_grad():
        out = model(**to_half_inputs(inputs))
    res = proc.post_process_instance_segmentation(out, threshold=0.3, mask_threshold=0.5,
                                                  target_sizes=[(H, W)])[0]
    masks = np.asarray(res["masks"].cpu()) > 0
    if len(masks) == 0:
        return None, 0.0
    sc = np.asarray(res["scores"].cpu())
    i = int(np.argmax(sc))
    return masks[i], float(sc[i])


def sam_text(proc, model, dev, pil, text, proj, H, W):
    """SAM3 con texto -> entre instancias detectadas, la de mayor IoU con la proyeccion."""
    inputs = proc(images=pil, text=text, return_tensors="pt").to(dev)
    with torch.no_grad():
        out = model(**to_half_inputs(inputs))
    res = proc.post_process_instance_segmentation(out, threshold=0.3, mask_threshold=0.5,
                                                  target_sizes=[(H, W)])[0]
    masks = np.asarray(res["masks"].cpu()) > 0
    if len(masks) == 0:
        return None, 0.0, 0
    ious = [iou(m, proj) for m in masks]
    i = int(np.argmax(ious))
    return masks[i], float(ious[i]), len(masks)


def main(acc, seq, cam, obj, frames, text, base=taco_io.BASE_DEFAULT):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    proc = Sam3Processor.from_pretrained(SAM3_DIR)
    model = Sam3Model.from_pretrained(SAM3_DIR, dtype=torch.float16).to(dev).eval()
    print(f"[SAM3] cargado en {dev}")

    vid = taco_io.paths(acc, seq, base)["ego_video"]
    results = []
    for fr in frames:
        out_dir = os.path.join(OUT, seq, str(fr))
        mpng = os.path.join(out_dir, f"ego_{fr}_{obj}_mask.png")
        if not os.path.exists(mpng):
            print(f"[frame {fr}] FALTA {mpng} -> ejecuta project_mesh_taco antes. Salto.")
            continue
        proj = np.array(Image.open(mpng).convert("L")) > 127
        if proj.sum() == 0:
            print(f"[frame {fr}] proyeccion vacia, salto.")
            continue

        img = taco_io.read_frame(vid, fr, rgb=True)
        H, W = img.shape[:2]
        pil = Image.fromarray(img)
        ys, xs = np.where(proj)
        box = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]

        m_box, sc_box = sam_box(proc, model, dev, pil, box, H, W)
        iou_box = iou(m_box, proj) if m_box is not None else 0.0

        iou_txt, n_txt, m_txt = 0.0, 0, None
        if text:
            m_txt, iou_txt, n_txt = sam_text(proc, model, dev, pil, text, proj, H, W)

        print(f"[frame {fr}] box: IoU={iou_box:.4f} (score {sc_box:.3f})  "
              f"text('{text}'): IoU={iou_txt:.4f} ({n_txt} inst)")

        # ---------- viz: proj (verde relleno) + SAM box (contorno amarillo) ----------
        viz = img.copy()
        g = np.zeros_like(viz); g[:, :, 1] = 255
        viz = np.where(proj[..., None], (0.5 * viz + 0.5 * g).astype(np.uint8), viz)
        if m_box is not None:
            cnts, _ = cv2.findContours(m_box.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(viz, cnts, -1, (255, 255, 0), 3)
        draw_label(viz, f"frame {fr}  SAM box IoU {iou_box:.3f}  text IoU {iou_txt:.3f}")
        Image.fromarray(viz).save(os.path.join(out_dir, f"ego_{fr}_{obj}_sam_sanity.png"))

        results.append({
            "frame": int(fr), "iou_sam_box": iou_box, "sam_box_score": float(sc_box),
            "iou_sam_text": iou_txt, "n_text_instances": int(n_txt),
            "proj_px": int(proj.sum()),
        })

    if not results:
        print("sin resultados.")
        return

    ib = [r["iou_sam_box"] for r in results]
    it = [r["iou_sam_text"] for r in results]
    summary = {
        "n": len(results), "text": text,
        "mean_iou_sam_box": sum(ib) / len(ib),
        "mean_iou_sam_text": sum(it) / len(it),
    }
    payload = {"acc": acc, "seq": seq, "obj": obj, "summary": summary, "results": results}
    fr0, fr1 = results[0]["frame"], results[-1]["frame"]
    out_json = os.path.join(OUT, seq, f"sam_sanity_{obj}_f{fr0}-{fr1}.json")
    with open(out_json, "w") as fh:
        json.dump(payload, fh, indent=2)

    print("\n================ SANITY SAM3 (ego) ================")
    for r in results:
        print(f"  frame {r['frame']:>3}  box IoU={r['iou_sam_box']:.4f}  text IoU={r['iou_sam_text']:.4f}")
    print(f"  mean box IoU = {summary['mean_iou_sam_box']:.4f}   "
          f"mean text IoU = {summary['mean_iou_sam_text']:.4f}")
    print(f"\n[OK] JSON -> {out_json}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--acc", default="(brush, brush, bowl)")
    ap.add_argument("--seq", default="20230919_036")
    ap.add_argument("--cam", default="21218078")
    ap.add_argument("--obj", default="target_024")
    ap.add_argument("--text", default="bowl", help="concepto SAM3 (vacio para desactivar)")
    ap.add_argument("--frames", type=int, nargs="*", help="lista explicita de frames")
    ap.add_argument("--start", type=int, default=10)
    ap.add_argument("--step", type=int, default=5)
    ap.add_argument("--count", type=int, default=10)
    a = ap.parse_args()
    frames = a.frames if a.frames else [a.start + i * a.step for i in range(a.count)]
    main(a.acc, a.seq, a.cam, a.obj, frames, a.text or "")
