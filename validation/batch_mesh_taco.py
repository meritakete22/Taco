"""Lote de project_mesh: corre varios frames y valida el IoU exo de la mascara malla.

Util para comprobar la calidad de la mascara de la malla (un lado de la comparacion) a lo largo
de una secuencia. Cada imagen lleva su IoU dibujado (lo hace project_mesh.main).

In:  --start/--step/--count + --obj.
Out: imagenes mesh_iou por frame + taco_out/<seq>/mesh_batch_<obj>_f<a>-<b>.json.
Uso (da3): python validation/batch_mesh_taco.py --start 10 --step 5 --count 10 --obj target_024
"""
import os
import json
import argparse

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # raiz del repo (script en subcarpeta)
import taco_io
import project_mesh_taco as pm


def main(acc, seq, cam, label, obj, start, step, count, base=taco_io.BASE_DEFAULT):
    frames = [start + i * step for i in range(count)]
    print(f"[lote] frames = {frames}")

    results = []
    for fr in frames:
        print(f"\n========== frame {fr} ==========")
        r = pm.main(acc, seq, cam, fr, label, obj, base=base)
        results.append(r)

    ious = [r["iou_exo"] for r in results]
    summary = {
        "n": len(results),
        "mean_iou_exo": sum(ious) / len(ious) if ious else 0.0,
        "min_iou_exo": min(ious) if ious else 0.0,
        "max_iou_exo": max(ious) if ious else 0.0,
    }

    payload = {
        "acc": acc, "seq": seq, "cam": cam, "obj": obj, "label": label,
        "frames": frames,
        "summary": summary,
        "results": results,
    }

    out_json = os.path.join(pm.OUT, seq, f"mesh_batch_{obj}_f{frames[0]}-{frames[-1]}.json")
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w") as fh:
        json.dump(payload, fh, indent=2)

    print("\n================ RESUMEN ================")
    for r in results:
        print(f"  frame {r['frame']:>3}  IoU={r['iou_exo']:.4f}  ratio={r['ratio']:.3f}  ego={r['ego_pct']:.2f}%")
    print(f"  mean IoU = {summary['mean_iou_exo']:.4f}  "
          f"[min {summary['min_iou_exo']:.4f}, max {summary['max_iou_exo']:.4f}]")
    print(f"\n[OK] JSON -> {out_json}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--acc", default="(brush, brush, bowl)")
    ap.add_argument("--seq", default="20230919_036")
    ap.add_argument("--cam", default="21218078")
    ap.add_argument("--label", type=int, default=4)
    ap.add_argument("--obj", default="target_024")
    ap.add_argument("--start", type=int, default=10)
    ap.add_argument("--step", type=int, default=5)
    ap.add_argument("--count", type=int, default=10)
    a = ap.parse_args()
    main(a.acc, a.seq, a.cam, a.label, a.obj, a.start, a.step, a.count)
