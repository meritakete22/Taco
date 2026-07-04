"""Metricas de calidad del inpainting (region del objeto) vs ego original.

Para cada ejemplo y strength compara 3 variantes contra la ego original, recortando a la bbox
de la mascara meshdepth:  base (sin ControlNet) | cnet_mesh (depth GT) | cnet_da3 (depth estimada).
Metricas: LPIPS (perceptual, menor=mejor), SSIM (estructura), PSNR (pixel), CLIP-sim (semantica).

Requiere (env tfm):  pip install torchmetrics lpips
Salida: taco_out/eval_cnet.tsv + resumen por variante.
Uso:  python eval_cnet.py            (edita EXAMPLES / STRENGTHS / G abajo)
"""
import os, csv
import numpy as np, torch
from PIL import Image

OUT = "taco_out"
G = "7.5"
STRENGTHS = ["0.6", "0.9"]
PAD = 20
# "acc", "seq", frame, "obj"
EXAMPLES = [
    ("(brush, brush, box)",   "20230927_029", 60, "target_136"),
    ("(brush, roller, bowl)", "20230927_035", 10, "target_146"),
    ("(brush, brush, kettle)","20230930_040", 10, "target_029"),
    ("(dust, brush, teapot)", "20230930_049", 10, "target_010"),
]

dev = "cuda" if torch.cuda.is_available() else "cpu"

from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
psnr = PeakSignalNoiseRatio(data_range=1.0).to(dev)
ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(dev)
lpips = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).to(dev)

try:
    from transformers import CLIPModel, CLIPProcessor
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(dev).eval()
    clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    HAS_CLIP = True
except Exception as e:
    print("[warn] CLIP no disponible, se omite:", e); HAS_CLIP = False


def load(p):
    return np.array(Image.open(p).convert("RGB")) if os.path.exists(p) else None


def crop(img, bb, ref_shape=None):
    if ref_shape is not None and img.shape[:2] != ref_shape:
        img = np.array(Image.fromarray(img).resize((ref_shape[1], ref_shape[0])))
    y0, y1, x0, x1 = bb
    return img[y0:y1, x0:x1]


def to_t(img):
    return torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float().div(255).to(dev)


def metrics(res, ref):
    rt, ft = to_t(res), to_t(ref)
    with torch.no_grad():
        P = psnr(rt, ft).item()
        S = ssim(rt, ft).item()
        L = lpips(rt.clamp(0, 1), ft.clamp(0, 1)).item()
        C = float("nan")
        if HAS_CLIP:
            ci = clip_proc(images=[Image.fromarray(res), Image.fromarray(ref)], return_tensors="pt").to(dev)
            out = clip_model.get_image_features(**ci)
            f = out if torch.is_tensor(out) else getattr(out, "image_embeds", getattr(out, "pooler_output", None))
            f = f / f.norm(dim=-1, keepdim=True)
            C = (f[0] * f[1]).sum().item()
    return P, S, L, C


def main():
    rows, agg = [], {}
    for acc, seq, fr, obj in EXAMPLES:
        d = os.path.join(OUT, acc, seq, str(fr))
        ego = load(os.path.join(d, f"ego_{fr}.png"))
        mpath = os.path.join(d, f"ego_{fr}_{obj}_meshdepth_mask.png")
        if ego is None or not os.path.exists(mpath):
            print(f"[skip] {acc}/{seq} f{fr}: falta ego o mascara"); continue
        mask = np.array(Image.open(mpath).convert("L"))
        ys, xs = np.where(mask > 127); H, W = mask.shape
        bb = (max(ys.min() - PAD, 0), min(ys.max() + PAD, H), max(xs.min() - PAD, 0), min(xs.max() + PAD, W))
        egoc = crop(ego, bb)
        for s in STRENGTHS:
            variants = {
                "base":      os.path.join(OUT, "results_cnet_base", acc, seq, f"frame_{fr}", "meshdepth",
                                          f"result_meshdepth_withprior_{G}_{s}.png"),
                "cnet_mesh": os.path.join(OUT, "pruebas_cnet",
                                          f"result_cnetdepth_{seq}_f{fr}_meshdepth_ctrlmesh_prior_{G}_{s}.png"),
                "cnet_da3":  os.path.join(OUT, "pruebas_cnet",
                                          f"result_cnetdepth_{seq}_f{fr}_meshdepth_ctrlda3_prior_{G}_{s}.png"),
            }
            for name, p in variants.items():
                img = load(p)
                if img is None:
                    print(f"[falta] {name}: {p}"); continue
                P, S, L, C = metrics(crop(img, bb, ego.shape[:2]), egoc)
                rows.append([acc, seq, fr, obj, s, name, P, S, L, C])
                agg.setdefault(name, []).append((P, S, L, C))
                print(f"  {acc[:20]:20s} f{fr} s{s} {name:9s}  PSNR={P:5.2f} SSIM={S:.3f} LPIPS={L:.3f} CLIP={C:.3f}")

    with open(os.path.join(OUT, "eval_cnet.tsv"), "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["acc", "seq", "frame", "obj", "strength", "variant", "PSNR", "SSIM", "LPIPS", "CLIP"])
        for r in rows:
            w.writerow(r[:6] + [f"{x:.4f}" for x in r[6:]])

    print("\n================ MEDIAS por variante ================")
    print(f"{'variant':10s} {'PSNR↑':>7s} {'SSIM↑':>7s} {'LPIPS↓':>7s} {'CLIP↑':>7s}  (n)")
    for name in ("base", "cnet_mesh", "cnet_da3"):
        if name not in agg:
            continue
        a = np.array(agg[name])
        print(f"{name:10s} {a[:,0].mean():7.2f} {a[:,1].mean():7.3f} {a[:,2].mean():7.3f} "
              f"{np.nanmean(a[:,3]):7.3f}  ({len(a)})")
    print(f"\nTABLA -> {OUT}/eval_cnet.tsv")


if __name__ == "__main__":
    main()
