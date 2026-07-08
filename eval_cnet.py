"""Metricas de calidad del inpainting (region del objeto) vs ego original.

Para cada ejemplo y strength compara las VARIANTS contra la ego original, recortando a la bbox
de la mascara meshdepth:  base (sin ControlNet) | cnet_mesh (depth GT) | cnet_da3 (estimada) | ...
Metricas: LPIPS (perceptual, menor=mejor), SSIM (estructura), PSNR (pixel), CLIP-sim (semantica).

Para que la comparacion sea justa, cada resultado se COMPOSITA sobre la ego original con la
mascara antes de medir (fuera del objeto todo es identico a la referencia; las diferencias
metricas provienen solo de la region inpaintada, no del roundtrip VAE/resize de cada pipeline).
Las medias son PAREADAS: un (ejemplo, strength) solo cuenta si existen TODAS las variantes,
y se reportan por strength con desviacion estandar (no se mezclan strengths).

Requiere (env tfm):  pip install torchmetrics lpips
Salida: taco_out/eval_cnet.tsv (todas las filas, tambien las no pareadas) + resumen pareado.
Uso:  python eval_cnet.py            (edita EXAMPLES / VARIANTS / STRENGTHS / G abajo)
"""
import os, csv
import numpy as np, torch
from PIL import Image

from visualization.viz_utils import load, bbox_of

OUT = "taco_out"
G = "7.5"
STRENGTHS = ["0.6", "0.9"]
PAD = 20
VARIANTS = ["base", "cnet_mesh", "cnet_da3"]   # anade "cnet_meshfull" cuando existan esos resultados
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


def crop(img, bb):
    y0, y1, x0, x1 = bb
    return img[y0:y1, x0:x1]


def variant_path(acc, seq, fr, name, s):
    if name == "base":
        return os.path.join(OUT, "results_cnet_base", acc, seq, f"frame_{fr}", "meshdepth",
                            f"result_meshdepth_withprior_{G}_{s}.png")
    ctrl = name.replace("cnet_", "")
    return os.path.join(OUT, "pruebas_cnet",
                        f"result_cnetdepth_{seq}_f{fr}_meshdepth_ctrl{ctrl}_prior_{G}_{s}.png")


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
        bb = bbox_of(mask, pad=PAD)
        if bb is None:
            print(f"[skip] {acc}/{seq} f{fr}: mascara vacia"); continue
        m3 = (mask > 127)[..., None]
        egoc = crop(ego, bb)
        for s in STRENGTHS:
            got = {}
            for name in VARIANTS:
                p = variant_path(acc, seq, fr, name, s)
                img = load(p)
                if img is None:
                    print(f"[falta] {name}: {p}"); continue
                if img.shape[:2] != ego.shape[:2]:
                    img = np.array(Image.fromarray(img).resize((ego.shape[1], ego.shape[0])))
                img = np.where(m3, img, ego)   # composita sobre la ego: solo cuenta la region del objeto
                P, S, L, C = metrics(crop(img, bb), egoc)
                rows.append([acc, seq, fr, obj, s, name, P, S, L, C])
                got[name] = (P, S, L, C)
                print(f"  {acc[:20]:20s} f{fr} s{s} {name:13s}  PSNR={P:5.2f} SSIM={S:.3f} LPIPS={L:.3f} CLIP={C:.3f}")
            if len(got) == len(VARIANTS):
                for name, v in got.items():
                    agg.setdefault((s, name), []).append(v)
            elif got:
                print(f"[no pareado] {acc} f{fr} s{s}: solo {sorted(got)} -> fuera de las medias")

    with open(os.path.join(OUT, "eval_cnet.tsv"), "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["acc", "seq", "frame", "obj", "strength", "variant", "PSNR", "SSIM", "LPIPS", "CLIP"])
        for r in rows:
            w.writerow(r[:6] + [f"{x:.4f}" for x in r[6:]])

    print("\n====== MEDIAS pareadas (solo ejemplos con todas las variantes) ======")
    for s in STRENGTHS:
        if not any((s, name) in agg for name in VARIANTS):
            print(f"\n-- strength {s}: sin ejemplos pareados --"); continue
        print(f"\n-- strength {s} --")
        print(f"{'variant':13s} {'PSNR↑':>12s} {'SSIM↑':>13s} {'LPIPS↓':>13s} {'CLIP↑':>13s}  (n)")
        for name in VARIANTS:
            a = np.array(agg.get((s, name), []))
            if not len(a):
                continue
            print(f"{name:13s} {a[:,0].mean():6.2f}±{a[:,0].std():4.2f} "
                  f"{a[:,1].mean():7.3f}±{a[:,1].std():5.3f} {a[:,2].mean():7.3f}±{a[:,2].std():5.3f} "
                  f"{np.nanmean(a[:,3]):7.3f}±{np.nanstd(a[:,3]):5.3f}  ({len(a)})")
    print(f"\nTABLA -> {OUT}/eval_cnet.tsv")


if __name__ == "__main__":
    main()
