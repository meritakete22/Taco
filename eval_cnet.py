"""Metricas de calidad del inpainting (region del objeto) vs ego original.

Para cada ejemplo y strength compara las VARIANTS contra la ego original, recortando a la bbox
de la mascara meshdepth:  base (sin ControlNet) | cnet_mesh (depth GT) | cnet_da3 (estimada) | ...
Metricas: LPIPS (perceptual, menor=mejor), SSIM (estructura), PSNR (pixel), CLIP-sim (semantica).

Para que la comparacion sea justa, cada resultado se COMPOSITA sobre la ego original con la
mascara antes de medir (fuera del objeto todo es identico a la referencia; las diferencias
metricas provienen solo de la region inpaintada, no del roundtrip VAE/resize de cada pipeline).
Las medias son PAREADAS: un (ejemplo, strength) solo cuenta si existen TODAS las variantes,
y se reportan por strength con desviacion estandar (no se mezclan strengths).

Region de medida (--region):
  crop   : (defecto, protocolo original) bbox del objeto + PAD px; el fondo del crop es identico
           entre resultado y referencia (composite), pero diluye PSNR/SSIM con pixeles iguales.
  object : SOLO los pixeles de la mascara: PSNR sobre el MSE enmascarado, SSIM/LPIPS como media
           del mapa espacial dentro de la mascara, CLIP sobre el objeto aislado (fondo negro).
  (ego-exo4d/translation evalua sobre la imagen COMPLETA a 256x256, sin crop ni mascara.)

Requiere (env tfm):  pip install torchmetrics lpips
Salida: taco_out/eval_cnet[_object].tsv (todas las filas, tambien las no pareadas) + resumen pareado.
Uso:  python eval_cnet.py                                        (EXAMPLES hardcodeados abajo)
      python eval_cnet.py --examples taco_out/examples_ok.txt --frames 15 45 75 105
      python eval_cnet.py --examples ... --region object --variants base cnet_mesh cnet_da3 cnet_meshfull
      (--examples: lineas acc|seq|obj, de select_accs.py; se cruza con --frames)
"""
import argparse, os, csv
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

REGION = "crop"   # se sobreescribe con --region
OUT_TSV = ""      # se sobreescribe con --out (ruta del tsv; evita pisar eval_cnet.tsv)

from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
psnr = PeakSignalNoiseRatio(data_range=1.0).to(dev)
ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(dev)
lpips = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).to(dev)
# versiones espaciales para --region object (mapa por pixel -> media sobre la mascara)
# OJO: la clase SSIM con return_full_image acumula los mapas en VRAM (OOM); usar la funcional.
from torchmetrics.functional.image import structural_similarity_index_measure as ssim_fn
import lpips as lpips_pkg
lpips_sp = lpips_pkg.LPIPS(net="alex", spatial=True).to(dev)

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


def clip_sim(res, ref):
    if not HAS_CLIP:
        return float("nan")
    ci = clip_proc(images=[Image.fromarray(res), Image.fromarray(ref)], return_tensors="pt").to(dev)
    out = clip_model.get_image_features(**ci)
    f = out if torch.is_tensor(out) else getattr(out, "image_embeds", getattr(out, "pooler_output", None))
    f = f / f.norm(dim=-1, keepdim=True)
    return (f[0] * f[1]).sum().item()


def metrics(res, ref, mask=None):
    """res/ref: crops HxWx3 uint8. mask: bool HxW del objeto (solo se usa con --region object)."""
    rt, ft = to_t(res), to_t(ref)
    with torch.no_grad():
        if REGION == "object" and mask is not None:
            mt = torch.from_numpy(mask).to(dev)
            # PSNR sobre el MSE de los pixeles del objeto (no del rectangulo)
            mse = ((rt - ft) ** 2)[:, :, mt].mean().clamp(min=1e-10)
            P = (10.0 * torch.log10(1.0 / mse)).item()
            # SSIM: mapa espacial completo -> media dentro de la mascara (funcional, sin estado)
            _, smap = ssim_fn(rt, ft, data_range=1.0, return_full_image=True)
            S = smap[:, :, mt].mean().item()
            # LPIPS espacial (lpips pkg, entrada en [-1,1]) -> media dentro de la mascara
            lmap = lpips_sp(rt * 2 - 1, ft * 2 - 1)
            L = lmap[0, 0][mt].mean().item()
            # CLIP del objeto aislado (fondo negro) en ambas imagenes
            m3 = mask[..., None]
            C = clip_sim(np.where(m3, res, 0).astype(np.uint8), np.where(m3, ref, 0).astype(np.uint8))
        else:
            P = psnr(rt, ft).item()
            S = ssim(rt, ft).item()
            L = lpips(rt.clamp(0, 1), ft.clamp(0, 1)).item()
            C = clip_sim(res, ref)
    return P, S, L, C


def main(examples):
    rows, agg = [], {}
    for acc, seq, fr, obj in examples:
        d = os.path.join(OUT, acc, seq, str(fr))
        ego = load(os.path.join(d, f"ego_{fr}.png"))
        mpath = os.path.join(d, f"ego_{fr}_{obj}_meshdepth_mask.png")
        if ego is None or not os.path.exists(mpath):
            print(f"[skip] {acc}/{seq} f{fr}: falta ego o mascara"); continue
        mask = np.array(Image.open(mpath).convert("L"))
        bb = bbox_of(mask, pad=PAD)
        if bb is None:
            print(f"[skip] {acc}/{seq} f{fr}: mascara vacia"); continue
        mbin = mask > 127
        m3 = mbin[..., None]
        egoc = crop(ego, bb)
        maskc = crop(mbin, bb)   # mascara recortada, para --region object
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
                P, S, L, C = metrics(crop(img, bb), egoc, maskc)
                rows.append([acc, seq, fr, obj, s, name, P, S, L, C])
                got[name] = (P, S, L, C)
                print(f"  {acc[:20]:20s} f{fr} s{s} {name:13s}  PSNR={P:5.2f} SSIM={S:.3f} LPIPS={L:.3f} CLIP={C:.3f}")
            if len(got) == len(VARIANTS):
                for name, v in got.items():
                    agg.setdefault((s, name), []).append(v)
            elif got:
                print(f"[no pareado] {acc} f{fr} s{s}: solo {sorted(got)} -> fuera de las medias")

    tsv = OUT_TSV or (os.path.join(OUT, "eval_cnet.tsv") if REGION == "crop"
                      else os.path.join(OUT, f"eval_cnet_{REGION}.tsv"))
    with open(tsv, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["acc", "seq", "frame", "obj", "strength", "variant", "PSNR", "SSIM", "LPIPS", "CLIP"])
        for r in rows:
            w.writerow(r[:6] + [f"{x:.4f}" for x in r[6:]])

    print(f"\n====== MEDIAS pareadas (solo ejemplos con todas las variantes) [region={REGION}] ======")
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
    print(f"\nTABLA -> {tsv}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--examples", default="", help="fichero acc|seq|obj (select_accs.py); si falta, usa EXAMPLES")
    ap.add_argument("--frames", type=int, nargs="+", default=[15, 45, 75, 105],
                    help="frames a evaluar cuando se usa --examples")
    ap.add_argument("--variants", nargs="+", default=None,
                    help="variantes a comparar (def. las de VARIANTS); ej: base cnet_mesh cnet_da3 cnet_meshfull")
    ap.add_argument("--region", choices=["crop", "object"], default="crop",
                    help="crop = bbox+PAD (protocolo original); object = solo pixeles de la mascara")
    ap.add_argument("--out", default="", help="ruta del tsv de salida (def. taco_out/eval_cnet[_region].tsv)")
    a = ap.parse_args()
    REGION = a.region
    OUT_TSV = a.out
    if a.variants:
        VARIANTS[:] = a.variants
    if a.examples:
        ex = []
        for line in open(a.examples):
            if not line.strip():
                continue
            acc, seq, obj = line.strip().split("|")
            ex.extend((acc, seq, f, obj) for f in a.frames)
    else:
        ex = EXAMPLES
    main(ex)
