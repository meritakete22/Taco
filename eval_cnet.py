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
  crop   : (defecto, protocolo principal) bbox del objeto + PAD px; el fondo del crop es identico
           entre resultado y referencia (composite), pero diluye PSNR/SSIM con pixeles iguales.
  object : SOLO los pixeles de la mascara: PSNR sobre el MSE enmascarado, SSIM/LPIPS como media
           del mapa espacial dentro de la mascara, CLIP/DISTS sobre el objeto aislado (fondo negro).

PROTOCOLO EGO-EXO4D (--resize, POR DEFECTO 256). El benchmark de referencia (ego clip generation)
NO mide sobre la imagen completa: recorta la bbox de la mascara ego GT y redimensiona ese crop a
256x256 antes de medir. Con --resize N el recorte se lleva a NxN (deformando el aspecto, como ellos)
justo antes de las metricas, que es lo unico que hace comparables LPIPS/SSIM entre trabajos: dependen
del tamano. --resize 0 mide en la resolucion nativa del recorte (lo que miden los TSV antiguos).
Nuestra bbox lleva ademas PAD px de margen porque nuestra mascara ego es una REPROYECCION y no una
anotacion, y puede caer algo desplazada; eso hay que declararlo al comparar.

Requiere (env tfm):  pip install torchmetrics lpips
Para DISTS (la quinta metrica de su tabla), cualquiera de estas:  pip install piq  |  pip install DISTS-pytorch
Salida: taco_out/eval_cnet[_object].tsv (todas las filas, tambien las no pareadas) + resumen pareado.
Uso:  python eval_cnet.py                                        (EXAMPLES hardcodeados abajo)
      python eval_cnet.py --examples taco_out/examples_ok.txt --frames 15 45 75 105
      python eval_cnet.py --examples ... --region object --variants base cnet_mesh cnet_da3 cnet_meshfull
      (--examples: lineas acc|seq|obj, de select_accs.py; se cruza con --frames)
"""
import argparse, os, csv, re
import numpy as np, torch
from PIL import Image

from visualization.viz_utils import load, bbox_of

# raiz de salida; export TACO_OUT=... para aislar cada camara en su propio arbol
OUT = os.environ.get("TACO_OUT", "taco_out")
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
RESIZE = 256      # protocolo Ego-Exo4D: el recorte se mide a 256x256. --resize 0 = nativo
OUT_TSV = ""      # se sobreescribe con --out (ruta del tsv; evita pisar eval_cnet.tsv)
CAM = ""          # --cam: va al nombre del tsv y a una columna, para saber de donde sale
SETUP = "meshdepth"   # --setup: variante de prior del lote. Da nombre a los ficheros de resultado
                      # y a la mascara sobre la que se recorta. Va al nombre del TSV si no es la
                      # de siempre, para no confundir dos lotes de la misma camara.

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

# ---- DISTS: la quinta metrica de la tabla de Ego-Exo4D. Hay dos implementaciones habituales y
# ---- se coge la que este instalada; si no hay ninguna, la columna sale NaN y se avisa una vez.
dists_fn, DISTS_SRC = None, "no disponible"
try:
    from torchmetrics.image import DeepImageStructureAndTextureSimilarity as _DISTS
    _dists = _DISTS().to(dev)
    dists_fn, DISTS_SRC = (lambda a, b: _dists(a, b).item()), "torchmetrics"
except Exception:
    try:
        from DISTS_pytorch import DISTS as _DISTS
        _dists = _DISTS().to(dev)
        dists_fn, DISTS_SRC = (lambda a, b: _dists(a, b).item()), "DISTS_pytorch"
    except Exception:
        try:
            import piq
            _dists = piq.DISTS().to(dev)
            dists_fn, DISTS_SRC = (lambda a, b: _dists(a, b).item()), "piq"
        except Exception:
            print("[warn] DISTS no disponible (pip install piq | DISTS-pytorch): columna a NaN")
print(f"[DISTS] {DISTS_SRC}")


def dists_sim(rt, ft):
    """DISTS con entradas en [0,1] (N,3,H,W). VGG por debajo: falla en recortes diminutos."""
    if dists_fn is None:
        return float("nan")
    try:
        return dists_fn(rt.clamp(0, 1), ft.clamp(0, 1))
    except Exception:
        return float("nan")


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


# Las dos variantes SIN ControlNet las escribe siempre la etapa 2 (compare_taco.py, que tiene
# prior y negro fijos en el codigo):
#   base -> lienzo = prior recoloreado ;  void -> lienzo a negro, SIN prior (ablacion del prior).
SIN_CNET = {"base": "withprior", "void": "negro"}


def variant_path(acc, seq, fr, name, s):
    if name in SIN_CNET:
        return os.path.join(OUT, "results_cnet_base", acc, seq, f"frame_{fr}", SETUP,
                            f"result_{SETUP}_{SIN_CNET[name]}_{G}_{s}.png")
    # cnetvoid_<tag> (25/09/2026): mismo generador que cnet_<tag> pero partiendo del lienzo SIN prior
    # (batch_cnet_depth.py --canvas void). Con peso 0 es la ablacion del prior limpia.
    # cnetpold_<tag> / cnetvoidpold_<tag> (26/09/2026): igual con el prompt generico viejo
    # (batch_cnet_depth.py --prompt old, sufijo _pold en el nombre).
    # cnet..ip<x>_<tag> (29/09/2026): escala del IP-Adapter distinta de 0.9 (--ip-scale x, sufijo _ip<x>).
    pref, ctrl = name.split("_", 1)
    m = re.fullmatch(r"cnet(void)?(pold|pen)?(?:ip([0-9.]+))?", pref)
    if not m:
        raise SystemExit(f"variante desconocida: {name}")
    canvas = ("void" if m.group(1) else "prior") + (f"_{m.group(2)}" if m.group(2) else "")
    if m.group(3):
        canvas += f"_ip{m.group(3)}"
    return os.path.join(OUT, "pruebas_cnet",
                        f"result_cnetdepth_{seq}_f{fr}_{SETUP}_ctrl{ctrl}_{canvas}_{G}_{s}.png")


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
    """res/ref: crops HxWx3 uint8. mask: bool HxW del objeto (solo se usa con --region object).

    Con RESIZE>0 el recorte se lleva a RESIZE x RESIZE ANTES de medir, que es el protocolo del
    benchmark de referencia. Se deforma el aspecto a proposito: ellos hacen lo mismo."""
    if RESIZE:
        wh = (RESIZE, RESIZE)
        res = np.array(Image.fromarray(res).resize(wh, Image.BICUBIC))
        ref = np.array(Image.fromarray(ref).resize(wh, Image.BICUBIC))
        if mask is not None:
            mask = np.array(Image.fromarray((mask > 0).astype(np.uint8) * 255)
                            .resize(wh, Image.NEAREST)) > 127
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
            ro = np.where(m3, res, 0).astype(np.uint8)
            fo = np.where(m3, ref, 0).astype(np.uint8)
            C = clip_sim(ro, fo)
            # DISTS no tiene mapa espacial: se mide sobre el objeto aislado, igual que CLIP
            D = dists_sim(to_t(ro), to_t(fo))
        else:
            P = psnr(rt, ft).item()
            S = ssim(rt, ft).item()
            L = lpips(rt.clamp(0, 1), ft.clamp(0, 1)).item()
            C = clip_sim(res, ref)
            D = dists_sim(rt, ft)
    return P, S, L, C, D


def main(examples):
    rows, agg = [], {}
    for acc, seq, fr, obj in examples:
        d = os.path.join(OUT, acc, seq, str(fr))
        ego = load(os.path.join(d, f"ego_{fr}.png"))
        mpath = os.path.join(d, f"ego_{fr}_{obj}_{SETUP}_mask.png")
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
                P, S, L, C, D = metrics(crop(img, bb), egoc, maskc)
                rows.append([acc, seq, fr, obj, s, name, P, S, L, D, C])
                got[name] = (P, S, L, D, C)
                print(f"  {acc[:20]:20s} f{fr} s{s} {name:13s}  PSNR={P:5.2f} SSIM={S:.3f} "
                      f"LPIPS={L:.3f} DISTS={D:.3f} CLIP={C:.3f}")
            if len(got) == len(VARIANTS):
                for name, v in got.items():
                    agg.setdefault((s, name), []).append(v)
            elif got:
                print(f"[no pareado] {acc} f{fr} s{s}: solo {sorted(got)} -> fuera de las medias")

    # el nombre lleva region y camara: con seis camaras el nombre es el unico identificador
    sufijo = (("" if REGION == "crop" else f"_{REGION}")
              + (f"_r{RESIZE}" if RESIZE else "")      # el resize va al nombre: no son la misma tabla
              + ("" if SETUP == "meshdepth" else f"_{SETUP}")   # dos lotes de la misma camara
              + (f"_{CAM}" if CAM else ""))
    tsv = OUT_TSV or os.path.join(OUT, f"eval_cnet{sufijo}.tsv")
    with open(tsv, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        # cam va la ULTIMA a proposito: stats_cap5.py lee con DictReader (por nombre de
        # columna), asi que los TSV antiguos, sin ella, se siguen leyendo igual
        w.writerow(["acc", "seq", "frame", "obj", "strength", "variant",
                    "PSNR", "SSIM", "LPIPS", "DISTS", "CLIP", "cam"])
        for r in rows:
            w.writerow(r[:6] + [f"{x:.4f}" for x in r[6:]] + [CAM])

    print(f"\n====== MEDIAS pareadas (solo ejemplos con todas las variantes) "
          f"[region={REGION}{f', resize {RESIZE}' if RESIZE else ''}] ======")
    for s in STRENGTHS:
        if not any((s, name) in agg for name in VARIANTS):
            print(f"\n-- strength {s}: sin ejemplos pareados --"); continue
        print(f"\n-- strength {s} --")
        print(f"{'variant':13s} {'PSNR↑':>12s} {'SSIM↑':>13s} {'LPIPS↓':>13s} "
              f"{'DISTS↓':>13s} {'CLIP↑':>13s}  (n)")
        for name in VARIANTS:
            a = np.array(agg.get((s, name), []))
            if not len(a):
                continue
            print(f"{name:13s} {a[:,0].mean():6.2f}±{a[:,0].std():4.2f} "
                  f"{a[:,1].mean():7.3f}±{a[:,1].std():5.3f} {a[:,2].mean():7.3f}±{a[:,2].std():5.3f} "
                  f"{np.nanmean(a[:,3]):7.3f}±{np.nanstd(a[:,3]):5.3f} "
                  f"{np.nanmean(a[:,4]):7.3f}±{np.nanstd(a[:,4]):5.3f}  ({len(a)})")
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
    ap.add_argument("--out", default="", help="ruta del tsv de salida (def. $TACO_OUT/eval_cnet[_region][_cam].tsv)")
    ap.add_argument("--cam", default="", help="camara exo: columna del tsv y sufijo del nombre")
    ap.add_argument("--resize", type=int, default=256,
                    help="lleva el recorte a NxN antes de medir (def. 256, protocolo Ego-Exo4D); "
                         "0 = resolucion nativa del recorte")
    ap.add_argument("--setup", default="meshdepth",
                    help="variante de prior del lote (meshdepth|mesh); da nombre a los ficheros "
                         "de resultado y a la mascara del recorte")
    # (14/09/2026) Luis: el strength se elige con `base` y se fija; el barrido de mapas corre solo a ese.
    ap.add_argument("--strengths", nargs="+", default=list(STRENGTHS),
                    help="strengths a medir (def. 0.6 0.9)")
    a = ap.parse_args()
    STRENGTHS[:] = a.strengths
    SETUP = a.setup
    REGION = a.region
    RESIZE = a.resize
    OUT_TSV = a.out
    CAM = a.cam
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
