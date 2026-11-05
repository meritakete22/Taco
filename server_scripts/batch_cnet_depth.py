"""Barrido ControlNet-depth + IP-Adapter con UNA sola carga del pipeline (batch de test_cnet_depth).

Lee taco_out/examples_ok.txt (lineas acc|seq|obj) y para cada ejemplo x frame x fuente de
control x strength genera el inpainting con prior. Mismo procesado y nombres que
test_cnet_depth.py (_fit_size, compositado con mascara sobre la ego, tag ctrl<src>).
Resumible: salta los resultados que ya existen.

Entorno: tfm. Uso:
  python batch_cnet_depth.py --examples taco_out/examples_ok.txt \
      --frames 15 45 75 105 --strengths 0.6 0.9 --sources mesh da3
"""
import argparse, os
import torch
from PIL import Image
from diffusers import StableDiffusionXLControlNetInpaintPipeline, ControlNetModel

from AutoInpainting_taco import _fit_size

# raiz de salida; export TACO_OUT=... para aislar cada camara en su propio arbol
OUT = os.environ.get("TACO_OUT", "taco_out")


def L(p):
    return Image.open(p).convert("RGB")


# --prompt old (26/09/2026, pedido por el director): el prompt GENERICO del generador viejo
# (AutoInpainting_taco.py, literal), sin el nombre del objeto. Mide cuanto del salto del "sin prior"
# limpio frente al void viejo viene de decirle al modelo que objeto pintar.
OLD_PROMPT = "alta resolución, render 8k, obra maestra fotográfica, hiperrealista"
OLD_NEG = "baja calidad, artefactos, deforme, geometría pobre, peor calidad, resolución baja"
# --prompt en (04/10/2026): el MISMO prompt generico traducido al ingles (los codificadores de texto
# de SDXL son de CLIP, entrenados en ingles). Va al nombre: ..._<canvas>_pen_<g>_<s>.png
EN_PROMPT = "high resolution, 8k render, photographic masterpiece, hyperrealistic"
EN_NEG = "low quality, artifacts, deformed, poor geometry, worst quality, low resolution"
OBJ_NEG = "bad quality, blurry, distorted geometry, extra objects, duplicate"


def tgt(acc):
    return [p.strip() for p in acc.strip("()").split(",")][-1]



def cnet_tag(src, cnet, cnet_end):
    """Sufijo del nombre para el peso del ControlNet: vacio con los valores de siempre (0.7/0.7),
    asi los resultados ya generados conservan su nombre."""
    t = src
    if abs(cnet - 0.7) > 1e-9:
        t += f"c{cnet:g}"
    if abs(cnet_end - 0.7) > 1e-9:
        t += f"e{cnet_end:g}"
    return t

def main(a):
    controlnet = ControlNetModel.from_pretrained(
        "diffusers/controlnet-depth-sdxl-1.0", torch_dtype=torch.float16, variant="fp16")
    pipe = StableDiffusionXLControlNetInpaintPipeline.from_pretrained(
        "diffusers/stable-diffusion-xl-1.0-inpainting-0.1",
        controlnet=controlnet, torch_dtype=torch.float16, variant="fp16")
    pipe.load_ip_adapter("h94/IP-Adapter", subfolder="sdxl_models",
                         weight_name="ip-adapter-plus_sdxl_vit-h.safetensors",
                         image_encoder_folder="models/image_encoder")
    pipe.set_ip_adapter_scale(a.ip_scale)
    if a.offload == "model":
        pipe.enable_model_cpu_offload()
    else:
        # (14/09/2026) GPU de 8 GB: con model offload el UNet, el ControlNet y el codificador del
        # IP-Adapter coinciden en la GPU (~8.9 GB) y Windows desborda a memoria compartida (lentisimo).
        # Por bloques el calculo es el mismo en la GPU; solo cambia cuando se suben los pesos.
        # Sin streams: con use_stream=True, pin_memory falla en Windows ("resource already mapped").
        pipe.enable_group_offload(onload_device=torch.device("cuda"), offload_type="block_level",
                                  num_blocks_per_group=1, use_stream=False,
                                  exclude_modules=["unet"] if a.offload == "unetgpu" else None)
    os.makedirs(a.outdir, exist_ok=True)
    neg = a.neg if a.neg is not None else {"old": OLD_NEG, "en": EN_NEG}.get(a.prompt, OBJ_NEG)
    psuf = {"old": "_pold", "en": "_pen"}.get(a.prompt, "")   # el prompt de siempre no cambia el nombre
    # 29/09/2026: la escala del IP-Adapter va al nombre si no es la de siempre (0.9), para que la
    # ablacion --ip-scale 0 no pise los resultados del metodo. Con 0.9 el nombre no cambia.
    ipsuf = "" if abs(a.ip_scale - 0.9) < 1e-9 else f"_ip{a.ip_scale:g}"
    print(f"[ip-adapter] scale={a.ip_scale:g}{'  (va al nombre: ' + ipsuf + ')' if ipsuf else ''}")
    print(f"[prompt] {a.prompt}  neg='{neg}'")

    examples = [l.strip().split("|") for l in open(a.examples) if l.strip()]
    print(f"[plan] {len(examples)} ejemplos x {len(a.frames)} frames x {len(a.sources)} fuentes "
          f"x {len(a.strengths)} strengths")
    done = skip = 0
    for acc, seq, obj in examples:
        for F in a.frames:
            d = os.path.join(OUT, acc, seq, str(F))
            base = f"ego_{F}_{obj}_{a.setup}"
            paths = dict(
                mask=os.path.join(d, f"{base}_mask.png"),
                # --canvas void (25/09/2026): lienzo SIN prior (objeto a negro), mismo generador que
                # el metodo -> la ablacion del prior limpia, sin mezclar con el pipeline de base/void
                prior=os.path.join(d, f"{base}_{a.canvas}.png"),
                cond=os.path.join(d, f"exo_{a.cam}_{F}_{obj}_cond.png"),
                ego=os.path.join(d, f"ego_{F}.png"))
            missing = [k for k, p in paths.items() if not os.path.exists(p)]
            if missing:
                print(f"[skip] {acc}/{seq} f{F}: faltan {missing}")
                continue
            mask = Image.open(paths["mask"]).convert("L")
            init, cond, ego = L(paths["prior"]), L(paths["cond"]), L(paths["ego"])
            prompt = {"old": OLD_PROMPT, "en": EN_PROMPT}.get(
                a.prompt, f"a {tgt(acc)}, photorealistic, sharp focus, top-down view")
            W, H = init.size
            nw, nh = _fit_size(W, H, a.size)
            for src in a.sources:
                cp = os.path.join(d, f"ego_{F}_{obj}_depthctrl_{src}.png")
                if not os.path.exists(cp):
                    print(f"[skip] {acc}/{seq} f{F}: falta depthctrl_{src}")
                    continue
                ctrl = L(cp)
                for s in a.strengths:
                    name = (f"result_cnetdepth_{seq}_f{F}_{a.setup}_ctrl{cnet_tag(src, a.cnet, a.cnet_end)}_{a.canvas}{psuf}{ipsuf}_"
                            f"{a.guidance}_{s}.png")
                    outp = os.path.join(a.outdir, name)
                    # OJO: el nombre no codifica la camara exo. Al reejecutar las MISMAS seqs con
                    # otra camara hace falta --force, o se salta todo silenciosamente.
                    if os.path.exists(outp) and not a.force:
                        skip += 1
                        continue
                    g = torch.Generator("cuda").manual_seed(a.seed)
                    res = pipe(prompt=prompt, negative_prompt=neg,
                               image=init.resize((nw, nh), Image.LANCZOS),
                               mask_image=mask.resize((nw, nh), Image.NEAREST),
                               control_image=ctrl.resize((nw, nh), Image.LANCZOS),
                               ip_adapter_image=cond,
                               controlnet_conditioning_scale=a.cnet,
                               control_guidance_end=a.cnet_end,
                               strength=s, guidance_scale=a.guidance,
                               num_inference_steps=a.steps, generator=g).images[0]
                    res = res.resize((W, H), Image.LANCZOS)
                    res = Image.composite(res, ego, mask)   # fuera del objeto: ego original
                    res.save(outp)
                    done += 1
                    print(f"[OK {done}] {name}", flush=True)
    print(f"\nFIN: generados={done}  ya existian={skip}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--examples", default="taco_out/examples_ok.txt")
    ap.add_argument("--frames", type=int, nargs="+", default=[15, 45, 75, 105])
    ap.add_argument("--strengths", type=float, nargs="+", default=[0.6, 0.9])
    ap.add_argument("--sources", nargs="+", default=["mesh", "da3"],
                    help="fuentes de control (de make_depth_control): mesh da3 [meshfull]")
    ap.add_argument("--setup", default="meshdepth")
    ap.add_argument("--force", action="store_true",
                    help="regenera aunque el resultado exista (obligatorio al cambiar de camara)")
    ap.add_argument("--cam", default="21218078")
    ap.add_argument("--guidance", type=float, default=7.5)
    ap.add_argument("--cnet", type=float, default=0.7)
    ap.add_argument("--canvas", choices=["prior", "void"], default="prior",
                    help="lienzo de partida: prior (el metodo) o void (sin prior, ablacion limpia). "
                         "Va al nombre: ..._ctrl<tag>_<canvas>_<g>_<s>.png; en eval_cnet la variante "
                         "con void se llama cnetvoid_<tag>")
    ap.add_argument("--cnet-end", type=float, default=0.7, dest="cnet_end")
    ap.add_argument("--ip-scale", type=float, default=0.9, dest="ip_scale")
    ap.add_argument("--prompt", choices=["obj", "old", "en"], default="obj",
                    help="obj = 'a <objeto>, photorealistic...' (el metodo); old = prompt generico del "
                         "generador viejo, sin nombre del objeto. old va al nombre: ..._<canvas>_pold_<g>_<s>.png")
    ap.add_argument("--neg", default=None,
                    help="negativo; por defecto el que va con --prompt (ingles con obj, el viejo con old)")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=1024)
    ap.add_argument("--outdir", default=os.path.join(OUT, "pruebas_cnet"))
    ap.add_argument("--offload", choices=["model", "group", "unetgpu"], default="model",
                    help="model = el de siempre (servidor); group / unetgpu = por bloques, para GPUs de 8 GB")
    main(ap.parse_args())
