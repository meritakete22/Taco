"""Prueba de inpainting SDXL con ControlNet-depth + IP-Adapter (vista EGO).

Combina en un solo pipeline: inpainting + ControlNet-depth (estructura) + IP-Adapter (apariencia).
Reutiliza los artefactos ya generados en taco_out/<acc>/<seq>/<frame>/:
  ego_<F>.png / <setup>_void.png / <setup>_prior.png  (init segun --prior/--void)
  ego_<F>_<obj>_<setup>_mask.png                        (mascara de inpainting)
  exo_<cam>_<F>_<obj>_cond.png                          (referencia IP-Adapter)
  ego_<F>_<obj>_depthctrl_<source>.png                  (control depth, de make_depth_control.py)

Entorno: tfm (diffusers). Salida: result_cnetdepth_<setup>_<init>_<g>_<s>.png en la misma carpeta.
Uso:
  python test_cnet_depth.py --acc "(brush, brush, box)" --seq 20230927_029 --frame 60 \
      --obj target_136 --setup meshdepth --prior --depth-source mesh --strength 0.8 --cnet 0.7
"""
import argparse, os
import torch
from PIL import Image
from diffusers import StableDiffusionXLControlNetInpaintPipeline, ControlNetModel

from AutoInpainting_taco import _fit_size   # mismo resize que la base (aspecto, multiplo de 8)

# raiz de salida; export TACO_OUT=... para aislar cada camara en su propio arbol
OUT = os.environ.get("TACO_OUT", "taco_out")


def L(p):
    return Image.open(p).convert("RGB")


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
    d = os.path.join(OUT, a.acc, a.seq, str(a.frame))
    base = f"ego_{a.frame}_{a.obj}_{a.setup}"
    mask = Image.open(os.path.join(d, f"{base}_mask.png")).convert("L")
    cond = L(os.path.join(d, f"exo_{a.cam}_{a.frame}_{a.obj}_cond.png"))
    ctrl = L(os.path.join(d, f"ego_{a.frame}_{a.obj}_depthctrl_{a.depth_source}.png"))
    if a.prior:
        init = L(os.path.join(d, f"{base}_prior.png"))
    elif a.void:
        init = L(os.path.join(d, f"{base}_void.png"))
    else:
        init = L(os.path.join(d, f"ego_{a.frame}.png"))
    prompt = a.prompt or f"a {tgt(a.acc)}, photorealistic, sharp focus, top-down view"

    controlnet = ControlNetModel.from_pretrained(
        "diffusers/controlnet-depth-sdxl-1.0", torch_dtype=torch.float16, variant="fp16")
    pipe = StableDiffusionXLControlNetInpaintPipeline.from_pretrained(
        "diffusers/stable-diffusion-xl-1.0-inpainting-0.1",
        controlnet=controlnet, torch_dtype=torch.float16, variant="fp16")
    pipe.load_ip_adapter("h94/IP-Adapter", subfolder="sdxl_models",
                         weight_name="ip-adapter-plus_sdxl_vit-h.safetensors",
                         image_encoder_folder="models/image_encoder")
    pipe.set_ip_adapter_scale(a.ip_scale)
    pipe.enable_model_cpu_offload()

    W, H = init.size
    nw, nh = _fit_size(W, H, a.size)   # conserva el aspecto (comparable con AutoInpainting)
    g = torch.Generator("cuda").manual_seed(a.seed)
    res = pipe(prompt=prompt,
               negative_prompt=a.neg,
               image=init.resize((nw, nh), Image.LANCZOS),
               mask_image=mask.resize((nw, nh), Image.NEAREST),
               control_image=ctrl.resize((nw, nh), Image.LANCZOS),
               ip_adapter_image=cond,
               controlnet_conditioning_scale=a.cnet,
               control_guidance_end=a.cnet_end,
               strength=a.strength,
               guidance_scale=a.guidance,
               num_inference_steps=a.steps,
               generator=g).images[0]
    res = res.resize((W, H), Image.LANCZOS)
    # compositar con la mascara: fuera del objeto queda la ego original pixel-perfecta
    # (el roundtrip VAE+resize no debe contaminar la zona no enmascarada)
    ego = L(os.path.join(d, f"ego_{a.frame}.png"))
    res = Image.composite(res, ego, mask)
    tag = "prior" if a.prior else ("void" if a.void else "ego")
    outdir = a.outdir or d
    os.makedirs(outdir, exist_ok=True)
    src_tag = cnet_tag(a.depth_source, a.cnet, a.cnet_end)
    name = f"result_cnetdepth_{a.seq}_f{a.frame}_{a.setup}_ctrl{src_tag}_{tag}_{a.guidance}_{a.strength}.png"
    out = os.path.join(outdir, name)
    res.save(out); print("[OK]", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--acc", required=True); 
    ap.add_argument("--seq", required=True)
    ap.add_argument("--frame", type=int, required=True); 
    ap.add_argument("--obj", required=True)
    ap.add_argument("--cam", default="21218078")
    ap.add_argument("--depth-source", default="mesh", dest="depth_source",
                    help="que control depth usar: mesh|da3|meshfull (de make_depth_control.py)")
    ap.add_argument("--setup", default="meshdepth")
    ap.add_argument("--prior", action="store_true"); 
    ap.add_argument("--void", action="store_true")
    ap.add_argument("--prompt", default="")
    ap.add_argument("--neg", default="bad quality, blurry, distorted geometry, extra objects, duplicate")
    ap.add_argument("--strength", type=float, default=0.85)
    ap.add_argument("--guidance", type=float, default=6.5)
    ap.add_argument("--cnet", type=float, default=0.7)
    ap.add_argument("--cnet-end", type=float, default=0.7, dest="cnet_end")
    ap.add_argument("--ip-scale", type=float, default=0.9, dest="ip_scale")
    ap.add_argument("--steps", type=int, default=30); 
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=1024)
    ap.add_argument("--outdir", default="", help="carpeta de salida (def: la del frame). Ej: taco_out/pruebas_cnet")
    main(ap.parse_args())
