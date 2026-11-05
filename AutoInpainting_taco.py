"""FASE D — Inpainting SDXL + IP-Adapter Plus (espacio EGO).

Se usa sobre todo como libreria desde visualization/compare_taco.py (cargar_pipeline +
ejecutar_inpainting), que le pasa el lienzo (prior o void) y la mascara explicitos.
Corre a out_size y devuelve a resolucion NATIVA; low_vram (cpu offload) ~1.8s/step.

In (taco_out/<seq>/<frame>/): ego_<frame>.png (lienzo), ego_<frame>_<obj>_<setup>_{mask,prior}.png
   (de denseDA3_taco, setup da3|mesh), exo_<cam>_<frame>_<obj>_cond.png (referencia IP-Adapter).
Out: result_..._<g>_<s>.png (nativa) + ..._input.png (lienzo pre).
Uso (tfm): python AutoInpainting_taco.py --seq <S> --frame <F> --obj <O> --setup da3 --use-prior
"""
import argparse
import logging
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from diffusers import AutoPipelineForInpainting, DDIMScheduler
from diffusers.image_processor import IPAdapterMaskProcessor
from diffusers.utils import load_image
from transformers import CLIPVisionModelWithProjection

logging.basicConfig(format="[%(asctime)s] %(levelname)s — %(message)s", level=logging.INFO)
log = logging.getLogger(__name__)

# raiz de salida; export TACO_OUT=... para aislar cada camara en su propio arbol
TACO_OUT = Path(os.environ.get('TACO_OUT') or (Path(__file__).parent / 'taco_out'))
# el standalone escribe aparte de compare_taco (que usa results/) para no mezclar layouts
RESULTS_DIR = TACO_OUT / 'results_single'


def aplicar_mascara(imagen_rgb, mascara_l):
    img = np.array(imagen_rgb.convert("RGB"))
    mask = np.array(mascara_l.convert("L"))
    img[mask > 127] = 0
    return Image.fromarray(img)


def cargar_pipeline(ip_adapter_scale=0.9, dtype=torch.float16, low_vram=True):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("Device: %s | dtype: %s | low_vram=%s", device, dtype, low_vram)
    image_encoder = CLIPVisionModelWithProjection.from_pretrained(
        "h94/IP-Adapter", subfolder="models/image_encoder", torch_dtype=dtype)
    pipeline = AutoPipelineForInpainting.from_pretrained(
        "diffusers/stable-diffusion-xl-1.0-inpainting-0.1",
        image_encoder=image_encoder, torch_dtype=dtype, variant="fp16", use_safetensors=True)
    pipeline.scheduler = DDIMScheduler.from_config(pipeline.scheduler.config)
    pipeline.load_ip_adapter("h94/IP-Adapter", subfolder="sdxl_models",
                             weight_name="ip-adapter-plus_sdxl_vit-h.safetensors")
    pipeline.set_ip_adapter_scale(ip_adapter_scale)
    if low_vram and device == "cuda":
        # SDXL+IP-Adapter (~8.7GB) NO cabe en 8.5GB -> Windows desborda a RAM (lentisimo).
        # offload mueve cada componente a GPU solo cuando se usa (el UNet cabe) -> rapido.
        pipeline.enable_model_cpu_offload()
        pipeline.enable_vae_slicing()
    else:
        pipeline = pipeline.to(device)
    log.info("IP-Adapter scale = %.2f", ip_adapter_scale)
    return pipeline


def _fit_size(w, h, longest):
    """(w,h) reescalado para que el lado largo = longest, multiplo de 8."""
    s = longest / float(max(w, h))
    nw, nh = int(round(w * s)), int(round(h * s))
    nw -= nw % 8; nh -= nh % 8
    return max(nw, 8), max(nh, 8)


def ejecutar_inpainting(pipeline, img_path, mask_path, cond_path, out_dir, tag_base,
                        prior_path=None, guidance=7.5, strength=0.90, guidance_rescale=0.7,
                        steps=60, seed=1024, out_size=None, save_input=True):
    device = next(pipeline.unet.parameters()).device
    imagen_lienzo = load_image(str(img_path)).convert("RGB")
    imagen_mascara = load_image(str(mask_path)).convert("L")
    imagen_referencia_clip = load_image(str(cond_path)).convert("RGB")

    if prior_path:
        tag = "_withprior"
        canvas = load_image(str(prior_path)).convert("RGB")
    else:
        tag = "_negro"
        canvas = aplicar_mascara(imagen_lienzo, imagen_mascara)

    native_size = canvas.size          # (W,H) nativo -> el resultado se devuelve a este tamano
    canvas_native = canvas             # lienzo de entrada (lo que ve el inpainting, pre)
    mask_proc = imagen_mascara
    # out_size: reescala lienzo+mascara (lado largo = out_size) para que SDXL no
    # corra a resolucion nativa (1920x1080) -> evita offload de VRAM y acelera mucho.
    if out_size:
        nw, nh = _fit_size(*canvas.size, out_size)
        canvas = canvas.resize((nw, nh), Image.LANCZOS)
        mask_proc = imagen_mascara.resize((nw, nh), Image.NEAREST)

    # la mascara de atencion del IP-Adapter debe tener el MISMO aspecto que el lienzo que se
    # genera (si se fija a 1024x1024 con lienzo 16:9, la region de atencion queda achatada)
    pw, ph = canvas.size
    processor = IPAdapterMaskProcessor()
    ip_adapter_masks = processor.preprocess([mask_proc], height=ph, width=pw)

    generator = torch.Generator(device=device).manual_seed(seed)
    log.info("seed=%d guidance=%.1f strength=%.2f steps=%d prior=%s", seed, guidance, strength, steps, bool(prior_path))

    resultado = pipeline(
        prompt="alta resolución, render 8k, obra maestra fotográfica, hiperrealista",
        negative_prompt="baja calidad, artefactos, deforme, geometría pobre, peor calidad, resolución baja",
        image=canvas,
        mask_image=mask_proc,
        ip_adapter_image=[imagen_referencia_clip],
        num_inference_steps=steps,
        guidance_scale=guidance,
        guidance_rescale=guidance_rescale,
        strength=strength,
        generator=generator,
        cross_attention_kwargs={"ip_adapter_masks": ip_adapter_masks},
    ).images[0]

    # devolver a resolucion NATIVA para que sea comparable con la ego / el prior
    if resultado.size != native_size:
        resultado = resultado.resize(native_size, Image.LANCZOS)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{tag_base}{tag}_{guidance}_{strength}.png"
    resultado.save(out_path)
    if save_input:
        # el INPUT que ve el inpainting (pre): lienzo/prior nativo + overlay de la mascara
        canvas_native.save(out_dir / f"{tag_base}{tag}_input.png")
    log.info("Guardado → %s", out_path)
    return resultado


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Inpainting SDXL + IP-Adapter Plus (TACO)")
    ap.add_argument("--acc", default="(brush, brush, bowl)")
    ap.add_argument("--seq", default="20230919_036")
    ap.add_argument("--frame", type=int, default=100)
    ap.add_argument("--obj", default="target_024")
    ap.add_argument("--cam", default="21218078")
    ap.add_argument("--setup", choices=["da3", "mesh"], default="da3",
                    help="prior/mascara a usar (da3=mascara DA3, mesh=mascara malla)")
    ap.add_argument("--use-prior", action="store_true")
    ap.add_argument("--strength", type=float, default=0.75,
                    help="<1 deja ver el prior (0.75 def.); ~0.99 regenera desde ruido")
    ap.add_argument("--guidance", type=float, default=7.5)
    ap.add_argument("--scale", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--size", type=int, default=1024,
                    help="lado largo al que corre SDXL (resultado vuelve a nativo); nativo=lentisimo")
    a = ap.parse_args()

    d = TACO_OUT / a.acc / a.seq / str(a.frame)
    base = f"ego_{a.frame}_{a.obj}_{a.setup}"   # salidas de denseDA3_taco
    img_path = d / f"ego_{a.frame}.png"
    mask_path = d / f"{base}_mask.png"
    cond_path = d / f"exo_{a.cam}_{a.frame}_{a.obj}_cond.png"
    prior_path = (d / f"{base}_prior.png") if a.use_prior else None

    for label, p in [("img", img_path), ("mask", mask_path), ("cond", cond_path)]:
        assert p.exists(), f"{label} no existe: {p}"
    if prior_path is not None:
        assert prior_path.exists(), f"prior no existe: {prior_path}"

    out_dir = RESULTS_DIR / a.acc / a.seq / str(a.frame)
    tag_base = f"result_{a.cam}_{a.obj}_{a.setup}"

    pipeline = cargar_pipeline(ip_adapter_scale=a.scale)
    ejecutar_inpainting(pipeline, img_path, mask_path, cond_path, out_dir, tag_base,
                        prior_path=prior_path, strength=a.strength, guidance=a.guidance,
                        seed=a.seed, steps=a.steps, out_size=a.size)
    print("end")
