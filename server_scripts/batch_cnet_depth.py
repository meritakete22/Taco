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

OUT = "taco_out"


def L(p):
    return Image.open(p).convert("RGB")


def tgt(acc):
    return [p.strip() for p in acc.strip("()").split(",")][-1]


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
    pipe.enable_model_cpu_offload()
    os.makedirs(a.outdir, exist_ok=True)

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
                prior=os.path.join(d, f"{base}_prior.png"),
                cond=os.path.join(d, f"exo_{a.cam}_{F}_{obj}_cond.png"),
                ego=os.path.join(d, f"ego_{F}.png"))
            missing = [k for k, p in paths.items() if not os.path.exists(p)]
            if missing:
                print(f"[skip] {acc}/{seq} f{F}: faltan {missing}")
                continue
            mask = Image.open(paths["mask"]).convert("L")
            init, cond, ego = L(paths["prior"]), L(paths["cond"]), L(paths["ego"])
            prompt = f"a {tgt(acc)}, photorealistic, sharp focus, top-down view"
            W, H = init.size
            nw, nh = _fit_size(W, H, a.size)
            for src in a.sources:
                cp = os.path.join(d, f"ego_{F}_{obj}_depthctrl_{src}.png")
                if not os.path.exists(cp):
                    print(f"[skip] {acc}/{seq} f{F}: falta depthctrl_{src}")
                    continue
                ctrl = L(cp)
                for s in a.strengths:
                    name = (f"result_cnetdepth_{seq}_f{F}_{a.setup}_ctrl{src}_prior_"
                            f"{a.guidance}_{s}.png")
                    outp = os.path.join(a.outdir, name)
                    if os.path.exists(outp):
                        skip += 1
                        continue
                    g = torch.Generator("cuda").manual_seed(a.seed)
                    res = pipe(prompt=prompt, negative_prompt=a.neg,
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
    ap.add_argument("--cam", default="21218078")
    ap.add_argument("--guidance", type=float, default=7.5)
    ap.add_argument("--cnet", type=float, default=0.7)
    ap.add_argument("--cnet-end", type=float, default=0.7, dest="cnet_end")
    ap.add_argument("--ip-scale", type=float, default=0.9, dest="ip_scale")
    ap.add_argument("--neg", default="bad quality, blurry, distorted geometry, extra objects, duplicate")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=1024)
    ap.add_argument("--outdir", default="taco_out/pruebas_cnet")
    main(ap.parse_args())
