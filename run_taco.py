"""Runner general del pipeline TACO: lanza CUALQUIER ejemplo y compara la mascara ego de la
MALLA 3D (setup 'mesh') contra la mascara ego de DA3 (setup 'da3').

Encadena por frame: load_mask (FASE B) -> project_mesh (FASE C1) -> denseDA3_taco (FASE C,
setups da3+mesh) -> compare_taco (FASE D, prior vs negro). Cada paso usa su entorno conda.

In:  --acc/--seq/--obj/--label de TACO + uno o varios --frames.
Out: artefactos en taco_out/<seq>/<frame>/ (mascaras, priors, GLB);
     inpainting + overview en taco_out/<outdir>/<seq>/frame_<F>/.
Uso (desde la raiz):
  python run_taco.py --acc "(cut, knife, pan)" --seq 20231020_236 --obj target_027 \
      --frames 120 --label 4
  python run_taco.py --acc "(cut, knife, bowl)" --seq 20231020_254 --obj target_022 \
      --frames 10 65 --label 4 --strengths 0.6 0.9 --guidances 7.5 --steps 30
"""
import argparse
import os
import subprocess

# rutas de los interpretes conda (sobreescribibles por variable de entorno)
DA3 = os.environ.get("TACO_PY_DA3", r"C:\Users\Luis\miniconda3\envs\da3\python.exe")
TFM = os.environ.get("TACO_PY_TFM", r"C:\Users\Luis\miniconda3\envs\tfm\python.exe")


def run(py, script, *args):
    """Lanza `py script *args` como subproceso y avisa si el codigo de retorno no es 0."""
    print(f">>> {script} {list(args)[:6]} ...", flush=True)
    rc = subprocess.run([py, script, *map(str, args)]).returncode
    if rc != 0:
        print(f"    [WARN] {script} rc={rc}", flush=True)
    return rc


def main(a):
    # Fases B/C por frame; si una falla se ABORTA ese frame (las siguientes dependen de ella).
    done = []
    for frame in a.frames:
        print(f"\n################ {a.acc} / {a.seq} / {a.obj}  frame={frame} ################", flush=True)
        if run(DA3, "load_mask_taco.py", "--acc", a.acc, "--seq", a.seq, "--cam", a.cam,
               "--frame", frame, "--label", a.label, "--obj", a.obj) != 0:
            print(f"[ABORT frame {frame}] fallo load_mask", flush=True); continue
        if run(DA3, "project_mesh_taco.py", "--acc", a.acc, "--seq", a.seq, "--cam", a.cam,
               "--frame", frame, "--label", a.label, "--obj", a.obj) != 0:
            print(f"[ABORT frame {frame}] fallo project_mesh", flush=True); continue
        dense = ["--acc", a.acc, "--seq", a.seq, "--cam", a.cam, "--frame", frame,
                 "--obj", a.obj, "--setups", *a.setups, "--exo-source", a.exo_source]
        if a.export_glb:
            dense.append("--export-glb")
        if run(DA3, "denseDA3_taco.py", *dense) != 0:
            print(f"[ABORT frame {frame}] fallo denseDA3", flush=True); continue
        done.append(frame)

    # FASE D una sola vez con TODOS los frames -> SDXL se carga 1 vez (no 1 por frame).
    if done:
        run(TFM, "visualization/compare_taco.py", "--seq", a.seq, "--cam", a.cam,
            "--obj", a.obj, "--frames", *done, "--setups", *a.setups,
            "--strengths", *a.strengths, "--guidances", *a.guidances,
            "--steps", a.steps, "--outdir", a.outdir)
    else:
        print("[WARN] ningun frame completo las fases B/C; no se lanza inpainting", flush=True)
    print("\nDONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Pipeline TACO para cualquier ejemplo (mascara malla vs DA3)")
    ap.add_argument("--acc", required=True)
    ap.add_argument("--seq", required=True)
    ap.add_argument("--obj", required=True)
    ap.add_argument("--cam", default="21218078")
    ap.add_argument("--label", type=int, default=4)
    ap.add_argument("--frames", type=int, nargs="+", required=True)
    ap.add_argument("--setups", nargs="+", default=["da3", "mesh"],
                    help="da3 (mascara DA3) | mesh (mascara malla)")
    ap.add_argument("--exo-source", choices=["mesh", "label"], default="mesh")
    ap.add_argument("--strengths", nargs="+", default=["0.6", "0.9"])
    ap.add_argument("--guidances", nargs="+", default=["7.5"])
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--export-glb", action="store_true")
    ap.add_argument("--outdir", default="results")
    a = ap.parse_args()
    main(a)
