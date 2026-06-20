"""Lanza el sweep mesh-only (compare_taco.py --setups mesh) para varios acc/seq.

Detecta obj y frames de los ficheros ego_<frame>_<obj>_mesh_prior.png ya generados en
taco_out/<acc>/<seq>/<frame>/ y corre el inpainting prior+negro x strengths a results_mesh.
Una carga de SDXL por seq (subproceso por seq).
"""
import os
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

TFM = r"C:\Users\Luis\miniconda3\envs\tfm\python.exe"
ROOT = Path(__file__).resolve().parent.parent
TACO_OUT = ROOT / "taco_out"
COMPARE = str(ROOT / "visualization" / "compare_taco.py")

ACCS = ["(brush, brush, bowl)", "(brush, brush, box)", "(dust, brush, box)"]
STRENGTHS = ["0.4", "0.75", "0.9"]
GUIDANCES = ["7.5"]
STEPS = "30"
OUTDIR = "results_mesh"
PAT = re.compile(r"^ego_(\d+)_(.+)_mesh_prior\.png$")


def collect():
    """Devuelve {(acc, seq, obj): [frames...]} a partir de los mesh_prior existentes."""
    groups = defaultdict(list)
    for acc in ACCS:
        base = TACO_OUT / acc
        if not base.exists():
            continue
        for p in base.rglob("ego_*_mesh_prior.png"):
            m = PAT.match(p.name)
            if not m:
                continue
            frame, obj = int(m.group(1)), m.group(2)
            seq = p.parent.parent.name
            groups[(acc, seq, obj)].append(frame)
    return groups


def main():
    groups = collect()
    total = sum(len(f) for f in groups.values())
    print(f"[plan] {len(groups)} seqs, {total} frames, strengths={STRENGTHS} -> "
          f"{total*2*len(STRENGTHS)*len(GUIDANCES)} inpaintings\n", flush=True)
    for (acc, seq, obj), frames in sorted(groups.items()):
        frames = sorted(set(frames))
        print(f"\n########## {acc} / {seq} / {obj}  frames={frames} ##########", flush=True)
        cmd = [TFM, COMPARE, "--acc", acc, "--seq", seq, "--obj", obj,
               "--frames", *map(str, frames), "--setups", "mesh",
               "--strengths", *STRENGTHS, "--guidances", *GUIDANCES,
               "--steps", STEPS, "--outdir", OUTDIR]
        rc = subprocess.run(cmd).returncode
        if rc != 0:
            print(f"    [WARN] rc={rc} en {acc}/{seq}", flush=True)
    print("\nDONE", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    sys.exit(main())
