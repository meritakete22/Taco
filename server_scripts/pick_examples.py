"""Selecciona los montajes mas ilustrativos a partir de una tabla de eval_cnet.

Rankea por ΔLPIPS = LPIPS(base) - LPIPS(cnet_da3)  (positivo = el ControlNet mejora) y copia los
montajes correspondientes a <outdir>/, con nombre  <grupo><rank>_dLPIPS<±v>_<seq>_f<F>_s<S>.png:
  top<N>      : donde mas gana el ControlNet-da3   (la historia positiva)
  peor<N>     : donde pierde                        (limitaciones, honestidad)
  meshfail<N> : donde cnet_mesh pierde mas vs base  (apoya "el formato importa mas que la precision")
  recup<N>    : seqs indicadas con --recover        (p.ej. las cut recuperadas con la cam nueva)

Uso (servidor):
  python pick_examples.py --tsv taco_out/eval_cnet_cam2.tsv --outdir reunion2/montajes \
      --recover 20231020_254 20231020_255 20231020_256
"""
import argparse, csv, glob, os, shutil
from collections import defaultdict


def load(tsv):
    """{(seq,frame,strength): {variant: lpips}} + obj por seq."""
    d, objs = defaultdict(dict), {}
    for r in csv.DictReader(open(tsv), delimiter="\t"):
        k = (r["seq"], r["frame"], r["strength"])
        try:
            d[k][r["variant"]] = float(r["LPIPS"])
        except (ValueError, KeyError):
            continue
        objs[r["seq"]] = r["obj"]
    return d, objs


def copy_montage(seq, F, S, dst_base, outdir):
    """Busca el montaje de esa (seq,frame,strength) y lo copia. True si lo encontro."""
    pat = os.path.join("taco_out", "pruebas_cnet", f"montage_{seq}_f{F}_*_s{S}.png")
    m = sorted(glob.glob(pat))
    if not m:
        return False
    os.makedirs(outdir, exist_ok=True)
    shutil.copy(m[0], os.path.join(outdir, dst_base))
    return True


def dump(items, grupo, outdir, n):
    hechos = 0
    for i, (delta, seq, F, S) in enumerate(items[:n], 1):
        name = f"{grupo}{i:02d}_dLPIPS{delta:+.3f}_{seq}_f{F}_s{S}.png"
        if copy_montage(seq, F, S, name, outdir):
            hechos += 1
            print(f"  OK {name}")
        else:
            print(f"  [sin montaje] {seq} f{F} s{S}")
    print(f"[{grupo}] copiados {hechos}/{min(n, len(items))}\n")


def main(a):
    d, objs = load(a.tsv)
    gana, pierde, meshfail, recup = [], [], [], []
    for (seq, F, S), v in d.items():
        if "base" not in v:
            continue
        if "cnet_da3" in v:
            delta = v["base"] - v["cnet_da3"]          # + = da3 mejora
            (gana if delta >= 0 else pierde).append((delta, seq, F, S))
            if seq in a.recover:
                recup.append((delta, seq, F, S))
        if "cnet_mesh" in v:
            meshfail.append((v["base"] - v["cnet_mesh"], seq, F, S))

    gana.sort(reverse=True)      # mayor mejora primero
    pierde.sort()                # mas negativo primero (peor)
    meshfail.sort()              # donde mesh pierde mas vs base
    recup.sort(reverse=True)

    print(f"[tabla] {a.tsv}: {len(d)} combinaciones (seq,frame,strength)\n")
    dump(gana, "top", a.outdir, a.n_top)
    dump(pierde, "peor", a.outdir, a.n_peor)
    dump(meshfail, "meshfail", a.outdir, a.n_mesh)
    if a.recover:
        dump(recup, "recup", a.outdir, a.n_recup)
    print(f"TODO -> {a.outdir}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsv", default="taco_out/eval_cnet_cam2.tsv")
    ap.add_argument("--outdir", default="reunion2/montajes")
    ap.add_argument("--recover", nargs="*", default=[], help="seqs a destacar (p.ej. cut recuperadas)")
    ap.add_argument("--n-top", type=int, default=15, dest="n_top")
    ap.add_argument("--n-peor", type=int, default=8, dest="n_peor")
    ap.add_argument("--n-mesh", type=int, default=8, dest="n_mesh")
    ap.add_argument("--n-recup", type=int, default=8, dest="n_recup")
    main(ap.parse_args())
