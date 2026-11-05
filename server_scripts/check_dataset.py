"""Comprueba que el dataset extraido tiene lo que necesita el pipeline, camara por camara.

Separa dos cosas:
  - COMUN: lo que no depende de la camara (video ego, calibraciones, poses, mallas). Si falta
    algo aqui, la seq no sirve con ninguna camara.
  - POR CAMARA: video allocentrico y mascaras 2D. Cada camara se evalua por separado, porque
    lo normal es tener una extraida entera y otra solo para unos dias.

Un .zip de camara se puede archivar cuando su cobertura incluye las seqs que vas a ejecutar.

Uso (servidor):
  python check_dataset.py --root /mnt/HHD8TB/shared_HHD/datasets_luis/taco --cam 21218078 22070938
  # solo un dia:               --pattern 20231020
  # solo las seqs de un batch: --examples taco_out/examples_cam2.txt
  # listar las seqs que le faltan a una camara:  --detalle 22070938
"""
import argparse, os, sys

COMUN = [
    ("Egocentric_RGB_Videos",         "color.mp4"),
    ("Allocentric_Camera_Parameters", "calibration.json"),
    ("Egocentric_Camera_Parameters",  "egocentric_intrinsic.txt"),
    ("Egocentric_Camera_Parameters",  "egocentric_frame_extrinsic.npy"),
]
POR_CAM = [("Allocentric_RGB_Videos", "{cam}.mp4"), ("2D_Segmentation", "{cam}_masks.npy")]


def seqs_de_examples(path):
    """Lee un examples (lineas 'acc|seq|obj', como las escribe select_accs.py) -> {(acc, seq)}."""
    out = set()
    for linea in open(path, encoding="utf-8"):
        linea = linea.strip()
        if not linea or linea.startswith("#"):
            continue
        campos = linea.split("|") if "|" in linea else linea.split(chr(9))
        if len(campos) >= 2:
            out.add((campos[0].strip(), campos[1].strip()))
    return out


def falta_comun(root, acc, seq):
    """Artefactos no dependientes de camara que faltan en esa seq."""
    faltan = [f"{t}/{f}" for t, f in COMUN
              if not os.path.exists(os.path.join(root, t, acc, seq, f))]
    d = os.path.join(root, "Object_Poses", acc, seq)
    objs = sorted(f[:-4] for f in os.listdir(d) if f.endswith(".npy")) if os.path.isdir(d) else []
    if not objs:
        faltan.append("Object_Poses/*.npy")
    for obj in objs:                                   # target_024 -> 024_cm.obj
        nnn = obj.split("_")[-1]
        if not os.path.exists(os.path.join(root, "object_models_released", f"{nnn}_cm.obj")):
            faltan.append(f"object_models_released/{nnn}_cm.obj")
    return faltan


def tiene_cam(root, acc, seq, cam):
    return all(os.path.exists(os.path.join(root, t, acc, seq, f.format(cam=cam)))
               for t, f in POR_CAM)


def listar(root, pattern, examples):
    base = os.path.join(root, "Object_Poses")
    if not os.path.isdir(base):
        sys.exit(f"[!] no existe {base}: comprueba --root")
    filtro = seqs_de_examples(examples) if examples else None
    pares = []
    for acc in sorted(os.listdir(base)):
        d = os.path.join(base, acc)
        if not os.path.isdir(d):
            continue
        for seq in sorted(os.listdir(d)):
            if not os.path.isdir(os.path.join(d, seq)):
                continue
            if pattern and not any(p in acc or p in seq for p in pattern):
                continue
            if filtro is not None and (acc, seq) not in filtro:
                continue
            pares.append((acc, seq))
    # (13/09/2026) En el servidor --examples dio 0 seqs sin decir por que: ahora lo dice.
    if filtro is not None:
        sin = sorted(filtro - set(pares))
        print(f"[examples] {len(filtro)} seqs en {examples}; {len(sin)} no casan con Object_Poses")
        for acc, seq in sin[:3]:
            print(f"    {acc!r} / {seq!r}  existe_dir={os.path.isdir(os.path.join(base, acc, seq))}")
    return pares


def main(a):
    pares = listar(a.root, a.pattern, a.examples)
    print(f"root={a.root}")
    print(f"seqs en Object_Poses{' (filtradas)' if a.pattern or a.examples else ''}: {len(pares)}\n")

    rotas = [(acc, seq, f) for acc, seq in pares if (f := falta_comun(a.root, acc, seq))]
    ok_comun = [(acc, seq) for acc, seq in pares if (acc, seq) not in {(x, y) for x, y, _ in rotas}]
    print(f"COMUN (video ego, calibraciones, poses, mallas): {len(ok_comun)}/{len(pares)} completas")
    for acc, seq, faltan in rotas[:a.max_show]:
        print(f"    {acc}/{seq}: falta {', '.join(faltan[:4])}")
    if len(rotas) > a.max_show:
        print(f"    ... y {len(rotas) - a.max_show} mas")

    print(f"\nPOR CAMARA (sobre las {len(ok_comun)} seqs con el comun completo)")
    print(f"  {'camara':<12} {'usables':>8} {'sin extraer':>12}   cobertura")
    cobertura = {}
    for cam in a.cam:
        con = [(acc, seq) for acc, seq in ok_comun if tiene_cam(a.root, acc, seq, cam)]
        cobertura[cam] = con
        pct = 100.0 * len(con) / max(len(ok_comun), 1)
        print(f"  {cam:<12} {len(con):>8} {len(ok_comun) - len(con):>12}   {pct:5.1f}%")

    if a.detalle:
        con = set(cobertura.get(a.detalle, []))
        sin = [p for p in ok_comun if p not in con]
        print(f"\n  seqs SIN la camara {a.detalle} ({len(sin)}):")
        for acc, seq in sin[:a.max_show]:
            print(f"    {acc}/{seq}")
        if len(sin) > a.max_show:
            print(f"    ... y {len(sin) - a.max_show} mas")

    print()
    if rotas:
        print(f"[i] {len(rotas)} seqs sin el comun completo: quedan fuera del pipeline con "
              f"CUALQUIER camara. Ojo, el comun NO viene en los zips de camara, asi que esto "
              f"no condiciona si puedes archivarlos.")
    for cam in a.cam:
        n = len(cobertura[cam])
        if n == 0:
            print(f"[--] {cam}: sin extraer. Su zip solo es archivo; moverlo no rompe nada.")
        elif n == len(ok_comun):
            print(f"[OK] {cam}: cobertura total ({n} seqs). Su zip ya no hace falta.")
        else:
            print(f"[OK] {cam}: {n} seqs extraidas. Su zip solo hace falta si quieres MAS seqs "
                  f"de esta camara; para reejecutar lo ya hecho, no.")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/mnt/HHD8TB/shared_HHD/datasets_luis/taco")
    ap.add_argument("--cam", nargs="+", default=["21218078"])
    ap.add_argument("--pattern", nargs="*", help="filtra por subcadena en acc o seq")
    ap.add_argument("--examples", help="fichero examples.txt con las seqs de un batch")
    ap.add_argument("--detalle", help="lista las seqs que NO tienen esa camara")
    ap.add_argument("--max-show", type=int, default=10, dest="max_show")
    sys.exit(main(ap.parse_args()))
