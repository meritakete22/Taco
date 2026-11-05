"""Inventario previo a la comparacion mesh vs meshdepth del PRIOR (apartado 5.2).

Antes de generar nada hay que saber que hay. Por cada (acc, seq, frame) de la lista comprueba
los seis ficheros que hacen falta y dice cuales faltan:

  ego_<F>.png                              el lienzo ego
  exo_<cam>_<F>_<obj>_meshmask.png         silueta exo (la pide denseDA3 --exo-source mesh)
  ego_<F>_<obj>_mask.png                   silueta ego de project_mesh (la usa el setup mesh)
  ego_<F>_<obj>_meshdepth_mask.png   \\     lo que YA deberia existir del lote
  ego_<F>_<obj>_meshdepth_prior.png  /
  ego_<F>_<obj>_mesh_mask.png        \\     lo que hay que generar
  ego_<F>_<obj>_mesh_prior.png       /

Escribe ademas una lista 'acc|seq|obj|frame' con los frames a los que les falta el prior mesh
pero tienen todo lo necesario para generarlo; es la entrada de gen_prior_mesh.sh.

Uso (cualquier env con python):
  python server_scripts/check_priors.py --examples taco_out/examples_cam2.txt --cam 22070938
"""
import argparse
import os

# raiz de salida; export TACO_OUT=... para aislar cada camara en su propio arbol
OUT = os.environ.get("TACO_OUT", "taco_out")


def main(a):
    ejemplos = []
    for linea in open(a.examples):
        linea = linea.strip()
        if not linea:
            continue
        acc, seq, obj = linea.split("|")
        ejemplos.append((acc, seq, obj))

    # nombre -> (cuantos hay, cuantos se esperaban)
    cuenta = {k: 0 for k in ("ego", "meshmask_exo", "mask_ego", "md_mask", "md_prior",
                             "m_mask", "m_prior")}
    total = 0
    pendientes, rotos = [], []

    for acc, seq, obj in ejemplos:
        for F in a.frames:
            d = os.path.join(OUT, acc, seq, str(F))
            hay = {
                "ego":          os.path.join(d, f"ego_{F}.png"),
                "meshmask_exo": os.path.join(d, f"exo_{a.cam}_{F}_{obj}_meshmask.png"),
                "mask_ego":     os.path.join(d, f"ego_{F}_{obj}_mask.png"),
                "md_mask":      os.path.join(d, f"ego_{F}_{obj}_meshdepth_mask.png"),
                "md_prior":     os.path.join(d, f"ego_{F}_{obj}_meshdepth_prior.png"),
                "m_mask":       os.path.join(d, f"ego_{F}_{obj}_mesh_mask.png"),
                "m_prior":      os.path.join(d, f"ego_{F}_{obj}_mesh_prior.png"),
            }
            total += 1
            for k, p in hay.items():
                if os.path.exists(p):
                    cuenta[k] += 1

            tiene_md = os.path.exists(hay["md_mask"]) and os.path.exists(hay["md_prior"])
            tiene_m = os.path.exists(hay["m_mask"]) and os.path.exists(hay["m_prior"])
            puede = all(os.path.exists(hay[k]) for k in ("ego", "meshmask_exo", "mask_ego"))

            if not tiene_md:
                # sin meshdepth no hay comparacion posible en ese frame, se genere o no el mesh
                rotos.append(f"{acc}|{seq}|{obj}|{F}")
            elif not tiene_m and puede:
                pendientes.append(f"{acc}|{seq}|{obj}|{F}")

    etiqueta = {
        "ego":          "lienzo ego",
        "meshmask_exo": "silueta exo (malla)",
        "mask_ego":     "silueta ego (project_mesh)",
        "md_mask":      "mascara  meshdepth",
        "md_prior":     "PRIOR    meshdepth",
        "m_mask":       "mascara  mesh",
        "m_prior":      "PRIOR    mesh",
    }
    print(f"\nraiz: {OUT}")
    print(f"lista: {a.examples}  ({len(ejemplos)} secuencias x {len(a.frames)} frames = {total})\n")
    for k in ("ego", "meshmask_exo", "mask_ego", "md_mask", "md_prior", "m_mask", "m_prior"):
        c = cuenta[k]
        pct = 100.0 * c / total if total else 0.0
        print(f"  {etiqueta[k]:30s} {c:5d}/{total}  {pct:5.1f}%")

    print(f"\n  frames SIN meshdepth (no comparables):        {len(rotos)}")
    print(f"  frames a los que falta el prior mesh:        {len(pendientes)}")

    if pendientes:
        with open(a.out, "w") as fh:
            fh.write("\n".join(pendientes) + "\n")
        print(f"\n  -> lista para generar: {a.out}")
    else:
        print("\n  -> nada que generar: los dos priors estan completos")

    if rotos:
        print("\n  ATENCION: hay frames sin meshdepth. Esos NO se pueden comparar y quedan fuera")
        print("  de las medias pareadas. Los primeros:")
        for r in rotos[:5]:
            print("   ", r)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--examples", default=os.path.join(OUT, "examples_ok.txt"),
                    help="fichero acc|seq|obj")
    ap.add_argument("--frames", type=int, nargs="+", default=[15, 45, 75, 105])
    ap.add_argument("--cam", default="21218078")
    ap.add_argument("--out", default=os.path.join(OUT, "todo_prior_mesh.txt"),
                    help="lista acc|seq|obj|frame de lo que hay que generar")
    main(ap.parse_args())
