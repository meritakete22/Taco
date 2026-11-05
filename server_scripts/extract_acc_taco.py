"""Extrae del dataset TACO entradas de los .zip filtrando por acc/seq y camara.

Generaliza extract_cut_taco.py: recorre todos los .zip de --zips y extrae las entradas cuyo
path casa con --pattern (subcadena, p.ej. "(cut" o "20231005_187"), recortando los prefijos
internos del zip (cephfs_yili/...). En Allocentric_RGB_Videos y 2D_Segmentation solo extrae
los ficheros de --cam. Salta lo que ya exista en --dest con el mismo tamano (resumible).

Uso (servidor):
  # los .zip estan archivados fuera del disco de trabajo: --zips apunta ahi, --dest al dataset
  python extract_acc_taco.py --zips /mnt/shared_dir/scratch/tfm_luis \
      --dest /mnt/HHD8TB/shared_HHD/datasets_luis/taco \
      --pattern "20231005" --cam 22070938
  # varios patrones (OR):  --pattern "(pour" "(dust"
  # solo listar sin extraer:  --dry-run
"""
import argparse, glob, os, zipfile

CAM_ONLY_DIRS = ("Allocentric_RGB_Videos", "2D_Segmentation")
TOP_DIRS = ("Allocentric_RGB_Videos/", "Egocentric_RGB_Videos/", "2D_Segmentation/",
            "Allocentric_Camera_Parameters/", "Egocentric_Camera_Parameters/",
            "Object_Poses/", "object_models_released/")


def relpath(name):
    """Ruta relativa a la raiz del dataset (recorta prefijos internos del zip); None si no aplica."""
    for top in TOP_DIRS:
        i = name.find(top)
        if i >= 0:
            return name[i:]
    return None


def want(name, patterns, cam):
    if name.endswith("/") or not any(p in name for p in patterns):
        return False
    if any(d in name for d in CAM_ONLY_DIRS) and cam not in os.path.basename(name):
        return False
    return True


def main(a):
    total = dict(extraidos=0, existian=0)
    for zp in sorted(glob.glob(os.path.join(a.zips, "*.zip"))):
        try:
            zf = zipfile.ZipFile(zp)
        except zipfile.BadZipFile:
            print(f"[WARN] zip corrupto, salto: {zp}")
            continue
        entries = [n for n in zf.namelist() if want(n, a.pattern, a.cam)]
        print(f"[{os.path.basename(zp)}] entradas a considerar: {len(entries)}")
        for n in entries:
            rel = relpath(n)
            if rel is None:
                continue
            dest = os.path.join(a.dest, rel)
            if a.dry_run:
                print(f"  (dry) {rel}")
                continue
            if os.path.exists(dest) and os.path.getsize(dest) == zf.getinfo(n).file_size:
                total["existian"] += 1
                continue
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with zf.open(n) as src, open(dest, "wb") as out:
                while True:
                    chunk = src.read(1 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
            total["extraidos"] += 1
            print(f"  OK {rel}")
        zf.close()
    print(f"\nExtraidos: {total['extraidos']} | ya existian: {total['existian']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--zips", required=True, help="carpeta con los .zip del dataset")
    ap.add_argument("--dest", required=True, help="raiz del dataset extraido (TACO_DATASET)")
    ap.add_argument("--pattern", nargs="+", required=True,
                    help="subcadena(s) a buscar en el path (acc, seq o fecha); OR entre varias")
    ap.add_argument("--cam", default="21218078", help="camara exo a extraer en video/masks")
    ap.add_argument("--dry-run", action="store_true", dest="dry_run",
                    help="solo listar lo que se extraeria")
    main(ap.parse_args())
