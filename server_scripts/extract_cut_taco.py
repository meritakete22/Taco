"""Extrae del dataset TACO las accs `(cut*` que se excluyeron en la primera descompresion.

Recorre todos los .zip de --zips y extrae las entradas cuyo path contiene una acc `(cut`,
saltando lo que ya exista en --dest. En Allocentric_RGB_Videos y 2D_Segmentation solo se
extraen los ficheros de la cam 21218078 (igual que en la extraccion original).

Uso (servidor):
  python extract_cut_taco.py --zips /mnt/HHD8TB/shared_HHD/datasets_luis/taco \
      --dest /mnt/HHD8TB/shared_HHD/datasets_luis/taco
"""
import argparse, glob, os, zipfile

CAM = "21218078"
CAM_ONLY_DIRS = ("Allocentric_RGB_Videos", "2D_Segmentation")
# carpetas raiz del dataset: todo prefijo interno del zip ANTES de una de estas se recorta
# (p.ej. 21218078.zip trae cephfs_yili/backup/.../TACO_Dataset_V1/Allocentric_RGB_Videos/...)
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


def want(name):
    if "(cut" not in name or name.endswith("/"):
        return False
    if any(d in name for d in CAM_ONLY_DIRS) and CAM not in os.path.basename(name):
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
        cut_entries = [n for n in zf.namelist() if want(n)]
        print(f"[{os.path.basename(zp)}] entradas cut a considerar: {len(cut_entries)}")
        for n in cut_entries:
            rel = relpath(n)
            if rel is None:
                continue
            dest = os.path.join(a.dest, rel)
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
        zf.close()
    print(f"\nExtraidos: {total['extraidos']} | ya existian: {total['existian']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--zips", required=True, help="carpeta con los .zip del dataset")
    ap.add_argument("--dest", required=True, help="raiz del dataset extraido (TACO_DATASET)")
    main(ap.parse_args())
