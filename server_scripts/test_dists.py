"""Prueba de que DISTS esta bien enchufada en eval_cnet.py. No toca el dataset.

Se fabrica sus propias imagenes y comprueba las cuatro cosas que fallan cuando una implementacion
esta mal conectada:

  1. dos imagenes IDENTICAS dan ~0                      (si no, la entrada no esta en [0,1])
  2. degradaciones crecientes dan valores crecientes    (si no, esta midiendo otra cosa)
  3. MENOR es mejor, al reves que SSIM                  (la direccion importa para las tablas)
  4. --resize se aplica de verdad antes de medir        (RESIZE cambia el resultado)

Uso (env tfm, desde la carpeta donde este eval_cnet.py):
    python test_dists.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_cnet as E   # noqa: E402  (imprime [DISTS] <fuente> al cargar)


def imagen(seed=0, n=320):
    """Una escena sintetica con estructura y textura: patron suave + grano fino.

    OJO: el PATRON tiene que depender de la semilla, no solo el grano. Con el patron fijo, dos
    semillas distintas daban la misma imagen con otro ruido, y el caso 'otra imagen' salia casi
    perfecto: la comprobacion 3 pasaba por la razon equivocada."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:n, 0:n] / n
    f1, f2, ph = rng.uniform(3, 9), rng.uniform(3, 9), rng.uniform(0, 2 * np.pi)
    ang = rng.uniform(0, np.pi)
    u = x * np.cos(ang) + y * np.sin(ang)
    base = np.stack([np.sin(f1 * np.pi * x + ph) * 0.5 + 0.5,
                     np.cos(f2 * np.pi * y + ph) * 0.5 + 0.5,
                     ((u % 0.4) / 0.4)], -1)
    grano = rng.normal(0, 0.06, (n, n, 3))
    return np.clip(base + grano, 0, 1)


def desenfoca(img, k):
    """Media movil separable: emborrona sin depender de cv2."""
    out = img.copy()
    for eje in (0, 1):
        acc = np.zeros_like(out)
        for d in range(-k, k + 1):
            acc += np.roll(out, d, axis=eje)
        out = acc / (2 * k + 1)
    return out


def u8(x):
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)


def main():
    if E.dists_fn is None:
        print("\nDISTS NO disponible. Instala una:  pip install piq   |   pip install DISTS-pytorch")
        return 1
    print(f"implementacion: {E.DISTS_SRC}\n")

    ref = imagen(0)
    casos = [
        ("identica", ref),
        ("desenfoque leve", desenfoca(ref, 2)),
        ("desenfoque fuerte", desenfoca(ref, 8)),
        ("ruido fuerte", np.clip(ref + np.random.default_rng(1).normal(0, 0.25, ref.shape), 0, 1)),
        ("otra imagen", imagen(99)),
    ]

    E.RESIZE = 256
    print(f"{'caso':22s} {'DISTS v':>9s} {'LPIPS v':>9s} {'SSIM ^':>9s} {'PSNR ^':>9s}")
    vals = []
    for nombre, img in casos:
        P, S, L, C, D = E.metrics(u8(img), u8(ref))
        vals.append(D)
        print(f"{nombre:22s} {D:9.4f} {L:9.4f} {S:9.4f} {P:9.2f}")

    print("\ncomprobaciones")
    ok = True

    c1 = vals[0] < 0.02
    print(f"  1. identica ~ 0                          {vals[0]:.4f}   {'OK' if c1 else 'MAL'}")
    ok &= c1

    c2 = vals[1] < vals[2] and vals[0] < vals[1]
    print(f"  2. crece con la degradacion              {vals[0]:.4f} < {vals[1]:.4f} < {vals[2]:.4f}"
          f"   {'OK' if c2 else 'MAL'}")
    ok &= c2

    # una escena DISTINTA tiene que puntuar peor que cualquier degradacion de la propia referencia
    c3 = vals[4] > vals[2]
    print(f"  3. otra escena peor que el peor deterioro {vals[4]:.4f} > {vals[2]:.4f}"
          f"   {'OK' if c3 else 'MAL'}")
    ok &= c3

    # 4. el resize tiene que cambiar el numero: si no, RESIZE no se esta leyendo
    borrosa = u8(desenfoca(ref, 4))
    E.RESIZE = 256
    d256 = E.metrics(borrosa, u8(ref))[4]
    E.RESIZE = 0
    dnat = E.metrics(borrosa, u8(ref))[4]
    E.RESIZE = 256
    c4 = abs(d256 - dnat) > 1e-6
    print(f"  4. --resize se aplica                    256:{d256:.4f}  nativo({ref.shape[0]}px):"
          f"{dnat:.4f}   {'OK' if c4 else 'MAL, RESIZE no se lee'}")
    ok &= c4

    print("\n" + ("TODO CORRECTO" if ok else "HAY ALGO MAL: no lances el lote"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
