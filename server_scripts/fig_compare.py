"""Montajes comparativos para la memoria y la presentacion.

Arma una fila por ejemplo con las celdas que se le pidan (lienzo, resultado, mapa de control,
ego real, vista alocentrica), recortadas al objeto, etiquetadas y a la misma altura. Varios
ejemplos se apilan en una sola imagen. Con --minis, en vez del montaje escribe cada celda del
PRIMER ejemplo como miniatura cuadrada para los diagramas TikZ (mini_<nombre>.png).

Las columnas se dan con --cols, cada una "tipo:setup:extra=Etiqueta". Lado EGO (recorte a la
bbox de la silueta ego ego_<F>_<obj>_<setup>_mask.png):
  ego                         -> ego_<F>.png (la imagen objetivo)
  canvas:<setup>:prior|void   -> ego_<F>_<obj>_<setup>_prior.png / _void.png
  mask:<setup>                -> ego_<F>_<obj>_<setup>_mask.png (la silueta ego)
  ctrl:<setup>:<fuente>       -> ego_<F>_<obj>_depthctrl_<fuente>.png
  res:<setup>:base|void       -> generador VIEJO (AutoInpainting_taco.py, DDIM), lienzo prior/negro
  res:<setup>:<variante>      -> generador del metodo, con la MISMA sintaxis que eval_cnet.py:
                                 cnet[void][pold][ip<x>]_<tag>, p.ej. cnetpold_priorbench6lift1c0
                                 (metodo), cnetvoidpold_priorbench6lift1c0 (sin prior),
                                 cnetpold_da3 (oracle a 0.7)
Lado EXO (recorte a la silueta exo exo_<cam>_<F>_<obj>_meshmask.png, camara --cam):
  exo                         -> exo_<cam>_<F>.png (con margen ancho: --exo-wide)
  sil                         -> la silueta exo proyectada
  annot                       -> la anotacion 2D de TACO (exo_<cam>_<F>_<obj>_mask.png)
  exodepth                    -> exo_<F>_<obj>_benchdepth_vis.png (denseDA3 --dump-depth)
  ref                         -> exo_<cam>_<F>_<obj>_cond.png, el recorte del IP-Adapter (sin recortar)
Un "*" detras del tipo (p.ej. "ctrl*:...", "ego*") deja el frame COMPLETO, sin recorte.

Presets (--fig). {S} = --setup. Los marcados con (m) usan el generador del metodo con el prompt
generico (pold): sirven para los arboles taco_out_metodo_22139908_d<dia> de los dias de test.
  galeria      (m) ego | sin prior | prior sin profundidad (CN 0) | metodo (CN 0.2) | oracle 0.7
  prior        (m) ego | lienzo sin objeto | sin prior | lienzo con el prior | prior (CN 0, sin profundidad)
  procedencia  (m) referencia | silueta | void | prior          (figura 4.6)
  control      (m) prior | mapa del metodo | ego real | mapa oracle, frame completo (figura 4.7)
  oracle       (m) ego | metodo | ControlNet 0.7 (mapa estimado) | oracle 0.7 | mapa oracle
  minis        (m) miniaturas de los diagramas (figuras 4.1 y 4.5, con el mapa de control); usar con --minis DIR
  vistas           ego | 1, 3 y 6 vistas (validacion 20231020, prompt con el objeto)
  prior_ddim       la version del 20/09: "sin prior" del generador VIEJO (mezcla de pipelines)
  mapas            ego | c0 | mapa | ControlNet 0.2 (prompt con el objeto)

Los ejemplos salen de --seqs (a mano) o se eligen por LPIPS de un TSV con --rank-tsv:
--pick best | worst | spread (mejor, intermedios y peor), sobre --rank-variant, en el MISMO
frame y strength que el montaje.

Uso tipico (servidor, en tacoScripts; env da3):
  D=20231027; T=$PWD/taco_out_metodo_22139908_d$D
  TACO_OUT=$T "$TACO_PY_DA3" fig_compare.py --fig galeria --examples taco_out/examples_22139908_$D.txt \\
      --rank-tsv $T/eval_cnet_r256_tabla6_22139908.tsv --pick spread --n 4 --out figs/galeria_$D.png
  TACO_OUT=$T "$TACO_PY_DA3" fig_compare.py --fig minis --examples taco_out/examples_22139908_$D.txt \\
      --seqs 20231027_015 --minis figs/minis_$D
"""
import argparse, csv, os, re, statistics, sys
import numpy as np
import cv2
from PIL import Image

# el script puede vivir en server_scripts/ (repo) o plano junto a viz_utils (servidor)
_aqui = os.path.dirname(os.path.abspath(__file__))
for _p in (_aqui, os.path.dirname(_aqui), os.getcwd()):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from visualization.viz_utils import load, bbox_of
except ImportError:                      # en el servidor los scripts van planos
    from viz_utils import load, bbox_of

OUT = os.environ.get("TACO_OUT", "taco_out")
G = "7.5"
CELL_H = 300
GAP = 8                                  # separacion blanca entre celdas y entre filas
MINI = 300                               # lado de las miniaturas de los diagramas
LADO_EXO = {"exo", "sil", "annot", "exodepth"}
METODO = "cnetpold_prior{S}c0.2"         # metodo congelado (rama A, 03/10): CN 0.2, prompt generico
SIN_PROF = "cnetpold_prior{S}c0"         # el mismo con el ControlNet a 0: prior sin profundidad

PRESETS = {
    # (20/10/2026) Rotulos con letra, como el resto de figuras de la memoria, y terminos S20.
    "galeria": ["ego=(a) real egocentric frame",
                "res:{S}:cnetvoidpold_prior{S}c0=(b) no prior",
                "res:{S}:" + SIN_PROF + "=(c) prior, no depth conditioning",
                "res:{S}:" + METODO + "=(d) method",
                "res:{S}:cnetpold_da3=(e) oracle"],
    "prior": ["ego=(a) real egocentric frame",
              "canvas:{S}:void=(b) void canvas",
              "res:{S}:cnetvoidpold_prior{S}c0=(c) result, no prior",
              "canvas:{S}:prior=(d) prior",
              "res:{S}:" + SIN_PROF + "=(e) result with the prior"],
    "procedencia": ["ref=(a) reference image",   # (26/10, S20)
                    "mask:{S}=(b) silhouette",
                    "canvas:{S}:void=(c) void canvas",   # (25/10, S20: "void canvas")
                    "canvas:{S}:prior=(d) prior"],
    # (05/10/2026, Luis) el prior y el mapa que DA3 saca de el, junto a la ego real y su mapa
    "control": ["canvas*:{S}:prior=(a) prior",
                "ctrl*:{S}:prior{S}=(b) control depth map",
                "ego*=(c) real egocentric frame",
                "ctrl*:{S}:da3=(d) upper bound"],  # pie de la figura 4.6 (Luis, 20/10/2026)
    "oracle": ["ego=(a) real egocentric frame",
               "res:{S}:" + METODO + "=(b) method",
               "res:{S}:cnetpold_prior{S}=(c) method, depth control 0.7",   # (26/10, Luis)
               "res:{S}:cnetpold_da3=(d) oracle",
               "ctrl:{S}:da3=(e) oracle control depth map"],
    # (25/10/2026, reunion del 05/10) el generador sin la imagen de referencia inventa el objeto.
    # Las dos sin ControlNet (CN 0), como la ablacion IP=0 de validacion (ip0val).
    "semantica": ["ego=(a) real egocentric frame",
                  "ref=(b) reference image",
                  "canvas:{S}:prior=(c) prior",
                  "res:{S}:cnetpoldip0_prior{S}c0=(d) without the reference image",
                  "res:{S}:" + SIN_PROF + "=(e) with the reference image"],
    # nombres = ficheros mini_<nombre>.png que cargan fig_dataset.tex y fig_pipeline.tex
    "minis": ["exo=exo", "sil=sil", "annot=gt", "exodepth=depth",
              "ego=ego", "ego*=ego_full", "mask:{S}=mask",
              "canvas:{S}:void=void", "canvas*:{S}:void=void_full",
              "canvas:{S}:prior=prior", "ref=ref", "ctrl:{S}:prior{S}=ctrl",
              "res:{S}:" + METODO + "=result"],
    "vistas": ["ego=target (real ego)",
               "res:bench1:cnet_priorbench3lift1c0=1 view",
               "res:bench3lift1:cnet_priorbench3lift1c0=3 views",
               "res:bench6lift1:cnet_priorbench3lift1c0=6 views"],
    "prior_ddim": ["ego=target (real ego)",
                   "canvas:{S}:void=canvas, object removed",
                   "res:{S}:void=result, no prior (old generator)",
                   "canvas:{S}:prior=canvas with the prior",
                   "res:{S}:cnet_prior{S}c0=result, method"],
    "mapas": ["ego=target (real ego)",
              "res:{S}:cnet_prior{S}c0=no ControlNet",
              "ctrl:{S}:prior{S}=control map",
              "res:{S}:cnet_prior{S}c0.2=ControlNet 0.2"],
}


def leer_examples(p):
    ex = []
    with open(p, encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                a, s, o = ln.split("|")
                ex.append((a.strip(), s.strip(), o.strip()))
    return ex


def ruta_res(setup, extra, seq, fr, s, acc):
    """Ruta de un resultado. Misma logica que variant_path() de eval_cnet.py."""
    if extra in ("base", "void"):
        sufijo = "withprior" if extra == "base" else "negro"
        return os.path.join(OUT, "results_cnet_base", acc, seq, f"frame_{fr}", setup,
                            f"result_{setup}_{sufijo}_{G}_{s}.png")
    pref, _, ctrl = extra.partition("_")
    m = re.fullmatch(r"cnet(void)?(pold)?(?:ip([0-9.]+))?", pref)
    if not m or not ctrl:
        raise SystemExit(f"[!] variante desconocida: {extra}")
    canvas = ("void" if m.group(1) else "prior") + ("_pold" if m.group(2) else "")
    if m.group(3):
        canvas += f"_ip{m.group(3)}"
    return os.path.join(OUT, "pruebas_cnet",
                        f"result_cnetdepth_{seq}_f{fr}_{setup}_ctrl{ctrl}_{canvas}_{G}_{s}.png")


def ruta(col, acc, seq, obj, fr, s, cam):
    """Ruta del PNG de una celda. col = (tipo, setup, extra, completo)."""
    tipo, setup, extra, _ = col
    d = os.path.join(OUT, acc, seq, str(fr))
    rutas = {
        "ego": lambda: os.path.join(d, f"ego_{fr}.png"),
        "canvas": lambda: os.path.join(d, f"ego_{fr}_{obj}_{setup}_{extra}.png"),
        "mask": lambda: os.path.join(d, f"ego_{fr}_{obj}_{setup}_mask.png"),
        "ctrl": lambda: os.path.join(d, f"ego_{fr}_{obj}_depthctrl_{extra}.png"),
        "res": lambda: ruta_res(setup, extra, seq, fr, s, acc),
        "exo": lambda: os.path.join(d, f"exo_{cam}_{fr}.png"),
        "sil": lambda: os.path.join(d, f"exo_{cam}_{fr}_{obj}_meshmask.png"),
        "annot": lambda: os.path.join(d, f"exo_{cam}_{fr}_{obj}_mask.png"),
        "exodepth": lambda: os.path.join(d, f"exo_{fr}_{obj}_benchdepth_vis.png"),
        "ref": lambda: os.path.join(d, f"exo_{cam}_{fr}_{obj}_cond.png"),
    }
    if tipo not in rutas:
        raise SystemExit(f"[!] tipo de columna desconocido: {tipo}")
    return rutas[tipo]()


def parse_cols(specs, setup):
    cols = []
    for sp in specs:
        cuerpo, _, etiqueta = sp.partition("=")
        cuerpo = cuerpo.format(S=setup)
        partes = cuerpo.split(":")
        tipo = partes[0]
        completo = tipo.endswith("*")
        tipo = tipo.rstrip("*")
        st = partes[1] if len(partes) > 1 and partes[1] else setup
        extra = partes[2] if len(partes) > 2 else ""
        cols.append(((tipo, st, extra, completo), (etiqueta or cuerpo).format(S=setup)))
    return cols


def area_silueta(acc, seq, obj, fr, setup):
    """Fraccion del frame ego que ocupa la silueta (None si no hay mascara)."""
    p = os.path.join(OUT, acc, seq, str(fr), f"ego_{fr}_{obj}_{setup}_mask.png")
    if not os.path.exists(p):
        return None
    m = np.array(Image.open(p).convert("L")) > 127
    return float(m.mean())


def holgura_borde(acc, seq, obj, fr, setup):
    """(25/10/2026) Distancia minima de la silueta ego al borde del frame, como fraccion del lado
    (0 = toca el borde; None si no hay mascara). Sirve para quedarse con objetos enteros en cuadro."""
    p = os.path.join(OUT, acc, seq, str(fr), f"ego_{fr}_{obj}_{setup}_mask.png")
    if not os.path.exists(p):
        return None
    m = np.array(Image.open(p).convert("L")) > 127
    ys, xs = np.nonzero(m)
    if not len(xs):
        return None
    h, w = m.shape
    return min(xs.min() / w, (w - 1 - xs.max()) / w, ys.min() / h, (h - 1 - ys.max()) / h)


def lpips_de(tsv, variante, strength, frame):
    val = {}
    with open(tsv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["variant"] != variante or abs(float(r["strength"]) - float(strength)) > 1e-9:
                continue
            if int(float(r["frame"])) != int(frame):
                continue
            val[(r["acc"], r["seq"])] = float(r["LPIPS"])
    return val


def elegir(ex, tsv, variante, strength, frame, pick, n, setup=None, min_area=0.0, borde=0.0, menos=None):
    """Ordena los ejemplos por LPIPS de una variante EN el frame y strength del montaje.
    (20/10/2026) Con min_area > 0 descarta antes los ejemplos cuya silueta ego ocupa menos de esa
    fraccion del frame: con el objeto casi fuera de cuadro el recorte es una tira de pocos pixeles,
    ilegible en una figura, y su LPIPS es casi 0 porque casi no hay nada que generar.
    (25/10/2026) Con borde > 0 descarta las siluetas a menos de esa fraccion del lado del borde del
    frame (objeto cortado). Con menos=VARIANTE ordena por LPIPS(variante) - LPIPS(menos): con
    pick=worst salen los ejemplos donde mas pierde la variante frente a la otra."""
    val = lpips_de(tsv, variante, strength, frame)
    if menos:
        otra = lpips_de(tsv, menos, strength, frame)
        val = {k: v - otra[k] for k, v in val.items() if k in otra}
    con = [(val[(a, s)], (a, s, o)) for a, s, o in ex if (a, s) in val]
    if min_area > 0:
        antes = len(con)
        con = [c for c in con if (area_silueta(*c[1], frame, setup) or 0.0) >= min_area]
        print(f"[rank] silueta ego >= {100 * min_area:.1f}% del frame: quedan {len(con)} de {antes}")
    if borde > 0:
        antes = len(con)
        con = [c for c in con if (holgura_borde(*c[1], frame, setup) or 0.0) >= borde]
        print(f"[rank] silueta ego a >= {100 * borde:.1f}% del borde (objeto entero): quedan {len(con)} de {antes}")
    if not con:
        raise SystemExit(f"[!] ninguna seq del examples esta en {tsv} con variant={variante} f{frame}")
    con.sort()
    if pick == "best":
        sel = con[:n]
    elif pick == "worst":
        sel = con[-n:]
    else:                                  # spread: mejor, intermedios, peor
        idx = [round(i * (len(con) - 1) / max(n - 1, 1)) for i in range(n)]
        sel = [con[i] for i in dict.fromkeys(idx)]
    print(f"[rank] LPIPS de {variante}{' - ' + menos if menos else ''} f{frame}: min {con[0][0]:.3f} · mediana "
          f"{statistics.median(v for v, _ in con):.3f} · max {con[-1][0]:.3f} (n={len(con)})")
    for v, (a, s, o) in sel:
        print(f"   {v:.3f}  {a}/{s}")
    return [e for _, e in sel]


def caja(mask_path, rel):
    """bbox con margen relativo al tamano del objeto, en coordenadas de la mascara."""
    if not os.path.exists(mask_path):
        return None, None
    m = np.array(Image.open(mask_path).convert("L"))
    bb = bbox_of(m, pad=0)
    if bb is None:
        return None, m.shape
    y0, y1, x0, x1 = bb
    p = int(rel * max(y1 - y0, x1 - x0))
    H, W = m.shape
    return (max(y0 - p, 0), min(y1 + p, H), max(x0 - p, 0), min(x1 + p, W)), m.shape


def recorta(img, bb, forma):
    """Recorta img con una bbox calculada sobre una mascara de tamano `forma` (se escala si la
    imagen tiene otra resolucion, p.ej. el mapa de profundidad exo)."""
    if bb is None:
        return img
    fy, fx = img.shape[0] / forma[0], img.shape[1] / forma[1]
    y0, y1, x0, x1 = bb
    return img[int(y0 * fy):max(int(y1 * fy), int(y0 * fy) + 1),
               int(x0 * fx):max(int(x1 * fx), int(x0 * fx) + 1)]


def a_alto(img, h):
    w = max(int(img.shape[1] * h / max(img.shape[0], 1)), 1)
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


def falta(h, w=None):
    w = w or h
    c = np.full((h, w, 3), 235, np.uint8)
    cv2.putText(c, "missing", (10, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 200), 2)
    return c


def celdas_ejemplo(cols, acc, seq, obj, fr, s, a):
    """Lista de (imagen recortada o None, etiqueta) de un ejemplo, o None si no hay mascara ego."""
    d = os.path.join(OUT, acc, seq, str(fr))
    bb_ego, f_ego = caja(os.path.join(d, f"ego_{fr}_{obj}_{a.setup}_mask.png"), a.ego_pad)
    if bb_ego is None:
        print(f"[skip] sin mascara ego (o vacia) en {seq} f{fr}")
        return None
    bb_exo, f_exo = caja(os.path.join(d, f"exo_{a.cam}_{fr}_{obj}_meshmask.png"), a.exo_pad)
    bb_exo_w, _ = caja(os.path.join(d, f"exo_{a.cam}_{fr}_{obj}_meshmask.png"), a.exo_wide)
    out, faltan = [], 0
    for col, etiqueta in cols:
        tipo, _, _, completo = col
        img = load(ruta(col, acc, seq, obj, fr, s, a.cam))
        if img is None:
            faltan += 1
            print(f"   [falta] {ruta(col, acc, seq, obj, fr, s, a.cam)}")
        elif completo or tipo == "ref":
            pass
        elif tipo in LADO_EXO:
            if bb_exo is None:
                print(f"   [!] sin silueta exo de la cam {a.cam}: {tipo} va sin recortar")
            else:
                img = recorta(img, bb_exo_w if tipo == "exo" else bb_exo, f_exo)
        else:
            img = recorta(img, bb_ego, f_ego)
        out.append((img, etiqueta))
    if faltan:
        print(f"[!] {seq} f{fr}: faltan {faltan} de {len(cols)} celdas")
    return out


# (20/10/2026, Luis) Rotulos con el estilo de la figura 3.2 de la memoria (Images/estilo_fig.py):
# Arial, negro sobre blanco, centrados DEBAJO de cada panel, letra al 2.23 % del ancho total (42 px
# en 1880, ~10 pt a \textwidth). Si no cabe en el panel se parte en dos lineas; no se encoge.
# En el servidor no hay Arial del sistema: copiar C:\Windows\Fonts\arial.ttf junto al script.
FRAC_ROTULO = 42 / 1880


def fuente(px):
    from PIL import ImageFont
    # Linux distingue mayusculas: copiada desde Windows la fuente puede llegar como ARIAL.TTF
    cands = ["arial.ttf"] + [os.path.join(d, n) for d in (_aqui, os.getcwd())
                             for n in ("arial.ttf", "ARIAL.TTF", "Arial.ttf")]
    for f in cands:
        try:
            return ImageFont.truetype(f, int(px))
        except OSError:
            pass
    print("[!] sin arial.ttf: los rotulos NO saldran con el estilo de la memoria")
    try:
        return ImageFont.truetype("DejaVuSans.ttf", int(px))
    except OSError:
        return ImageFont.load_default()


def lineas(draw, texto, font, ancho):
    if draw.textbbox((0, 0), texto, font=font)[2] <= ancho or " " not in texto:
        return [texto]
    p = texto.split(" ")
    cands = [(" ".join(p[:k]), " ".join(p[k:])) for k in range(1, len(p))]
    return list(min(cands, key=lambda ab: max(draw.textbbox((0, 0), s, font=font)[2] for s in ab)))


ANCHO_FIG = 2600                         # px; el tamano impreso del rotulo lo fija FRAC_ROTULO


def montaje(filas_celdas, a):
    """(20/10/2026) Rejilla de celdas del MISMO tamano, como las figuras de la memoria: cada imagen
    se encaja (sin deformar) en su celda sobre blanco, las columnas quedan alineadas entre filas y
    los rotulos van una sola vez, debajo de la ultima fila, centrados en su columna. La celda toma
    la relacion de aspecto MEDIANA de todas las imagenes. Antes cada fila se escalaba a la misma
    altura y, con recortes de aspecto distinto, las filas salian de anchos distintos y los rotulos
    se pisaban."""
    from PIL import ImageDraw
    ncol = max(len(f) for f in filas_celdas)
    ims = [[im if im is not None else falta(CELL_H) for im, _ in f] for f in filas_celdas]
    asp = statistics.median(im.shape[1] / max(im.shape[0], 1) for f in ims for im in f)
    cw = (ANCHO_FIG - (ncol - 1) * GAP) // ncol
    ch = int(min(max(cw / asp, 0.6 * cw), 1.4 * cw))
    px = int(round(a.font * ANCHO_FIG))
    font = fuente(px)
    tmp = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    etiquetas = [e for _, e in filas_celdas[-1]]
    ls = [lineas(tmp, e, font, cw) for e in etiquetas]
    banda = int(px * (0.35 + 1.2 * max(len(l) for l in ls)))
    alto = len(ims) * ch + (len(ims) - 1) * GAP
    fig = Image.new("RGB", (ANCHO_FIG, alto + banda), (255, 255, 255))
    for r, fila in enumerate(ims):
        for c, im in enumerate(fila):
            p = Image.fromarray(im)
            f = min(cw / p.width, ch / p.height)
            p = p.resize((max(1, int(p.width * f)), max(1, int(p.height * f))), Image.LANCZOS)
            x0, y0 = c * (cw + GAP), r * (ch + GAP)
            fig.paste(p, (x0 + (cw - p.width) // 2, y0 + (ch - p.height) // 2))
    d = ImageDraw.Draw(fig)
    for c, l in enumerate(ls):
        for k, s in enumerate(l):
            tw = d.textbbox((0, 0), s, font=font)[2]
            d.text((c * (cw + GAP) + (cw - tw) // 2, alto + int(px * (0.2 + 1.2 * k))), s,
                   fill=(0, 0, 0), font=font)
    return np.asarray(fig)


def minis(celdas, carpeta):
    """Cada celda como miniatura cuadrada sobre blanco, mini_<etiqueta>.png (las cargan los .tex)."""
    os.makedirs(carpeta, exist_ok=True)
    for img, nombre in celdas:
        if img is None:
            print(f"[!] sin imagen para mini_{nombre}.png")
            continue
        im = Image.fromarray(img)
        lado = max(im.size)
        fondo = Image.new("RGB", (lado, lado), (255, 255, 255))
        fondo.paste(im, ((lado - im.width) // 2, (lado - im.height) // 2))
        p = os.path.join(carpeta, f"mini_{nombre}.png")
        fondo.resize((MINI, MINI), Image.LANCZOS).save(p)
        print("[OK]", p)


def main(a):
    ex = leer_examples(a.examples)
    especificaciones = a.cols if a.cols else PRESETS[a.fig]
    cols = parse_cols(especificaciones, a.setup)
    if a.seqs:
        pedidas = set(a.seqs)
        ex = [e for e in ex if e[1] in pedidas]
        if len(ex) != len(pedidas):
            print(f"[!] pedidas {len(pedidas)} seqs, encontradas {len(ex)} en el examples")
    elif a.rank_tsv:
        ex = elegir(ex, a.rank_tsv, a.rank_variant.format(S=a.setup), a.strength, a.frame, a.pick, a.n,
                    a.setup, a.min_area, a.borde,
                    a.rank_minus.format(S=a.setup) if a.rank_minus else None)
    else:
        ex = ex[:a.n]

    filas = []
    for acc, seq, obj in ex:
        c = celdas_ejemplo(cols, acc, seq, obj, a.frame, a.strength, a)
        if c is not None:
            filas.append(c)
            print(f"[fila] {acc}/{seq} f{a.frame}")
            if a.minis:
                minis(c, a.minis)
                return
    if not filas:
        raise SystemExit("[!] ninguna fila montada")
    out = a.out or os.path.join(OUT, f"fig_{a.fig}_f{a.frame}_s{a.strength}.png")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    Image.fromarray(montaje(filas, a)).save(out)
    print("[OK]", out, f"({len(filas)} ejemplos x {len(cols)} columnas)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--examples", required=True)
    ap.add_argument("--fig", default="galeria", choices=sorted(PRESETS))
    ap.add_argument("--cols", nargs="+", help="columnas a mano; sustituye al preset")
    ap.add_argument("--setup", default="bench6lift1", help="setup de la mascara y de las celdas {S}")
    ap.add_argument("--cam", default="22139908", help="camara alocentrica de las celdas exo/sil/annot/ref")
    ap.add_argument("--frame", type=int, default=45)
    ap.add_argument("--strength", default="0.9")
    ap.add_argument("--seqs", nargs="+", help="secuencias concretas (20231027_015 ...)")
    ap.add_argument("--rank-tsv", help="TSV de metricas para elegir los ejemplos")
    ap.add_argument("--rank-variant", default=METODO, help="variante por la que se ordena ({S} = --setup)")
    ap.add_argument("--pick", default="spread", choices=["best", "worst", "spread"])
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--min-area", type=float, default=0.01, dest="min_area",
                    help="con --rank-tsv, fraccion minima del frame ego que ocupa la silueta (def. 1%%)")
    ap.add_argument("--borde", type=float, default=0.0,
                    help="con --rank-tsv, distancia minima de la silueta al borde del frame, fraccion del lado "
                         "(p. ej. 0.02 = objeto entero en cuadro; def. 0, sin filtro)")
    ap.add_argument("--rank-minus", help="ordena por LPIPS(--rank-variant) - LPIPS(esta variante) ({S} = --setup)")
    ap.add_argument("--ego-pad", type=float, default=0.25, help="margen del recorte ego, fraccion del objeto")
    ap.add_argument("--exo-pad", type=float, default=0.15, help="margen de sil/annot/exodepth")
    ap.add_argument("--exo-wide", type=float, default=1.10, help="margen del frame exo (plano general)")
    ap.add_argument("--font", type=float, default=FRAC_ROTULO, help="letra del rotulo / ancho total (def. el de la memoria)")
    ap.add_argument("--minis", help="carpeta: escribe las celdas del 1er ejemplo como mini_<etiqueta>.png")
    ap.add_argument("--out")
    main(ap.parse_args())
