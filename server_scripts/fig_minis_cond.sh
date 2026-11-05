#!/usr/bin/env bash
# Genera las dos miniaturas que le faltan a la figura 4.6 de la memoria (fig_cond.tex):
#   mini_ego.png     el frame egocentrico original
#   mini_result.png  el resultado del pipeline completo (SDXL + ControlNet-depth + IP-Adapter)
#
# Se hace en el servidor porque el unico paso caro es test_cnet_depth.py, que necesita
# diffusers/controlnet-depth-sdxl-1.0 (~2 GB, ya cacheado alli por los batches).
#
# El recorte replica EXACTAMENTE el de Memoria/Images/04_prior/gen_figs_metodo.py
# (caja de la mascara meshdepth con pad 0.25, cuadrado sobre blanco, 300x300), para que las dos
# nuevas encajen con las seis que ya estan en Images/diagramas/.
#
# Uso:
#   export TACO_PY_DA3=... TACO_PY_TFM=... TACO_DATASET=... DA3_MODEL=...
#   ./fig_minis_cond.sh
# Cambiar de frame o de secuencia:
#   SEQ=20231005_186 FRAME=30 OBJ=target_022 ACC="(brush, brush, bowl)" ./fig_minis_cond.sh
#
# Al terminar, copiar los dos PNG a Memoria/Images/diagramas/ y recompilar la memoria.
set -u
: "${TACO_PY_DA3:?export TACO_PY_DA3}"
: "${TACO_PY_TFM:?export TACO_PY_TFM}"
: "${TACO_DATASET:?export TACO_DATASET}"
: "${DA3_MODEL:?export DA3_MODEL}"

# la raiz del repo, este el .sh en server_scripts/ o copiado a la raiz
cd "$(dirname "$0")"
[ -f taco_io.py ] || cd ..
[ -f taco_io.py ] || { echo "[!] no encuentro la raiz del repo Taco"; exit 1; }

ACC="${ACC:-(brush, brush, bowl)}"
SEQ="${SEQ:-20230919_036}"
CAM="${CAM:-21218078}"
FRAME="${FRAME:-10}"
OBJ="${OBJ:-target_024}"
LABEL="${LABEL:-4}"
STRENGTH="${STRENGTH:-0.6}"
GUIDANCE="${GUIDANCE:-7.5}"
STEPS="${STEPS:-30}"
OUTDIR="${OUTDIR:-taco_out/figs_minis}"
MINI="${MINI:-300}"
PAD="${PAD:-0.25}"

D="taco_out/$ACC/$SEQ/$FRAME"
echo "=== $ACC / $SEQ / frame $FRAME / $OBJ  (cam $CAM) ==="
mkdir -p "$OUTDIR"

# ---------- 1. artefactos geometricos (env da3) ----------
# meshdepth no usa DA3: es raycast de la malla con Open3D. El mapa de control da3 si lo usa.
echo "[1/4] mascara exo + proyeccion de la malla"
"$TACO_PY_DA3" load_mask_taco.py    --acc "$ACC" --seq "$SEQ" --cam "$CAM" --frame "$FRAME" --label "$LABEL" --obj "$OBJ" >/dev/null || exit 1
"$TACO_PY_DA3" project_mesh_taco.py --acc "$ACC" --seq "$SEQ" --cam "$CAM" --frame "$FRAME" --label "$LABEL" --obj "$OBJ" || exit 1

echo "[2/4] prior meshdepth"
"$TACO_PY_DA3" denseDA3_taco.py --acc "$ACC" --seq "$SEQ" --cam "$CAM" --frame "$FRAME" --obj "$OBJ" \
    --setups meshdepth --exo-source mesh --depth-source mesh || exit 1

echo "[3/4] mapa de profundidad de control (da3)"
"$TACO_PY_DA3" make_depth_control.py --acc "$ACC" --seq "$SEQ" --frame "$FRAME" --obj "$OBJ" --source da3 || exit 1

# ---------- 2. inpainting completo (env tfm) ----------
# --prior + ctrl da3: la misma configuracion que dibuja la figura 4.6.
echo "[4/4] inpainting SDXL + ControlNet-depth + IP-Adapter"
"$TACO_PY_TFM" test_cnet_depth.py --acc "$ACC" --seq "$SEQ" --frame "$FRAME" --obj "$OBJ" --cam "$CAM" \
    --setup meshdepth --prior --depth-source da3 \
    --strength "$STRENGTH" --guidance "$GUIDANCE" --steps "$STEPS" || exit 1

RES="$D/result_cnetdepth_${SEQ}_f${FRAME}_meshdepth_ctrlda3_prior_${GUIDANCE}_${STRENGTH}.png"
[ -f "$RES" ] || { echo "[!] no aparece $RES"; ls "$D" | grep result_ ; exit 1; }

# ---------- 3. recorte de las dos miniaturas ----------
"$TACO_PY_DA3" - "$D" "$OBJ" "$FRAME" "$RES" "$OUTDIR" "$MINI" "$PAD" <<'PYEOF'
import sys, os
import numpy as np
from PIL import Image

d, obj, frame, res_path, outdir, mini, pad = sys.argv[1:8]
mini, pad = int(mini), float(pad)

ego = np.array(Image.open(os.path.join(d, f"ego_{frame}.png")).convert("RGB"))
m = np.array(Image.open(os.path.join(d, f"ego_{frame}_{obj}_meshdepth_mask.png")).convert("L")) > 127
ys, xs = np.where(m)
if not ys.size:
    raise SystemExit("[!] mascara meshdepth vacia")

# misma caja que gen_figs_metodo.py: bbox de la mascara ensanchada un pad por cada lado
y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
my, mx = int((y1 - y0) * pad), int((x1 - x0) * pad)
y0, y1 = max(0, y0 - my), min(ego.shape[0], y1 + my)
x0, x1 = max(0, x0 - mx), min(ego.shape[1], x1 + mx)
print(f"  caja de recorte: y[{y0}:{y1}] x[{x0}:{x1}]")

def guarda(img, nombre):
    im = Image.fromarray(img[y0:y1, x0:x1])
    lado = max(im.size)                      # cuadrar sobre blanco, como las otras seis
    fondo = Image.new("RGB", (lado, lado), (255, 255, 255))
    fondo.paste(im, ((lado - im.width) // 2, (lado - im.height) // 2))
    p = os.path.join(outdir, nombre)
    fondo.resize((mini, mini), Image.LANCZOS).save(p)
    print("[OK]", p)

guarda(ego, "mini_ego.png")
guarda(np.array(Image.open(res_path).convert("RGB")), "mini_result.png")
PYEOF

echo
echo "================================================================"
echo "Listo. Copia estos dos a Memoria/Images/diagramas/ :"
echo "   $OUTDIR/mini_ego.png"
echo "   $OUTDIR/mini_result.png"
echo "================================================================"
