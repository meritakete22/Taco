#!/usr/bin/env bash
# Genera el prior de la variante 'mesh' para los frames que le faltan, a partir de la lista que
# escribe check_priors.py (acc|seq|obj|frame).
#
#   ./gen_prior_mesh.sh <camara> [lista]        (def. $TACO_OUT/todo_prior_mesh.txt)
#
# La variante mesh usa la mascara ego de project_mesh y profundidad ESTIMADA por DA3, anclada a
# la z GT del objeto. Necesita DA3 por frame, pero NO toca SDXL: es mucho mas barato que un lote
# de inpainting. El prior meshdepth ya existe del lote grande, asi que aqui solo se genera el
# que falta.
#
# Aisla la salida igual que run_camara.sh: exporta TACO_OUT antes de llamar, o pasalo tu.
set -u
: "${TACO_PY_DA3:?export TACO_PY_DA3}"
: "${TACO_DATASET:?export TACO_DATASET}"
: "${DA3_MODEL:?export DA3_MODEL}"
# La raiz del repo es donde vive denseDA3_taco.py. Se busca en la carpeta del script y en la
# de arriba, para que funcione tanto con server_scripts/ como con todo plano en una carpeta.
here="$(cd "$(dirname "$0")" && pwd)"
if   [ -f "$here/denseDA3_taco.py" ];    then root="$here"
elif [ -f "$here/../denseDA3_taco.py" ]; then root="$(cd "$here/.." && pwd)"
else echo "no encuentro denseDA3_taco.py: deja este script en la carpeta del repo"; exit 1; fi
cd "$root"

CAM="${1:?uso: ./gen_prior_mesh.sh <camara> [lista]}"
OUT="${TACO_OUT:-taco_out}"
LISTA="${2:-$OUT/todo_prior_mesh.txt}"
[ -f "$LISTA" ] || { echo "no existe $LISTA (corre check_priors.py antes)"; exit 1; }

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="gen_prior_mesh_${CAM}_${STAMP}.log"
N=$(wc -l < "$LISTA")
T0=$(date +%s)
echo "generando prior mesh para $N frames  cam=$CAM  out=$OUT" | tee -a "$LOG"

ok=0; fallo=0
while IFS='|' read -r ACC SEQ OBJ F; do
  [ -z "${ACC:-}" ] && continue
  if "$TACO_PY_DA3" denseDA3_taco.py --acc "$ACC" --seq "$SEQ" --cam "$CAM" --frame "$F" \
       --obj "$OBJ" --setups mesh --exo-source mesh --depth-source da3 >>"$LOG" 2>&1; then
    ok=$((ok+1))
  else
    fallo=$((fallo+1)); echo "  [fail] $ACC/$SEQ f$F" | tee -a "$LOG"
  fi
  [ $(( (ok+fallo) % 25 )) -eq 0 ] && echo "  $((ok+fallo))/$N  (+$(( $(date +%s) - T0 ))s)" | tee -a "$LOG"
done < "$LISTA"

SEG=$(( $(date +%s) - T0 ))
echo "listo: $ok generados, $fallo fallidos, ${SEG}s ($(( SEG / 60 )) min)" | tee -a "$LOG"
[ "$ok" -gt 0 ] && echo "s/frame: $(( SEG / ok ))" | tee -a "$LOG"
echo "log: $LOG"
