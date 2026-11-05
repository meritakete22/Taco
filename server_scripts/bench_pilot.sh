#!/usr/bin/env bash
# Piloto del setup bench (07/09/2026): SOLO geometria, sin inpainting. Responde a la pregunta del
# director: cuanto difiere el mapa de control estimado del GT, con UNA vista exo y con VARIAS.
#
#   ./bench_pilot.sh <cam_principal> <lista_ejemplos> <arbol_TACO_OUT> [cams_extra...]
# Ejemplo (servidor):
#   ./bench_pilot.sh 22139908 taco_out/examples_pilot10.txt $PWD/taco_out_22139908_d20231020 22070938 22139905
#
# Para cada ejemplo y frame corre, sobre el arbol dado (donde ya estan load_mask/project_mesh de
# la camara principal):
#   bench1  : denseDA3 --depth-source bench --name bench1                       (1 vista exo)
#   benchN  : denseDA3 --depth-source bench --name bench<N> --cams <extras>      (N vistas exo)
#   + make_depth_control --source bench1 / bench<N>
# y al final eval_depthctrl.py con los setups generados -> <arbol>/eval_depthctrl_<setups>.tsv
# Las vistas extra necesitan su silueta exo (load_mask + project_mesh con --cam <extra>).
# Reanudable: salta lo que ya tenga *_objdepth.npy / depthctrl_*.png.
set -uo pipefail
CAM="${1:?uso: ./bench_pilot.sh <cam> <lista> <TACO_OUT> [cams_extra...]}"
EX="${2:?falta la lista acc|seq|obj}"
export TACO_OUT="${3:?falta el arbol TACO_OUT (absoluto)}"
shift 3
EXTRA="$*"
: "${TACO_PY_DA3:?export TACO_PY_DA3}"; : "${TACO_DATASET:?export TACO_DATASET}"; : "${DA3_MODEL:?export DA3_MODEL}"
FRAMES="${FRAMES:-15 45 75 105}"
POSES="${POSES:-est}"
here="$(cd "$(dirname "$0")" && pwd)"
if   [ -f "$here/denseDA3_taco.py" ];    then cd "$here"
elif [ -f "$here/../denseDA3_taco.py" ]; then cd "$here/.."
else echo "no encuentro denseDA3_taco.py"; exit 1; fi
[ -f "$EX" ] || { echo "no existe $EX"; exit 1; }

NX=$(echo $EXTRA | wc -w)
# SETUPS= para correr solo uno (p.ej. SETUPS=bench3); FORCE=1 rehace aunque exista; REF=ego
# hace que DA3 tome la ego void como referencia (--ref). Con REF=ego dar un nombre de setup
# distinto (SETUPS="bench1ego bench3ego") para no pisar el lote anterior: el nombre del setup
# decide si lleva --cams (todo lo que no empiece por bench1 es multivista).
if [ -z "${SETUPS:-}" ]; then
  SETUPS="bench1"; [ "$NX" -gt 0 ] && SETUPS="bench1 bench$((NX+1))"
fi
REF="${REF:-exo}"; FORCE="${FORCE:-0}"
# LIFT=first: DA3 ve las N vistas pero la nube se levanta SOLO de la principal (las extra solo
# ayudan a estimar). LIFT=auto: descarta las vistas cuya huella no encaje con la silueta ego.
LIFT="${LIFT:-all}"
LOG="bench_pilot_${CAM}_$(date +%Y%m%d_%H%M%S).log"
echo "cam=$CAM extras=[$EXTRA] setups=[$SETUPS] poses=$POSES ref=$REF lift=$LIFT force=$FORCE out=$TACO_OUT lista=$EX ($(wc -l < "$EX") seqs)" | tee "$LOG"
T0=$(date +%s)

while IFS='|' read -r ACC SEQ OBJ; do
  [ -z "$ACC" ] && continue
  for F in $FRAMES; do
    d="$TACO_OUT/$ACC/$SEQ/$F"
    [ -f "$d/ego_${F}_${OBJ}_mask.png" ] || { echo "[skip] $ACC/$SEQ f$F: sin project_mesh de la $CAM" | tee -a "$LOG"; continue; }
    # siluetas exo de las vistas extra
    for C in $EXTRA; do
      [ -f "$d/exo_${C}_${F}_${OBJ}_meshmask.png" ] && continue
      "$TACO_PY_DA3" load_mask_taco.py    --acc "$ACC" --seq "$SEQ" --cam $C --frame $F --label 4 --obj "$OBJ" >>"$LOG" 2>&1 || echo "  [warn B cam $C] f$F" | tee -a "$LOG"
      "$TACO_PY_DA3" project_mesh_taco.py --acc "$ACC" --seq "$SEQ" --cam $C --frame $F --label 4 --obj "$OBJ" >>"$LOG" 2>&1 || echo "  [warn C1 cam $C] f$F" | tee -a "$LOG"
    done
    for S in $SETUPS; do
      # las vistas extra solo entran en los setups multivista (bench3, bench3ego...), no en bench1*
      case "$S" in bench1*) CAMSARG="";; *) CAMSARG="--cams $EXTRA";; esac
      if [ "$FORCE" = 1 ] || [ ! -f "$d/ego_${F}_${OBJ}_${S}_objdepth.npy" ]; then
        "$TACO_PY_DA3" denseDA3_taco.py --acc "$ACC" --seq "$SEQ" --cam $CAM --frame $F --obj "$OBJ" \
            --exo-source mesh --depth-source bench --poses $POSES --ref $REF --lift $LIFT --name $S $CAMSARG >>"$LOG" 2>&1 \
            || { echo "  [fail $S] $ACC/$SEQ f$F" | tee -a "$LOG"; continue; }
        rm -f "$d/ego_${F}_${OBJ}_depthctrl_${S}.png"
      fi
      [ -f "$d/ego_${F}_${OBJ}_depthctrl_${S}.png" ] || \
        "$TACO_PY_DA3" make_depth_control.py --acc "$ACC" --seq "$SEQ" --frame $F --obj "$OBJ" --source $S >>"$LOG" 2>&1 \
            || echo "  [fail ctrl $S] $ACC/$SEQ f$F" | tee -a "$LOG"
    done
    echo "  [ok] $ACC/$SEQ f$F  $(grep -h '^\[bench\] pose exo' "$LOG" | tail -1)" | tee -a "$LOG"
  done
done < "$EX"
echo "geometria: $(( $(date +%s) - T0 ))s" | tee -a "$LOG"

"$TACO_PY_DA3" eval_depthctrl.py --examples "$EX" --frames $FRAMES --setups $SETUPS 2>&1 | tee -a "$LOG"
echo "total: $(( $(date +%s) - T0 ))s" | tee -a "$LOG"
