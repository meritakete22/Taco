#!/usr/bin/env bash
# AFINADO EN LOCAL (14/09/2026): mapa de control x peso del ControlNet a UN strength, sobre el paquete
# de pack_tuning.sh (40 secuencias de los 704 repartidas por tripletes, un frame cada una).
#
# Todo lo que se compara se genera AQUI y con la misma tuberia, porque el efecto que se busca es
# pequeno (del orden de 0.005 de LPIPS) y mezclar imagenes de dos GPUs podria meter un desfase de ese
# tamano. La referencia "sin control" es el peso 0 (c0): mismo pipeline con el ControlNet anulado, y es
# la misma para los dos mapas. El base y el void del servidor se miden al lado solo como contexto.
# Control local/servidor: el cnet del prior a 0.2 del servidor (pruebas_cnet_servidor/) se mide igual
# que el local; si salen distintos, NO se mezclan tablas de las dos maquinas.
#
# Orden de las pasadas (una carga del pipeline por peso, los dos mapas juntos): 0, 0.2, 0.1, 0.4, 0.7.
# Es reanudable (batch_cnet_depth.py salta lo que existe) y se puede cortar tras cualquier peso: la
# medida final solo usa las variantes que esten completas.
#
# Uso (Git Bash, desde Taco/):
#   TACO_OUT=$PWD/taco_out_tuning40 bash server_scripts/tuning_local.sh
# Solo medir lo que ya haya:   SOLO_MEDIR=1 TACO_OUT=... bash server_scripts/tuning_local.sh
set -uo pipefail
PY_TFM="${TACO_PY_TFM:-C:/Users/Luis/miniconda3/envs/tfm/python.exe}"
PY_DA3="${TACO_PY_DA3:-C:/Users/Luis/miniconda3/envs/da3/python.exe}"
: "${TACO_OUT:?export TACO_OUT=<arbol local del paquete>}"
ROOT="$(cd "$(dirname "$0")/.." && (pwd -W 2>/dev/null || pwd))"
TACO_OUT="$(cygpath -m "$TACO_OUT" 2>/dev/null || echo "$TACO_OUT")"
# PYTHONIOENCODING: la consola de Windows (cp1252) no imprime las flechas del resumen de eval_cnet.py
export TACO_OUT PYTHONPATH="$ROOT" PYTHONIOENCODING=utf-8
cd "$ROOT"
N="${N:-40}"; FRAME="${FRAME:-45}"; S="${S:-0.9}"; SETUP="${SETUP:-bench3lift1}"; CAM="${CAM:-22139908}"
MAPS="${MAPS:-bench3lift1 priorbench3lift1}"; PESOS="${PESOS:-0 0.2 0.1 0.4 0.7}"
# GPU local de 8 GB: por bloques (ver batch_cnet_depth.py --offload). En el servidor, OFFLOAD=model
OFFLOAD="${OFFLOAD:-group}"
EX="$TACO_OUT/examples_tuning${N}.txt"
LOG="$TACO_OUT/tuning_$(date +%Y%m%d_%H%M%S).log"
[ -f "$EX" ] || { echo "no existe $EX: descomprime antes el paquete en $TACO_OUT"; exit 1; }
T0=$(date +%s)
etapa() { echo "[$(date +%H:%M:%S)] +$(( ($(date +%s) - T0) / 60 )) min  $*" | tee -a "$LOG"; }
wtag() { LC_ALL=C awk -v w="$1" 'BEGIN { if (w + 0 == 0.7) print ""; else printf "c%g\n", w + 0 }'; }
etapa "INICIO  out=$TACO_OUT  ejemplos=$(wc -l < "$EX")  frame=$FRAME  strength=$S  mapas=[$MAPS]  pesos=[$PESOS]"

# ---------- 1: generacion ----------
if [ -z "${SOLO_MEDIR:-}" ]; then
  for W in $PESOS; do
    # con peso 0 el mapa no cuenta: se genera una sola vez, con el primero de MAPS que sea del prior
    if LC_ALL=C awk -v w="$W" 'BEGIN { exit !(w + 0 == 0) }'; then SRCS="prior${SETUP}"; else SRCS="$MAPS"; fi
    etapa "peso $W  fuentes [$SRCS]"
    "$PY_TFM" server_scripts/batch_cnet_depth.py --examples "$EX" --frames $FRAME --strengths $S \
        --sources $SRCS --setup "$SETUP" --cam "$CAM" --cnet "$W" --offload "$OFFLOAD" 2>&1 | grep --line-buffered -v "Warning\|warn(" | tee -a "$LOG" \
        | grep --line-buffered "^\[OK\|^\[skip\|^FIN\|Error\|Traceback"
  done
fi

# ---------- 2: medida con las variantes completas ----------
VARS="void base"
for W in $PESOS; do
  if LC_ALL=C awk -v w="$W" 'BEGIN { exit !(w + 0 == 0) }'; then SRCS="prior${SETUP}"; else SRCS="$MAPS"; fi
  for SRC in $SRCS; do
    v="cnet_${SRC}$(wtag "$W")"
    n=$(ls "$TACO_OUT/pruebas_cnet"/result_cnetdepth_*_f${FRAME}_${SETUP}_ctrl${SRC}$(wtag "$W")_prior_7.5_${S}.png 2>/dev/null | wc -l)
    if [ "$n" -ge "$(wc -l < "$EX")" ]; then VARS="$VARS $v"; else etapa "  $v incompleta ($n): fuera de la medida"; fi
  done
done
TSV="$TACO_OUT/eval_cnet_r256_tuning${N}_${CAM}.tsv"
etapa "metricas: $VARS"
"$PY_TFM" eval_cnet.py --examples "$EX" --frames $FRAME --strengths $S --region crop --resize 256 \
    --cam "$CAM" --setup "$SETUP" --variants $VARS --out "$TSV" 2>&1 | tee -a "$LOG" | sed -n '/MEDIAS pareadas/,$p'

# ---------- 3: control local frente a servidor (cnet del prior a 0.2) ----------
if [ -d "$TACO_OUT/pruebas_cnet_servidor" ] && echo " $VARS " | grep -q " cnet_prior${SETUP}c0.2 "; then
  etapa "control local/servidor: cnet_prior${SETUP}c0.2"
  mv "$TACO_OUT/pruebas_cnet" "$TACO_OUT/pruebas_cnet_local" && mv "$TACO_OUT/pruebas_cnet_servidor" "$TACO_OUT/pruebas_cnet"
  "$PY_TFM" eval_cnet.py --examples "$EX" --frames $FRAME --strengths $S --region crop --resize 256 \
      --cam "$CAM" --setup "$SETUP" --variants base "cnet_prior${SETUP}c0.2" \
      --out "$TACO_OUT/eval_cnet_r256_tuning${N}_servidor_${CAM}.tsv" 2>&1 | tee -a "$LOG" | sed -n '/MEDIAS pareadas/,$p'
  mv "$TACO_OUT/pruebas_cnet" "$TACO_OUT/pruebas_cnet_servidor" && mv "$TACO_OUT/pruebas_cnet_local" "$TACO_OUT/pruebas_cnet"
fi

# ---------- 4: contrastes (cada variante contra c0; compuesto contra prior al mismo peso) ----------
PAIRS=""
for W in $PESOS; do
  LC_ALL=C awk -v w="$W" 'BEGIN { exit !(w + 0 == 0) }' && continue
  t="$(wtag "$W")"
  echo " $VARS " | grep -q " cnet_${SETUP}${t} " && echo " $VARS " | grep -q " cnet_prior${SETUP}${t} " \
    && PAIRS="$PAIRS cnet_${SETUP}${t}:cnet_prior${SETUP}${t}"
  for SRC in $MAPS; do
    echo " $VARS " | grep -q " cnet_${SRC}${t} " && echo " $VARS " | grep -q " cnet_prior${SETUP}c0 " \
      && PAIRS="$PAIRS cnet_${SRC}${t}:cnet_prior${SETUP}c0"
  done
done
STATS="$TACO_OUT/stats_tuning${N}_${CAM}.txt"
etapa "contrastes:${PAIRS:- ninguno}"
"$PY_DA3" server_scripts/stats_cap5.py --tsv "$TSV" ${PAIRS:+--pairs $PAIRS} --out "$STATS" >>"$LOG" 2>&1 \
  || echo "  [fail stats]" | tee -a "$LOG"
etapa "FIN  TSV=$TSV  contrastes=$STATS  log=$LOG"
