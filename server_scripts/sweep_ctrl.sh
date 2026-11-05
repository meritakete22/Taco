#!/usr/bin/env bash
# BARRIDO de MAPA DE CONTROL x PESO DEL CONTROLNET sobre un arbol que YA tiene el lote del metodo
# (prior, void, mascara, cond y base). 12/09/2026.
#
# Para que: decidir en los 704 (el conjunto de VALIDACION, Luis 12/09) que mapa de control lleva el
# metodo y con que peso, comparando cada mapa en su MEJOR peso con la misma rejilla; y medir la cota
# superior (da3 = DA3 sobre la ego REAL, con el objeto) sobre el MISMO prior y la misma rejilla.
#
# Por que no batch_cnet_full.sh: su etapa 1 da un frame por hecho solo si existen los mapas de TODAS
# las fuentes pedidas, asi que con una fuente nueva rehace denseDA3 en los 704 frames, y su etapa 2
# regenera el base entero. Aqui no se toca nada de eso:
#   0. comprueba que el arbol tiene prior y base del setup
#   1. mapas de control que falten (make_depth_control.py; el da3 se puede COPIAR con ORACLE_FROM)
#   2. una pasada de ControlNet por (fuente, peso)       (batch_cnet_depth.py, reanudable)
#   3. metricas de todas las variantes a la vez, pareadas  (eval_cnet.py, crop + resize 256)
#   4. contrastes (stats_cap5.py): cada variante contra base y void, y las fuentes entre si al MISMO
#      peso (positivo = gana la que va ANTES en SWEEP)
#
# Variables:
#   TACO_OUT     arbol ABSOLUTO del lote del metodo (obligatoria)
#   SWEEP        "fuente:peso,peso fuente:peso"   def. "bench3lift1:0.1,0.2,0.4,0.7 priorbench3lift1:0.1,0.2,0.4,0.7"
#   STR          strengths (def. "0.6 0.9"). Luis, 14/09/2026: el strength se elige antes con `base` y se
#                fija, asi que el barrido va con UNO (STR=0.9) y cuesta la mitad.
#                (bench3lift1 = mapa COMPUESTO: escena del void + z del objeto proyectado;
#                 priorbench3lift1 = DA3 sobre el PRIOR; da3 = DA3 sobre la ego real, cota superior)
#                Peso 0 (p.ej. "priorbench3lift1:0,0.1,0.2") = el mismo pipeline con el ControlNet
#                anulado: es la referencia LIMPIA (14/09/2026), y todas las variantes se contrastan con ella.
#   TAG          nombre del barrido: log, TSV y contrastes (def. ctrl)
#   ORACLE_FROM  arbol ABSOLUTO de los MISMOS frames del que copiar depthctrl_da3.png en vez de
#                recalcularlo (~2 h de DA3). Es el mismo calculo: depth_da3() de make_depth_control.py
#                y letterbox_to_square/DA3_PROCESS_RES de denseDA3_taco.py no han cambiado desde el 20/08.
#                (05/10/2026) Copia tambien depthctrl_mesh.png y depthctrl_meshfull.png: salen de la malla,
#                la pose y la ego real (meshfull, ademas, de DA3 sobre la ego real), no del setup.
#   CAM SETUP EX (def. 22139908, bench3lift1, taco_out/examples_cam2.txt)
#   VOIDC0       =1 (25/09/2026): una pasada mas con --canvas void --cnet 0 sobre la PRIMERA fuente de
#                SWEEP -> variante cnetvoid_<fuente>c0 = "sin prior" con el MISMO generador que el metodo
#                (el `void` de la etapa 2 sale de AutoInpainting_taco.py: DDIM y otro prompt).
#   PROMPT       obj (def.) | old (26/09/2026): old = prompt generico del generador viejo, sin el nombre
#                del objeto. Las variantes pasan a llamarse cnetpold_* / cnetvoidpold_*.
#   IP           escala del IP-Adapter (def. 0.9; 29/09/2026). Si no es 0.9 va al nombre del resultado y
#                de la variante (cnet[pold]ip<x>_*). IP=0 = ablacion sin IP-Adapter.
#   SKIP_BASE    =1 (29/09/2026): no mide `void` ni `base` (generador viejo). Para los arboles hechos con
#                batch_cnet_full.sh SKIP_BASE=1, donde no existen; si no, las medias pareadas salen vacias.
#   EXTRA_VARS   variantes YA generadas que se miden en la misma pasada (p.ej. las cnet_* con el prompt
#                de siempre), para contrastarlas pareadas con las nuevas.
#   EXTRA_PAIRS  pares A:B extra para stats_cap5.py (positivo = gana A).
#
# Uso (servidor, desde tacoScripts; ~2 h por (fuente, peso) nuevo y ~16 min de metricas por variante):
#   TACO_OUT=$PWD/taco_out_metodo_22139908_d20231020 TAG=mapas nohup ./sweep_ctrl.sh > sweep_mapas.out 2>&1 &
set -uo pipefail
: "${TACO_PY_DA3:?export TACO_PY_DA3}"; : "${TACO_PY_TFM:?export TACO_PY_TFM}"
: "${TACO_DATASET:?export TACO_DATASET}"; : "${DA3_MODEL:?export DA3_MODEL}"
: "${TACO_OUT:?export TACO_OUT=<arbol ABSOLUTO del lote del metodo>}"
export TACO_OUT
cd "$(dirname "$0")"
CAM="${CAM:-22139908}"; SETUP="${SETUP:-bench3lift1}"; EX="${EX:-taco_out/examples_cam2.txt}"
SWEEP="${SWEEP:-bench3lift1:0.1,0.2,0.4,0.7 priorbench3lift1:0.1,0.2,0.4,0.7}"
TAG="${TAG:-ctrl}"; ORACLE_FROM="${ORACLE_FROM:-}"; VOIDC0="${VOIDC0:-0}"
PROMPT="${PROMPT:-obj}"; EXTRA_VARS="${EXTRA_VARS:-}"; EXTRA_PAIRS="${EXTRA_PAIRS:-}"
case "$PROMPT" in obj) PP="" ;; old) PP="pold" ;; *) echo "PROMPT tiene que ser obj u old: $PROMPT"; exit 1;; esac
IP="${IP:-0.9}"; SKIP_BASE="${SKIP_BASE:-0}"
LC_ALL=C awk -v x="$IP" 'BEGIN { exit !(x - 0.9 > 1e-9 || 0.9 - x > 1e-9) }' && PP="${PP}ip$(LC_ALL=C awk -v x="$IP" 'BEGIN { printf "%g", x }')"
CV="cnet${PP}_"; CVV="cnetvoid${PP}_"   # prefijos de las variantes de este barrido
FRAMES="15 45 75 105"; STR="${STR:-0.6 0.9}"; G=7.5
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="sweep_${TAG}_${CAM}_${STAMP}.log"
T0=$(date +%s)
etapa() { echo "[$(date +%H:%M:%S)] +$(( $(date +%s) - T0 ))s  $*" | tee -a "$LOG"; }

case "$TACO_OUT" in /*) ;; *) echo "TACO_OUT tiene que ser ABSOLUTO: $TACO_OUT"; exit 1;; esac
[ -d "$TACO_OUT" ] || { echo "no existe $TACO_OUT"; exit 1; }
[ -f "$EX" ] || { echo "no existe $EX"; exit 1; }
if [ -n "$ORACLE_FROM" ] && [ ! -d "$ORACLE_FROM" ]; then echo "no existe ORACLE_FROM=$ORACLE_FROM"; exit 1; fi

# Sufijo del peso en el nombre del resultado: la MISMA regla que cnet_tag() de batch_cnet_depth.py
# (nada con 0.7; si no, "c" + el peso con %g: 0.4 -> c0.4, 1.0 -> c1).
# LC_ALL=C: con la locale espanola awk lee "0.4" como 0.
wtag() { LC_ALL=C awk -v w="$1" 'BEGIN { if (w + 0 == 0.7) print ""; else printf "c%g\n", w + 0 }'; }

etapa "INICIO  tag=$TAG  cam=$CAM  setup=$SETUP  prompt=$PROMPT  ip=$IP  out=$TACO_OUT  sweep=[$SWEEP]${ORACLE_FROM:+  oracle_from=$ORACLE_FROM}"
echo "ejemplos: $(wc -l < "$EX") seqs  frames=[$FRAMES]  strengths=[$STR]" | tee -a "$LOG"

# ---------- 0: lo que el barrido da por hecho ----------
nex=0; nprior=0; nbase=0
while IFS='|' read -r ACC SEQ OBJ; do
  [ -z "$ACC" ] && continue
  for F in $FRAMES; do
    nex=$((nex + 1))
    [ -f "$TACO_OUT/$ACC/$SEQ/$F/ego_${F}_${OBJ}_${SETUP}_prior.png" ] && nprior=$((nprior + 1))
    [ -f "$TACO_OUT/results_cnet_base/$ACC/$SEQ/frame_$F/$SETUP/result_${SETUP}_withprior_${G}_${STR%% *}.png" ] && nbase=$((nbase + 1))
  done
done < "$EX"
etapa "comprobacion: priors $nprior/$nex, base $nbase/$nex (setup $SETUP)"
if [ "$nprior" -eq 0 ]; then echo "ningun prior del setup $SETUP en $TACO_OUT: arbol o setup equivocado"; exit 1; fi

# ---------- 1: mapas de control que falten ----------
for SPEC in $SWEEP; do
  SRC="${SPEC%%:*}"
  hay=0; gen=0; cop=0; fal=0
  while IFS='|' read -r ACC SEQ OBJ; do
    [ -z "$ACC" ] && continue
    for F in $FRAMES; do
      out="$TACO_OUT/$ACC/$SEQ/$F/ego_${F}_${OBJ}_depthctrl_${SRC}.png"
      if [ -f "$out" ]; then hay=$((hay + 1)); continue; fi
      # (05/10/2026) da3, mesh y meshfull no dependen del setup: se copian del arbol viejo
      orc="$ORACLE_FROM/$ACC/$SEQ/$F/ego_${F}_${OBJ}_depthctrl_${SRC}.png"
      if [ -n "$ORACLE_FROM" ] && [ -f "$orc" ] && case "$SRC" in da3|mesh|meshfull) true;; *) false;; esac; then
        cp -f "$orc" "$out" && cop=$((cop + 1)); continue
      fi
      if "$TACO_PY_DA3" make_depth_control.py --acc "$ACC" --seq "$SEQ" --frame $F --obj "$OBJ" \
           --source "$SRC" </dev/null >>"$LOG" 2>&1; then
        gen=$((gen + 1))
      else
        fal=$((fal + 1)); echo "  [fail ctrl-$SRC] $ACC/$SEQ f$F" | tee -a "$LOG"
      fi
    done
  done < "$EX"
  etapa "mapas $SRC: ya estaban $hay, generados $gen, copiados $cop, fallos $fal"
done

# ---------- 2: ControlNet, una pasada por (fuente, peso) ----------
VARS="void base"; [ "$SKIP_BASE" = 1 ] && VARS=""
for SPEC in $SWEEP; do
  SRC="${SPEC%%:*}"; WS="${SPEC#*:}"
  for W in ${WS//,/ }; do
    etapa "ControlNet  fuente=$SRC  peso=$W  -> variante ${CV}${SRC}$(wtag "$W")"
    "$TACO_PY_TFM" batch_cnet_depth.py --examples "$EX" --frames $FRAMES --strengths $STR \
        --sources "$SRC" --guidance $G --cam "$CAM" --setup "$SETUP" --cnet "$W" --prompt "$PROMPT" --ip-scale "$IP" </dev/null > "$LOG.pasada" 2>&1 \
      || echo "  [fail cnet $SRC $W]" | tee -a "$LOG"
    cat "$LOG.pasada" >> "$LOG"
    etapa "  $(grep -a '^FIN:' "$LOG.pasada" | tail -1)  saltados=$(grep -ac '^\[skip\]' "$LOG.pasada")"
    VARS="$VARS ${CV}${SRC}$(wtag "$W")"
  done
done
if [ "$VOIDC0" = 1 ]; then
  SRC0="${SWEEP%%:*}"
  etapa "sin prior limpio: fuente=$SRC0 peso=0 lienzo=void -> variante ${CVV}${SRC0}c0"
  "$TACO_PY_TFM" batch_cnet_depth.py --examples "$EX" --frames $FRAMES --strengths $STR       --sources "$SRC0" --guidance $G --cam "$CAM" --setup "$SETUP" --cnet 0 --canvas void --prompt "$PROMPT" --ip-scale "$IP" </dev/null > "$LOG.pasada" 2>&1     || echo "  [fail cnet void]" | tee -a "$LOG"
  cat "$LOG.pasada" >> "$LOG"
  etapa "  $(grep -a '^FIN:' "$LOG.pasada" | tail -1)  saltados=$(grep -ac '^\[skip\]' "$LOG.pasada")"
  VARS="$VARS ${CVV}${SRC0}c0"
fi
rm -f "$LOG.pasada"
[ -n "$EXTRA_VARS" ] && VARS="$VARS $EXTRA_VARS"

# ---------- 3: metricas, todas las variantes a la vez (medias pareadas) ----------
TSV="$TACO_OUT/eval_cnet_r256_${TAG}_${CAM}.tsv"
etapa "metricas (crop, resize 256): $VARS"
"$TACO_PY_TFM" eval_cnet.py --examples "$EX" --frames $FRAMES --region crop --resize 256 \
    --cam "$CAM" --setup "$SETUP" --strengths $STR --variants $VARS --out "$TSV" </dev/null > "$LOG.eval" 2>&1 \
  || echo "  [fail eval]" | tee -a "$LOG"
cat "$LOG.eval" >> "$LOG"
etapa "  resultados que faltan: $(grep -ac '^\[falta\]' "$LOG.eval")"
sed -n '/MEDIAS pareadas/,$p' "$LOG.eval" | tee -a "$LOG"
rm -f "$LOG.eval"

# ---------- 4: contrastes ----------
# Cada fuente contra las que van DESPUES en SWEEP, a los pesos que compartan.
PAIRS=""
SPECS=($SWEEP)
for ((i = 0; i < ${#SPECS[@]}; i++)); do
  for ((j = i + 1; j < ${#SPECS[@]}; j++)); do
    Si="${SPECS[$i]%%:*}"; Wi="${SPECS[$i]#*:}"
    Sj="${SPECS[$j]%%:*}"; Wj="${SPECS[$j]#*:}"
    TJ=","; for w in ${Wj//,/ }; do TJ="${TJ}$(wtag "$w"),"; done
    for W in ${Wi//,/ }; do
      t="$(wtag "$W")"
      case "$TJ" in *",$t,"*) PAIRS="$PAIRS ${CV}${Si}${t}:${CV}${Sj}${t}" ;; esac
    done
  done
done
# Referencia limpia (14/09/2026): el MISMO pipeline con el ControlNet anulado (peso 0). `base` sale de
# otro pipeline (AutoInpainting_taco.py: DDIM, otro prompt, guidance_rescale, mascaras del IP-Adapter),
# asi que "cnet vs base" no aisla el ControlNet. Si alguna fuente lleva peso 0, todas las variantes cnet
# se contrastan tambien contra esa c0 (positivo = gana la variante con ControlNet).
REF=""
for SPEC in $SWEEP; do
  WS="${SPEC#*:}"
  for W in ${WS//,/ }; do
    if [ -z "$REF" ] && LC_ALL=C awk -v w="$W" 'BEGIN { exit !(w + 0 == 0) }'; then REF="${CV}${SPEC%%:*}c0"; fi
  done
done
if [ -n "$REF" ]; then
  for v in $VARS; do
    case "$v" in "$CV"*) [ "$v" != "$REF" ] && PAIRS="$PAIRS $v:$REF" ;;
                  "$CVV"*) PAIRS="$PAIRS $REF:$v" ;; esac   # positivo = gana el metodo (prior)
  done
fi
[ -n "$EXTRA_PAIRS" ] && PAIRS="$PAIRS $EXTRA_PAIRS"
STATS="$TACO_OUT/stats_${TAG}_${CAM}.txt"
etapa "contrastes, pares entre fuentes:${PAIRS:- ninguno}"
"$TACO_PY_DA3" stats_cap5.py --tsv "$TSV" ${PAIRS:+--pairs $PAIRS} --out "$STATS" </dev/null > "$LOG.stats" 2>&1 \
  || echo "  [fail stats]" | tee -a "$LOG"
grep -a "aviso\|Error\|Traceback" "$LOG.stats" | tee -a "$LOG"
rm -f "$LOG.stats"

etapa "FIN  TSV=$TSV  contrastes=$STATS  log=$LOG"
