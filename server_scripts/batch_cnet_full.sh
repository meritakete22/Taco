#!/usr/bin/env bash
# Batch completo cnet-vs-base sobre los ejemplos validados (taco_out/examples_ok.txt).
# Por ejemplo y frame (15 45 75 105):
#   [da3 env]  load_mask -> project_mesh -> denseDA3 meshdepth -> depth de control mesh+da3
#   [tfm env]  compare_taco (BASE: mesh mask + prior, sin ControlNet) -> results_cnet_base
# Despues, con UNA carga de SDXL+ControlNet:
#   [tfm env]  batch_cnet_depth.py (ctrlmesh + ctrlda3, prior, s0.6/0.9)
# Y por ultimo montajes (orig|base|ctrlda3|ctrlmesh) + metricas (eval_cnet.py).
set -u
: "${TACO_PY_DA3:?export TACO_PY_DA3}"
: "${TACO_PY_TFM:?export TACO_PY_TFM}"
: "${TACO_DATASET:?export TACO_DATASET}"
: "${DA3_MODEL:?export DA3_MODEL}"
cd "$(dirname "$0")"
CAM="${CAM:-21218078}"; G=7.5   # sobreescribible: CAM=22070938 ./batch_cnet_full.sh
# Aislamiento por camara: exporta TACO_OUT=/ruta/taco_out_<cam> y cada camara escribe en su
# propio arbol. Con eso NO hace falta FORCE=1 ni respaldar nada antes de reejecutar.
echo "TACO_OUT=${TACO_OUT:-taco_out}  CAM=$CAM"
FRAMES="15 45 75 105"
STR="${STR:-0.6 0.9}"   # 25/09/2026: STR=0.9 para los dias de test (strength fijado)
# fuentes del mapa de control. meshfull ya cumplio su papel (replicado 30/08/2026: identico a
# mesh), asi que para una camara nueva basta con  SOURCES="da3"  y la etapa 3 baja a un tercio.
SOURCES="${SOURCES:-mesh da3 meshfull}"
# PROMPT (29/09/2026): obj (def.) | old = prompt generico sin el nombre del objeto. DECIDIDO el 28/09:
# el METODO usa old. Va a batch_cnet_depth.py --prompt y a las variantes de la etapa 5 (cnetpold_*).
# IP (29/09/2026): escala del IP-Adapter (def. 0.9). Si no es 0.9 va al nombre (_ip<x>), ablacion IP=0.
PROMPT="${PROMPT:-obj}"; IP="${IP:-0.9}"
# SKIP_BASE=1 (29/09/2026): se salta la etapa 2 (base/void con el generador viejo, AutoInpainting_taco.py)
# y la 4 (montajes de las variantes viejas). El metodo ya no los usa; el "sin prior" limpio es
# cnetvoid* (sweep_ctrl.sh VOIDC0=1). Las metricas de la etapa 5 miden entonces solo las cnet*.
SKIP_BASE="${SKIP_BASE:-0}"
case "$PROMPT" in obj) PP="" ;; old) PP="pold" ;; *) echo "PROMPT tiene que ser obj u old: $PROMPT"; exit 1;; esac
LC_ALL=C awk -v x="$IP" 'BEGIN { exit !(x - 0.9 > 1e-9 || 0.9 - x > 1e-9) }' && PP="${PP}ip$(LC_ALL=C awk -v x="$IP" 'BEGIN { printf "%g", x }')"
# variante de PRIOR. meshdepth = profundidad de la malla por raycast + test de oclusion;
# mesh = profundidad DA3 anclada con la pose GT del objeto. La fuente de profundidad se deriva
# del setup y se puede forzar con DEPTH_SOURCE.
# bench* (07/09/2026) = el METODO con las entradas del benchmark: DA3 sobre [exo(s), ego void],
# poses estimadas, sin malla ni calibracion ni Object_Poses. El nombre del setup es libre
# (bench1, bench3...) y es tambien el nombre de la FUENTE de control (SOURCES=bench1), porque
# make_depth_control --source bench* lee los .npy del setup del mismo nombre. CAMS="c2 c3" anade
# vistas exo a DA3 (multivista); para ellas se corren load_mask + project_mesh (silueta exo).
SETUP="${SETUP:-meshdepth}"
case "$SETUP" in
  meshdepth) DSRC="mesh"  ;;
  bench*)    DSRC="bench" ;;
  *)         DSRC="da3"   ;;
esac
DSRC="${DEPTH_SOURCE:-$DSRC}"
CAMS="${CAMS:-}"
BENCH_ARGS=""
# LIFT (08/09/2026): de que vistas se levanta la nube. Con varias camaras el metodo es
# LIFT=first (DA3 ve N vistas, se levanta solo de la principal); ver el piloto del 08/09.
[ "$DSRC" = bench ] && BENCH_ARGS="--name $SETUP --poses ${POSES:-est} --ref ${REF:-exo} --lift ${LIFT:-all} ${CAMS:+--cams $CAMS}"
# GEOM_FROM: arbol (ABSOLUTO) del que copiar mascara y void del setup meshdepth encima de los del
# setup nuevo. Sirve para que la region de medida sea IDENTICA a la del lote ya publicado y la
# unica diferencia entre los dos sea la profundidad del prior. Vacio = no copiar nada.
GEOM_FROM="${GEOM_FROM:-}"
EX="${EX:-taco_out/examples_ok.txt}"    # sobreescribible: EX=taco_out/examples_cut.txt ./batch_cnet_full.sh
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="batch_cnet_${CAM}_${STAMP}.log"
COSTE="coste_${CAM}_${STAMP}.txt"
# cronometro por etapa: el anexo de reproducibilidad pide horas totales y s/imagen, y eso
# es gratis de apuntar ahora e imposible de reconstruir despues
T0=$(date +%s)
etapa() { echo "[$(date +%H:%M:%S)] +$(( $(date +%s) - T0 ))s  $*" | tee -a "$LOG" "$COSTE"; }
etapa "INICIO  cam=$CAM  out=${TACO_OUT:-taco_out}  setup=$SETUP  depth-source=$DSRC  sources=[$SOURCES]  prompt=$PROMPT  ip=$IP  skip_base=$SKIP_BASE${CNET:+  cnet=$CNET}${CAMS:+  cams+=[$CAMS]}${BENCH_ARGS:+  bench=[$BENCH_ARGS]}"
[ -f "$EX" ] || { echo "falta $EX (corre select_accs.py antes)"; exit 1; }
echo "ejemplos: $(wc -l < "$EX")  frames=[$FRAMES]  strengths=[$STR]" | tee -a "$LOG"

# copia mascara y void del arbol de referencia (GEOM_FROM) sobre los del setup actual, para que
# la region medida sea la MISMA que la de los lotes con los que se compara. Se llama en los dos
# caminos: cuando se generan los artefactos y cuando ya estaban [done].
geom_copy() {   # $1=dir  $2=ACC  $3=SEQ  $4=FRAME  $5=OBJ
  [ -z "$GEOM_FROM" ] && return 0
  for W in mask void; do
    gsrc="$GEOM_FROM/$2/$3/$4/ego_${4}_${5}_meshdepth_${W}.png"
    if [ -f "$gsrc" ]; then cp -f "$gsrc" "$1/ego_${4}_${5}_${SETUP}_${W}.png"
    else echo "  [warn sin geom $W] f$4" | tee -a "$LOG"; fi
  done
}

# ---------- etapa 1: artefactos (env da3) ----------
while IFS='|' read -r ACC SEQ OBJ; do
  [ -z "$ACC" ] && continue
  echo "===== [artefactos] $ACC / $SEQ / $OBJ =====" | tee -a "$LOG"
  for F in $FRAMES; do
    # resumible: si ya hay prior meshdepth y ambos controles, salta el frame.
    # OJO: esos ficheros NO llevan la camara en el nombre. Al cambiar de camara sobre las
    # MISMAS seqs hay que forzar la regeneracion:   FORCE=1 ./batch_cnet_full.sh
    d="${TACO_OUT:-taco_out}/$ACC/$SEQ/$F"
    if [ -z "${FORCE:-}" ] && [ -f "$d/ego_${F}_${OBJ}_${SETUP}_prior.png" ]; then
      hecho=1
      for SRC in $SOURCES; do [ -f "$d/ego_${F}_${OBJ}_depthctrl_$SRC.png" ] || hecho=0; done
      if [ "$hecho" = 1 ]; then
        if [ -n "$GEOM_FROM" ]; then
          geom_copy "$d" "$ACC" "$SEQ" "$F" "$OBJ"
          for SRC in $SOURCES; do
            "$TACO_PY_DA3" make_depth_control.py --acc "$ACC" --seq "$SEQ" --frame $F --obj "$OBJ" \
                --source $SRC >>"$LOG" 2>&1 || echo "  [fail ctrl-$SRC] f$F" | tee -a "$LOG"
          done
          echo "  [done+geom] f$F" | tee -a "$LOG"
        else
          echo "  [done] f$F" | tee -a "$LOG"
        fi
        continue
      fi
    fi
    "$TACO_PY_DA3" load_mask_taco.py    --acc "$ACC" --seq "$SEQ" --cam $CAM --frame $F --label 4 --obj "$OBJ" >>"$LOG" 2>&1 || { echo "  [fail B]  f$F" | tee -a "$LOG"; continue; }
    "$TACO_PY_DA3" project_mesh_taco.py --acc "$ACC" --seq "$SEQ" --cam $CAM --frame $F --label 4 --obj "$OBJ" >>"$LOG" 2>&1 || { echo "  [fail C1] f$F" | tee -a "$LOG"; continue; }
    # vistas exo adicionales (multivista bench): su silueta la pone project_mesh con SU camara
    for C in $CAMS; do
      [ -f "$d/exo_${C}_${F}_${OBJ}_meshmask.png" ] && continue
      "$TACO_PY_DA3" load_mask_taco.py    --acc "$ACC" --seq "$SEQ" --cam $C --frame $F --label 4 --obj "$OBJ" >>"$LOG" 2>&1 || echo "  [warn B cam $C] f$F" | tee -a "$LOG"
      "$TACO_PY_DA3" project_mesh_taco.py --acc "$ACC" --seq "$SEQ" --cam $C --frame $F --label 4 --obj "$OBJ" >>"$LOG" 2>&1 || echo "  [warn C1 cam $C] f$F" | tee -a "$LOG"
    done
    "$TACO_PY_DA3" denseDA3_taco.py --acc "$ACC" --seq "$SEQ" --cam $CAM --frame $F --obj "$OBJ" \
        --setups $SETUP --exo-source mesh --depth-source $DSRC $BENCH_ARGS >>"$LOG" 2>&1 || { echo "  [fail C]  f$F" | tee -a "$LOG"; continue; }
    # mascara y void del arbol de referencia, para que la region medida no cambie
    geom_copy "$d" "$ACC" "$SEQ" "$F" "$OBJ"
    for SRC in $SOURCES; do
      "$TACO_PY_DA3" make_depth_control.py --acc "$ACC" --seq "$SEQ" --frame $F --obj "$OBJ" --source $SRC >>"$LOG" 2>&1 || echo "  [fail ctrl-$SRC] f$F" | tee -a "$LOG"
    done
    echo "  [ok] f$F" | tee -a "$LOG"
  done
done < "$EX"

etapa "fin etapa 1 (artefactos)"

# ---------- etapa 2: BASE sin ControlNet (env tfm; SDXL 1 vez POR SEQ) ----------
[ "$SKIP_BASE" = 1 ] || while IFS='|' read -r ACC SEQ OBJ; do
  [ -z "$ACC" ] && continue
  echo "===== [base] $ACC / $SEQ =====" | tee -a "$LOG"
  "$TACO_PY_TFM" visualization/compare_taco.py --acc "$ACC" --seq "$SEQ" --cam $CAM --obj "$OBJ" \
      --frames $FRAMES --setups $SETUP --strengths $STR --guidances $G --steps 30 \
      --outdir results_cnet_base >>"$LOG" 2>&1 || echo "  [fail D-base] $ACC/$SEQ" | tee -a "$LOG"
done < "$EX"

etapa "fin etapa 2 (base sin ControlNet)"

# ---------- etapa 3: ControlNet (env tfm; SDXL 1 vez PARA TODO) ----------
echo "===== [controlnet] batch_cnet_depth.py =====" | tee -a "$LOG"
"$TACO_PY_TFM" batch_cnet_depth.py --examples "$EX" --frames $FRAMES --strengths $STR \
    --sources $SOURCES --guidance $G --cam "$CAM" --setup "$SETUP" ${CNET:+--cnet $CNET} --prompt "$PROMPT" --ip-scale "$IP" ${FORCE:+--force} 2>&1 | tee -a "$LOG"
etapa "fin etapa 3 (ControlNet)"

# ---------- etapa 4: montajes (orig | base | ctrl da3 | ctrl mesh) ----------
echo "===== [montajes] =====" | tee -a "$LOG"
[ "$SKIP_BASE" = 1 ] || while IFS='|' read -r ACC SEQ OBJ; do
  [ -z "$ACC" ] && continue
  for F in $FRAMES; do for S in $STR; do
    "$TACO_PY_TFM" montage_cnet.py --acc "$ACC" --seq "$SEQ" --frame $F --obj "$OBJ" \
        --guidance $G --strength $S >>"$LOG" 2>&1 || true
  done; done
done < "$EX"

etapa "fin etapa 4 (montajes)"

# ---------- etapa 5: metricas ----------
# Tres pasadas, y las tres son baratas (solo leen imagenes ya generadas):
#   crop            recorte a resolucion nativa. Es lo que miden los TSV de las camaras anteriores,
#                   asi que se mantiene para poder comparar con ellas.
#   crop --resize   el mismo recorte llevado a 256x256: PROTOCOLO de Ego-Exo4D, y lo unico que
#                   hace comparables LPIPS/SSIM con sus cifras publicadas.
#   object          solo los pixeles de la mascara, la comprobacion estricta.
# El nombre del TSV lleva region, resize y camara; la camara va ademas en una columna.
# void = lienzo negro sin prior. Lo escribe siempre compare_taco.py en la etapa 2, asi que la
# ablacion del prior no cuesta ni una imagen extra: solo hay que medirla.
# CNET (09/09/2026): peso del ControlNet (def. el 0.7 de test_cnet_depth). Con el mapa
# estimado 0.7 perjudica; la meseta esta en 0.1-0.2 (barrido de 4 pesos, ver CLAUDE.md).
# El peso va al nombre del resultado si no es 0.7, asi que la variante medida lo lleva tambien.
CSUF=""
if [ -n "${CNET:-}" ] && [ "$CNET" != "0.7" ]; then CSUF="c$CNET"; fi
VARS="void base"; [ "$SKIP_BASE" = 1 ] && VARS=""
for SRC in $SOURCES; do VARS="$VARS cnet${PP}_${SRC}${CSUF}"; done
RESIZE="${RESIZE:-256}"
# region | resize | para que
#  crop  |   0    -> eval_cnet_<cam>.tsv         nativo, continuidad con las camaras ya medidas
#  crop  |  256   -> eval_cnet_r256_<cam>.tsv    PROTOCOLO (es el defecto de eval_cnet.py)
# object |   0    -> eval_cnet_object_<cam>.tsv  comprobacion estricta
for SPEC in "crop 0" "crop $RESIZE" "object 0"; do
  set -- $SPEC; R="$1"; RZ="$2"
  echo "===== [metricas] eval_cnet.py region=$R resize=$RZ =====" | tee -a "$LOG"
  "$TACO_PY_TFM" eval_cnet.py --examples "$EX" --frames $FRAMES \
      --region "$R" --resize "$RZ" --cam "$CAM" --setup "$SETUP" --strengths $STR --variants $VARS 2>&1 | tee -a "$LOG"
done
etapa "fin etapa 5 (metricas)"

# ---------- coste ----------
NIMG=$(find "${TACO_OUT:-taco_out}/pruebas_cnet" -name "*.png" 2>/dev/null | wc -l)
SEG=$(( $(date +%s) - T0 ))
{ echo "camara            : $CAM"
  echo "ejemplos          : $(wc -l < "$EX") seqs x $(echo $FRAMES | wc -w) frames"
  echo "imagenes generadas: $NIMG"
  echo "tiempo total      : ${SEG}s ($(( SEG / 3600 ))h $(( (SEG % 3600) / 60 ))m)"
  [ "$NIMG" -gt 0 ] && echo "s/imagen          : $(( SEG / NIMG ))"
} | tee -a "$LOG" "$COSTE"

echo "================ TODO LISTO (log: $LOG, coste: $COSTE) ================" | tee -a "$LOG"
