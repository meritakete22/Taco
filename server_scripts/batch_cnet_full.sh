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
FRAMES="15 45 75 105"
STR="0.6 0.9"
EX="${EX:-taco_out/examples_ok.txt}"    # sobreescribible: EX=taco_out/examples_cut.txt ./batch_cnet_full.sh
LOG="batch_cnet_$(date +%Y%m%d_%H%M%S).log"
[ -f "$EX" ] || { echo "falta $EX (corre select_accs.py antes)"; exit 1; }
echo "ejemplos: $(wc -l < "$EX")  frames=[$FRAMES]  strengths=[$STR]" | tee -a "$LOG"

# ---------- etapa 1: artefactos (env da3) ----------
while IFS='|' read -r ACC SEQ OBJ; do
  [ -z "$ACC" ] && continue
  echo "===== [artefactos] $ACC / $SEQ / $OBJ =====" | tee -a "$LOG"
  for F in $FRAMES; do
    # resumible: si ya hay prior meshdepth y ambos controles, salta el frame
    d="taco_out/$ACC/$SEQ/$F"
    if [ -f "$d/ego_${F}_${OBJ}_meshdepth_prior.png" ] && \
       [ -f "$d/ego_${F}_${OBJ}_depthctrl_mesh.png" ] && \
       [ -f "$d/ego_${F}_${OBJ}_depthctrl_da3.png" ]; then
      echo "  [done] f$F" | tee -a "$LOG"; continue
    fi
    "$TACO_PY_DA3" load_mask_taco.py    --acc "$ACC" --seq "$SEQ" --cam $CAM --frame $F --label 4 --obj "$OBJ" >>"$LOG" 2>&1 || { echo "  [fail B]  f$F" | tee -a "$LOG"; continue; }
    "$TACO_PY_DA3" project_mesh_taco.py --acc "$ACC" --seq "$SEQ" --cam $CAM --frame $F --label 4 --obj "$OBJ" >>"$LOG" 2>&1 || { echo "  [fail C1] f$F" | tee -a "$LOG"; continue; }
    "$TACO_PY_DA3" denseDA3_taco.py --acc "$ACC" --seq "$SEQ" --cam $CAM --frame $F --obj "$OBJ" \
        --setups meshdepth --exo-source mesh --depth-source mesh >>"$LOG" 2>&1 || { echo "  [fail C]  f$F" | tee -a "$LOG"; continue; }
    "$TACO_PY_DA3" make_depth_control.py --acc "$ACC" --seq "$SEQ" --frame $F --obj "$OBJ" --source mesh >>"$LOG" 2>&1 || echo "  [fail ctrl-mesh] f$F" | tee -a "$LOG"
    "$TACO_PY_DA3" make_depth_control.py --acc "$ACC" --seq "$SEQ" --frame $F --obj "$OBJ" --source da3  >>"$LOG" 2>&1 || echo "  [fail ctrl-da3]  f$F" | tee -a "$LOG"
    echo "  [ok] f$F" | tee -a "$LOG"
  done
done < "$EX"

# ---------- etapa 2: BASE sin ControlNet (env tfm; SDXL 1 vez POR SEQ) ----------
while IFS='|' read -r ACC SEQ OBJ; do
  [ -z "$ACC" ] && continue
  echo "===== [base] $ACC / $SEQ =====" | tee -a "$LOG"
  "$TACO_PY_TFM" visualization/compare_taco.py --acc "$ACC" --seq "$SEQ" --cam $CAM --obj "$OBJ" \
      --frames $FRAMES --setups meshdepth --strengths $STR --guidances $G --steps 30 \
      --outdir results_cnet_base >>"$LOG" 2>&1 || echo "  [fail D-base] $ACC/$SEQ" | tee -a "$LOG"
done < "$EX"

# ---------- etapa 3: ControlNet (env tfm; SDXL 1 vez PARA TODO) ----------
echo "===== [controlnet] batch_cnet_depth.py =====" | tee -a "$LOG"
"$TACO_PY_TFM" batch_cnet_depth.py --examples "$EX" --frames $FRAMES --strengths $STR \
    --sources mesh da3 --guidance $G --cam "$CAM" 2>&1 | tee -a "$LOG"

# ---------- etapa 4: montajes (orig | base | ctrl da3 | ctrl mesh) ----------
echo "===== [montajes] =====" | tee -a "$LOG"
while IFS='|' read -r ACC SEQ OBJ; do
  [ -z "$ACC" ] && continue
  for F in $FRAMES; do for S in $STR; do
    "$TACO_PY_TFM" montage_cnet.py --acc "$ACC" --seq "$SEQ" --frame $F --obj "$OBJ" \
        --guidance $G --strength $S >>"$LOG" 2>&1 || true
  done; done
done < "$EX"

# ---------- etapa 5: metricas ----------
# EVAL_OUT: nombre del tsv de salida (para NO pisar taco_out/eval_cnet.tsv de otros batches)
echo "===== [metricas] eval_cnet.py =====" | tee -a "$LOG"
"$TACO_PY_TFM" eval_cnet.py --examples "$EX" --frames $FRAMES ${EVAL_OUT:+--out "$EVAL_OUT"} 2>&1 | tee -a "$LOG"

echo "================ TODO LISTO (log: $LOG) ================" | tee -a "$LOG"
