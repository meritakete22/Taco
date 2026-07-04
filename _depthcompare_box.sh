#!/usr/bin/env bash
# Depthcompare local para 2 accs de 'box' (target_136), frames 30/60/90.
# Genera prior mesh (depth DA3) + meshdepth (depth malla) -> inpainting -> COMPARE_*.png
set -u
DA3="/c/Users/Luis/miniconda3/envs/da3/python.exe"
TFM="/c/Users/Luis/miniconda3/envs/tfm/python.exe"
cd "/c/Users/Luis/Documents/TFM/Taco"
CAM=21218078; OBJ=target_136
FRAMES="30 60 90"
STR="0.6 0.9"

run_acc () {
  ACC="$1"; SEQ="$2"
  echo "######## $ACC / $SEQ ########"
  good=()
  for F in $FRAMES; do
    echo "---- frame $F ----"
    "$DA3" load_mask_taco.py    --acc "$ACC" --seq "$SEQ" --cam $CAM --frame $F --label 4 --obj $OBJ || { echo "[skip $F] load_mask"; continue; }
    "$DA3" project_mesh_taco.py --acc "$ACC" --seq "$SEQ" --cam $CAM --frame $F --label 4 --obj $OBJ || { echo "[skip $F] project_mesh"; continue; }
    "$DA3" denseDA3_taco.py --acc "$ACC" --seq "$SEQ" --cam $CAM --frame $F --obj $OBJ \
        --setups mesh --exo-source mesh --depth-source da3 || { echo "[skip $F] denseDA3 da3"; continue; }
    "$DA3" denseDA3_taco.py --acc "$ACC" --seq "$SEQ" --cam $CAM --frame $F --obj $OBJ \
        --setups meshdepth --exo-source mesh --depth-source mesh || { echo "[skip $F] denseDA3 mesh"; continue; }
    chk=$("$TFM" -c "import numpy as np,sys; from PIL import Image; d=sys.argv[1]; print('OK' if all((np.array(Image.open(d+'/ego_'+sys.argv[2]+'_'+sys.argv[3]+'_'+s+'_mask.png').convert('L'))>127).sum()>0 for s in ('mesh','meshdepth')) else 'EMPTY')" "taco_out/$ACC/$SEQ/$F" "$F" "$OBJ")
    if [ "$chk" = "OK" ]; then good+=("$F"); else echo "[skip $F] mascara vacia ($chk)"; fi
  done
  if [ ${#good[@]} -eq 0 ]; then echo "[!] sin frames validos para $ACC/$SEQ"; return; fi
  echo ">>> frames validos: ${good[*]}"
  "$TFM" visualization/compare_taco.py --acc "$ACC" --seq "$SEQ" --cam $CAM --obj $OBJ \
      --frames "${good[@]}" --setups mesh meshdepth --strengths $STR --guidances 7.5 \
      --steps 30 --outdir results_depthcompare || { echo "[!] fallo FASE D $ACC"; return; }
  "$TFM" visualization/_compare_inpaint_depth.py --acc "$ACC" --seq "$SEQ" --obj $OBJ \
      --frames "${good[@]}" --strengths $STR
}

run_acc "(brush, brush, box)" "20230927_029"
run_acc "(dust, brush, box)"  "20230927_030"
echo "================ TODO LISTO ================"
