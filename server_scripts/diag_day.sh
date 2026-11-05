#!/usr/bin/env bash
# Diagnostico geometrico de TODAS las seqs de un dia/patron con la cam indicada.
# Por seq x frame: load_mask + project_mesh (con --cam $CAM) y calcula recall e IoU exo.
# Salida: taco_out/diag_align_cam<CAM>_<DAY>.tsv (acc seq obj frame recall iou_exo ego_px),
# formato compatible con diag_ego_sam.py --in.
# Uso:  CAM=22070938 DAY=20231020 ./diag_day.sh
set -u
: "${TACO_PY_DA3:?export TACO_PY_DA3}"
: "${TACO_DATASET:?export TACO_DATASET}"
cd "$(dirname "$0")"
CAM="${CAM:-22070938}"
DAY="${DAY:-20231020}"
FRAMES="${FRAMES:-15 45 75 105}"
# misma raiz que los scripts de python, que ya honran TACO_OUT
OUT="${TACO_OUT:-taco_out}"
TSV="$OUT/diag_align_cam${CAM}_${DAY}.tsv"
mkdir -p "$OUT"
printf "acc\tseq\tobj\tframe\trecall\tiou_exo\tego_px\n" > "$TSV"

# todas las (acc, seq) del dia con poses de target
mapfile -t SEQS < <(find "$TACO_DATASET/Object_Poses" -mindepth 2 -maxdepth 2 -type d -name "${DAY}_*" | sort)
echo "seqs del dia $DAY: ${#SEQS[@]}  cam=$CAM  frames=[$FRAMES]"

for sp in "${SEQS[@]}"; do
  seq=$(basename "$sp")
  acc=$(basename "$(dirname "$sp")")
  obj=$(find "$sp" -maxdepth 1 -name 'target_*.npy' -printf '%f\n' | sort | head -1 | sed 's/\.npy$//')
  [ -z "$obj" ] && { echo "  [skip] $acc/$seq sin target"; continue; }
  for F in $FRAMES; do
    "$TACO_PY_DA3" load_mask_taco.py --acc "$acc" --seq "$seq" --cam $CAM --frame $F --label 4 --obj "$obj" >/dev/null 2>&1 \
      || { printf "%s\t%s\t%s\t%s\tNA\tNA\tNA\n" "$acc" "$seq" "$obj" "$F" >> "$TSV"; continue; }
    out=$("$TACO_PY_DA3" project_mesh_taco.py --acc "$acc" --seq "$seq" --cam $CAM --frame $F --label 4 --obj "$obj" 2>&1) \
      || { printf "%s\t%s\t%s\t%s\tNA\tNA\tNA\n" "$acc" "$seq" "$obj" "$F" >> "$TSV"; continue; }
    iou=$(echo "$out"   | grep -oP 'IoU\(pred_malla, GT_exo\) = \K[0-9.]+')
    egopx=$(echo "$out" | grep -oP 'mascara ego px=\K[0-9]+')
    rec=$("$TACO_PY_DA3" - "$acc" "$seq" "$obj" "$F" "$CAM" << 'PYEOF'
import os, sys
import numpy as np
from PIL import Image
acc, seq, obj, F, cam = sys.argv[1:6]
d = f"{os.environ.get('TACO_OUT', 'taco_out')}/{acc}/{seq}/{F}"
try:
    gt = np.array(Image.open(f"{d}/exo_{cam}_{F}_{obj}_mask.png").convert("L")) > 127
    pm = np.array(Image.open(f"{d}/exo_{cam}_{F}_{obj}_meshmask.png").convert("L")) > 127
    print(f"{(pm & gt).sum() / max(gt.sum(), 1):.3f}")
except Exception:
    print("NA")
PYEOF
)
    printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "$acc" "$seq" "$obj" "$F" "${rec:-NA}" "${iou:-NA}" "${egopx:-NA}" >> "$TSV"
  done
  echo "  $acc/$seq  obj=$obj  ok"
done
echo "TABLA -> $TSV"
