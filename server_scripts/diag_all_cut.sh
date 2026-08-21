#!/usr/bin/env bash
# Diagnostico masivo de mascara exo/ego (SIN DA3 ni inpainting): 1 seq/acc, varios frames.
# A diferencia del diag_all.sh original, INCLUYE las accs (cut*.
# Salida: taco_out/diag_mask.tsv (acc seq obj frame iou_exo ego_px) + masks/overlays por frame.
set -u
: "${TACO_PY_DA3:?export TACO_PY_DA3}"
: "${TACO_DATASET:?export TACO_DATASET}"
cd "$(dirname "$0")"
CAM="${CAM:-21218078}"
FRAMES="${FRAMES:-15 45 75 105}"
TSV="taco_out/diag_mask.tsv"
mkdir -p taco_out
printf "acc\tseq\tobj\tframe\tiou_exo\tego_px\n" > "$TSV"

# ACC_FILTER: regex opcional para procesar solo algunas accs (p.ej. ACC_FILTER='^\(cut')
mapfile -t ACCS < <(find "$TACO_DATASET/Object_Poses" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' \
                    | grep -E "${ACC_FILTER:-.}" | sort)
echo "accs: ${#ACCS[@]} (filtro='${ACC_FILTER:-ninguno}')  frames=[$FRAMES]"

for acc in "${ACCS[@]}"; do
  seq=$(find "$TACO_DATASET/Object_Poses/$acc" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' | sort | head -1)
  [ -z "$seq" ] && continue
  obj=$(find "$TACO_DATASET/Object_Poses/$acc/$seq" -maxdepth 1 -name 'target_*.npy' -printf '%f\n' | sort | head -1 | sed 's/\.npy$//')
  [ -z "$obj" ] && continue
  for F in $FRAMES; do
    "$TACO_PY_DA3" load_mask_taco.py --acc "$acc" --seq "$seq" --cam $CAM --frame $F --label 4 --obj "$obj" >/dev/null 2>&1 \
      || { printf "%s\t%s\t%s\t%s\tNA\tNA\n" "$acc" "$seq" "$obj" "$F" >> "$TSV"; continue; }
    out=$("$TACO_PY_DA3" project_mesh_taco.py --acc "$acc" --seq "$seq" --cam $CAM --frame $F --label 4 --obj "$obj" 2>&1)
    iou=$(echo "$out"   | grep -oP 'IoU\(pred_malla, GT_exo\) = \K[0-9.]+')
    egopx=$(echo "$out" | grep -oP 'mascara ego px=\K[0-9]+')
    printf "%s\t%s\t%s\t%s\t%s\t%s\n" "$acc" "$seq" "$obj" "$F" "${iou:-NA}" "${egopx:-NA}" >> "$TSV"
  done
  echo "  $acc/$seq  obj=$obj  ok"
done
echo "TABLA -> $TSV"
