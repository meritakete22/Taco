#!/usr/bin/env bash
# Diagnostico comparativo de VARIAS camaras exo sobre el MISMO dia.
# Responde: de N camaras que ven la misma escena, cuales proyectan la malla sobre el objeto.
#
# Se lanza UNA vez y encadena todo (no paralelizable: los tres diag_day escriben el mismo
# ego_<frame>_<obj>_mask.png, que no lleva la camara en el nombre -> carrera de escritura).
#   etapa 1  diag_day.sh  por camara      (CPU, ~30-40 min/camara)
#   etapa 2  diag_ego_sam.py por camara   (GPU, juez independiente)
#   etapa 3  tablas comparativas
# Resumible: salta la etapa 1 de una camara si su tabla ya tiene >= MIN_ROWS filas.
#
# Uso (servidor):
#   export TACO_PY_DA3=... TACO_PY_TFM=... TACO_DATASET=... DA3_MODEL=... SAM3_DIR=...
#   nohup ./diag_4cams.sh > diag_4cams.out 2>&1 &
#   # subconjunto:  CAMS="21218078 22139905" ./diag_4cams.sh
set -u
: "${TACO_PY_DA3:?export TACO_PY_DA3}"
: "${TACO_PY_TFM:?export TACO_PY_TFM}"
: "${TACO_DATASET:?export TACO_DATASET}"
cd "$(dirname "$0")"

CAMS="${CAMS:-21218078 22070938 22139905 22139906}"
DAY="${DAY:-20231020}"
MIN_ROWS="${MIN_ROWS:-900}"
OUT="${TACO_OUT:-taco_out}"
mkdir -p "$OUT"

# cerrojo: dos instancias a la vez escriben el mismo TSV y los mismos PNG (ego_<F>_<obj>_mask
# no lleva la camara en el nombre) -> ficheros corruptos. Solo se permite una.
exec 9>"$OUT/.diag_4cams.lock"
flock -n 9 || { echo "[!] ya hay otra instancia de diag_4cams.sh corriendo; salgo"; exit 1; }

tabla_geo() { echo "$OUT/diag_align_cam${1}_${DAY}.tsv"; }
tabla_sam() {   # SOLO el nombre por camara. El fallback generico hacia cam2.tsv hacia que la
                # etapa 2 se saltara TODAS las camaras y que el informe leyera el fichero de otra.
  local f="$OUT/diag_ego_sam_cam${1}_${DAY}.tsv"
  if [ ! -f "$f" ] && [ "$1" = "22070938" ] && [ -f "$OUT/diag_ego_sam_cam2.tsv" ]; then
    f="$OUT/diag_ego_sam_cam2.tsv"   # nombre heredado de la primera ejecucion
  fi
  echo "$f"
}
filas() { [ -f "$1" ] && wc -l < "$1" || echo 0; }

echo "camaras=[$CAMS]  dia=$DAY"

# ---------------- etapa 1: diagnostico geometrico ----------------
for c in $CAMS; do
  t=$(tabla_geo "$c")
  if [ "$(filas "$t")" -ge "$MIN_ROWS" ]; then
    echo "[skip geo] cam $c ya tiene $(filas "$t") filas"
    continue
  fi
  echo "===== [geo] cam $c  $(date +%H:%M:%S)"
  CAM=$c DAY=$DAY ./diag_day.sh || echo "  [!] diag_day fallo en cam $c"
done

# ---------------- etapa 2: juez independiente (SAM) ----------------
for c in $CAMS; do
  t=$(tabla_geo "$c"); s=$(tabla_sam "$c")
  [ "$(filas "$t")" -ge 2 ] || { echo "[skip sam] cam $c sin tabla geometrica"; continue; }
  # solo se salta si el diagnostico esta COMPLETO: un fichero a medias (ejecucion cortada)
  # se rehace, que si no una tabla parcial pasa por buena.
  if [ "$(filas "$s")" -ge "$(filas "$t")" ]; then
    echo "[skip sam] cam $c ya diagnosticada, $(filas "$s") filas ($s)"
    continue
  fi
  [ "$(filas "$s")" -ge 2 ] && echo "  [rehacer] $s tiene $(filas "$s") de $(filas "$t") filas"
  echo "===== [sam] cam $c  $(date +%H:%M:%S)"
  CAM=$c "$TACO_PY_TFM" diag_ego_sam.py --in "$t" --out "$OUT/diag_ego_sam_cam${c}_${DAY}.tsv" \
    || echo "  [!] diag_ego_sam fallo en cam $c"
done

# ---------------- etapa 3: comparativa ----------------
echo
echo "===== IoU exo (malla vs mascara anotada) por camara, dia $DAY ====="
# la media sola engana: una camara puede tener buena media y muchos frames catastroficos a la vez.
printf "  %-11s %8s %7s %8s %9s %8s\n" camara media frames "<0.4" "0.4-0.6" ">=0.6"
for c in $CAMS; do
  t=$(tabla_geo "$c"); [ "$(filas "$t")" -ge 2 ] || continue
  printf "  %-11s " "$c"
  LC_ALL=C awk -F'\t' 'NR>1 && $6!="NA"{s+=$6;n++; if($6+0<0.4) a++; else if($6+0<0.6) m++; else g++}
    END{ printf "%8.3f %7d %8d %9d %8d\n", (n?s/n:0), n, a, m, g }' "$t"
done

echo
echo "===== veredictos SAM por camara (contain_exo es el juez independiente) ====="
for c in $CAMS; do
  s=$(tabla_sam "$c"); [ "$(filas "$s")" -ge 2 ] || continue
  printf "  %-11s " "$c"
  # los tsv traen \r al final: sin limpiarlo los veredictos se pisan al imprimir
  awk -F'\t' '{gsub(/\r/,"")} NR==1{for(i=1;i<=NF;i++) if($i ~ /veredicto/) k=i; next}
    {v[$k]++} END{ for(x in v) printf "%s=%d  ", x, v[x]; print "" }' "$s"
done
echo
echo "TABLAS -> $OUT/diag_align_cam*_${DAY}.tsv  y  $OUT/diag_ego_sam_cam*_${DAY}.tsv"
