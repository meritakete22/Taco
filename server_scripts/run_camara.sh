#!/usr/bin/env bash
# Lanza el lote completo de UNA camara sobre UNA lista de secuencias, aislado del resto.
#
#   ./run_camara.sh <camara> <lista_de_ejemplos> [etiqueta]
#
# Ejemplo:
#   ./run_camara.sh 22139908 taco_out/examples_cam2.txt d20231020
#
# Por que existe: ningun nombre de fichero intermedio codifica la camara exo, asi que reejecutar
# las mismas secuencias con otra camara pisaba lo anterior (nos paso cuatro veces, y la ultima
# destruyo los resultados de inpainting del conjunto principal). Este script fija
# TACO_OUT=taco_out_<camara>_<etiqueta>, de modo que cada ejecucion vive en su propio arbol:
# nada que forzar, nada que respaldar, y los TSV salen con la camara en el nombre.
#
# Deja al lado del log un coste_<cam>_<fecha>.txt con el tiempo por etapa y un gpu_<cam>.csv con
# el muestreo de VRAM y ocupacion, que es lo que pide el anexo de reproducibilidad.
set -euo pipefail

CAM="${1:?uso: ./run_camara.sh <camara> <lista_de_ejemplos> [etiqueta]}"
EX="${2:?falta la lista de ejemplos (fichero acc|seq|obj)}"
TAG="${3:-}"

: "${TACO_PY_DA3:?export TACO_PY_DA3}"
: "${TACO_PY_TFM:?export TACO_PY_TFM}"
: "${TACO_DATASET:?export TACO_DATASET}"
: "${DA3_MODEL:?export DA3_MODEL}"

# La raiz del repo es donde vive denseDA3_taco.py. Se busca en la carpeta del script y en la
# de arriba, para que funcione tanto con server_scripts/ como con todo plano en una carpeta.
here="$(cd "$(dirname "$0")" && pwd)"
if   [ -f "$here/denseDA3_taco.py" ];    then root="$here"
elif [ -f "$here/../denseDA3_taco.py" ]; then root="$(cd "$here/.." && pwd)"
else echo "no encuentro denseDA3_taco.py: deja este script en la carpeta del repo"; exit 1; fi
cd "$root"
[ -f "$EX" ] || { echo "no existe la lista $EX"; exit 1; }

SUF="$CAM${TAG:+_$TAG}"
export TACO_OUT="$PWD/taco_out_$SUF"         # ABSOLUTA: la leen scripts que corren desde sitios distintos
mkdir -p "$TACO_OUT"

# El arbol nuevo necesita la lista de ejemplos dentro, porque los scripts la buscan ahi por defecto.
cp -f "$EX" "$TACO_OUT/$(basename "$EX")"

echo "=========================================================="
echo " camara    : $CAM"
echo " ejemplos  : $EX  ($(wc -l < "$EX") secuencias)"
echo " salida    : $TACO_OUT"
echo "=========================================================="

# ---- muestreo de GPU en segundo plano (VRAM y ocupacion cada 15 s) ----
GPUCSV="gpu_${SUF}_$(date +%Y%m%d_%H%M%S).csv"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total \
             --format=csv -l 15 > "$GPUCSV" 2>/dev/null &
  SMI=$!
  trap 'kill $SMI 2>/dev/null || true' EXIT
  echo "muestreo de GPU -> $GPUCSV (pid $SMI)"
fi

# ---- el lote ----
# el lote puede estar en la raiz o en server_scripts/, segun el layout
if   [ -x "$root/batch_cnet_full.sh" ];                 then LOTE="$root/batch_cnet_full.sh"
elif [ -x "$root/server_scripts/batch_cnet_full.sh" ];  then LOTE="$root/server_scripts/batch_cnet_full.sh"
else echo "no encuentro batch_cnet_full.sh"; exit 1; fi
CAM="$CAM" EX="$EX" "$LOTE"

echo
echo "=========================================================="
echo " TSV generados:"
ls -1 "$TACO_OUT"/eval_cnet*.tsv 2>/dev/null || echo "  (ninguno: mira el log)"
echo " VRAM maxima observada:"
if [ -f "$GPUCSV" ]; then
  awk -F', ' 'NR>1 {gsub(/ MiB/,"",$3); if ($3+0>m) m=$3+0} END {print "  " m " MiB"}' "$GPUCSV"
fi
echo "=========================================================="
