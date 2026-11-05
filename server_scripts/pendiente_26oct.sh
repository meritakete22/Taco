#!/usr/bin/env bash
# Recetas del 26/10/2026. NO es un lote: copiar cada bloque a mano, en tacoScripts, con el entorno de
# siempre. Solo CPU, minutos.
#
# 0) SUBIR fig_compare.py. Comprobar:   grep -c 'depth control 0.7' fig_compare.py   -> 1
set -u
echo "Este fichero son recetas: copia el bloque que toque."; exit 0

# ---------------------------------------------------------------------------------------------
# 1) Figura 5.5 (cota superior) con los ejemplos donde MAS gana el oracle al metodo, con el objeto
#    entero: ordena por LPIPS(metodo) - LPIPS(oracle) y coge los 3 mayores (--pick worst). Rotulo
#    nuevo de la columna (c): "method, depth control 0.7".
T=$PWD/taco_out_metodo_22139908_d20231031; EX=taco_out/examples_22139908_20231031.txt
TACO_OUT=$T "$TACO_PY_DA3" fig_compare.py --fig oracle --examples $EX \
    --rank-tsv $T/eval_cnet_r256_tabla6_22139908.tsv --rank-variant 'cnetpold_prior{S}c0.2' \
    --rank-minus cnetpold_da3 --pick worst --n 3 --borde 0.02 --out figs/fig5_oracle_dif.png
#    Pegame la salida entera (los [rank] dicen la diferencia de LPIPS de cada ejemplo).

# ---------------------------------------------------------------------------------------------
# 2) (opcional) Figura 4.5 con el rotulo "(a) reference image" en vez de "(a) reference" (S20: un
#    termino por concepto). Mismo ejemplo de siempre.
TACO_OUT=$T "$TACO_PY_DA3" fig_compare.py --fig procedencia --examples $EX --seqs 20231031_130 \
    --out figs/fig4_4_procedencia.png

# ---------------------------------------------------------------------------------------------
# 3) (26/10, tarde) Escala 0.7 con el mapa ESTIMADO en VALIDACION y la configuracion congelada (6 vistas,
#    prompt generico, s0.9). Hace falta para escribir en el 5.3 que 0.2 se eligio frente a 0 y a 0.7: hoy
#    el 0.7 solo esta medido en test. Las pasadas a 0 y 0.2 ya existen (cn02val) y el mapa
#    depthctrl_priorbench6lift1 tambien: solo genera 704 imagenes (~70 min estimados) + metricas.
#    GPU: NO solapar con ip0all. Antes:  nvidia-smi   (y que no quede ningun sweep_ctrl.sh vivo)
V=$PWD/taco_out_metodo_22139908_d20231020
TACO_OUT=$V SETUP=bench6lift1 PROMPT=old SKIP_BASE=1 STR=0.9 TAG=cn07val \
  SWEEP='priorbench6lift1:0,0.2,0.7' nohup ./sweep_ctrl.sh > sweep_cn07val.out 2>&1 &
#    Para pegarme las medias:  grep -A10 'MEDIAS pareadas' sweep_cn07val_*.log
#    (o tail -30 sweep_cn07val.out). Salida: $V/eval_cnet_r256_cn07val_22139908.tsv
