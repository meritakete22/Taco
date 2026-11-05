#!/usr/bin/env bash
# Recetas del 25/10/2026: los TODO de la reunion del 05/10 (notas_reunion_05oct.txt) y las figuras
# del 5.5 con el objeto entero en cuadro. NO es un lote: copiar cada bloque a mano, en tacoScripts,
# con el entorno de siempre (TACO_PY_DA3, TACO_PY_TFM, TACO_DATASET, DA3_MODEL).
#
# 0) SUBIR fig_compare.py y media_ejemplos.py. Comprobar:
#      grep -c holgura_borde fig_compare.py   -> 2
#      grep -c semantica fig_compare.py       -> 1
set -u
echo "Este fichero son recetas: copia el bloque que toque."; exit 0

# ---------------------------------------------------------------------------------------------
# 1) Figuras 5.4 y 5.5 con el objeto ENTERO en el frame (solo CPU, minutos). --borde 0.02 descarta
#    las siluetas ego a menos del 2 % del lado del borde (38 px en horizontal, 22 en vertical).
T=$PWD/taco_out_metodo_22139908_d20231031; EX=taco_out/examples_22139908_20231031.txt; R=$T/eval_cnet_r256_tabla6_22139908.tsv
for P in prior oracle; do
  TACO_OUT=$T "$TACO_PY_DA3" fig_compare.py --fig $P --examples $EX --rank-tsv $R --pick spread --n 3 \
      --borde 0.02 --out figs/fig5_${P}_entero.png
done
#    (las galerias del 5.6, igual, por si se quieren con el mismo criterio)
for D in 20230927 20231005 20231027 20231031; do
  T=$PWD/taco_out_metodo_22139908_d$D
  TACO_OUT=$T "$TACO_PY_DA3" fig_compare.py --fig galeria --examples taco_out/examples_22139908_$D.txt \
      --rank-tsv $T/eval_cnet_r256_tabla6_22139908.tsv --pick spread --n 3 --borde 0.02 --out figs/fig5_galeria_${D}_entero.png
done

# ---------------------------------------------------------------------------------------------
# 2) TODO 2c: media de test POR EJEMPLO (solo lectura, segundos). Pegar la salida entera.
"$TACO_PY_DA3" media_ejemplos.py taco_out_metodo_22139908_d2023{0927,1005,1027,1031}/eval_cnet_r256_tabla6_22139908.tsv

# ---------------------------------------------------------------------------------------------
# 3) TODO "buscar ejemplo de como inventa el objeto sin el IP-Adapter" (solo CPU). Validacion, CN 0,
#    las dos variantes ya existen (ip0val). Elige los tres ejemplos donde MAS sube el LPIPS al quitar la
#    imagen de referencia (--rank-minus + --pick worst), con el objeto entero. La eleccion es a proposito
#    y el pie lo dira.
T=$PWD/taco_out_metodo_22139908_d20231020
TACO_OUT=$T "$TACO_PY_DA3" fig_compare.py --fig semantica --examples taco_out/examples_cam2.txt \
    --rank-tsv $T/eval_cnet_r256_ip0val_22139908.tsv --rank-variant 'cnetpoldip0_prior{S}c0' \
    --rank-minus 'cnetpold_prior{S}c0' --pick worst --n 3 --borde 0.02 --out figs/fig5_semantica.png
#    (25/10, 2a vuelta) FALLA: en ip0val la referencia CON IP-Adapter se midio con el nombre de mapa
#    priorbench3lift1 (a peso 0 el mapa no cuenta; setup y prior son los de 6 vistas). Version buena:
TACO_OUT=$T "$TACO_PY_DA3" fig_compare.py --examples taco_out/examples_cam2.txt     --rank-tsv $T/eval_cnet_r256_ip0val_22139908.tsv --rank-variant cnetpoldip0_priorbench6lift1c0     --rank-minus cnetpold_priorbench3lift1c0 --pick worst --n 3 --borde 0.02     --cols "ego=(a) real egocentric frame" "ref=(b) reference image" "canvas:bench6lift1:prior=(c) prior"            "res:bench6lift1:cnetpoldip0_priorbench6lift1c0=(d) without the reference image"            "res:bench6lift1:cnetpold_priorbench3lift1c0=(e) with the reference image"     --out figs/fig5_semantica.png

# ---------------------------------------------------------------------------------------------
# 4) GPU, encadenado (~10 h estimadas, sin medir): (a) curva del oracle con la configuracion CONGELADA
#    (pregunta 3 de la reunion; antes era 1 vista y prompt con objeto) y (b) TODO "oracle (CN 0.7)" de
#    la ablacion sin IP-Adapter: quitar la imagen de referencia con el ControlNet a 0, a 0.2 (metodo) y
#    con el oracle a 0.7. La (b) usa el oracle a 0.7 de la (a), por eso van en este orden.
V=$PWD/taco_out_metodo_22139908_d20231020
nohup bash -c "
TACO_OUT=$V SETUP=bench6lift1 PROMPT=old SKIP_BASE=1 STR=0.9 TAG=oraclecfg \
  SWEEP='priorbench6lift1:0 da3:0.2,0.4,0.7,1.0' ORACLE_FROM=$PWD/taco_out_22139908_d20231020 ./sweep_ctrl.sh
TACO_OUT=$V SETUP=bench6lift1 PROMPT=old SKIP_BASE=1 STR=0.9 IP=0 TAG=ip0all \
  SWEEP='priorbench6lift1:0,0.2 da3:0.7' \
  EXTRA_VARS='cnetpold_priorbench6lift1c0 cnetpold_priorbench6lift1c0.2 cnetpold_da3' \
  EXTRA_PAIRS='cnetpold_priorbench6lift1c0:cnetpoldip0_priorbench6lift1c0 cnetpold_priorbench6lift1c0.2:cnetpoldip0_priorbench6lift1c0.2 cnetpold_da3:cnetpoldip0_da3' \
  ./sweep_ctrl.sh
" > oracle_ip0.out 2>&1 &
#    Resultados: $V/eval_cnet_r256_oraclecfg_22139908.tsv y $V/eval_cnet_r256_ip0all_22139908.tsv
#    Para pegarme las medias:  grep -A14 'MEDIAS pareadas' sweep_oraclecfg_*.log sweep_ip0all_*.log
