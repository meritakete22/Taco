#!/usr/bin/env bash
# Lo que queda por ejecutar para la memoria (20/10/2026). NO es un lote: son recetas sueltas,
# cada una en su bloque. Se lanzan a mano en el servidor, en tacoScripts, con el entorno de siempre
# (TACO_PY_DA3, TACO_PY_TFM, TACO_DATASET, DA3_MODEL exportados).
#
# 0) SUBIR antes: fig_compare.py (rotulos nuevos) y la fuente Arial, que el servidor no tiene:
#      scp server_scripts/fig_compare.py  C:/Windows/Fonts/arial.ttf  <servidor>:<tacoScripts>/
#    Comprobar:  grep -c FRAC_ROTULO fig_compare.py   (tiene que dar >= 2)   y   ls arial.ttf
#    Sin arial.ttf el script avisa "[!] sin arial.ttf" y los rotulos no salen con el estilo.
set -u
echo "Este fichero son recetas: copia el bloque que toque."; exit 0

# ---------------------------------------------------------------------------------------------
# 1) Ejemplo unico de las figuras 4.5, 4.6 y de las miniaturas (regla fija de pick_fig.py)
#    Solo CPU. Deja la eleccion en la ultima linea: PICK<TAB>acc|seq|obj
mkdir -p figs
"$TACO_PY_DA3" pick_fig.py --day 20231031 > figs/pick_20231031.txt
tail -1 figs/pick_20231031.txt
IFS='|' read -r ACC SEQ OBJ <<< "$(tail -1 figs/pick_20231031.txt | cut -f2)"
T=$PWD/taco_out_metodo_22139908_d20231031; EX=taco_out/examples_22139908_20231031.txt

# 2) Profundidad exo del objeto para la miniatura "depth" (denseDA3 --dump-depth). Se corre en una
#    COPIA del frame para no tocar el arbol medido, y solo se trae de vuelta el PNG nuevo. ~1 min GPU.
C=$PWD/taco_out_figs; mkdir -p "$C/$ACC/$SEQ"; cp -r "$T/$ACC/$SEQ/45" "$C/$ACC/$SEQ/"
TACO_OUT=$C "$TACO_PY_DA3" denseDA3_taco.py --acc "$ACC" --seq "$SEQ" --cam 22139908 --frame 45 \
    --obj "$OBJ" --setups bench6lift1 --exo-source mesh --depth-source bench --name bench6lift1 \
    --poses est --ref exo --lift first --cams 22070938 22139905 22139909 22139906 21218078 --dump-depth
cp -n "$C/$ACC/$SEQ/45/exo_45_${OBJ}_benchdepth_vis.png" "$T/$ACC/$SEQ/45/"

# 3) Figuras de UN ejemplo (solo CPU): miniaturas de los diagramas, 4.5 procedencia y 4.6 mapas
TACO_OUT=$T "$TACO_PY_DA3" fig_compare.py --fig minis --examples $EX --seqs $SEQ --minis figs/minis
TACO_OUT=$T "$TACO_PY_DA3" fig_compare.py --fig procedencia --examples $EX --seqs $SEQ --out figs/fig4_4_procedencia.png
TACO_OUT=$T "$TACO_PY_DA3" fig_compare.py --fig control --examples $EX --seqs $SEQ --out figs/fig4_5_control.png

# 4) Figuras del 5.5 y 5.6 (solo CPU), ejemplos elegidos por LPIPS del metodo (--pick spread)
for D in 20230927 20231005 20231027 20231031; do
  T=$PWD/taco_out_metodo_22139908_d$D
  TACO_OUT=$T "$TACO_PY_DA3" fig_compare.py --fig galeria --examples taco_out/examples_22139908_$D.txt \
      --rank-tsv $T/eval_cnet_r256_tabla6_22139908.tsv --pick spread --n 3 --out figs/fig5_galeria_$D.png
done
T=$PWD/taco_out_metodo_22139908_d20231031; EX=taco_out/examples_22139908_20231031.txt
TACO_OUT=$T "$TACO_PY_DA3" fig_compare.py --fig prior  --examples $EX --rank-tsv $T/eval_cnet_r256_tabla6_22139908.tsv --pick spread --n 3 --out figs/fig5_prior.png
TACO_OUT=$T "$TACO_PY_DA3" fig_compare.py --fig oracle --examples $EX --rank-tsv $T/eval_cnet_r256_tabla6_22139908.tsv --pick spread --n 3 --out figs/fig5_oracle.png
# caso de fallo con la mano delante (5.6): la secuencia ocluida mediana que lista pick_fig.py
"$TACO_PY_DA3" pick_fig.py --day 20231031 --list ocluida > figs/pick_ocluida_20231031.txt
#   y despues:  fig_compare.py --fig galeria --examples $EX --seqs <seq ocluida> --out figs/fig5_fallo_mano.png
#
#   Bajar figs/ entero. Destinos en la memoria (los copia Luis):
#     figs/minis/mini_*.png        -> Memoria/Images/diagramas/
#     figs/fig4_4_procedencia.png  -> Memoria/Images/05_inpainting/
#     figs/fig4_5_control.png      -> Memoria/Images/05_inpainting/
#     figs/fig5_*.png              -> Memoria/Images/07_resultados/

# 4b) (20/10/2026, 23:30) REPETIR el paso 4 con el fig_compare.py nuevo (subirlo antes): rejilla de
#     celdas iguales (antes los rotulos se pisaban) y --min-area 0.01 por defecto, que descarta los
#     ejemplos cuya silueta ego ocupa menos del 1 % del frame (el 20231031_174, LPIPS 0.015, era una
#     tira de pocos pixeles y estiraba la figura a 9032 px). Comprobar: grep -c min_area fig_compare.py
#     El caso de fallo: la mediana de los 17 ocluidos de pick_ocluida (fila 9) es 20231031_156.
#     (mismo bucle del paso 4, y ademas:)
T=$PWD/taco_out_metodo_22139908_d20231031; EX=taco_out/examples_22139908_20231031.txt
TACO_OUT=$T "$TACO_PY_DA3" fig_compare.py --fig galeria --examples $EX --seqs 20231031_156 --out figs/fig5_fallo_mano.png

# ---------------------------------------------------------------------------------------------
# 5) Cifra pendiente del 5.1 (\depende "IoU > 0.95"): IoU de la silueta proyectada con la anotacion,
#    camara principal 22139908, en los cinco dias. Solo lee los TSV del diagnostico geometrico.
#    (20/10/2026) En Python: el awk del servidor es mawk y no tiene asort().
for f in $(find . -maxdepth 2 -name 'diag_align_cam22139908_*.tsv' | sort); do
  "$TACO_PY_DA3" -c "
import csv, sys, statistics as st
v = [float(r['iou_exo']) for r in csv.DictReader(open(sys.argv[1]), delimiter='\t') if r['iou_exo'] not in ('NA', '')]
print(sys.argv[1], 'n=%d media=%.3f mediana=%.3f >0.95: %.1f%% >=0.6: %.1f%%' % (len(v), st.mean(v), st.median(v),
      100 * sum(x > 0.95 for x in v) / len(v), 100 * sum(x >= 0.6 for x in v) / len(v)))" "$f"
done

# ---------------------------------------------------------------------------------------------
# 6) OPCIONAL (GPU, ~5 h estimadas): curva de escala del oracle con la configuracion CONGELADA
#    (6 vistas, prompt generico, s0.9). Hoy el 5.5.3 la da con 1 vista y el prompt con el objeto,
#    y lo declara. El mapa da3 ya esta copiado en el arbol de validacion (21/09) y el c0 existe
#    (cn02val), asi que solo genera las cuatro pasadas del oracle.
TACO_OUT=$PWD/taco_out_metodo_22139908_d20231020 SETUP=bench6lift1 PROMPT=old SKIP_BASE=1 STR=0.9 \
  TAG=oraclecfg SWEEP="priorbench6lift1:0 da3:0.2,0.4,0.7,1.0" \
  ORACLE_FROM=$PWD/taco_out_22139908_d20231020 nohup ./sweep_ctrl.sh > sweep_oraclecfg.out 2>&1 &
#    Resultado: taco_out_metodo_22139908_d20231020/eval_cnet_r256_oraclecfg_22139908.tsv
