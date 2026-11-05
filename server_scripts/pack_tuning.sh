#!/usr/bin/env bash
# PAQUETE PARA AFINAR EN LOCAL (14/09/2026, Luis: "hacer pruebas con 40 para tener ya fijos los parametros").
# SOLO CPU: se puede lanzar con el cribado de vistas corriendo en la GPU.
#
#   1. elige N secuencias de los 704 repartidas por TRIPLETES (una de cada triplete y luego segunda
#      vuelta), con semilla fija, prefiriendo las que NO son del piloto de 40 (10 seqs y 2 tripletes,
#      y ya se equivoco dos veces frente a los 704). Un frame fijo por secuencia.
#   2. genera los mapas COMPUESTOS (fuente = SETUP) que falten: make_depth_control.py, sin DA3.
#   3. empaqueta lo que necesitan batch_cnet_depth.py y eval_cnet.py: ego, mascara, prior, recorte de
#      referencia, los dos mapas de control, base y void del lote del metodo y el cnet del prior a 0.2.
#      Ese ultimo va renombrado a pruebas_cnet_servidor/ para que no lo pise ni lo salte el barrido
#      local: sirve de control de que local y servidor dan lo mismo.
#
# Variables: TACO_OUT (arbol ABSOLUTO del lote del metodo, obligatoria), N (40), FRAME (45),
#   SETUP (bench3lift1), CAM (22139908), S (0.9), EX (taco_out/examples_cam2.txt),
#   PILOT (taco_out/examples_pilot10.txt)
# Uso (servidor, desde tacoScripts):
#   TACO_OUT=$PWD/taco_out_metodo_22139908_d20231020 ./pack_tuning.sh
# Sale tuning40_bench3lift1_f45.tar en tacoScripts; se descomprime en local en Taco/taco_out_tuning40.
set -uo pipefail
: "${TACO_PY_DA3:?export TACO_PY_DA3}"; : "${TACO_DATASET:?export TACO_DATASET}"
: "${TACO_OUT:?export TACO_OUT=<arbol ABSOLUTO del lote del metodo>}"
export TACO_OUT
cd "$(dirname "$0")"
N="${N:-40}"; FRAME="${FRAME:-45}"; SETUP="${SETUP:-bench3lift1}"; CAM="${CAM:-22139908}"; S="${S:-0.9}"
EX="${EX:-taco_out/examples_cam2.txt}"; PILOT="${PILOT:-taco_out/examples_pilot10.txt}"
LISTA="taco_out/examples_tuning${N}.txt"
TAR="tuning${N}_${SETUP}_f${FRAME}.tar"
case "$TACO_OUT" in /*) ;; *) echo "TACO_OUT tiene que ser ABSOLUTO: $TACO_OUT"; exit 1;; esac
[ -f "$EX" ] || { echo "no existe $EX"; exit 1; }

# ---------- 1: seleccion ----------
N="$N" EX="$EX" PILOT="$PILOT" LISTA="$LISTA" "$TACO_PY_DA3" - <<'EOF'
import collections, os, random
N = int(os.environ["N"])
ex = [l.strip() for l in open(os.environ["EX"]) if l.strip()]
pil = os.environ["PILOT"]
pilot = {l.strip() for l in open(pil) if l.strip()} if os.path.exists(pil) else set()
rng = random.Random(1024)
by = collections.defaultdict(list)
for l in ex:
    by[l.split("|")[0]].append(l)
for acc in by:
    rng.shuffle(by[acc])
    by[acc].sort(key=lambda l: l in pilot)          # estable: primero las que no son del piloto
pick = []
while len(pick) < N and any(by.values()):
    for acc in sorted(by):
        if by[acc] and len(pick) < N:
            pick.append(by[acc].pop(0))
open(os.environ["LISTA"], "w", newline="\n").write("\n".join(pick) + "\n")
print(f"[seleccion] {len(pick)} secuencias, {len({p.split('|')[0] for p in pick})} tripletes, "
      f"{sum(p in pilot for p in pick)} del piloto -> {os.environ['LISTA']}")
EOF

# ---------- 2 y 3: mapas compuestos y lista de ficheros ----------
FL="$(mktemp)"; FLS="$(mktemp)"; falta=0; gen=0
F=$FRAME
while IFS='|' read -r ACC SEQ OBJ; do
  [ -z "$ACC" ] && continue
  OBJ="${OBJ%$'\r'}"          # por si la lista llega con CRLF
  d="$ACC/$SEQ/$F"
  if [ ! -f "$TACO_OUT/$d/ego_${F}_${OBJ}_depthctrl_${SETUP}.png" ]; then
    if "$TACO_PY_DA3" make_depth_control.py --acc "$ACC" --seq "$SEQ" --frame $F --obj "$OBJ" \
         --source "$SETUP" </dev/null >/dev/null 2>&1; then gen=$((gen + 1)); else echo "  [fail ctrl] $d"; fi
  fi
  for f in "$d/ego_${F}.png" "$d/ego_${F}_${OBJ}_${SETUP}_mask.png" "$d/ego_${F}_${OBJ}_${SETUP}_prior.png" \
           "$d/exo_${CAM}_${F}_${OBJ}_cond.png" \
           "$d/ego_${F}_${OBJ}_depthctrl_${SETUP}.png" "$d/ego_${F}_${OBJ}_depthctrl_prior${SETUP}.png" \
           "results_cnet_base/$ACC/$SEQ/frame_$F/$SETUP/result_${SETUP}_withprior_7.5_${S}.png" \
           "results_cnet_base/$ACC/$SEQ/frame_$F/$SETUP/result_${SETUP}_negro_7.5_${S}.png"; do
    if [ -f "$TACO_OUT/$f" ]; then echo "$f" >> "$FL"; else echo "  [falta] $f"; falta=$((falta + 1)); fi
  done
  f="pruebas_cnet/result_cnetdepth_${SEQ}_f${F}_${SETUP}_ctrlprior${SETUP}c0.2_prior_7.5_${S}.png"
  if [ -f "$TACO_OUT/$f" ]; then echo "$f" >> "$FLS"; else echo "  [falta] $f"; falta=$((falta + 1)); fi
done < "$LISTA"
echo "[mapas compuestos] generados $gen"

cp "$LISTA" "$TACO_OUT/examples_tuning${N}.txt"
tar -cf "$TAR" -C "$TACO_OUT" -T "$FL" "examples_tuning${N}.txt"
tar -rf "$TAR" -C "$TACO_OUT" --transform 's,^pruebas_cnet/,pruebas_cnet_servidor/,' -T "$FLS"
rm -f "$FL" "$FLS" "$TACO_OUT/examples_tuning${N}.txt"
echo "[paquete] $TAR  $(du -h "$TAR" | cut -f1)  ficheros=$(tar -tf "$TAR" | wc -l)  faltan=$falta"
[ "$falta" -eq 0 ] || echo "  OJO: faltan ficheros; en local esos ejemplos saldran como [skip] o [falta]"
