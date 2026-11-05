# Pipeline TACO: Exo→Ego 3D Prior para Inpainting

## Objetivo

Dado un vídeo egocéntrico (ego) y uno alocéntrico (exo) de la misma escena (dataset TACO), generar un **prior 3D** que condicione un modelo de inpainting (SDXL + IP-Adapter Plus) para regenerar un objeto en la vista egocéntrica.

Flujo: **exo → 3D → ego** → inpainting.

---

## Estructura del proyecto

```
Taco/
  # --- pipeline (raíz) ---
  taco_io.py                     # utilidades compartidas (rutas, calibración, I/O)
  extract_frames_taco.py         # FASE A: extraer frames exo + ego
  load_mask_taco.py              # FASE B: máscara exo del labelmap (llama a FASE A)
  project_mesh_taco.py           # FASE C1: máscara ego por proyección de la malla 3D + IoU exo + cond
  mesh_depth_taco.py             # depth GT del objeto por raycast (Open3D); alimenta el setup meshdepth
  denseDA3_taco.py               # FASE C: máscara+prior exo→ego, setups da3/mesh/meshdepth ★
  AutoInpainting_taco.py         # FASE D: SDXL inpainting + IP-Adapter Plus
  run_taco.py                    # ★ runner general (encadena B→C1→C→D; compara da3 vs mesh)
  run_pipeline_taco.bat          # (legacy) .bat que encadena fases; el entry real es run_taco.py
  validation/                    # validación y diagnóstico
    explore_acc_taco.py          #   lista acc/seq con datos completos
    batch_mesh_taco.py           #   IoU exo de la máscara malla en varios frames
    sanity_sam_ego.py            #   máscara ego vs SAM3 (no hay GT ego)
  visualization/                 # comparación y visualización
    viz_utils.py                 #   helpers compartidos de montajes (load, bbox, celdas etiquetadas)
    compare_taco.py              #   FASE D: barrido inpainting prior/void × setups
    prior_object_taco.py         #   extrae el prior del objeto aislado (prior ∩ máscara)
    prior_provenance_taco.py     #   montaje EXO→COND→void→mask→PRIOR (procedencia del prior)
  taco_out/                      # salidas (generadas al ejecutar)
    <acc>/<seq>/<frame>/
      exo_<cam>_<frame>.png  exo_<cam>_<frame>_<obj>_mask.png  exo_<cam>_<frame>_<obj>_cond.png
      exo_<cam>_<frame>_<obj>_meshmask.png  exo_<cam>_<frame>_<obj>_mesh_iou.png
      ego_<frame>.png  ego_<frame>_<obj>_mask.png            ← lienzo + máscara ego (malla)
      ego_<frame>_<obj>_<setup>_{mask,prior,void,check}.png  ← prior por setup (da3|mesh|meshdepth)
    <outdir>/<acc>/<seq>/frame_<F>/<setup>/result_<setup>_{withprior,negro}_<g>_<s>.png + _input.png
```

> **Objetivo actual:** comparar tres formas de generar el prior/máscara ego, todos producidos por
> `denseDA3_taco.py` vía `--setups`. **Ninguno es ground-truth de la vista ego** (TACO no trae máscara ego).
>
> **Exploración adicional (en la rama, no integrada en el pipeline canónico):** condicionar el
> inpainting con la profundidad vía **ControlNet-depth** (ver sección al final). Scripts sueltos:
> `make_depth_control.py`, `test_cnet_depth.py`, `eval_cnet.py`, `montage_cnet.py`,
> `visualization/compare_depth*.py`.

### Los tres setups (`--setups` de denseDA3_taco.py)

Todos levantan la nube densa del objeto **exo** y la proyectan a la **ego** (estilo egoexo4d, con
cámaras GT de TACO). Cambian la **máscara ego** y la **profundidad** con la que se levanta el prior:

| setup | máscara ego | profundidad del prior | notas |
|---|---|---|---|
| **`da3`** | huella de la proyección exo→ego (solidificada) | **DA3** estimada | todo DA3 |
| **`mesh`** | silueta de la malla (`project_mesh`, `fillPoly`) | **DA3** estimada | forma malla + depth estimada |
| **`meshdepth`** | silueta de la malla (raycast Open3D) | **malla GT** (raycast) + **oclusión rayo-punto** | todo GT (metric) |

- **`da3` vs `mesh`**: solo cambia la **máscara** (huella de la proyección vs silueta de la malla).
- **`meshdepth`**: sustituye la depth de DA3 por la **GT de la malla** (`mesh_depth_taco.py`), con test
  de oclusión ego rayo-punto (`--occ-eps`). Requiere `--depth-source mesh` (por defecto `da3`).

`run_taco.py` corre por defecto `da3 mesh` (no expone `--depth-source`); para `meshdepth` se llama a
`denseDA3_taco.py` directamente con `--setups meshdepth --depth-source mesh`.

---

## Dataset TACO

**Ruta base (local):** `C:\Users\Luis\Documents\TFM\Data\TacoDataset`
**En servidor:** vía variable de entorno `TACO_DATASET` (y `TACO_PY_DA3`/`TACO_PY_TFM`/`DA3_MODEL`).

### Estructura de carpetas relevante

```
TacoDataset/
  Allocentric_RGB_Videos/<acc>/<seq>/<cam>.mp4        # vídeo exo (cam usada: 21218078.mp4)
  Egocentric_RGB_Videos/<acc>/<seq>/color.mp4         # vídeo ego
  Allocentric_Camera_Parameters/<acc>/<seq>/calibration.json
  Egocentric_Camera_Parameters/<acc>/<seq>/
    egocentric_intrinsic.txt       # K ego (3x3)
    egocentric_frame_extrinsic.npy # (N,4,4) world->cam por frame
  2D_Segmentation/<acc>/<seq>/<cam>_masks.npy         # (N_annot,H,W) labelmap uint8
  Object_Poses/<acc>/<seq>/<obj>.npy                  # (N,4,4) pose object->world, T en metros
  object_models_released/<NNN>_cm.obj                 # malla 3D del objeto (vértices en CM)
```

**Mallas 3D:** `object_models_released/<NNN>_cm.obj` (Meshlab, `v`+`f a//na`), vértices en
**cm**. `target_024`→`024_cm.obj` (~50k vért, ~100k caras). Pose `object→world` con traslación en
**metros** y malla centrada en origen (`t_pose` = centro del objeto en mundo).

### Nombre de carpeta `acc` = triplete (paper TACO, arXiv:2401.08399)

El nombre de la `acc` es el **triplete de comportamiento** `(acción, herramienta, objeto_objetivo)`
— p.ej. `(brush, brush, bowl)` = acción *brush*, tool *brush*, target *bowl*. **Es semántico:** dice
qué objeto es el *tool* y cuál el *target* (el que inpaintamos). El `seq` (`YYYYMMDD_NNN`) es solo
fecha + nº de toma.

### Esquema de segmentación (paper §3.2)

Las máscaras 2D se renderizan de las mallas 3D de **4 entidades** (mano izq, mano der, tool, target)
y se refinan con SAM. El labelmap tiene valores `{0=fondo, 1, 2, 3, 4}`. Mapeo verificado por IoU
malla→exo en seqs **bien calibradas**: **1,2 = manos, 3 = tool, 4 = target** → por eso `--label 4`
(el objeto a inpaintar) es el default correcto. El **número** de label lo fija el orden de canales del
dataset, no el nombre del acc.

### Secuencia validada

- **acc:** `(brush, brush, bowl)` · **seq:** `20230919_036` · **cam exo:** `21218078` · **obj:** `target_024` (label 4)

### Hechos validados del dataset

⚠ Las cifras de la seq validada (262/260/53) NO son del dataset: los frames por secuencia van de
**68 a 497** (mediana 148). Medido sobre las 2317 seqs con `server_scripts/stats_dataset.py`.

| Hecho | Valor (todo el dataset, 2317 seqs) |
|---|---|
| Cámaras alocéntricas | **12** en los 2317 `calibration.json`, siempre el mismo conjunto |
| Resolución exo | **21218078 → 2048×1500; las otras 11 → 4096×3000** (campo `imgSize`) |
| Resolución ego | 1920×1080 |
| FPS | 30, exo y ego |
| Frames/seq | min 68, max 497, mediana 148, media 156.8 · **total 363 198 por vista** |
| Frames exo == extrínsecos ego | **2317/2317 (100%)** → un solo contador de frames rige ambas vistas |
| Máscaras anotadas | `n = ceil(n_frames/5)`, verificado 80/80 seqs (stride 5) |
| Mapeo frame↔máscara | `mask_idx = frame // 5` |
| Labelmap | **1024×750 para las 12 cámaras**, uint8, valores {0,1,2,3,4}, NO binaria |
| Convención extrínsecos | **world→cam** para exo y ego |
| Cámara exo | pinhole + distCoeff 5-coef OpenCV estándar |
| Cámara ego | pinhole puro (sin distorsión apreciable) |
| **k3 patológico en las 12** | de −214 (22139910) a +147 (22139909); la 21218078 tiene −19.14 |

**Seq validada `(brush, brush, bowl)/20230919_036`:** 262 frames exo, 260 ego, 53 máscaras. Es la
**única** de las 80 con ego extraído en la que el vídeo ego no cuadra con el exo (−2 frames). No
generalizar su desajuste.

**Mapeo de labels 1 y 2:** son las dos manos, pero **cuál es izquierda y cuál derecha NO está
verificado**. Un vistazo a `20230919_036` f10 sugiere que podría ser al revés de lo intuitivo. No
afirmarlo en la memoria sin comprobarlo.

### Advertencia sobre distorsión exo

`distCoeff` de la cámara exo tiene **k3 ≈ -19** (patológico). `cv2.undistort` sobre la imagen completa
produce un ojo de pez. La imagen RAW ya es prácticamente rectilínea. **No des-distorsionar** — RAW + K raw.

---

## Pipeline paso a paso

### FASE A — `extract_frames_taco.py`
Lee frame del vídeo exo (RAW) y del ego. Guarda PNGs y matrices K.
**Salidas:** `exo_<cam>_<frame>.png`, `ego_<frame>.png` (+ `_calib.txt`).

### FASE B — `load_mask_taco.py`
Carga el labelmap exo (1024×750), extrae binaria del label, reescala ×2 (NEAREST) a la resolución exo.
**Salidas:** `exo_<cam>_<frame>_<obj>_mask.png` (+ overlay).

### FASE C1 — `project_mesh_taco.py` (máscara ego por proyección de malla GT) ★
Proyecta los vértices de la malla (con su pose `object→world`) a cada cámara y rasteriza la silueta
(`cv2.fillPoly`). En **exo** compara con la máscara GT (IoU = auto-validación de la geometría); en
**ego** da la máscara densa (no hay GT ego).
1. Malla `<NNN>_cm.obj` (cm → `/100`) + pose object→world. `X_world = R_pose·(V/100) + t_pose`.
2. Proyecta a exo → silueta → **IoU vs máscara exo GT**.
3. Misma proyección a ego → **máscara ego**.

**IoU exo (target_024):** 0.80–0.98 según frame. **Entorno:** `da3`.
**Salidas:** `exo_..._mesh_iou.png` (verde=TP/rojo=FP/azul=FN), `exo_..._meshmask.png`,
`exo_..._cond.png` (recorte RGB del objeto para IP-Adapter), `ego_<frame>_<obj>_mask.png`,
`ego_..._meshmask_overlay.png`. Lote: `validation/batch_mesh_taco.py`.

### `mesh_depth_taco.py` — profundidad GT del objeto por raycast
Rasteriza la malla con **ray casting** de Open3D: para el píxel (u,v), rayo desde el origen de cámara
con `dir = K⁻¹·[u,v,1]` (z=1) → `t_hit` = profundidad **z** en cámara. La **1ª intersección** = superficie
visible (auto-oclusión resuelta). Da la depth **métrica GT** del objeto (exo y ego). Alimenta el setup
`meshdepth` de `denseDA3_taco.py`. **Entorno:** `da3`.

### FASE C — `denseDA3_taco.py` (máscara + prior exo→ego) ★
Levanta la nube densa del objeto **exo** y la proyecta a la **ego**, muestreando el color exo →
**prior recoloreado** (lienzo no-negro) + **void** (objeto a negro, sin prior). La depth del objeto exo
viene de **DA3** (`--depth-source da3`, se ancla la escala con la z GT del objeto) o de la **malla**
(`--depth-source mesh`, GT métrica, sin anclaje). Con depth de malla se aplica el **test de oclusión ego
rayo-punto** (ver Matemática).

**Flags clave:** `--setups da3 mesh meshdepth` · `--depth-source da3|mesh` · `--exo-source mesh|label`
(objeto exo de la silueta de la malla, recomendado, o del labelmap) · `--occ-eps` (tol. oclusión, 0.01 m)
· `--dump-depth` (guarda el mapa de profundidad EXO del objeto, colormap + `.npy`, para comparar da3 vs
malla) · `--close-kernel` · `--export-glb` (nube 3D estimada por DA3) · `--model_path`/`DA3_MODEL`.

**Entorno:** `da3`.
**Salidas por setup:** `ego_<frame>_<obj>_<setup>_{mask,prior,void,check}.png`
(setup ∈ {da3, mesh, meshdepth}). Con `--dump-depth`: `exo_<frame>_<obj>_<source>depth{.npy,_vis.png}`.

### FASE D — `AutoInpainting_taco.py` / `visualization/compare_taco.py`
SDXL inpainting + IP-Adapter Plus. Consume `ego_<frame>_<obj>_<setup>_{prior,void,mask}.png` + el
`cond` (referencia IP-Adapter). Corre a `out_size=1024` y devuelve a resolución **NATIVA** (comparable
con ego/prior); guarda el **input** (`..._input.png`) junto al resultado.

`compare_taco.py` (comparativa): por (frame, setup) corre **prior vs void (negro)** × strength × guidance,
cargando SDXL **una sola vez**, y arma `overview_frame_<F>.png`.
**Salidas:** `taco_out/<outdir>/<acc>/<seq>/frame_<F>/<setup>/result_<setup>_{withprior,negro}_<g>_<s>.png`.

**Entorno:** `tfm`. **Modelos (caché HF):** `diffusers/stable-diffusion-xl-1.0-inpainting-0.1`,
`h94/IP-Adapter` (`ip-adapter-plus_sdxl_vit-h.safetensors`).
**⚡ VRAM (8.5GB):** `cargar_pipeline(low_vram=True)` → `enable_model_cpu_offload()` + `enable_vae_slicing()`
→ ~1.8s/step. **strength≈0.99 regenera desde ruido** (el prior apenas influye); usar **<1** (~0.6–0.8).

### Sanity check ego — `validation/sanity_sam_ego.py`
No hay GT ego → se valida la máscara ego proyectada contra una segmentación **independiente** de SAM3
sobre el RGB ego (prompt `box` = bbox de la proyección, y `text` = concepto p.ej. "bowl"). IoU alto ⇒ la
proyección cae sobre el objeto real. **Cruzar siempre con el IoU exo.**
**Entorno:** `tfm` (transformers con `Sam3Model`). **Modelo SAM3:** carpeta local (env `SAM3_DIR`; en
servidor `/mnt/.../Sam3`). Cargar en fp16, castear `pixel_values`/`input_boxes` a half.

---

## Comandos de ejecución

### Pipeline completo ★ — `run_taco.py` (da3 vs mesh)
```bash
python run_taco.py --acc "(brush, brush, bowl)" --seq 20230919_036 --frames 10 \
    --setups da3 mesh --strengths 0.6 0.9 --guidances 7.5 --steps 30
```
Encadena por frame: `load_mask` → `project_mesh` → `denseDA3_taco` (setups) → `compare_taco` (FASE D).

### FASE C con depth de malla (setup meshdepth) — directo a denseDA3
```bash
C:\Users\Luis\miniconda3\envs\da3\python.exe denseDA3_taco.py \
    --acc "(brush, brush, bowl)" --seq 20230919_036 --cam 21218078 --frame 10 \
    --obj target_024 --setups meshdepth --exo-source mesh --depth-source mesh
```

### Interpretes por variable de entorno (local o servidor)
`run_taco.py` lee `TACO_PY_DA3`, `TACO_PY_TFM`, `TACO_DATASET`; `denseDA3_taco.py` lee `DA3_MODEL`.
En servidor se exportan a las rutas correspondientes (envs `da3`/`tfm` recreados; ver memoria del proyecto).

---

## Entornos Python

| Entorno | Ejecutable (local) | Contiene |
|---|---|---|
| `da3` | `C:\Users\Luis\miniconda3\envs\da3\python.exe` | cv2, torch, open3d, DepthAnything3, sam3 |
| `tfm` | `C:\Users\Luis\miniconda3\envs\tfm\python.exe` | diffusers, transformers, torch |

---

## Matemática clave

### Convención extrínsecos (world→cam)
```
X_cam = R @ X_world + T
X_world = R.T @ (X_cam - T)   # inversa
centro_camara_en_mundo = -R.T @ T
```

### Lift exo → 3D → ego
```python
X_cam_exo = K_exo_inv @ [u, v, 1] * depth_metric   # lift
X_world   = R_exo.T @ (X_cam_exo - T_exo)           # exo→world
X_ego     = R_ego @ X_world + T_ego                 # world→ego
x = K_ego @ X_ego;  u_ego, v_ego = x[0]/x[2], x[1]/x[2]   # proyectar
```

### Anclaje de escala DA3 (solo --depth-source da3)
```python
z_obj_exo_GT = (R_exo @ obj_center_world + T_exo)[2]   # de Object_Poses
scale = z_obj_exo_GT / median(DA3_depth[mask])
depth_metric = DA3_depth * scale
```

### Test de oclusión ego rayo-punto (solo --depth-source mesh)
Un punto exo reproyectado a la ego es visible solo si no queda **detrás** de la superficie ego más
cercana (de la malla por raycast, `depth_ego_mesh`):
```python
z_pt    = X3D_obj_in_ego[2]                 # distancia cámara-ego → PUNTO exo
d_front = depth_ego_mesh[pixel_del_punto]   # distancia cámara-ego → SUPERFICIE malla (mismo rayo)
visible = (d_front > 0) & (z_pt <= d_front + occ_eps)   # z-buffer entre cámaras
```
Evita que el reverso del objeto (visible en exo, oculto en ego) "atraviese" la cara frontal.

---

## Exploración: ControlNet-depth (rama, no en el pipeline canónico)

Condicionar el inpainting con la profundidad vía **ControlNet-depth** además del IP-Adapter, en un solo
pipeline (`StableDiffusionXLControlNetInpaintPipeline` + `controlnet-depth-sdxl-1.0` + IP-Adapter Plus).
- `make_depth_control.py --source mesh|da3|meshfull` → mapa de depth ego de control: malla GT raycast
  (objeto sobre negro), DA3 full-frame, o **meshfull** = escena DA3 con el objeto sustituido por la GT
  de la malla (escala DA3 anclada a la malla en el objeto; mismo formato full-frame que da3 → única
  comparación que aísla de verdad la fuente de depth del objeto).
- `test_cnet_depth.py` → inpaint con `control_image` (depth) + prior/void; resize conservando aspecto
  (`_fit_size` de AutoInpainting, como la base) y resultado **compositado con la máscara** sobre la ego
  (fuera del objeto queda la ego original). Salida `result_cnetdepth_..._ctrl{mesh,da3,meshfull}_...`.
- `eval_cnet.py` → métricas en la región del objeto (LPIPS/SSIM/PSNR/CLIP) vs la ego original.
  Composita cada variante sobre la ego con la máscara antes de medir (las diferencias vienen solo de la
  región inpaintada) y reporta **medias pareadas por strength** (± std; un ejemplo solo cuenta si
  existen todas las `VARIANTS`).
- `montage_cnet.py` → montaje 4-paneles base | cnet-mesh | cnet-da3 | ego.
- Los helpers de montaje (load/bbox/celdas) están en `visualization/viz_utils.py`.

**Hallazgos (n=8, objetos simples cenitales, ANTES de los arreglos de comparabilidad):**
ControlNet-depth **≫ base** en todas las métricas (LPIPS 0.396→~0.31). Entre fuentes de control,
**da3 ≥ mesh** — pero esa comparación estaba confundida por el **formato** (mesh = objeto-sobre-negro,
fuera de distribución del ControlNet) y por post-procesados distintos (aspecto/compositado).
**CERRADO (08/2026):** se regeneró con `--source meshfull` y los arreglos, a escala (n=333/332), y la
GT sigue sin ganar → la ventaja de `da3` NO era un artefacto del formato. Único pendiente de este
bloque: probar casos complejos/ocluidos.

---

## Datos verificados para la memoria

Cifras comprobadas (no estimadas) que se citarán en la memoria escrita. Fuente indicada en cada bloque.

### Escala de TACO (paper arXiv:2401.08399, sección de dataset)
| dato | valor |
|---|---|
| tripletes ⟨herramienta, acción, objeto objetivo⟩ | **131** |
| objetos | **20 categorías, 196 instancias** (mallas hasta 100K caras) |
| participantes | **14** |
| secuencias | ~2.5K (**2317** con poses, contadas en disco) |
| cámaras alocéntricas | **12** FLIR sincronizadas, 4096×3000, 30 Hz |
| cámara egocéntrica | RealSense L515, 1920×1080, 30 Hz |

### Lo que hay extraído en el servidor (`check_dataset.py`)
- **2317** seqs con poses · **2311** con todos los artefactos · **6 sin `color.mp4`**:
  `(cut, spatula, pan)/20231020_021`, `(empty, bowl, plate)/20231027_132`,
  `(empty, cup, kettle)/20231019_038`, `(put in|put out|skim off, spatula, bowl)/20231024_201..203`.
  → recuperados desde `Egocentric_RGB_Videos.zip`; explica el "todo NA" de `20231020_021` en el diag cam2.
- Máscaras: ~~39 MB~~ **23 MB por seq y cámara** (labelmap uint8; MEDIDO 29/09/2026 con `find -printf %s`:
  22139906/22139905/22070938/22139909 5.3 G en 235 seqs, 22139908 16.0 G en 706, 21218078 52.6 G en 2317).
  `2D_Segmentation.zip` ocupa solo **2.5 G** con las 12 cámaras: borrar máscaras extraídas es barato de deshacer. Extraer 2 cámaras completas ≈ 180 GB de máscaras + 106 de vídeo.
- Zips: 4 cámaras descargadas (21218078, 22070938, 22139905, 22139906), **2317 ficheros cada uno**
  → todas las cámaras cubren todas las seqs. Archivados en `/mnt/shared_dir/scratch/tfm_luis/`.

### Resoluciones (¡asimetría!)
`21218078` se publica a **2048×1500**, la mitad del sensor; `22070938` a **4096×3000**.
⇒ el batch principal muestrea el color exo a media resolución, y la replicación con cam2 **cambia dos
variables a la vez** (calibración + resolución). Va a "amenazas a la validez" del cap. 7.

### Composición de los conjuntos experimentales
| conjunto | cámara | días | seqs | resultados |
|---|---|---|---|---|
| principal | 21218078 | **19 días**, 20230917→20231104 (**sin 20231020**) | 138 diag → 134 ejecutadas | n=531; ablación meshfull n=333/332 |
| replicación | 22070938 | solo **20231020** | **234** diag → 176 sel | n=704 |

- **n=531 CONFIRMADO** contra `taco_out/eval_cnet.tsv`: 134 secuencias, 531 pares (seq,frame),
  completos en ambos strengths. 134×4=536, faltan 5 por vídeos más cortos que el frame 105.
- **RESUELTO (26/08/2026) el lío de 128 vs 134.** No era que `examples_ok.txt` se regenerase
  después: el batch principal **se lanzó con `examples_all.txt` (134 líneas)**, no con
  `examples_ok.txt` (128). Verificado: `wc -l` da 134/128/176/6 para all/ok/cam2/cut, y
  `cut -f2 eval_cnet.tsv | sort -u` da exactamente **134**. `examples_cam2.txt` = **176** líneas,
  que cuadra con las 176 seleccionadas de la replicación.
  ✅ **CERRADO (28/08/2026, Luis):** `examples_all.txt` = **todas** las seqs; `examples_ok.txt` =
  todas **menos las `cut*`**, que con la 21218078 tienen malas las poses/calibración exo. Cuadra con
  el `wc -l` de arriba: `examples_cut.txt` tiene **6** líneas y 134 − 128 = 6. Es decir, la lista
  `ok` NO sale de la regla de ≥2 frames buenos: sale de excluir a mano el bloque `cut`.
  ⚠ **Consecuencia para la memoria:** el batch principal se lanzó con `all`, así que **las 6 seqs
  `cut` SÍ están dentro de las n=531**, con un prior no fiable (el color exo se muestrea sobre la
  mano). No describir el conjunto principal como «filtrado por el diagnóstico»: se ejecutó sin
  filtrar.
  ✅ **DECIDIDO (28/08/2026, Luis):** las 6 se **quedan dentro de las medias**. No se
  recalcula nada excluyéndolas; lo que se hace es **declararlo en el capítulo 5**, al
  describir el conjunto: hay casos en los que la calibración de la cámara alocéntrica es
  errónea y su prior no es fiable, y están dentro. Es defendible porque esas 6 aparecen en
  **todas** las variantes de **todas** las tablas: mueven el valor absoluto de una métrica,
  no la comparación entre variantes, que es lo que el capítulo afirma. Para saber cuántas
  filas son: `grep -c '(cut' <(cut -f2 -d$'	' eval_cnet.tsv)`.
- **Un triplete por secuencia, confirmado**: 134 secuencias = **134 tripletes distintos**, ninguno
  repetido. El dataset en disco tiene **151 carpetas de triplete** (el paper dice 131 tipos: usar la
  cifra empírica y citar la del paper aparte) → cobertura **134/151 ≈ 89%**. Argumento fuerte: el
  resultado no depende de un objeto ni de una acción concretos.
- **Disjuntos confirmado sobre el TSV**: el conjunto **ejecutado** abarca **19 días**, del 20230917
  al 20231104, y **no incluye el 20231020**, único día de la replicación. ⚠ El conjunto
  **diagnosticado** (`diag_ego_sam_noncut.tsv`) abarca **20 días**: hay seqs diagnosticadas que no
  llegaron a ejecutarse. Son dos cifras distintas, no una errata.

### Veredictos del diagnóstico (`server_scripts/tabla_veredictos.py`, 26/08/2026)
Fuente: `diag_ego_sam_noncut.tsv` (principal) y `diag_ego_sam_cam22070938_20231020.tsv` (replicación).

| veredicto | principal | % | replicación | % |
|---|---:|---:|---:|---:|
| OK | 407 | 74.5 | 415 | 44.3 |
| OCLUIDO | 51 | 9.3 | 224 | 23.9 |
| DUDOSO | 33 | 6.0 | 34 | 3.6 |
| EXO_CALIB_MALA | 27 | 4.9 | 5 | 0.5 |
| EGO_DESPLAZADA | 24 | 4.4 | **248** | **26.5** |
| EXO/POSE_MALA | 4 | 0.7 | 10 | 1.1 |
| **frames** | **546** | | **936** | |
| **seqs (≥2 buenos)** | **128 de 138** | 92.8 | **176 de 234** | 75.2 |

- Descartes del principal por causa dominante: 6 EXO_CALIB_MALA, 3 EGO_DESPLAZADA, 1 EXO/POSE_MALA.
  Descartes de la replicación: **55 de 58 por EGO_DESPLAZADA**, 3 por EXO/POSE_MALA.
- **La replicación es MÁS DIFÍCIL que el principal, no una copia fácil**: su máscara ego está
  desplazada en el **26.5%** de los frames contra el **4.4%** del principal. Y aun así los
  resultados replican → refuerza el argumento del cap. 5, no lo debilita.
- **Comprobación de consistencia del diagnóstico**: EGO_DESPLAZADA no depende de la cámara exo
  (compara máscara ego proyectada vs SAM sobre la imagen ego). Las dos cámaras con proyección sana
  dan **248** (22070938) y **249** (22139905) de 936. Coinciden con un frame de diferencia.
- Las otras dos cámaras dan muchas menos EGO_DESPLAZADA (46 y 57) **no porque su máscara sea mejor**
  sino porque la cascada las rechaza antes en el test alocéntrico y el ego nunca se evalúa. Al leer
  la columna hay que tenerlo en cuenta: la cascada tapa un fallo ya atribuido a una causa anterior.
- Selección por cámara el 20231020 (mismas 234 seqs): 21218078 → 133, 22070938 → 176,
  22139905 → 178, 22139906 → 157.

### Comparativa de 5 cámaras exo sobre el mismo día (20231020, 936 frames c/u)
| cámara | IoU medio | frames <0.4 | EXO_CALIB_MALA | lectura |
|---|---:|---:|---:|---|
| 21218078 | 0.660 | **238** | (pendiente) | bimodal: buena en la mayoría, **falla en el 25%** |
| 22070938 | 0.642 | 8 | 5 | correcta |
| 22139905 | 0.590 | 66 | 5 | correcta, algo peor de media |
| 22139906 | **0.778** | 13 | **277** | proyección correcta, **el diagnóstico falla** |
| 22139908 | 0.688 | 18 | 215 (190 artefacto) | proyección correcta, **el diagnóstico falla** |

Distribución de IoU y cruce IoU×SAM (`cross_diag.py`, umbral IoU 0.6):

| cámara | media | <0.4 | 0.4-0.6 | ≥0.6 | CALIB_MALA | artefacto | real |
|---|---:|---:|---:|---:|---:|---:|---:|
| 21218078 | 0.660 | **238** | 65 | 633 | 314 | 203 | **111** |
| 22070938 | 0.642 | 8 | 227 | 701 | 5 | 5 | 0 |
| 22139905 | 0.590 | 66 | 383 | 487 | 5 | 0 | 5 |
| 22139906 | 0.778 | 13 | 100 | 823 | 277 | 248 | 29 |
| 22139908 | 0.688 | 18 | 194 | 724 | 215 | 190 | 25 |

- **Por qué importa la 22139908 (29/08/2026):** su IoU medio 0.688 cae justo en el hueco entre la
  22070938 (0.642) y la 22139906 (0.778), que era el salto donde la relación IoU→calidad ENTRE
  cámaras dejaba de ser plana. Con ella el eje queda 0.590 / 0.642 / **0.688** / 0.778 y se puede
  ver si el cambio es gradual o un umbral. Su distribución es unimodal y sana (18 frames <0.4),
  o sea que es la tercera cámara que confirma que los 238 de la 21218078 son una anomalía suya.
- **El artefacto del juez separa las cámaras en dos grupos limpios (29/08/2026, n=5).** Artefactos:
  22139906 → 248, 21218078 → 203, **22139908 → 190**, frente a 22070938 → 5 y 22139905 → 0. Las tres
  primeras son **planos generales de la sala**; las dos últimas, planos cerrados de la mesa. El
  recuento de artefactos mide el **encuadre**, no la calidad de la calibración: la 22139906 tiene a
  la vez el mejor IoU (0.778) y el mayor número de artefactos. Para la memoria: el juez SAM con
  prompt de texto solo es fiable en planos cerrados.
- **La media engaña**: la 21218078 tiene la 2ª mejor media y 30× más frames catastróficos que la
  22070938. Su distribución es **bimodal** (238 abajo / 65 en medio / 633 arriba): fallo de todo o
  nada sobre un subconjunto, no degradación gradual. Matiza lo escrito antes ("día entero
  inservible"): fallaba en un 25% de los frames.
- **Separación limpia de causas en la 21218078** (cruce IoU × contain_exo):
  - **111 REALES** (IoU bajo + SAM tampoco lo ve) = **solo tripletes con cuchillo**:
    `(cut, knife, bowl)` 37, `(scrape off, knife, plate)` 27, `(cut, knife, pan)` 26,
    `(cut, knife, plate)` 21. ⇒ confirma a escala el relato cut-20231020.
  - **203 ARTEFACTOS** (IoU alto + contain_exo≈0), 14 tripletes, sobre todo con objetivo `pan`.
- **⚠ Modo de fallo del juez SAM = INSTANCIA EQUIVOCADA** (importante para el cap. 6). Verificado
  visualmente: la 21218078 y la 22139906 son **planos generales de la sala**, con decenas de
  cacharros por el suelo. Con prompt de **texto**, SAM se engancha a otro ejemplar de la misma
  categoría (un cuenco del suelo) y `contain_exo`→0 aunque la malla caiga bien sobre el objeto.
  Casos: `(brush, roller, plate)/20231020_001` f15 y `..._003` f15; comparar con la 22070938
  (plano cerrado de la mesa) que da 0.84 en el mismo frame.
  Los artefactos se concentran en objetivos `pan`/`plate`, las categorías con más ejemplares
  sueltos en la escena. Agravado en la 21218078 por la media resolución.
  **Arreglo natural**: prompt de **caja** (bbox de la proyección) en vez de texto — elimina el fallo
  a cambio de algo de independencia del juez. Pendiente de probar.
- La 21218078 es plano general **también en los días del batch principal** (verificado), así que la
  posición no cambia entre sesiones. Queda ABIERTO por qué allí solo hubo 7 EXO_CALIB_MALA en 147
  seqs: la hipótesis es la composición (pocos objetivos `pan`/`plate` entre esos 147).
  ⇒ Ninguna señal basta sola. **El cruce IoU × contain_exo separa la causa**: IoU alto + contain
  bajo = falla el juez; ambos bajos = falla la cámara. La cascada actual no lo distingue: hay que
  añadir la guarda de IoU antes de marcar EXO_CALIB_MALA.
- ⚠ El filtrado del batch principal descartó 7 seqs por EXO_CALIB_MALA con esta cámara: revisar si
  alguna era artefacto `pan` (descartar de más solo reduce muestra, pero hay que contarlo bien).

### Tercera cámara: sensibilidad al punto de vista (cam 22139906, mismas 176 seqs, n=704, crop)
Mismo día, mismas secuencias, mismos frames ego y misma máscara: **solo cambia la vista exo** de la
que se levanta el prior. Comparación pareada con `cross_cams.py`.

| variante | cam 22070938 | cam 22139906 | Δ LPIPS |
|---|---:|---:|---:|
| base s0.6 | 0.343 | 0.331 | −0.012 |
| base s0.9 | 0.325 | 0.314 | −0.012 |
| cnet_mesh s0.6 | 0.343 | 0.329 | −0.013 |
| cnet_mesh s0.9 | 0.340 | 0.332 | −0.008 |
| **cnet_da3** s0.6 | 0.303 | 0.298 | **−0.005** |
| **cnet_da3** s0.9 | 0.278 | 0.276 | **−0.002** |

- **Los tres patrones se replican por tercera vez** (da3 gana las 4 métricas; la ganancia crece con
  el strength; mesh pierde a s0.9: 0.332 vs 0.314).
- El hueco entre cámaras pasa de 0.012 (base) a 0.005 / 0.002 (cnet_da3): el método es **poco
  sensible a qué cámara alocéntrica se use**, siempre que la proyección sea correcta.
  ⚠ NO interpretarlo como que el ControlNet compensa los priors malos: el análisis fino de abajo
  (n=704 en vez de dos medias) muestra que la mejora es **uniforme**, no selectiva.

### IoU de la proyección vs calidad del resultado (`iou_vs_quality.py`, cam 22139906, s0.6, n=704)
| tramo IoU | n | base | cnet_da3 | Δ |
|---|---:|---:|---:|---:|
| 0.40–0.60 | 84 | 0.396 | 0.357 | −0.039 |
| 0.60–0.75 | 196 | 0.336 | 0.307 | −0.029 |
| 0.75–0.85 | 179 | 0.323 | 0.292 | −0.031 |
| ≥0.85 | 233 | 0.308 | 0.273 | −0.035 |

- **Una proyección mejor alineada da mejor resultado**: monótono de 0.6 en adelante, Pearson
  IoU×LPIPS = **−0.249** (base) sobre 704 casos. La calidad del prior depende de la geometría.
- **El ControlNet mejora TODO por igual** (−0.029 a −0.039 en todos los tramos) y la correlación no
  se debilita (−0.289 con cnet_da3): **no rescata selectivamente los priors mal alineados**.
- El tramo <0.4 rompe la monotonía (0.360) pero son solo 12 casos: ruido.

### Cuarta cámara (22139905) y lectura conjunta de las tres
Mismas 176 seqs del 20231020, n=704. **Cuarta réplica** de los tres patrones (da3 gana las 4
métricas; la ganancia crece con el strength; mesh pierde a s0.9: 0.344 vs 0.324).

| cámara | IoU medio | base s0.6 | cnet_da3 s0.6 |
|---|---:|---:|---:|
| 22139905 | 0.590 | 0.344 | 0.308 |
| 22070938 | 0.642 | 0.343 | 0.303 |
| 22139906 | 0.778 | 0.331 | 0.298 |

- **ENTRE cámaras la relación IoU→calidad es débil y no lineal**: entre 0.590 y 0.642 de IoU la
  diferencia en LPIPS es 0.001 (ruido); solo la 22139906, 0.14 por encima, se despega (−0.013).
  ⇒ No usar el IoU medio para elegir cámara salvo diferencias grandes.
- **DENTRO de cada cámara sí es monótona y consistente.** Cam 22139905 (IoU más repartido):
  <0.40 → 0.461 (n=49) · 0.40–0.60 → 0.351 (n=317) · 0.60–0.75 → 0.326 (n=287) ·
  0.75–0.85 → 0.287 (n=48). Pearson **−0.303** (base) y **−0.350** (cnet_da3), coherente con el
  −0.249/−0.289 de la 22139906. El tramo ≥0.85 tiene n=3: ignorar.
- Se repite que el ControlNet **baja todos los tramos por igual** y la correlación se refuerza en
  vez de debilitarse: mejora uniforme, no rescate selectivo de priors mal alineados.
- **Contraintuitivo**: la 22139906 es plano general y aun así da MEJOR prior que la 22070938
  (plano cerrado). Manda la precisión de la proyección (IoU 0.778 vs 0.642), no la densidad de
  píxeles del color muestreado. Confirmado con ffprobe: ambas son 4096×3000, así que la
  diferencia no viene de la resolución.
- ⚠⚠ **Trampa de reproducibilidad (nos mordió 4 veces)**: ningún nombre de fichero intermedio ni de
  resultado codifica la cámara exo, y las lógicas de reanudación de `batch_cnet_full.sh` (etapa 1) y
  `batch_cnet_depth.py` dan el trabajo por hecho. Al reejecutar las MISMAS seqs con otra cámara hay
  que pasar `FORCE=1` y `--force` (flags añadidos) y respaldar antes `pruebas_cnet`,
  `results_cnet_base` y los `ego_*_meshdepth_*` / `ego_*_depthctrl_*` de las seqs afectadas.
  ⚠ **CONSUMADO (27/08/2026)**: no se respaldó. En el servidor `taco_out/pruebas_cnet` tiene
  **2816 = 704×2×2** ficheros, o sea UNA sola tanda de la replicación; **los resultados de
  inpainting del conjunto principal ya no existen**. Los TSV de métricas SÍ sobreviven (los seis
  `eval_*.tsv`), así que ninguna cifra del cap. 5 se pierde — pero cualquier figura que necesite
  las imágenes del principal exige relanzar el batch. Las figuras cualitativas se sacan de la
  replicación y se declara de dónde salen.

### Quinta cámara (22139908) — PRIMERA medida con el protocolo completo (30/08/2026)

Mismas 176 seqs del 20231020, n=704 pareado. Es la primera tanda medida con **PAD 20 + resize 256
+ DISTS**, o sea el protocolo de Ego-Exo4D entero. Árbol aislado `taco_out_22139908_d20231020`.
TSV: `eval_cnet_r256_22139908.tsv`.

| strength | variante | PSNR↑ | SSIM↑ | LPIPS↓ | DISTS↓ | CLIP↑ |
|---|---|---:|---:|---:|---:|---:|
| 0.6 | void (sin prior) | 11.68 | 0.547 | 0.416 | 0.271 | 0.864 |
| 0.6 | base | 17.38 | 0.768 | 0.272 | 0.182 | 0.898 |
| 0.6 | cnet_mesh | 17.04 | 0.755 | 0.282 | 0.181 | 0.909 |
| 0.6 | **cnet_da3** | **18.15** | **0.780** | **0.246** | **0.169** | **0.917** |
| 0.6 | cnet_meshfull | 17.09 | 0.756 | 0.283 | 0.182 | 0.907 |
| 0.9 | void (sin prior) | 13.57 | 0.619 | 0.363 | 0.236 | 0.877 |
| 0.9 | base | 18.40 | 0.774 | 0.269 | 0.182 | 0.894 |
| 0.9 | cnet_mesh | 17.19 | 0.749 | 0.295 | 0.187 | 0.903 |
| 0.9 | **cnet_da3** | **19.96** | **0.796** | **0.226** | **0.163** | **0.921** |
| 0.9 | cnet_meshfull | 17.48 | 0.755 | 0.295 | 0.186 | 0.906 |

- **DESCOMPOSICIÓN DE LA APORTACIÓN (30/08/2026, n=704 pareado, la tabla del 5.2 + 5.3).** El
  `void` (lienzo negro, SIN prior) ya estaba generado: `compare_taco.py` tiene
  `VARIANTS = [("prior","_withprior"), ("negro","_negro")]` fijas en el código, así que la etapa 2
  del batch lo escribe siempre. Solo hizo falta añadir la variante `void` a `eval_cnet.py`
  (`SIN_CNET = {"base": "withprior", "void": "negro"}`) y una pasada de métricas, cero GPU de
  difusión. Reparto del ΔLPIPS:

  | strength | prior (void→base) | depth (base→cnet_da3) | total | peso del prior |
  |---|---:|---:|---:|---:|
  | 0.6 | **0.144** | 0.026 | 0.170 | 85% |
  | 0.9 | **0.094** | 0.043 | 0.137 | 69% |

  El prior 3D es la aportación **dominante** (PSNR +5.7 dB y SSIM +0.221 a s0.6); el
  condicionamiento por profundidad añade un incremento menor pero consistente, y su **peso
  relativo crece con el strength** (15% → 31%), coherente con que a s0.9 el lienzo inicial pesa
  menos y manda el condicionamiento.
  El prior además **estabiliza**: la std de LPIPS baja de 0.133 (void) a 0.086 (base).
- **Quinta réplica de los tres patrones**, ahora con 5 métricas: `cnet_da3` gana **las cinco** en
  **los dos** strengths, y la ventaja crece con el strength (ΔLPIPS 0.026 → 0.043).
- **`meshfull` replicado en datos disjuntos, y es idéntico a `mesh`**: 0.283 vs 0.282 (s0.6) y
  0.295 vs 0.295 (s0.9). Confirma a la primera lo que el conjunto principal decía con n=333/332:
  la depth GT no aporta **ni con el formato justo**, y la desventaja de `mesh` no era del formato.
- ⚠ **Matiz importante para el cap. 5:** aquí `base` **gana** a `cnet_mesh` y a `cnet_meshfull` en
  PSNR/SSIM/LPIPS en los dos strengths. O sea que «ControlNet-depth ≫ base» **no** es cierto en
  general: depende de la fuente. Con depth GT el ControlNet es **contraproducente**; solo la
  estimada mejora. No escribir el titular antiguo sin la fuente al lado.
- **CLIP discrepa de las demás**: las tres variantes de ControlNet superan a `base` en CLIP aunque
  pierdan en LPIPS. Mismo tipo de discrepancia que el PSNR en la tabla 5 de Ego-Exo4D → argumento
  para reportar las cinco métricas y no fiarse de una.
- Escala para la tabla comparativa: CLIP ×100 → base 89.8, `cnet_da3` 91.7.

### Segunda cámara con el protocolo completo: 22139905 (30/08/2026)

Re-medida **sin regenerar imágenes** (las del árbol compartido `taco_out`, atribuidas por fecha),
r256 + PAD 20 + DISTS, n=704 pareado. TSV: `taco_out/eval_cnet_r256_22139905.tsv`.
Sin `meshfull` (esa tanda no lo generó), así que van 4 variantes.

| s | variante | PSNR↑ | SSIM↑ | LPIPS↓ | DISTS↓ | CLIP↑ |
|---|---|---:|---:|---:|---:|---:|
| 0.6 | void | 11.67 | 0.546 | 0.416 | 0.271 | 0.864 |
| 0.6 | base | 16.67 | 0.742 | 0.314 | 0.199 | 0.891 |
| 0.6 | cnet_mesh | 16.78 | 0.742 | 0.312 | 0.194 | 0.901 |
| 0.6 | **cnet_da3** | **18.00** | **0.768** | **0.273** | **0.181** | **0.911** |
| 0.9 | void | 13.42 | 0.609 | 0.366 | 0.239 | 0.878 |
| 0.9 | base | 17.54 | 0.754 | 0.293 | 0.193 | 0.895 |
| 0.9 | cnet_mesh | 16.94 | 0.734 | 0.309 | 0.195 | 0.901 |
| 0.9 | **cnet_da3** | **19.69** | **0.783** | **0.242** | **0.171** | **0.919** |

**Descomposición replicada en TRES cámaras** (ΔLPIPS; la 22139909 se añadió el 30/08/2026 al cerrar
su lote):

| cámara | IoU | s | prior (void→base) | depth (base→cnet_da3) | total | peso del prior |
|---|---:|---|---:|---:|---:|---:|
| 22139908 | 0.688 | 0.6 | 0.144 | 0.026 | 0.170 | 85% |
| 22139909 | 0.612 | 0.6 | 0.112 | 0.041 | 0.153 | 73% |
| 22139905 | 0.590 | 0.6 | 0.102 | 0.041 | 0.143 | 71% |
| 21218078 | 0.660 † | 0.6 | 0.078 | 0.038 | 0.116 | **67%** |
| 22139908 | 0.688 | 0.9 | 0.094 | 0.043 | 0.137 | 69% |
| 22139909 | 0.612 | 0.9 | 0.075 | 0.057 | 0.132 | 57% |
| 22139905 | 0.590 | 0.9 | 0.073 | 0.051 | 0.124 | 59% |
| 21218078 | 0.660 † | 0.9 | 0.064 | 0.039 | 0.103 | 62% |

† media **engañosa**: distribución bimodal, 238 de 936 frames con IoU<0.4 (ver la cámara de
calibración mala más abajo). No usarla como punto del eje IoU.

- El prior domina en las tres cámaras y los dos strengths, y su **peso relativo cae al subir el
  strength** (85→69, 73→57, 71→59) mientras el de la profundidad sube. Mecánicamente coherente: a
  s0.9 el lienzo inicial se destruye más y pesa más el condicionamiento.
- **El `void` es IDÉNTICO en las tres cámaras** (0.416 / 0.271 / 0.864 a s0.6; PSNR 11.67-11.68) y
  tiene que serlo: el lienzo negro no usa la vista alocéntrica, la máscara sale de la malla y de la
  pose ego. Sirve de **control interno**: confirma que los tres árboles miden los mismos 704
  ejemplos. Buen ancla para la tabla del cap. 5. (A s0.9 hay ±0.2 dB de PSNR entre cámaras: es el
  ruido de la generación, no una diferencia de conjunto.)
- **El efecto de la calidad de proyección, ahora en el protocolo y con TRES puntos monótonos:**
  con los mismos frames y la misma máscara ego, `base` a s0.6 da 0.314 (IoU 0.590), 0.304
  (IoU 0.612) y 0.272 (IoU 0.688). Solo cambia la vista de la que se levanta el prior.
- `cnet_mesh` vuelve a perder contra `base` a s0.9 (0.309 vs 0.293); a s0.6 empatan.

### Benchmark de referencia: Ego-Exo4D, Exo-to-Ego Translation (paper sec. 5.1.2)

Es el trabajo publicado mas cercano y de donde salen el protocolo de medida y las metricas. Ficha
completa en `../Papers/Exo_to_Ego_Translation_Ego_Exo4D.pdf`.

**La tarea.** Sintetizar un clip ego a partir de uno exo. Entrada RESTRINGIDA a propostio: solo
vista exo + mascaras de objeto. **Excluyen** depth, nubes de puntos, IMU y SLAM porque "no suelen
estar disponibles en videos en el mundo real". Hay una variante que si da la pose ego respecto a la
exo, que ellos tratan como **cota superior** por ser informacion normalmente no disponible.
⇒ Esto situa nuestro trabajo: TACO SI da calibracion y mallas, o sea que estamos en el regimen
"facil" de ellos, y la aportacion no es competir en su benchmark sino medir cuanto vale esa
geometria cuando la hay.

**Se descompone en dos subtareas**, y solo la segunda es la nuestra:
1. *Ego Track Prediction*: predecir la mascara del objeto en los frames ego no observados.
2. ***Ego Clip Generation*: generar el RGB dentro de la mascara ego GT dada.** ← equivalente a lo
   que hacemos nosotros (nosotros no predecimos la mascara: la proyectamos desde la malla).

**Sus 6 entradas por frame** (todas redimensionadas a **256x256**): exo frame, exo mask, exo object
crop, cropped exo mask, ego mask, cropped ego mask. Nuestro `exo reference crop` es su *exo object
crop*; nuestro prior/void no tiene equivalente en su lista.

**Baselines.** `pix2pix-pix` (las 6 imagenes concatenadas por canales) y **`DiT-pix`** (DiT de
difusion; condiciona por concatenacion de canales + dos ResNet-50 que inyectan features por
**AdaLN**). Tambien prueban variantes clip-to-clip: **no dan ventaja cuantitativa**, solo mas
consistencia temporal.

**Resultados publicados (tabla 5 del paper), sobre imagen completa a 256x256:**

| metodo | SSIM ↑ | PSNR ↑ | DISTS ↓ | LPIPS ↓ | CLIP ↑ |
|---|---:|---:|---:|---:|---:|
| pix2pix-pix | 0.42 | **16.4** | 0.36 | 0.50 | 79.8 |
| **DiT-pix** | **0.59** | 16.1 | **0.31** | **0.46** | **81.9** |

- DiT-pix gana en 4 de 5; pix2pix-pix solo se lleva el PSNR. Ese patron (PSNR discrepando del
  resto) es util para nosotros: justifica reportar las cuatro y no fiarse de una.
- ✅ **CORREGIDO (29/08/2026): NO evaluan la imagen completa.** Yo lo habia escrito mal en el
  capitulo 5 y Luis lo cazo. El paper dice que en *Ego Clip Generation* se le da la **mascara ego
  GT** y el modelo genera el RGB **dentro de ella**, trabajando sobre el **ego object crop**
  redimensionado a 256x256 (la salida de DiT-pix es literalmente "the ego object crop"). O sea que
  su protocolo es **crop, como el nuestro**, no imagen completa.
  ⇒ El argumento del cap. 5 ya NO es "nos separamos del benchmark porque ellos miden todo el
  frame" sino "el crop es la misma decision que toma el benchmark de referencia". El documento NO
  declara explicitamente la region exacta de evaluacion: no afirmar mas de eso.
- ⚠ **Su CLIP esta en escala 0-100** (79.8 / 81.9) y el nuestro en 0-1.
  **DECIDIDO (29/08/2026, Luis): escalar el nuestro x100** al montar la tabla, para que este en la
  misma escala. Hacerlo **al escribir la tabla, NO en eval_cnet.py**: los seis TSV ya existentes
  estan en 0-1 y cambiar el script los dejaria incoherentes entre si.
- Usan **DISTS**, que nosotros no calculamos. **Luis quiere anadirla si se puede.**
  ⚠ Coste real: recalcular DISTS exige **las imagenes de resultado**, y las del conjunto
  principal ya no existen (ver la trampa de reproducibilidad). Solo es recalculable donde
  sobrevivan las imagenes.
- **DECIDIDO (29/08/2026, Luis) sobre como citarlos:** hablar de sus resultados **por encima**, como
  contexto, y centrar el texto en lo nuestro (que aporta el depth y cuanto mejora). **Nunca**
  ponerlo como competicion cabeza a cabeza: distinto dataset (Ego-Exo4D vs TACO) y distintas
  entradas (ellos excluyen depth y calibracion a proposito).

**Su ablacion de condicionamiento** (cualitativa, sin numeros):
- **sin el exo object crop** → falla el color y la textura del objeto; lo atribuyen a que el objeto
  ocupa una region pequena del frame exo completo. ⇒ es el argumento de ellos a favor del crop, y
  respalda nuestro IP-Adapter alimentado con el `exo reference crop`.
- **sin la mascara ego recortada** → predice mal la **orientacion** del objeto. ⇒ respalda que la
  geometria de la mascara aporta configuracion, no solo localizacion.

**Su conclusion de fondo:** el problema NO es una transformacion geometrica de punto de vista sino
sintesis generativa de vista nueva, porque la vista fuente puede no contener lo que se ve desde la
ego. Es exactamente la limitacion de "viewpoint mismatch" que tenemos documentada.

### Protocolo de medida alineado con Ego-Exo4D (29/08/2026)

**DECIDIDO (Luis):** el capitulo 5 mide con **el mismo protocolo que el benchmark** para poder
poner las cifras al lado. Cambios ya hechos en el codigo:

- **`eval_cnet.py --resize N`, POR DEFECTO 256 (decidido 29/08/2026)**: lleva el recorte a NxN (deformando el aspecto, como ellos) justo
  antes de las metricas. `256` = protocolo Ego-Exo4D. **Es imprescindible**: LPIPS y SSIM dependen
  del tamano, asi que sin el resize las cifras no son comparables aunque la region si lo sea.
  El resize va al **nombre del TSV** (`_r256`): no son la misma tabla que las nativas.
  Medir en nativo se pide a mano con `--resize 0`. `server_scripts/test_dists.py` comprueba
  que DISTS este bien enchufada (identica~0, crece con la degradacion, menor=mejor, resize
  aplicado) sin tocar el dataset.
- **DISTS**, la quinta metrica de su tabla. Se coge la implementacion que este instalada
  (torchmetrics / DISTS_pytorch / piq, en ese orden); si no hay ninguna, columna NaN y aviso.
  Con `--region object` se mide sobre el objeto aislado sobre negro, igual que CLIP.
- **Esquema del TSV**: `... PSNR SSIM LPIPS DISTS CLIP cam`. Los TSV **antiguos no tienen DISTS**;
  `stats_cap5.py` los sigue leyendo porque `load()` coge las columnas que existan y `diffs()` salta
  la metrica ausente. No reordenar columnas: se lee por nombre con DictReader.
- **`batch_cnet_full.sh` etapa 5 hace ahora TRES pasadas**: `crop` nativo (continuidad con los TSV
  de las camaras ya medidas), `crop --resize 256` (protocolo) y `object` (comprobacion estricta).
  Son baratas: solo leen imagenes ya generadas. Se controla con `RESIZE=` (def. 256).

**Diferencias que quedan con su protocolo, y hay que declararlas:**
1. Su bbox sale de la **mascara ego GT**; la nuestra de la **reproyeccion**, que puede caer
   desplazada. Por eso anadimos **PAD=20 px** de margen: si el objeto se pinta donde no toca, el
   error se cuenta donde aparece Y donde falta, en vez de quedarse fuera del rectangulo.
   (Ese es el argumento del cap. 5 para el PAD, dado por Luis.)
2. **Su CLIP esta en 0-100**; escalar el nuestro x100 al montar la tabla, NO en el script.
3. Distinto dataset (Ego-Exo4D vs TACO) y ellos excluyen depth/calibracion a proposito.
   ⇒ citar como **contexto**, nunca cabeza a cabeza.

### Inventario de resultados: `server_scripts/check_results.py` (29/08/2026)

Solo lectura. Por cada arbol de salida dice cuantos resultados hay por variante y strength, cuantos
ejemplos estan completos, y escribe `todo_resultados.txt`. Caza las dos cosas que nos han mordido:
ficheros de mas en `pruebas_cnet` (arbol con dos ejecuciones mezcladas) y TSV cuya columna `cam` no
cuadra con el nombre del arbol.

**Foto del 29/08/2026 (servidor):**
- `taco_out` (arbol compartido, el viejo): base/cnet_mesh/cnet_da3 completos 704/704,
  **cnet_meshfull 0**. `pruebas_cnet` = 2816 = 704x2x2, o sea UNA sola tanda sin meshfull.
  Conviven **tres TSV de camaras distintas** (`_cam2`, `_cam22139905`, `_cam22139906`), 4224 filas
  cada uno = 704x3x2. **Los TSV sobreviven; las imagenes son de la ultima ejecucion y no se puede
  saber de cual.** Ademas `eval_cnet.tsv` y `eval_cnet_object.tsv` con 3851 filas = conjunto
  principal (19 dias), que ya sale del diseno.
  ⚠ **La 22139905 YA esta medida** (sin meshfull, sin DISTS, sin resize). Relanzarla no es
  anadir una camara nueva: es re-medirla con el protocolo nuevo.
- `taco_out_22139908_d20231020`: **RESUELTO (30/08/2026)**. La foto de 667/704 sin TSV era el
  lote **a mitad**, no un fallo: el `batch_cnet_full.sh` llevaba 18 h y la etapa 5 aun no habia
  corrido. Al terminar queda **704/704 en las 4 variantes** y cuatro TSV:
  `eval_cnet_22139908.tsv` (crop nativo), `eval_cnet_r256_22139908.tsv` y
  `eval_cnet_object_r256_22139908.tsv` (5632 filas = 704x4x2) y
  `eval_cnet_r256_void_22139908.tsv` (7040 = 704x5x2, con `void`).
  ⇒ **Leccion**: no interpretar un inventario de un arbol con el lote vivo. Comprobar antes
  con `ps` y con `find ... -newermt '-10 minutes'`.

**Diseno del conjunto, confirmado por Luis (30/08/2026):** **6 camaras alocentricas** sobre el
mismo dia y las mismas 176 seqs. Cinco ya tienen datos y la sexta se esta midiendo. Pero el
conjunto es **asimetrico y hay que declararlo en el 5.1**:
- **3 camaras conservan las imagenes** ⇒ medibles con el protocolo completo (r256 + DISTS,
  y `void`): 22139908, 22139905, 22139909.
- **3 camaras NO** (22139906, 22070938, 21218078): sus imagenes se perdieron o nunca se
  guardaron. **Sus TSV si sobreviven**, pero medidos ANTES de fijar el protocolo: resolucion
  nativa y sin DISTS. No son recalculables sin relanzar el inpainting (~19 h por camara).

### Atribución de las imágenes del árbol compartido (30/08/2026) — RESUELTO

`taco_out` (árbol compartido) tiene UNA sola tanda de imágenes y ningún nombre codifica la cámara.
Se atribuyó **por fecha**, y sale limpio:

- las 4224 PNG de `taco_out/pruebas_cnet` están **todas fechadas 2026-08-24**;
- `batch_cam22139905.out` acabó el **24 ago 09:42**; `batch_cam22139906.out` el 23 ago;
  `batch_cam2.out` (22070938) el 21 jul. **Sin solape.**

⇒ **Las imágenes del árbol compartido son de la 22139905.** Citable en la memoria con la fecha
como evidencia. Las 4224 = 2816 resultados (2 fuentes × 2 strengths × 704) + 1408 montajes, o sea
**sin `meshfull`**. Sí conserva los **1408 ficheros `negro`** ⇒ se puede replicar la ablación del
prior (void→base) en una segunda cámara.

**Qué es recuperable y qué no** (para no volver a mirarlo):

| cámara | imágenes | variantes medibles con el protocolo |
|---|---|---|
| 22139908 | árbol propio `taco_out_22139908_d20231020` | **5**: void, base, cnet_mesh, cnet_da3, cnet_meshfull |
| 22139905 | árbol compartido `taco_out` | **4**: void, base, cnet_mesh, cnet_da3 |
| 22139906 | solo `pruebas_cnet_22139906.tgz` | ninguna tabla pareada: faltan `base` y void |
| 22070938 | solo `priors_cam22070938_20231020.tar.gz` | ninguna |
| 21218078 | ninguna | ninguna |

⇒ El techo real es **dos cámaras en el protocolo nuevo**. Llegar a cinco exigiría relanzar
inpainting (≈19 h por cámara). Las otras tres se quedan con sus TSV nativos sin DISTS, y eso se
declara en el capítulo 5.

### Estado del conjunto experimental (29/08/2026)

- **DECIDIDO (Luis): el bloque de 19 dias / 134 secuencias SALE del diseno del cap. 5.** No se puede
  replicar con las demas camaras (coste), asi que el capitulo se apoya en **2 dias x varias camaras**.
  ⇒ Se pierde el argumento de variedad (134 tripletes = 89% del catalogo). Lo que queda es
  **23 tripletes distintos** en las 176 seqs del 20231020, y eso se declara como **limitacion** en el
  5.1 y se retoma en el 5.6. No volver a escribir el 89% en el capitulo 5.
- **BLOQUEO del segundo dia (20231027, cam 22070938): faltan las mascaras.**
  `find $TACO_DATASET/2D_Segmentation -path '*20231027_*' -name '22070938_masks.npy' | wc -l` → **0**.
  Sintoma: `diag_day.sh` escribio 616 filas con recall NA y `diag_ego_sam.py` solo evaluo 12 (hace
  `continue` si no existe `ego_<F>_<obj>_mask.png`). El dia tiene **154 seqs** (616/4), mas corto que
  el 20231020 (234), como se queria. Hay que extraer esa camara para ese dia del zip antes de nada.
- ⚠ **Bug del diagnostico (pendiente de arreglar):** en `diag_ego_sam.py` la cascada hace
  `if recall is None or recall < 0.50: ver = "EXO/POSE_MALA"`, o sea que **confunde "sin dato" con
  "pose mala"**. Los 10 EXO/POSE_MALA del 20231020 pueden incluir seqs que no se pudieron procesar.
  Arreglo: veredicto `SIN_DATO` aparte, y volver a pasar `tabla_veredictos.py` (es solo lectura).

### Tercera cámara con el protocolo completo: 22139909 (30/08/2026) — CERRADA

Es la del **`k3 = +147`**, el coeficiente de distorsión más extremo de las doce (rango −214 a +147).
Como el pipeline trabaja en RAW sin des-distorsionar, es la única cámara que prueba si una lente muy
distorsionada degrada el prior.

- **Diagnóstico geométrico:** IoU medio **0.612**, n=936, `<0.4`: **14**, 0.4-0.6: 321, ≥0.6: 601.
  Unimodal y sana ⇒ la distorsión extrema **no rompe la proyección**.
- **Batch** lanzado el 30/08 01:58 con `SOURCES=da3` ⇒ variantes `void`, `base`, `cnet_da3`.
  Árbol `taco_out_22139909_d20231020`. **Total 14 h 23 m**, 2816 imágenes, 18 s/imagen.
  TSV: `eval_cnet_r256_22139909.tsv` (y `eval_cnet_22139909.tsv` nativo, `eval_cnet_object_22139909.tsv`).

n=704 pareado, r256 + PAD 20 + DISTS:

| s | variante | PSNR↑ | SSIM↑ | LPIPS↓ | DISTS↓ | CLIP↑ |
|---|---|---:|---:|---:|---:|---:|
| 0.6 | void | 11.67 | 0.545 | 0.416 | 0.271 | 0.864 |
| 0.6 | base | 16.71 | 0.737 | 0.304 | 0.193 | 0.895 |
| 0.6 | **cnet_da3** | **18.01** | **0.763** | **0.263** | **0.176** | **0.915** |
| 0.9 | void | 13.36 | 0.604 | 0.366 | 0.239 | 0.878 |
| 0.9 | base | 17.30 | 0.744 | 0.291 | 0.192 | 0.894 |
| 0.9 | **cnet_da3** | **19.57** | **0.774** | **0.234** | **0.168** | **0.919** |

- **Sexta réplica de los patrones**: `cnet_da3` gana **las cinco** métricas en **los dos** strengths,
  y la ventaja crece con el strength (ΔLPIPS 0.041 → 0.057).
- **La distorsión extrema no penaliza el resultado, no solo la proyección**: con `k3 = +147` esta
  cámara da `base` 0.304, **mejor** que la 22139905 (0.314), que tiene una lente normal. Trabajar en
  RAW sin des-distorsionar está justificado también aguas abajo, no solo en el IoU.
- Encaja además como punto intermedio en la relación IoU→calidad: ver la tabla de descomposición.

### Cuarta cámara con el protocolo: 21218078, el CASO ADVERSO (31/08/2026)

Es la cámara con la **calibración mala en el 20231020** (238 de 936 frames con IoU<0.4, distribución
bimodal). Se lanzó a propósito como **caso adverso**, no como una réplica más: era la única forma de
tener el extremo malo del eje de calidad geométrica dentro del protocolo. Mismas 176 seqs, n=704
pareado, r256 + PAD 20 + DISTS. Árbol `taco_out_21218078_d20231020`, TSV `eval_cnet_r256_21218078.tsv`.

| s | variante | PSNR↑ | SSIM↑ | LPIPS↓ | DISTS↓ | CLIP↑ |
|---|---|---:|---:|---:|---:|---:|
| 0.6 | void | 11.69 | 0.547 | 0.416 | 0.271 | 0.864 |
| 0.6 | base | 17.37 | 0.763 | 0.338 | 0.203 | 0.878 |
| 0.6 | cnet_mesh | 17.28 | 0.758 | 0.334 | 0.197 | 0.895 |
| 0.6 | **cnet_da3** | **18.39** | **0.780** | **0.300** | **0.185** | **0.900** |
| 0.9 | void | 13.54 | 0.621 | 0.365 | 0.238 | 0.877 |
| 0.9 | base | 18.03 | 0.771 | 0.301 | 0.191 | 0.892 |
| 0.9 | cnet_mesh | 17.62 | 0.760 | 0.316 | 0.194 | 0.899 |
| 0.9 | **cnet_da3** | **20.20** | **0.798** | **0.262** | **0.175** | **0.908** |

- **Séptima réplica de los patrones**: `cnet_da3` gana las cinco métricas en los dos strengths, y
  `cnet_mesh` vuelve a perder contra `base` a s0.9 (0.316 vs 0.301). El resultado aguanta incluso
  cuando la geometría de partida es mala.
- **El `void` sale idéntico por CUARTA vez** (0.416 / 0.271 / 0.864 a s0.6): el control interno
  confirma que los cuatro árboles miden los mismos 704 ejemplos.
- **Confirmado el caso adverso**: `base` da **0.338** a s0.6 y **0.301** a s0.9, el **peor** de las
  cuatro cámaras en los dos strengths (las sanas van de 0.272 a 0.314). Con la misma máscara ego y
  los mismos frames, la única diferencia es de qué vista se levanta el prior.
- **⚠⚠ ROMPE la monotonía IoU medio → calidad, y esa es la lección.** Su IoU **medio** es 0.660,
  por encima de la 22139909 (0.612) y la 22139905 (0.590), y aun así da el peor resultado de las
  cuatro. No es una contradicción: su distribución es **bimodal** (238 frames catastróficos frente a
  8/14/18 en las sanas), así que la media no describe el conjunto. ⇒ Para la memoria: **el eje
  IoU→calidad solo es monótono entre cámaras con distribución sana**; con una bimodal hay que mirar
  la cola, no la media. Refuerza lo que ya se dijo en la comparativa de 5 cámaras, ahora medido
  aguas abajo y no solo en la proyección.
- **Discordancia entre familias de métricas en el caso adverso** (dato citable en el 5.5): esta
  cámara tiene el **PSNR y el SSIM más altos** de las cuatro en `base` (17.37 / 0.763, contra
  16.67-16.71 / 0.737-0.742 de las sanas) y a la vez el **peor LPIPS, DISTS y CLIP**. O sea que las
  métricas de píxel **no detectan** el fallo de calibración y las tres perceptuales sí. Es el mismo
  tipo de discrepancia que el PSNR de la tabla 5 de Ego-Exo4D, y aquí con una causa identificada.
  ⚠ No hay comprobación de POR QUÉ (la hipótesis natural es que un prior desplazado empuja al modelo
  a rellenar algo más suave y parecido al fondo, que premia el error cuadrático y castiga lo
  perceptual). **No afirmarlo sin verificarlo**; queda como observación, no como explicación.
- **Peso del prior en la descomposición: 67% a s0.6**, el más bajo de las cuatro cámaras, con la
  aportación de la profundidad casi intacta (0.038 frente a 0.026-0.041 de las sanas). Coherente:
  cuando la calibración degrada el prior, lo que pierde valor es el prior, no el condicionamiento
  por profundidad.
- **Coste**: e1 3 h 51 · e2 5 h 47 · e3 4 h 06 (dos fuentes) · e4 8 min. Su etapa 1 fue **más rápida
  que la de la 22139909 (3 h 51 vs 4 h 05) pese a llevar el doble de fuentes**, consistente con que
  esta cámara se publica a 2048×1500, la mitad de píxeles que las demás.

### SEGUNDO DÍA: 20231027 con la 22139908 (31/08/2026)

Primer conjunto **realmente disjunto** del protocolo: hasta aquí todo eran vistas distintas del
**mismo** día y las **mismas** 176 seqs. Este día son **otras secuencias**, así que convierte la
replicación entre cámaras en generalización a datos nuevos. ⚠ Consecuencia: el `void` ya **no** sale
en 0.416 — son ejemplos distintos y deja de ser el control interno que era entre cámaras.

- **El día tiene 154 seqs** (616 filas de diagnóstico = 154 × 4 frames). Las máscaras de la 22139908
  para el 20231027 **sí estaban** (154); el bloqueo documentado de ese día era de la 22070938.
- **Diagnóstico geométrico: IoU medio 0.734** (n=608, `<0.4`: **8**, 0.4-0.6: 58, ≥0.6: 542). Es la
  **mejor geometría de todo lo medido**, por encima del 0.688 que era el máximo (misma cámara,
  20231020). ⇒ la calidad de la proyección depende del día/escena, no solo de la cámara.
- **Veredictos SAM** (n=607): OK 427 · OCLUIDO 52 · DUDOSO 27 · EGO_DESPLAZADA 60 ·
  EXO_CALIB_MALA 33 · EXO/POSE_MALA 8 → **83.4% de frames buenos**, entre el conjunto principal
  (89.8%) y la replicación del 20231020 (71.8%).
- **Selección: 132 de 153 seqs** (86.3%, regla de ≥2 frames buenos) ⇒ **n = 528** ejemplos.
  Queda entre el principal (92.8%) y la replicación (75.2%).
- **⚠ Los 21 descartes NO están repartidos**: 10 son `(cut, spoon, plate)`, 4 `(brush, eraser,
  plate)`, 3 `(pour in some, bowl, plate)` y 3 `(empty, bowl, plate)` — casi todos con **`plate` de
  objetivo**, la firma del artefacto del juez ya documentada.
- **CRUCE IoU × contain_exo (`cross_diag.py`): de los 33 EXO_CALIB_MALA, 31 son ARTEFACTO del juez
  y solo 2 son fallos REALES.** Segunda medida independiente del mismo modo de fallo, ahora en otro
  día. ⇒ **el filtro de selección es conservador: descarta secuencias sanas.** El lote se lanzó con
  las 132, así que el conjunto está sesgado hacia abajo en tamaño, no en calidad — declararlo.
  El arreglo pendiente sigue siendo el mismo: **guarda de IoU antes de marcar EXO_CALIB_MALA**.
- Lote con `SOURCES=da3` ⇒ variantes `void`, `base`, `cnet_da3`; árbol
  `taco_out_22139908_d20231027`; lista `taco_out/examples_22139908_20231027.txt`.
  **Total 11 h 03**, 2100 imágenes, 18 s/imagen; e1 3 h 20 · e2 4 h 15 · e3 1 h 31 · e4 5 min ·
  e5 1 h 52. La etapa 2 cerró **525 de 528** (3 vídeos más cortos que el frame 105).

**Resultados, n=525 pareado, r256 + PAD 20 + DISTS** (TSV `eval_cnet_r256_22139908.tsv` dentro del
árbol del día; ojo: mismo nombre que el del 20231020, los distingue el árbol):

| s | variante | PSNR↑ | SSIM↑ | LPIPS↓ | DISTS↓ | CLIP↑ |
|---|---|---:|---:|---:|---:|---:|
| 0.6 | void | 8.67 | 0.382 | 0.565 | 0.343 | 0.830 |
| 0.6 | base | 16.94 | 0.773 | 0.354 | 0.205 | 0.879 |
| 0.6 | **cnet_da3** | **17.75** | **0.788** | **0.321** | **0.195** | **0.900** |
| 0.9 | void | 9.85 | 0.492 | 0.513 | 0.304 | 0.843 |
| 0.9 | base | 17.69 | 0.777 | 0.350 | 0.206 | 0.874 |
| 0.9 | **cnet_da3** | **19.12** | **0.801** | **0.295** | **0.191** | **0.899** |

- **Octava réplica de los patrones, y la primera en datos disjuntos**: `cnet_da3` gana las cinco
  métricas en los dos strengths y la ventaja crece con el strength (0.033 → 0.055). Deja de ser
  replicación entre vistas y pasa a ser **generalización a secuencias nuevas**.
- Descomposición: prior **0.211** / depth 0.033 a s0.6 (**87%** del peso) y 0.163 / 0.055 a s0.9
  (**75%**). Mismo movimiento que en las cuatro cámaras del 20231020 (el peso del prior cae al subir
  el strength), pero con el prior aportando **más en absoluto** que en ningún otro conjunto.
- **⚠⚠ NO COMPARAR LPIPS ENTRE DÍAS.** El `void` de este día es **0.565**, muy lejos del 0.416 del
  20231020, y el `void` no usa la vista alocéntrica: la diferencia es de los **ejemplos**, no del
  método. Por eso `base` sale aquí en 0.354, peor que cualquier cámara del 20231020 (0.272-0.338),
  **pese a tener el mejor IoU de todo lo medido (0.734)**. ⇒ el eje IoU→calidad solo es
  interpretable **dentro del mismo conjunto de escenas**; entre días manda la dificultad del día.
- **En términos relativos el método aporta lo mismo o más en el día difícil**: la mejora
  `void`→`cnet_da3` es 40.9% en el 20231020 (0.416→0.246) y **43.2%** aquí (0.565→0.321). Es la
  forma correcta de comparar los dos días, y refuerza el resultado en vez de debilitarlo.

### TERCER DÍA: 20231005 con la 22139908 (01/09/2026)

Elegido por **variedad**, no por tamaño: de los días disponibles es el que más tripletes aporta que
no están en los otros dos (**23 nuevos** de 32, frente a 20 del 20231104 y 17 del 20231006), y a la
vez el más barato (87 seqs). Se eligió con un recuento explícito de tripletes nuevos, no a ojo.

- **Extracción**: ni las máscaras ni el vídeo exo de la 22139908 estaban en disco para ese día; sí el
  ego (87/87). Dos pasadas de `extract_acc_taco.py` (el zip de segmentación vive en `$TACO_DATASET`,
  los de cámara en el scratch) y quedó completo.
- **Diagnóstico geométrico: IoU medio 0.765, n=323, y CERO frames con IoU<0.4.** Es el mejor de todo
  lo medido, por encima del 0.734 del 20231027 y del 0.688 del 20231020.
- **Selección: 86 de 87 seqs (98.9%)** ⇒ **n = 344** ejemplos. Con el 20231027 (86.3%) y la
  replicación del 20231020 (75.2%) queda un gradiente limpio de dificultad geométrica entre días.
- Lote con `SOURCES=da3` ⇒ `void`, `base`, `cnet_da3`; árbol `taco_out_22139908_d20231005`;
  lista `taco_out/examples_22139908_20231005.txt`. Estimado ~7 h.
- Toda la cadena (extracción → diag geo → juez SAM → selección → lote) se lanzó como **un solo
  `nohup bash -c` con `set -e`**, que es la forma de encadenarlo desatendido sin arrancar el lote si
  algo falla antes.
- Etapas: e1 2 h 02 · e2 2 h 35 · e3 55 min · e4 3 min. Las métricas cierran **n=320 de 344**
  (24 vídeos no llegan al frame 105).

**Resultados, n=320 pareado, r256 + PAD 20 + DISTS** (`taco_out_22139908_d20231005/eval_cnet_r256_22139908.tsv`):

| s | variante | PSNR↑ | SSIM↑ | LPIPS↓ | DISTS↓ | CLIP↑ |
|---|---|---:|---:|---:|---:|---:|
| 0.6 | void | 9.75 | 0.478 | 0.463 | 0.318 | 0.843 |
| 0.6 | base | 16.66 | 0.799 | 0.305 | 0.204 | 0.883 |
| 0.6 | **cnet_da3** | **17.11** | **0.811** | **0.276** | **0.190** | **0.908** |
| 0.9 | void | 10.84 | 0.561 | 0.415 | 0.285 | 0.854 |
| 0.9 | base | 18.02 | 0.807 | 0.293 | 0.201 | 0.881 |
| 0.9 | **cnet_da3** | **18.13** | **0.827** | **0.254** | **0.182** | **0.910** |

- **Novena réplica**: `cnet_da3` gana las cinco métricas en los dos strengths; la ventaja crece con
  el strength (0.029 → 0.039). Descomposición: prior 0.158 / depth 0.029 a s0.6 (**85%**) y
  0.122 / 0.039 a s0.9 (**76%**) — el mismo movimiento por tercer día consecutivo.

### LOS TRES DÍAS JUNTOS: cómo compararlos (01/09/2026)

Todos con la 22139908, `base` y `void` a s0.6:

| día | IoU proyección | n | void | base | cnet_da3 | mejora void→cnet_da3 |
|---|---:|---:|---:|---:|---:|---:|
| 20231020 | 0.688 | 704 | 0.416 | 0.272 | 0.246 | **40.9%** |
| 20231005 | 0.765 | 320 | 0.463 | 0.305 | 0.276 | **40.4%** |
| 20231027 | 0.734 | 525 | 0.565 | 0.354 | 0.321 | **43.2%** |

- **El `void` ordena los días y el IoU no.** `base` sigue exactamente el orden del `void`
  (0.272 < 0.305 < 0.354 con void 0.416 < 0.463 < 0.565), mientras que el IoU de la proyección va en
  otro orden (0.688 / 0.765 / 0.734). ⇒ **entre días manda la dificultad de las escenas, no la
  calidad de la geometría**; el `void` es la medida correcta de esa dificultad porque no usa la
  vista alocéntrica. Dentro de un mismo día y entre cámaras, el IoU sí ordena (ver 20231020).
- **La mejora RELATIVA es estable: 40-43% en los tres días** (y 34-37% para `base` solo), pese a que
  los valores absolutos van de 0.246 a 0.321. **Esa es la forma de reportar el resultado entre
  conjuntos**: en absoluto no son comparables, en relativo sí, y la aportación del método no depende
  de la dificultad del día.



### CONTRASTES ESTADÍSTICOS (`stats_cap5.py`, 01/09/2026) — los tests del capítulo 5

Seis conjuntos (4 cámaras del 20231020 + los días 20231027 y 20231005), los dos strengths y los dos
niveles de agregación. Salida en `taco_out/stats_cap5_r256.txt`. Wilcoxon pareado + Holm dentro de
cada familia, d_z de Cohen y **tasa de victorias** (fracción de ejemplos en que gana la primera).

- **El nivel de SECUENCIA no cambia ninguna conclusión.** Es el análisis conservador (promedia los 4
  frames de cada seq antes de contrastar, así que no infla el n con dependencia intra-secuencia) y
  las tasas de victorias incluso **suben**. ⇒ se puede reportar el nivel de ejemplo sin reparos,
  citando que el conservador coincide.
- **Shapiro rechaza la normalidad en la mayoría de contrastes** ⇒ Wilcoxon como test principal está
  justificado; el t-test coincide en signo y magnitud en todos los casos relevantes.

**Ablación del prior (5.2) — `base` vs `void`.** El resultado más sólido de todo el trabajo:
significativo con **p < 1e-12 en los seis conjuntos, las cinco métricas y los dos strengths**, con
tasas de victorias del **92-100%** y d_z entre **1.0 y 3.7**. En LPIPS la mejora media va de 0.064
(21218078, s0.9) a 0.211 (20231027, s0.6). No hay ni un conjunto donde falle.

**Aportación de la profundidad (5.3) — `cnet_da3` vs `base`.** Significativo (p<1e-12) en
prácticamente todos los conjuntos y métricas, con victorias del **67-95%** y d_z de 0.3 a 1.5. En
LPIPS, que es la métrica de referencia, gana entre el **76% y el 95%** de los ejemplos.
⚠ **Única excepción, y hay que declararla**: en el **20231005 el PSNR no distingue** — a s0.9
p=0.64 (nivel ejemplo) y p=0.83 (secuencia), con un 50-53% de victorias, o sea empate; a s0.6 gana
pero flojo (67%). Las otras cuatro métricas sí separan con claridad en ese mismo día (LPIPS 83% y
90% de victorias). Es otra instancia del patrón de la tabla 5 de Ego-Exo4D: **el PSNR discrepa**.

**`cnet_mesh` vs `base` — el signo depende de la métrica y del strength.** Aquí está la prueba de
que «ControlNet-depth ≫ base» **no** es cierto en general:
- a **s0.9 pierde sistemáticamente** en PSNR/SSIM/LPIPS en las tres cámaras que lo tienen, con
  victorias de solo **15-37%** y p<1e-12;
- a **s0.6 el resultado es mixto**: en la 22139905 la diferencia en PSNR/SSIM/LPIPS **no es
  significativa** tras Holm (p=0.06 / 0.29 / 0.06), mientras DISTS y CLIP sí favorecen a `mesh`;
  en la 21218078 pasa algo parecido.
⇒ Redactarlo como «con depth GT el condicionamiento no ayuda y a strength alto perjudica», nunca
como una mejora general del ControlNet.

**`cnet_meshfull` ≡ `cnet_mesh`, ahora con test.** LPIPS **no significativo** en ninguno de los dos
strengths (p Holm 0.53 y 0.51) con victorias del 44-51%, y DISTS igual a s0.6 (p=1.00). Confirma
estadísticamente lo que decían las medias: **la desventaja de la depth GT no era un artefacto del
formato objeto-sobre-negro**. Cierra la ablación de `meshfull` sin ambigüedad.

**`cnet_da3` vs `cnet_mesh` / `cnet_meshfull`.** El contraste más fuerte después de la ablación del
prior: victorias del **84-100%**, d_z hasta **2.7**, p<1e-12 en todo. La fuente de profundidad
importa mucho más que el hecho de condicionar.

### Cierre de la fase experimental (30/08/2026)

| cámara | variantes con el protocolo (r256 + PAD 20 + DISTS) | n | papel |
|---|---|---:|---|
| 22139908 | void, base, cnet_mesh, cnet_da3, cnet_meshfull | 704 | IoU alto (0.688) |
| 22139909 | void, base, cnet_da3 | 704 | distorsión extrema (k3=+147) |
| 22139905 | void, base, cnet_mesh, cnet_da3 | 704 | IoU bajo sano (0.590) |
| **21218078** | void, base, cnet_mesh, cnet_da3 | 704 | **caso adverso** (calib. bimodal) |
| 22139906 / 22070938 | ninguna: sin imágenes que medir | — | solo TSV nativos |

**FASE EXPERIMENTAL CERRADA (31/08/2026): cuatro cámaras medidas con el protocolo — tres sanas que
cubren el rango de IoU y una adversa — y no queda nada por medir ni por rehacer.** Las dos ausencias son deliberadas: `meshfull` está en la
22139908 y en el conjunto principal (n=333/332), y `mesh` vs `da3` está replicado cinco veces en las
tablas nativas. Lo único que obligaría a relanzar inpainting sería querer la tabla ENTRE cámaras
también en el protocolo, y eso se descartó: se queda en nativo y se declara.

⚠ **REABIERTA y vuelta a cerrar el 05/09/2026** por una restricción del director, no por los
datos: ver la sección siguiente.

### LAS DOS VARIANTES DEL PRIOR, MEDIDAS DESPUÉS DEL GENERADOR (05/09/2026)

**Por qué se hizo.** Jesús impuso que **la malla no puede formar parte del método**, solo de la
construcción del dataset y de las ablaciones. Pero *todas* las cifras del capítulo 5 se habían
producido con el prior `meshdepth` (profundidad de malla por raycast), así que el capítulo 4 iba a
describir un método distinto del medido. Se relanzó una cámara con el prior `mesh` (profundidad
DA3 anclada con la pose GT del objeto) para poder leer las cifras publicadas como cifras del
método.

**Nombres, que se confunden.** En el código el setup `mesh` = en la memoria `estimated`; el setup
`meshdepth` = `raycast`. Nada que ver con las *fuentes de la depth de control* (`mesh`, `da3`,
`meshfull`), que se llaman igual y son otra cosa.

**Cómo se lanzó.** `SETUP` y `GEOM_FROM` son variables nuevas de `batch_cnet_full.sh`, y
`eval_cnet.py` tiene `--setup`. `GEOM_FROM` copia máscara y void del árbol viejo encima de los del
nuevo: la máscara de `mesh` la rasteriza `fillPoly` y la de `meshdepth` el raycast, y no son
idénticas (IoU 0.991), así que sin eso cambiarían DOS cosas a la vez y la comparación no valdría.
Árbol `taco_out_22139908_d20231020_est`, cámara 22139908, día 20231020, las mismas 176 seqs,
`SOURCES=da3` ⇒ variantes `void`, `base`, `cnet_da3`. **15 h 54 m**, 1408 imágenes.
TSV: `eval_cnet_r256_mesh_22139908.tsv` (y el nativo y el `object`).

**Medias, n=704 pareado, r256 + PAD 20 + DISTS** (LPIPS · DISTS · PSNR):

| s | variante | `raycast` (malla) | `estimated` (DA3) |
|---|---|---|---|
| 0.6 | void | 0.416 · 0.271 · 11.68 | **idéntico** |
| 0.6 | base | 0.272 · 0.182 · 17.38 | 0.274 · 0.182 · 17.66 |
| 0.6 | cnet_da3 | 0.246 · 0.169 · 18.15 | 0.244 · 0.168 · 18.51 |
| 0.9 | void | 0.363 · 0.236 · 13.57 | **idéntico** |
| 0.9 | base | 0.269 · 0.182 · 18.40 | 0.272 · 0.184 · 18.40 |
| 0.9 | cnet_da3 | 0.226 · 0.163 · 19.96 | 0.227 · 0.163 · 19.94 |

**Contraste pareado** (`merge_priors.py` + `stats_cap5.py`,
`taco_out_22139908_d20231020_est/stats_priors_22139908.txt`):

- **Control**: el `void` sale con **máxima diferencia 0.0000 sobre los 1408 ejemplos**, y su par
  desaparece de los contrastes porque `contrast()` descarta las diferencias todo-cero. Confirma
  que los dos lotes miden exactamente los mismos ejemplos y sobre la misma región.
- Diferencias máximas: **0.003 LPIPS · 0.0015 DISTS · 0.006 SSIM · 0.006 CLIP · 0.36 dB PSNR**.
- |d_z| ≤ **0.26** (nivel ejemplo) y ≤ 0.45 (nivel secuencia); victorias del **40% al 61%**.
  Comparar con la ablación del prior en esta misma cámara: d_z **1.0–3.7** y victorias **92–100%**.
  ⇒ elegir prior es ~50× menos importante en LPIPS que tener uno.
- ⚠ **NO escribir "no hay diferencia significativa"**: varias lo son (SSIM p≈4e-11 a favor de
  `raycast`, PSNR p≈7e-10 a favor de `estimated`). Con n=704 se detectan efectos diminutos.
  **Lo cierto y defendible es que las métricas no coinciden en la ganadora**: PSNR siempre
  `estimated`, SSIM y CLIP siempre `raycast`, y LPIPS y DISTS **cambian de signo entre strengths**.
- Tercera instancia documentada de la discrepancia del PSNR (con la tabla 5 de Ego-Exo4D y el caso
  adverso de la 21218078).
- Encaja con lo que ya dice el 5.2: comparados **como imágenes** `raycast` gana por 0.012 de LPIPS;
  al pasar por el generador esa ventaja baja a ≤0.003 y pierde la dirección.

**DECIDIDO (05/09/2026, Luis): estos datos NO se desarrollan en la memoria, a lo sumo se comentan
por encima.** El motivo es que el director descarta el raycast para el método, así que la
comparación deja de ser una pregunta abierta. ⚠ **Lo que SÍ tiene que sobrevivir es una frase que
diga con qué prior se midió el capítulo 5**, porque si no el capítulo 4 describe el prior estimado
y el 5 mide el de malla sin nada que los una. El mínimo es: el método usa `estimated`; las medidas
a gran escala se hicieron con `raycast`; se comprobó en una cámara que son intercambiables.

**Herramientas nuevas** (en `server_scripts/`, en el servidor van planas en `tacoScripts/`):
- `merge_priors.py`: funde dos TSV que solo cambian el prior, poniendo sufijo `_raycast` /
  `_estimated` a la columna `variant`, y comprueba que el `void` coincida. Existe porque
  `eval_cnet.py` empareja variantes dentro de una ejecución y `stats_cap5.py` contrasta dentro de
  un TSV: ninguno sabe comparar el mismo `base` de dos lotes.
- `stats_cap5.py`: pares nuevos (`base_raycast` vs `base_estimated`, etc.; **positivo = gana la de
  malla**) y la columna de comparación ensanchada de 26 a 40 caracteres.
- ⚠ El `void` del lote viejo de la 22139908 **no está** en `eval_cnet_r256_22139908.tsv` sino en
  `eval_cnet_r256_void_22139908.tsv`. Para fundir hay que usar ese, o el control no se puede hacer.

---

## GIRO (07/09/2026): entradas legales según el benchmark — dos fugas detectadas

Tras hablar con el director: el trabajo debe resolverse **con las entradas que propone el benchmark
Exo-to-Ego de Ego-Exo4D** (vista exo + máscaras + ego con el objeto quitado; la pose exo↔ego solo en
la variante "cota superior"). Lo medido con información extra de TACO vale **solo como ablación**.
Verificado en el código, las dos fugas son:

1. **`make_depth_control.py --source da3`** pasa DA3 sobre la **ego CON el objeto** (`depth_da3`
   lee `read_frame(ego_video)` sin enmascarar). El mapa de control `cnet_da3` lleva por tanto la
   profundidad **real** del objeto visto desde la ego, que es justo lo que hay que reconstruir.
   ⇒ Todas las cifras de `cnet_da3` del cap. 5 son una **cota superior con fuga**, no el método.
2. **`denseDA3_taco.py --depth-source da3`** (el prior "estimado") tiene dos apoyos ilegales:
   DA3 ve `[exo, ego]` con la **ego con el objeto**, y la escala se ancla con la **z GT del objeto**
   (`Object_Poses`). Y `--depth-source mesh` (meshdepth) usa la malla, ya descartada por Jesús.

**Lo que DA3 ofrece para hacerlo bien** (verificado en `depth-anything-3/src/depth_anything_3/api.py`
y `specs.py`): `inference(images, extrinsics=None, intrinsics=None, align_to_input_ext_scale=True)`.
Si se pasan poses **world→cam** (convención de TACO: `_normalize_extrinsics` hace
`c2w = inverse(ext)`), DA3 alinea la escala de su depth al baseline de esas poses por Umeyama
(`prediction.depth /= scale`) → depth exo y ego en **metros sin tocar `Object_Poses`**. Sin poses,
`Prediction` trae `extrinsics`/`intrinsics` **estimadas** (variante estricta, sin calibración).
`Prediction` = `depth (N,H,W)`, `conf`, `extrinsics`, `intrinsics`, `is_metric`, `scale_factor`.

**Plumbing**: una fuente nueva `--source X` en `make_depth_control.py` fluye sola por nombre:
`depthctrl_X.png` → `test_cnet_depth.py --depth-source X` → `result_..._ctrlX_...` →
`eval_cnet.py --variants cnet_X` y `batch_cnet_full.sh SOURCES=X`. No hay que tocar nada más aguas
abajo (solo el `choices` del argparse).

**Local (07/09/2026)**: 6 accs con ego (`(brush, brush, bowl|box|cup)`, `(cut, knife, bowl|pan)`,
`(dust, brush, bowl|box)`), todas **solo con la 21218078**. GPU RTX 5070 Laptop, 8 GB.

### El método legal, implementado: `--depth-source bench` (07/09/2026)

**Decisiones (Luis, tras hablar con Jesús):** ni la malla ni las poses GT forman parte del método,
solo de las ablaciones ⇒ las poses exo↔ego las **estima DA3**. DA3 ve la ego **void** (objeto a
negro). La máscara ego sigue saliendo de la malla (**construcción del dataset**, como la del
benchmark). El prior RGB se mantiene (sale de la misma proyección). Primera medida pedida por el
director: **cuánto difiere el mapa de control estimado del GT**, con 1 vista exo y luego con varias.

**Código (todo por nombre, sin tocar nada aguas abajo):**
- `denseDA3_taco.py --depth-source bench [--poses est|gt] [--cams c2 c3] [--name X]`: DA3 sobre
  `[exo(s), void]` con `ref_view_strategy='first'`; usa `prediction.extrinsics/intrinsics`
  (reescaladas de 504 al cuadrado nativo) para levantar y proyectar; **sin `Object_Poses`**. Levanta
  cada vista con su depth/K/T, concatena y resuelve por **z-buffer** (pinta de lejos a cerca; esto
  también cambia los setups viejos, antes mandaba el orden de barrido de la exo). Escribe además
  `ego_<F>_<obj>_<X>_{objdepth,scenedepth}.npy` (+`_vis.png`) y `_pose.json` (error de pose vs GT,
  huella). Setup de salida = `--name` (def. `bench`).
  `--poses gt` = ablación "con pose" del benchmark: DA3 sin poses de entrada y luego depth × cociente
  de baselines `|t_gt|/|t_est|`, proyección con la calibración de TACO. ⚠ Pasarle las poses a DA3
  (`inference(extrinsics=...)`) **no vale con 2 vistas**: su Umeyama (evo) degenera
  (`Degenerate covariance rank`).
- `make_depth_control.py --source bench*`: escena del void + objeto reproyectado dentro de la
  máscara; huecos por **vecino más cercano** (`cv2.distanceTransformWithLabels`, ⚠ no
  `distanceTransform`) + gaussiana σ=3. `fill_object()` es compartida con el evaluador.
- `eval_depthctrl.py` (env da3): por (ejemplo, frame, setup) mide pose (rot/tdir/escala/fx),
  huella (`inside_frac`, `iou_solid`), forma del objeto vs raycast GT alineado por mediana
  (AbsRel, δ1.25, RMSE-log) y el **mapa compuesto tal como lo ve el ControlNet** vs la misma escena
  con el objeto GT (`bias_m`, `mae_m` en metros; `ctrl_mae` en gris 0-255). `--local` mide todo el
  árbol. La GT se rasteriza dentro (no hace falta `depthctrl_mesh`).
- `batch_cnet_full.sh`: `SETUP=bench1 SOURCES=bench1 [CAMS="c2 c3"] [POSES=est]` ⇒ etapa 1 con
  `--depth-source bench --name $SETUP --cams $CAMS`, y `load_mask`+`project_mesh` para las cámaras
  extra (necesitan su silueta exo). El resto de etapas funcionan por nombre (`cnet_bench1`).
- `bench_pilot.sh <cam> <lista> <TACO_OUT> [cams_extra...]`: SOLO geometría (etapa 1 de `bench1` y
  `bench<N>` + `eval_depthctrl`), reanudable. Es lo que responde la pregunta del director sin gastar
  inpainting.

**Primer dato, seq validada f10 (local, 21218078):** pose estimada con **rot 4.09°, dirección de t
2.70°**, escala 0.806 (`is_metric=1` pero un 19 % corta), fx ego 0.929. **92.7 % de los puntos caen
dentro de la máscara, IoU huella solidificada 0.816.** Objeto: AbsRel **0.034**, δ1.25 **1.00**,
sesgo **−3.3 cm** (más cerca), MAE 4.1 cm; mapa de control **3.0/255** de diferencia con el GT
dentro del objeto. ⚠ La IoU cruda (0.15) mide dispersión (14 k puntos exo para 83 k px ego), no
pose: por eso el evaluador reporta `inside_frac` e `iou_solid`. **`--poses gt` sale PEOR (IoU 0.621)**:
la depth de DA3 es coherente con sus poses, no con las de TACO; el método totalmente estimado es
autoconsistente. Segundo frame visto: inside 48 %, IoU 0.62 ⇒ hay variabilidad, esperar al piloto.
Piloto local en marcha sobre todos los frames con `project_mesh` (~60, ~50 s/frame, est y gt);
`run_bench_local.sh` en el scratchpad; TSV con `eval_depthctrl.py --local --setups bench_est bench_gt`.

**Figura:** `Images/diagramas/fig_pipeline.tex` es ya la versión benchmark (`fig_pipeline_bench.tex`;
la v1 con escala GT queda en `fig_pipeline_v1_gt.tex`). Miniaturas regeneradas con
`gen_figs_metodo.py --solo miniaturas --setup bench_est` (nuevas `mini_objdepth`, `mini_scenedepth`;
`mini_ctrl` y `mini_depth` ya no salen de la fuga ni del raycast). PNG para la presentación:
`Images/diagramas/fig_pipeline_bench.png` (2787×1544; `preview_big.tex` + `pdftoppm -r 110`).
⚠ El texto del 4.1/4.3 describe todavía el método viejo: hay que reescribirlo detrás de la figura.

**Consecuencia para el cap. 5:** `cnet_da3` pasa a ser **cota superior con fuga** y `cnet_mesh`/
`meshdepth` ablación con GT. Las cifras del método tienen que salir del setup `bench*`.

**Receta del piloto en el servidor (pendiente de lanzar):**
```bash
# subir denseDA3_taco.py make_depth_control.py eval_depthctrl.py batch_cnet_full.sh bench_pilot.sh
sed -i 's/\r$//' *.sh; chmod +x *.sh
head -10 taco_out/examples_cam2.txt > taco_out/examples_pilot10.txt
nohup ./bench_pilot.sh 22139908 taco_out/examples_pilot10.txt $PWD/taco_out_22139908_d20231020 \
      22070938 22139905 > bench_pilot.out 2>&1 &
# -> bench1 (1 vista) y bench3 (3 vistas) sobre 40 ejemplos + eval_depthctrl_bench1_bench3.tsv
```
Después, inpainting pareado sobre los mismos 10: `SETUP=bench1 SOURCES=bench1 EX=... ./batch_cnet_full.sh`
(con `TACO_OUT` del árbol y `GEOM_FROM` para copiar máscara/void del meshdepth y que la región medida
no cambie), y comparar contra `void/base/cnet_da3/cnet_mesh` ya existentes en ese árbol.

### Piloto LOCAL del setup bench, CERRADO (07/09/2026): 59 frames, 21218078, 6 accs, 1 vista

TSV `taco_out/eval_depthctrl_local_bench.tsv` (`eval_depthctrl.py --local --setups bench_est bench_gt`).
Medias (mediana) con poses **estimadas** (`bench_est`) / con calibración GT + escala por baselines (`bench_gt`):

| métrica | est | gt | lectura |
|---|---:|---:|---|
| rot_deg / tdir_deg | 4.6 / 4.0 | (misma estimación) | DA3 estima la pose exo→ego con ~4-6° de error, estable (std 1.5 / 2.8) |
| tscale, fx_ratio | 0.86, 0.94 | — | escala DA3 un 14 % corta; focal ego un 6 % corta |
| inside_frac | 0.53 (0.57) | 0.60 (0.67) | **la mitad de los puntos cae fuera de la máscara ego** |
| iou_solid | 0.47 (0.51) | 0.50 (0.52) | 18 frames <0.3 y 14 ≥0.7: **bimodal** |
| absrel / d125 | 0.041 / 0.99 | 0.042 / 1.00 | **la forma del objeto es buena** (4 % de error, alineada por mediana) |
| bias_m / mae_m | −7.6 / 9.3 cm | −2.1 / 5.1 cm | el objeto estimado queda **más cerca** de lo real |
| ctrl_mae (0-255) | 16.2 (11.8) | 8.6 (7.1) | el mapa de control difiere del GT sobre todo por la colocación |

- **Diagnóstico**: el problema con 1 vista NO es la forma (AbsRel 4 %) sino la **colocación**: ~4-6°
  de error de pose a ~1.7 m de la exo desplazan la nube del orden del tamaño del objeto.
  Pearson rot×iou_solid = −0.38, tdir×iou_solid = −0.40. El frame 10 de la seq validada (0.82) era
  de los buenos, no la norma. Por acc: box de 20230927 (0.74) y dust-box 20230927 (0.80) bien;
  cut-bowl 20231020 (0.08) y dust-box 20230930 (0.09) mal — y con poses GT esos mismos suben a
  0.39/0.26, así que en los `cut` la culpa es de la pose estimada, no solo de la calibración mala.
- **Usar la calibración GT con la depth de DA3 (`bench_gt`) mejora poco** (0.47→0.50): la depth
  estimada no es coherente con la geometría real ni escalando por baselines. Confirma que el
  anclaje viejo con la z GT del objeto era lo que colocaba bien el prior, y eso ya no es legal.
- **Lo que esto implica para el método (pendiente de decidir con Luis/Jesús):**
  1. **Multivista** (piloto del servidor, `bench3`): más vistas deberían apretar la pose. Es lo
     primero que hay que mirar.
  2. **Alineado guiado por la silueta ego, que es LEGAL** (la silueta ego es entrada de la tarea):
     ajustar traslación/escala de la nube proyectada para que su huella solidificada encaje con la
     máscara ego (maximizar IoU). Coste bajo (búsqueda 1D-3D por frame), y ataca justo el fallo
     medido (colocación) sin tocar la forma (que ya es buena). No implementado.
  3. Fallback: si ni con varias vistas ni con alineado la colocación llega a IoU ~0.8, el prior
     del método será peor que el `estimated` del cap. 5, y eso se declara.
- El log del piloto tiene 234 líneas `ModuleNotFoundError: triton` = 2 por frame: **inofensivo**.

### Piloto del SERVIDOR, 1 vs 3 vistas (08/09/2026): la agregación engaña, falta la pose por vista

`bench_pilot.sh 22139908 examples_pilot10.txt taco_out_22139908_d20231020 22070938 22139905`,
40 ejemplos (10 seqs × 4 frames), poses estimadas, 1641 s en total. TSV
`taco_out_22139908_d20231020/eval_depthctrl_bench1_bench3.tsv` (80 filas). Medias (mediana):

| métrica | bench1 (1 vista) | bench3 (3 vistas) | lectura |
|---|---:|---:|---|
| rot_deg / tdir_deg (exo principal→ego) | 3.16 / 3.25 | 3.72 / **5.68** | la pose de la principal EMPEORA al añadir vistas |
| tscale / fx_ratio | 0.98 / 1.03 | **1.23** / 1.06 | con 3 vistas la escala se pasa un 23 % |
| inside_frac | **0.83** (0.89) | **0.23** (0.22) | ⚠ ver abajo: NO es comparable entre setups |
| iou_solid | 0.69 | 0.40 | |
| cov_direct | 0.52 | 0.65 | más puntos, más píxeles con dato directo |
| absrel / d125 | 0.039 / 0.99 | 0.059 / 0.96 | forma algo peor con 3 vistas |
| bias_m / mae_m | −11.2 / 11.3 cm | **−2.2 / 6.2 cm** | la profundidad del objeto es MUCHO mejor con 3 vistas |
| ctrl_mae (0-255) | 18.7 (13.8) | **6.8** (5.0) | el mapa de control se acerca 3× al GT |

- **La 22139908 con 1 vista coloca mucho mejor que la 21218078 del piloto local** (inside 0.83 vs
  0.53, IoU solid 0.69 vs 0.47, tdir 3.3° vs 4.0°): la colocación con 1 vista depende de la cámara.
- **⚠ `inside_frac` e `iou_solid` de bench3 mezclan los puntos de las TRES vistas**, y
  `eval_depthctrl.py` solo resumía la pose de `cams[0]`. Las dos cámaras extra (22070938 y
  22139905) son planos cerrados de la mesa: aportan muchos más puntos del objeto que la principal
  (plano general) y **dominan la fracción**. Si DA3 les estima mal la pose, el total se hunde
  aunque la principal coloque igual que en bench1. Por eso el bench3 es a la vez "mejor
  profundidad" y "peor colocación": no se contradicen, miden cosas distintas. La pose de cada
  vista extra estaba en los `_pose.json` (`pose_info[cam]`) pero nadie la leía.
- **Lo que hay que mirar antes de decidir nada**: la pose y la huella POR VISTA en bench3. Si las
  extra tienen tdir grande y la principal no, la multivista sirve para la profundidad (escala,
  sesgo) y el problema es la pose de las extra; si todas van mal, DA3 no aguanta baselines tan
  anchos con 4 imágenes y hay que cambiar de estrategia.

**Herramientas añadidas (08/09/2026), todo local y compilado, pendiente de subir:**
- `server_scripts/bench_views.py` (solo lectura, sin GPU): lee los `<setup>_pose.json` del árbol y
  saca rot/tdir/escala de CADA cámara, la huella por vista si el json es nuevo, y la pose de la
  principal pareada entre dos setups. TSV `bench_views_<setups>.tsv`. **Es lo primero que hay que
  correr, sobre los json que ya existen.**
- `denseDA3_taco.py`: `view_id` por punto arrastrado por todos los filtros; `footprint.views`
  en el json con `n_pts`, `inside_frac`, `iou_solid` de cada cámara; **`--ref exo|ego`**: con
  `ego` la void va primera y es la referencia de DA3, así cada pose exo→ego sale directa (con la
  exo de referencia, exo_i→ego encadena exo_i→exo_1→ego). Verificado que en 1 vista no cambia
  nada (f10 validada: 4.09°/2.70°/92.7 %/0.816 idénticos). `--ref ego` en ese frame: pose mejor
  (2.81°/2.02°, escala 0.865, fx 0.98) pero huella algo peor (85.7 %, 0.712): un frame, no
  concluye nada.
- `eval_depthctrl.py`: columnas nuevas al final (`rot_max`, `tdir_max` = peor vista;
  `inside_main` = solo la principal, comparable con bench1; `inside_min`, `iou_min`; `ref`).
  Los TSV viejos siguen leyéndose (NaN donde no hay `footprint.views`).
- `bench_pilot.sh`: `SETUPS=` (correr solo uno), `FORCE=1` (rehacer y borrar el depthctrl),
  `REF=ego`. El nombre del setup decide si lleva `--cams`: todo lo que no empiece por `bench1`
  es multivista. Con `REF=ego` usar nombres nuevos (`bench1ego bench3ego`) para no pisar.

**Receta (servidor), en este orden:**
```bash
# 0) sin GPU, sobre los json que ya hay: la pose de las tres camaras en bench3
TACO_OUT=$PWD/taco_out_22139908_d20231020 python bench_views.py --setups bench1 bench3
# 1) subir denseDA3_taco.py eval_depthctrl.py bench_pilot.sh bench_views.py; sed -i 's/\r$//' *.sh
# 2) rehacer bench3 con la huella por vista (~15 min) y medir
FORCE=1 SETUPS=bench3 nohup ./bench_pilot.sh 22139908 taco_out/examples_pilot10.txt \
      $PWD/taco_out_22139908_d20231020 22070938 22139905 > bench3_views.out 2>&1 &
# 3) la ego como referencia, 1 y 3 vistas (~25 min), nombres nuevos
REF=ego SETUPS="bench1ego bench3ego" nohup ./bench_pilot.sh 22139908 taco_out/examples_pilot10.txt \
      $PWD/taco_out_22139908_d20231020 22070938 22139905 > bench_ego.out 2>&1 &
# 4) resumen conjunto
TACO_OUT=$PWD/taco_out_22139908_d20231020 python bench_views.py --setups bench1 bench3 bench1ego bench3ego
```

**Decisión de Luis (08/09/2026): se sigue por la multivista; el alineado por silueta no se
descarta para más adelante.**

### RESUELTO el 1 vs 3 vistas (08/09/2026): la multivista NO coloca, y por qué

`bench_views.py` sobre los json de bench3 (25 de 40 con huella por vista, ver el aviso de abajo).
Mismos 40 ejemplos, `ref=exo`, poses estimadas:

| vista | papel | rot | tdir | \|t_est\|/\|t_gt\| | puntos | dentro de la máscara | IoU solid |
|---|---|---:|---:|---:|---:|---:|---:|
| 22139908 | principal (= referencia de DA3) | 3.72 | 5.68 | **1.229** | 70 k | **0.834** | 0.662 |
| 22070938 | extra | 3.86 | **2.17** | **1.022** | 267 k | **0.010** | 0.062 |
| 22139905 | extra | 4.17 | 3.64 | **0.912** | 338 k | 0.326 | 0.300 |

Tres hechos, todos limpios y pareados sobre los mismos frames:

1. **La caída global de `inside_frac` (0.833 → 0.230) NO es de la principal: es de las extra.**
   `inside_main` en bench3 vale **0.834**, idéntico al 0.833 de bench1. La principal coloca
   exactamente igual con 1 y con 3 vistas. Lo que hunde la media es que las extra son planos
   cerrados de la mesa: aportan 4-5× más puntos del objeto y casi todos caen fuera de la máscara.
2. **El error de pose frente a la GT NO predice la colocación.** La 22070938 tiene el **mejor**
   error de pose de las tres (tdir 2.17°, escala 1.022) y la **peor** huella (1 % dentro). Y la
   principal, cuya pose EMPEORA al añadir vistas (tdir 3.25 → 5.68, escala 0.982 → 1.229),
   coloca igual de bien. Lo que importa es la **coherencia interna** entre la depth y la pose de
   cada par, no el parecido con la calibración de TACO. Es la misma lección que el `--poses gt`
   del piloto local, ahora medida en 40 frames y con tres cámaras.
3. **La reconstrucción multivista de DA3 está distorsionada por dentro.** Si su constelación
   fuese una copia a escala de la real, los tres `|t_est|/|t_gt|` serían iguales; valen
   **1.229 / 1.022 / 0.912**, un 35 % de dispersión. No existe una escala global que arregle las
   tres a la vez, así que las nubes de distintas vistas no registran entre sí en la ego.

⚠ **Lo que SÍ mejora con 3 vistas es la profundidad**: sesgo −11.2 → −2.2 cm, MAE 11.3 → 6.2 cm,
mapa de control 18.7 → 6.8 (mediana 13.8 → 5.0). Pero **no es atribuible a la principal**: dentro
de la máscara la 22139905 mete ~110 k puntos (0.326 × 338 k) contra los ~58 k de la principal, o
sea que la depth medida ahí es sobre todo suya. Y la forma empeora (AbsRel 0.039 → 0.059,
δ1.25 0.986 → 0.963). Además `s_metric = 1/mediana(tscale)` cambia entre setups (1.018 vs 0.978)
y en bench3 esa mediana se toma sobre tres escalas que no coinciden. **No escribir "la multivista
mejora el mapa de control" sin este matiz.**

**`--ref ego` DESCARTADO** (probado en los mismos 40 ejemplos, 1112 s): poner la ego void como
referencia de DA3 empeora todo. Con 1 vista, dentro de la máscara 0.833 → **0.692**, IoU 0.694 →
0.632, sesgo −11.2 → −14.9 cm, control 18.7 → **23.1**. Con 3 vistas, `inside_main` 0.834 →
0.701 y fx 1.064 → 1.165. La referencia se queda en la exo principal.

⚠ **Solo 25 de los 40 json de bench3 tienen `footprint.views`**: 15 frames conservan el json de
la primera tanda. Comprobar `grep '\[fail' bench3_views.out` antes de dar por buena la n.

### `--lift`: separar cuántas vistas VE DA3 de cuántas se LEVANTAN (08/09/2026)

Es el experimento decisivo que falta, y sale de los tres hechos de arriba: si las vistas extra
colocan mal pero la principal es inmune, hay que probar a usarlas **solo para estimar**.

- `denseDA3_taco.py --lift all|first|auto` (def. `all`, el comportamiento de siempre):
  - **`first`**: DA3 ve las N vistas, pero la nube se levanta SOLO de la principal. Responde
    exactamente a la pregunta del director: ¿las vistas extra mejoran la reconstrucción del par
    (exo principal, ego)? Si `bench3lift1` mejora el sesgo/control de `bench1` manteniendo
    `inside ≈ 0.83`, la multivista sirve y así es como se usa.
  - **`auto`** (+`--lift-min-inside`, def. 0.5): descarta las vistas cuya huella no encaje con la
    silueta ego. **Es legal**: la silueta ego es una de las cuatro entradas de la tarea. Es la
    versión débil (selección, no alineado) de la idea que quedó aparcada.
  - El json guarda `lift` y `lift_info` (fracción por vista y vistas conservadas); `eval_depthctrl`
    trae columnas `lift` y `nlift`.
- `bench_pilot.sh`: variable **`LIFT=`**. Verificado en local que con 1 vista no cambia nada
  (f10 validada: 4.09°/2.70°/92.7 %/0.816, idénticos).

**Receta (servidor), ~10 min por setup (bench3 tardó 614 s en 40 ejemplos):**
```bash
# subir denseDA3_taco.py eval_depthctrl.py bench_pilot.sh bench_views.py y quitarles el CRLF
LIFT=first SETUPS=bench3lift1 nohup ./bench_pilot.sh 22139908 taco_out/examples_pilot10.txt $PWD/taco_out_22139908_d20231020 22070938 22139905 > bench3lift1.out 2>&1 &
LIFT=auto  SETUPS=bench3auto  nohup ./bench_pilot.sh 22139908 taco_out/examples_pilot10.txt $PWD/taco_out_22139908_d20231020 22070938 22139905 > bench3auto.out 2>&1 &
# el resumen de cada lote lo escribe ya bench_pilot.sh; esta pasada es la COMPARATIVA.
# ⚠ TACO_OUT es obligatorio a mano: sin el mira taco_out y salen 160 "[skip] faltan ficheros"
TACO_OUT=$PWD/taco_out_22139908_d20231020 "$TACO_PY_DA3" eval_depthctrl.py --examples taco_out/examples_pilot10.txt --frames 15 45 75 105 --setups bench1 bench3 bench3lift1 bench3auto
```
**Criterio de decisión, fijado ANTES de ver los números:** el método se queda con la variante que
mantenga `inside_main ≥ 0.83` y baje `ctrl_mae` respecto a `bench1`. Si ninguna lo consigue, la
multivista no entra en el método (se reporta como ablación) y el siguiente paso es el alineado
guiado por la silueta.

### CERRADO: el método levanta de UNA vista y estima con VARIAS (`--lift first`, 08/09/2026)

**n=40 pareado** (los cuatro setups sobre los mismos 40 ejemplos; se relanzaron en serie los frames
que habían muerto por lanzar dos lotes a la vez en la misma GPU). Cámara 22139908 + 22070938 +
22139905, día 20231020, poses estimadas, `ref=exo`.
TSV `taco_out_22139908_d20231020/eval_depthctrl_bench1_bench3_bench3lift1_bench3auto.tsv`.

| métrica | `bench1` 1 vista | `bench3` levanta de 3 | **`bench3lift1` levanta de 1** | `bench3auto` filtro silueta |
|---|---:|---:|---:|---:|
| dentro de la máscara | 0.833 | 0.230 | **0.849** | 0.810 |
| IoU huella solidificada | **0.694** | 0.402 | 0.666 | 0.648 |
| cobertura directa | 0.519 | 0.654 | 0.546 | 0.597 |
| AbsRel (forma) | 0.039 | 0.059 | **0.028** | 0.037 |
| δ1.25 | 0.986 | 0.963 | **0.998** | 0.991 |
| RMSE-log | 0.054 | 0.086 | **0.039** | 0.051 |
| sesgo | −11.2 cm | −2.2 cm | **+1.5 cm** | 0.0 cm |
| MAE | 11.3 cm | 6.2 cm | **5.0 cm** | 5.2 cm |
| **ctrl_mae** (0-255) | 18.73 | 6.81 | **5.45** | 5.56 |
| pose vs GT: rot / tdir / escala | 3.16 / 3.25 / 0.982 | 3.72 / 5.68 / 1.229 | 3.72 / 5.68 / 1.229 | ídem |

**El método queda fijado: DA3 sobre `[exo₁…exoₙ, ego void]` con la exo principal de referencia, y la
nube se levanta SOLO de la exo principal.** Con 3 vistas y `--lift first` gana en todo menos en la
IoU de la huella (0.666 vs 0.694, −0.028) mientras el mapa de control mejora **3.4×** (18.73 → 5.45)
y la forma un 28 % (AbsRel 0.039 → 0.028). El sesgo pasa de −11.2 cm a +1.5 cm.

Tres cosas que salen de esta tabla y valen para la memoria:

1. **Multivista para ESTIMAR, monovista para LEVANTAR.** Las vistas extra mejoran la reconstrucción
   del par (exo principal, ego) — profundidad, escala y forma — pero sus nubes no registran con la
   principal y hay que descartarlas. `bench3` y `bench3lift1` son **la misma pasada de DA3**: solo
   cambia de qué vistas se levanta, y la fracción dentro de la máscara va de 0.230 a 0.849.
2. **El error de pose frente a la calibración de TACO no predice nada.** Los tres setups de 3 vistas
   comparten pose (rot 3.72°, tdir 5.68°, escala 1.229), **peor** que la de 1 vista (3.16 / 3.25 /
   0.982), y aun así colocan mejor y estiman mejor la profundidad. Lo que importa es la coherencia
   interna entre la depth y la pose, no el parecido con la GT. Tercera vez que aparece (con el
   `--poses gt` local y con la 22070938 del piloto).
3. **El filtro por silueta no es la solución.** `bench3auto` conserva **1.2 vistas de media** — o sea
   que casi siempre acaba quedándose solo con la principal — y cuando conserva una segunda empeora
   (0.810 vs 0.849). El criterio de silueta como **selector** no aporta; si se retoma tendría que
   ser como **alineador** (mover la nube), no como filtro.

**Pendiente de decidir**: si 2 vistas bastan o si más de 3 siguen mejorando. No es necesario para
cerrar el método, es una curva bonita para el capítulo 5 (`SETUPS=bench2lift1 CAMS=<una>`).

### Inpainting del método (08-09/09/2026): el prior SÍ, el mapa de control NO — y por qué

Lote `SETUP=bench3lift1 SOURCES=bench3lift1 LIFT=first CAMS="22070938 22139905" GEOM_FROM=<mismo
árbol>`. Etapa 1 por **`[done+geom]` en los 40** (no repitió DA3, copió máscara/void del
`meshdepth`), **36 min** en total. Log `batch_cnet_22139908_20260908_085909.log`.

**PROTOCOLO r256 + PAD 20, n=40 pareado, los mismos 40 ejemplos en las dos tablas.**
TSV: `eval_cnet_r256_bench3lift1_22139908.tsv` (método) y `eval_cnet_r256_meshdepth_pilot10.tsv`
(malla + oracle, medido a mano después).

| s | variante | prior | control | LPIPS↓ | DISTS↓ | PSNR↑ | SSIM↑ | CLIP↑ |
|---|---|---|---|---:|---:|---:|---:|---:|
| 0.6 | void | — | — | 0.531 | 0.335 | 9.28 | 0.429 | 0.838 |
| 0.6 | base (método) | estimado | — | 0.371 | 0.215 | 16.23 | 0.763 | 0.879 |
| 0.6 | base (malla) | raycast | — | **0.354** | 0.208 | 16.58 | 0.776 | 0.886 |
| 0.6 | cnet_bench3lift1 | estimado | proyectado | 0.384 | 0.218 | 15.78 | 0.759 | 0.895 |
| 0.6 | cnet_mesh | raycast | malla | 0.362 | 0.207 | 16.35 | 0.775 | 0.900 |
| 0.6 | **cnet_da3 (oracle)** | raycast | **con fuga** | **0.326** | **0.196** | **17.06** | **0.792** | **0.908** |
| 0.9 | void | — | — | 0.490 | 0.299 | 10.05 | 0.493 | 0.851 |
| 0.9 | base (método) | estimado | — | 0.345 | 0.205 | 17.81 | 0.777 | 0.887 |
| 0.9 | base (malla) | raycast | — | **0.326** | 0.202 | 18.25 | 0.790 | 0.896 |
| 0.9 | cnet_bench3lift1 | estimado | proyectado | 0.379 | 0.215 | 16.33 | 0.758 | 0.898 |
| 0.9 | cnet_mesh | raycast | malla | 0.375 | 0.216 | 16.47 | 0.764 | 0.888 |
| 0.9 | **cnet_da3 (oracle)** | raycast | **con fuga** | **0.286** | **0.191** | **18.57** | **0.806** | **0.905** |

**Control de que las dos tablas son comparables:** el `void` sale **idéntico** en las dos
(0.531 · 0.335 · 9.28 y 0.490 · 0.299 · 10.05). Mismos ejemplos, misma región. ✔

1. **El prior legal FUNCIONA y cuesta poco.** `void`→`base` del método: 0.531→**0.371** (s0.6) y
   0.490→**0.345** (s0.9). El prior de malla llega a 0.354 / 0.326, así que **pasar a la cadena
   legal cuesta 0.017-0.019 de LPIPS y conserva el 88-90 % de lo que aporta el prior**. Esa es la
   cifra que el cap. 5 necesita, y es una buena noticia: el prior es la aportación dominante
   (0.160 de 0.177) y sobrevive casi entera sin malla, sin calibración y sin `Object_Poses`.
   ⚠ Comparar con el 05/09: `estimated` (DA3 anclado con la pose GT + calibración GT) vs `raycast`
   daba ≤0.003. O sea que **quitar el anclaje y la calibración cuesta ~0.017**, seis veces más que
   cambiar de fuente de profundidad manteniendo la geometría GT. Las n no coinciden (704 vs 40):
   citarlo como orden de magnitud, no como medida.
2. **El mapa de control del método NO añade y a s0.9 perjudica**: 0.384 vs su propio base 0.371
   (s0.6) y 0.379 vs 0.345 (s0.9). Misma forma que `cnet_mesh` (0.375 vs 0.326 a s0.9).
   Se repite en las tres regiones medidas (crop nativo, r256, object).
3. **Solo el oracle mejora, y por mucho** (0.326 / 0.286). ⇒ **el resultado del cap. 5 "condicionar
   por profundidad aporta" descansa ENTERO sobre `cnet_da3`, que tiene la fuga.** Con el mapa legal,
   sobre estos 40, no aporta. Hay que reescribir la contribución 3 con esto delante.
4. **CLIP vuelve a discrepar**: `cnet_bench3lift1` tiene el mejor CLIP de las no-oracle a s0.9
   (0.898 vs 0.887 de su base) mientras pierde las otras cuatro. Cuarta instancia del desacuerdo
   entre familias de métricas.

#### CAUSA ENCONTRADA (09/09/2026): al mapa compuesto se le aplasta el rango dinámico

Medido en la seq validada f10, histograma del **gris que ve el ControlNet** (0-255):

| mapa | p1 | p50 | p99 | std |
|---|---:|---:|---:|---:|
| `da3` (oracle) | 9 | 105 | 239 | 65.6 |
| **`bench_est` (método, compuesto)** | **153** | **188** | **248** | **28.4** |
| `robbench_est` (compuesto, norm. p1-p99) | 0 | 94 | 255 | 75.9 |
| `priorbench_est` (DA3 sobre el prior) | 10 | 104 | 239 | 65.0 |

La escena que DA3 estima del **void** tiene cola: p50 1.10 m, **p99 1.49 m, max 3.17 m**. Como
`make_depth_control` normaliza con **min-max**, ese 1 % más lejano se come el 60 % del rango y todo
lo relevante queda entre 153 y 248: **el ControlNet recibe una imagen casi plana**. No es que el
mapa esté mal — `ctrl_mae` 5.45/255 decía que se parece mucho al GT — es que **se le va el
contraste al pasarlo a gris**. El oracle no lo sufre porque es una sola pasada de DA3 sobre una
imagen ego completa y su rango está bien repartido.

**Dos arreglos implementados, los dos legales y baratos** (`make_depth_control.py`):
- **`--source prior<setup>`**: DA3 sobre el **prior ego** (`ego_<F>_<obj>_<setup>_prior.png`), el
  lienzo con el objeto ya repintado desde la exo. Da un mapa full-frame **de una sola pasada**,
  como el oracle, pero sin haber visto nunca el objeto real. Su histograma sale **clavado al del
  oracle** (10/104/239 vs 9/105/239). Es el candidato fuerte.
- **`--source rob<fuente>`**: la misma fuente con **normalización robusta p1-p99** en vez de
  min-max. Aísla "¿era solo el rango?" de "¿era componer en vez de una pasada?".
  ⚠ La normalización por defecto **no cambia**: los mapas `da3`/`mesh`/`meshfull` del cap. 5 salen
  idénticos. `rob` es opt-in y viaja en el nombre de la fuente (`cnet_robbench3lift1`).

**Siguiente lote (pendiente de lanzar, ~1 h 45; `seed=1024` fijo, así que `base` sale idéntico y es
comparable con la tabla de arriba):**
```bash
TACO_OUT=$PWD/taco_out_22139908_d20231020 CAM=22139908 EX=taco_out/examples_pilot10.txt SETUP=bench3lift1 SOURCES="priorbench3lift1 robbench3lift1" LIFT=first CAMS="22070938 22139905" GEOM_FROM=$PWD/taco_out_22139908_d20231020 nohup ./batch_cnet_full.sh > bench3lift1_fix.out 2>&1 &
```
Decide entre tres finales: (a) el mapa legal funciona con el arreglo ⇒ el método conserva el
ControlNet; (b) funciona solo `prior*` ⇒ el mapa de control se construye de una pasada sobre el
prior y eso es el método; (c) ninguno mejora a `base` ⇒ **el ControlNet sale del método** y el cap.
5 lo reporta como resultado negativo con el oracle como cota superior.

**Cautelas de n=40:** 10 secuencias (6 `(brush, roller, plate)`, 4 `(cut, knife, bowl)`), un día y
una cámara. Sirve para decidir el diseño; las cifras del capítulo tienen que salir de un lote
grande.

### Los dos arreglos del mapa de control, MEDIDOS (09/09/2026): ninguno supera a `base`

Lote `SOURCES="priorbench3lift1 robbench3lift1"` sobre los mismos 40, r256 + PAD 20.
⚠ La etapa 1 **no** salió por `[done+geom]` sino por el camino completo: la condición de reanudación
exige que existan los `depthctrl_` de **todas** las fuentes pedidas, y las dos eran nuevas. Rehízo
DA3 (determinista, prior idéntico) y `geom_copy()` se llamó igual, así que la región medida no
cambia. `base` sale en 0.371 / 0.344, a 0.001 del lote anterior (ruido de redondeo del pareado).

**LPIPS, todas las fuentes de control contra `base`:**

| mapa de control | s0.6 | s0.9 | DISTS s0.6 | CLIP s0.6 |
|---|---:|---:|---:|---:|
| **`base` (sin ControlNet)** | **0.371** | **0.344** | 0.216 | 0.878 |
| `prior*` (DA3 sobre el prior ego) | 0.375 | 0.367 | **0.214** | **0.895** |
| `bench3lift1` (compuesto, 08/09) | 0.384 | 0.379 | 0.218 | 0.895 |
| `rob*` (compuesto, norm. p1-p99) | 0.383 | 0.383 | 0.220 | 0.893 |
| *`da3` oracle (con fuga)* | *0.326* | *0.286* | *0.196* | *0.908* |

1. **El rango dinámico NO era la causa.** `rob*` sale en 0.383 / 0.383, igual que el compuesto sin
   arreglar (0.384 / 0.379), pese a que su histograma pasa de p1=153 a p1=0. Hipótesis del
   09/09 **descartada por medida**; el aplastamiento existía pero no era lo que dolía.
2. **`prior*` es el mejor mapa legal y empata con `base` a s0.6** (0.375 vs 0.371; gana DISTS
   0.214 vs 0.216 y CLIP 0.895 vs 0.878), pero **a s0.9 sigue 0.023 por detrás** (0.367 vs 0.344).
   Ya no perjudica como el compuesto, pero tampoco aporta.
3. **Ningún mapa construido solo con entradas del benchmark supera a no condicionar.** El oracle sí,
   y por mucho (0.326 / 0.286). ⇒ lo que separa al oracle no es el formato ni la normalización:
   es la **exactitud** de la profundidad ego del objeto.
4. El patrón por familias de métricas se repite: las variantes con ControlNet ganan CLIP siempre y
   DISTS a veces, y pierden LPIPS/PSNR/SSIM. Quinta instancia del desacuerdo.

**LO QUE FALTA PROBAR ANTES DE DECLARARLO NEGATIVO: el PESO del ControlNet.**
`controlnet_conditioning_scale=0.7` y `control_guidance_end=0.7` están **fijos desde que el mapa
era el oracle**, y nunca se han tocado. Con un mapa exacto conviene mandar fuerte; con uno
aproximado (sesgo +1.5 cm, 85 % de los puntos dentro de la máscara) ese peso **obliga** al generador
a seguir una geometría ligeramente desviada, y eso encaja con que el daño crezca justo a s0.9,
donde el condicionamiento pesa más. Un peso bajo debería dejar que la profundidad **informe** el
relieve del objeto sin dictarlo, que es exactamente lo que Luis quiere del control depth.

**Implementado (09/09/2026):** `cnet_tag()` en `test_cnet_depth.py` y `batch_cnet_depth.py` mete el
peso en el NOMBRE del resultado cuando no es 0.7 (`ctrl<fuente>c<peso>[e<fin>]`).
⚠ Con 0.7 el nombre **no cambia**: nada de lo ya generado se pisa ni hay que remedir. Y como
`eval_cnet.py` construye la ruta con `ctrl{variante sin 'cnet_'}`, la variante nueva se mide sola
pasando `--variants cnet_<fuente>c<peso>`. Cero plumbing.

**Receta (solo etapas 3 y 5; los artefactos y el mapa `priorbench3lift1` ya existen), ~25 min por peso:**
```bash
cd $PWD; export TACO_OUT=$PWD/taco_out_22139908_d20231020
for W in 0.4 0.2; do
  "$TACO_PY_TFM" batch_cnet_depth.py --examples taco_out/examples_pilot10.txt --frames 15 45 75 105       --strengths 0.6 0.9 --sources priorbench3lift1 --setup bench3lift1 --cam 22139908 --cnet $W
done
"$TACO_PY_TFM" eval_cnet.py --examples taco_out/examples_pilot10.txt --frames 15 45 75 105     --region crop --resize 256 --cam 22139908 --setup bench3lift1     --variants void base cnet_priorbench3lift1 cnet_priorbench3lift1c0.4 cnet_priorbench3lift1c0.2     --out $TACO_OUT/eval_cnet_r256_cnetscale_22139908.tsv
```
Si con peso bajo `cnet_prior*` baja de `base` en los dos strengths, el ControlNet se queda en el
método con ese peso (y hay que declarar que el peso se eligió en un piloto de 40, no en el conjunto
de evaluación). Si no, **el ControlNet sale del método** y el cap. 5 lo reporta como resultado
negativo con el oracle como cota superior: *la profundidad ayuda solo si es exacta; la que se puede
estimar desde las entradas del benchmark no basta.* Es un resultado publicable y honesto.

### ERA EL PESO: con `--cnet 0.2` el mapa legal SÍ aporta (09/09/2026)

`batch_cnet_depth.py --sources priorbench3lift1 --cnet 0.4 / 0.2` sobre los mismos 40, r256 + PAD 20.
Solo etapas 3 y 5 (los artefactos y el mapa ya existían), ~25 min por peso.
TSV `taco_out_22139908_d20231020/eval_cnet_r256_cnetscale_22139908.tsv`.

| s | variante | PSNR↑ | SSIM↑ | LPIPS↓ | DISTS↓ | CLIP↑ |
|---|---|---:|---:|---:|---:|---:|
| 0.6 | void | 9.28 | 0.429 | 0.531 | 0.335 | 0.838 |
| 0.6 | base (sin ControlNet) | 16.23 | 0.763 | 0.371 | 0.216 | 0.878 |
| 0.6 | cnet peso 0.7 | 15.95 | 0.760 | 0.375 | 0.214 | 0.895 |
| 0.6 | cnet peso 0.4 | 16.07 | 0.766 | 0.370 | 0.211 | **0.900** |
| 0.6 | **cnet peso 0.2** | **16.24** | **0.770** | **0.362** | **0.211** | 0.896 |
| 0.9 | void | 10.05 | 0.493 | 0.490 | 0.299 | 0.851 |
| 0.9 | **base (sin ControlNet)** | **17.82** | **0.777** | **0.344** | 0.205 | 0.887 |
| 0.9 | cnet peso 0.7 | 16.68 | 0.763 | 0.367 | 0.212 | 0.902 |
| 0.9 | cnet peso 0.4 | 16.96 | 0.769 | 0.351 | 0.204 | 0.901 |
| 0.9 | cnet peso 0.2 | 17.30 | 0.771 | 0.347 | **0.203** | **0.908** |

1. **A s0.6, `cnet` con peso 0.2 gana a `base` en LAS CINCO métricas** (LPIPS 0.362 vs 0.371,
   SSIM 0.770 vs 0.763, DISTS 0.211 vs 0.216, CLIP 0.896 vs 0.878, PSNR empate 16.24 vs 16.23).
   **Es la primera vez que un mapa de control construido SOLO con entradas del benchmark aporta.**
2. **La tendencia es monótona en los dos strengths y en todas las métricas**: 0.7 → 0.4 → 0.2 mejora
   LPIPS de 0.375 → 0.370 → 0.362 (s0.6) y de 0.367 → 0.351 → 0.347 (s0.9). No es un punto suelto:
   son tres pesos y dos strengths moviéndose en el mismo sentido. **El peso 0.7 heredado del oracle
   era la causa**, no el formato ni la normalización (que ya se descartaron por medida).
3. **A s0.9 todavía NO gana** en LPIPS/PSNR/SSIM (0.347 vs 0.344), aunque sí en DISTS y CLIP.
   Coherente con la mecánica: a strength alto el condicionamiento pesa más, así que un mapa
   aproximado necesita un peso aún menor.
4. **El mínimo no está acotado**: 0.2 es el extremo probado y sigue siendo el mejor. Falta 0.1.
5. Tamaño del efecto, para no exagerarlo: la mejora de `base` a `cnet` 0.2 a s0.6 es **0.009** de
   LPIPS, frente a los **0.160** que aporta el prior. El condicionamiento por profundidad legal vale
   ~6 % de lo que vale el prior. Real, medible y en la dirección correcta, pero secundario.

⚠⚠ **El peso se ha elegido mirando el MISMO conjunto en el que se mide.** Con n=40 y tres pesos eso
es selección sobre el conjunto de evaluación, y hay que declararlo o, mejor, **fijar el peso aquí y
validarlo en un lote grande e independiente**. Es lo que se hará en el lote definitivo.

**Siguiente paso inmediato (~25 min): cerrar el peso con 0.1.**
```bash
export TACO_OUT=$PWD/taco_out_22139908_d20231020
"$TACO_PY_TFM" batch_cnet_depth.py --examples taco_out/examples_pilot10.txt --frames 15 45 75 105 --strengths 0.6 0.9 --sources priorbench3lift1 --setup bench3lift1 --cam 22139908 --cnet 0.1
"$TACO_PY_TFM" eval_cnet.py --examples taco_out/examples_pilot10.txt --frames 15 45 75 105 --region crop --resize 256 --cam 22139908 --setup bench3lift1 --variants void base cnet_priorbench3lift1c0.4 cnet_priorbench3lift1c0.2 cnet_priorbench3lift1c0.1 --out $TACO_OUT/eval_cnet_r256_cnetscale_22139908.tsv
```
Si 0.1 empeora respecto a 0.2, el mínimo queda acotado entre 0.1 y 0.4 y se fija **0.2**. Si sigue
mejorando, probar 0.05 antes de cerrar. Con el peso fijado, el método queda completo:
**DA3 multivista → nube levantada de la exo principal → prior RGB + mapa de control de una pasada
sobre ese prior → SDXL con IP-Adapter y ControlNet-depth a peso bajo.**

### PESO CERRADO EN 0.2 (09/09/2026): la curva se aplana en 0.1-0.2

Cuarto peso medido sobre los mismos 40. **LPIPS del barrido completo:**

| peso del ControlNet | s0.6 | s0.9 |
|---|---:|---:|
| sin ControlNet (`base`) | 0.371 | **0.344** |
| 0.7 (el heredado del oracle) | 0.375 | 0.367 |
| 0.4 | 0.370 | 0.351 |
| **0.2** | **0.362** | 0.347 |
| 0.1 | 0.363 | **0.344** |

**Las dos curvas tienen forma distinta, y esa es la lectura fina:**

- **A s0.6 la curva es en U con mínimo por DEBAJO de `base`**: 0.375 → 0.370 → **0.362** → 0.363.
  El condicionamiento por profundidad **aporta de verdad**, y su óptimo está en torno a 0.2.
  Con ese peso gana a `base` en las cinco métricas (PSNR 16.24 vs 16.23, SSIM 0.770 vs 0.763,
  LPIPS 0.362 vs 0.371, DISTS 0.211 vs 0.216, CLIP 0.896 vs 0.878).
- **A s0.9 la curva es monótona y CONVERGE a `base`**: 0.367 → 0.351 → 0.347 → 0.344, que es
  exactamente el valor de `base`. Peso 0 sería `base` por definición, así que **a strength alto el
  ControlNet nunca ayuda: lo mejor que consigue es dejar de estorbar.** Sí gana DISTS (0.203 vs
  0.205) y CLIP (0.905 vs 0.887) en todo el rango, y pierde PSNR/SSIM.
  Mecánicamente coherente: a s0.9 el lienzo inicial se destruye más y el condicionamiento manda,
  así que una profundidad ligeramente desviada tiene más palanca para hacer daño.
- Que la curva **converja al valor de `base` cuando el peso tiende a 0** es un buen control de
  cordura del montaje entero: dice que la única diferencia entre las variantes es el ControlNet.

**DECISIÓN: peso 0.2.** Entre 0.1 y 0.2 no hay diferencia real (0.362 vs 0.363 a s0.6, 0.347 vs
0.344 a s0.9), así que **lo defendible es "la meseta está en 0.1-0.2 y se fija 0.2"**, no un óptimo
exacto. Eso además desactiva en parte la objeción de haber elegido el peso sobre el conjunto de
medida: no es un valor de filo de cuchillo, es una meseta ancha.
⚠ Aun así hay que **declarar que el peso se fijó en un piloto de 40 ejemplos** y validarlo en el
lote grande, que es independiente en secuencias.

**Implementado:** `batch_cnet_full.sh` acepta **`CNET=`**, que va a `batch_cnet_depth.py --cnet` y,
lo importante, **también al nombre de la variante que mide la etapa 5** (`CSUF`), porque el peso
viaja en el nombre del resultado cuando no es 0.7. Sin eso la etapa 5 buscaría `cnet_<fuente>` y
mediría un fichero que no existe.

### EL MÉTODO, COMPLETO (09/09/2026)

```
DA3 sobre [exo₁…exoₙ, ego void], referencia = exo principal
  → profundidad + pose relativa + intrínsecas, todo estimado
  → nube levantada SOLO de la exo principal (--lift first), z-buffer
  → prior RGB en la ego  +  mapa de control = DA3 sobre ese prior (una sola pasada)
  → SDXL inpainting + IP-Adapter (recorte de referencia exo) + ControlNet-depth a peso 0.2
```
Sin malla, sin calibración, sin `Object_Poses`. La máscara ego y el recorte de referencia salen de
la construcción del dataset, igual que en el benchmark.

**Aportación medida, n=40, s0.6, LPIPS:** void 0.531 → prior 0.371 (**0.160**) → +control 0.362
(**0.009**). El prior es el 95 % de la mejora; el condicionamiento por profundidad, el 5 %.

**Lote definitivo (LANZADO el 11/09; resultados en la seccion siguiente), 18 h 19 m:**
```bash
TACO_OUT=$PWD/taco_out_metodo_22139908_d20231020 CAM=22139908 EX=taco_out/examples_cam2.txt SETUP=bench3lift1 SOURCES=priorbench3lift1 LIFT=first CAMS="22070938 22139905" CNET=0.2 nohup ./batch_cnet_full.sh > metodo_full.out 2>&1 &
```
⚠ Decisiones a tomar antes de lanzarlo:
1. **Árbol NUEVO** (no `GEOM_FROM`): así el `cond` del IP-Adapter se regenera desde la silueta
   (`project_mesh --cond-from mesh`, ya es el defecto) en vez de la anotación, que no es entrada
   del benchmark. El precio es que la región medida ya no es idéntica a la de los lotes viejos, así
   que **las cifras del método no se comparan directamente con las tablas del oracle**: para eso
   está el piloto de 40, que sí es pareado.
2. La etapa 1 tiene que correr `denseDA3` de verdad (~15 s/frame) más el DA3 del mapa `prior*`
   (otros ~15 s), sobre 704 ejemplos: cuenta unas 6 h solo de etapa 1.
3. `SOURCES=priorbench3lift1` deja **una** fuente de control ⇒ etapa 3 corta, como en los lotes de
   `SOURCES=da3`.

### EL LOTE DEL MÉTODO, n=704 (12/09/2026) — las cifras del capítulo 5

Árbol nuevo `taco_out_metodo_22139908_d20231020`, cámara 22139908 + 22070938 + 22139905, día
20231020, las mismas 176 seqs, `SETUP=bench3lift1 SOURCES=priorbench3lift1 LIFT=first CNET=0.2`.
**18 h 19 m**, 1408 imágenes, 46 s/imagen. La etapa 5 midió `cnet_priorbench3lift1c0.2` (con el
`c0.2`: el `CSUF` funcionó). TSV `eval_cnet_r256_bench3lift1_22139908.tsv` y
`eval_cnet_object_bench3lift1_22139908.tsv`.

**n=704 pareado, r256 + PAD 20 + DISTS** (el protocolo):

| s | variante | PSNR↑ | SSIM↑ | LPIPS↓ | DISTS↓ | CLIP↑ |
|---|---|---:|---:|---:|---:|---:|
| 0.6 | void | 11.64 | 0.545 | 0.416 | 0.271 | 0.861 |
| 0.6 | base (prior del método) | 17.27 | **0.760** | 0.281 | 0.185 | 0.891 |
| 0.6 | **cnet peso 0.2** | 17.27 | 0.759 | **0.276** | **0.179** | **0.913** |
| 0.9 | void | 13.50 | 0.618 | 0.363 | 0.238 | 0.875 |
| 0.9 | base (prior del método) | **18.29** | **0.769** | 0.274 | 0.183 | 0.892 |
| 0.9 | **cnet peso 0.2** | 17.96 | 0.763 | **0.269** | **0.178** | **0.914** |

#### ⚠⚠ LO IMPORTANTE: el árbol nuevo SÍ es comparable con las tablas del oracle

Yo había avisado de lo contrario (el `cond` del IP-Adapter se regenera desde la silueta en vez de
la anotación, así que la región medida podía cambiar). **El `void` dice que no cambia**: sale en
11.64 / 0.545 / **0.416** / **0.271** / 0.861 contra 11.68 / 0.547 / **0.416** / **0.271** / 0.864
del árbol viejo de la misma cámara. LPIPS y DISTS coinciden a tres decimales; las discrepancias
máximas son 0.04 dB de PSNR, 0.002 de SSIM y 0.003 de CLIP. Tiene sentido: la máscara ego y por
tanto la región de medida salen de la malla en los dos árboles, y lo único que cambia es el recorte
de referencia que ve el IP-Adapter.
⇒ **Se pueden poner en la misma tabla el método y el oracle**, declarando que el control (`void`)
coincide y que **diferencias por debajo de ~0.005 no se pueden atribuir** (es el orden de la
discrepancia residual entre árboles).

#### Comparación con las tablas viejas de esta misma cámara (n=704 las dos)

| s | | prior raycast (malla) | **prior del método (legal)** | coste de la legalidad |
|---|---|---:|---:|---:|
| 0.6 | base | 0.272 | **0.281** | 0.009 |
| 0.9 | base | 0.269 | **0.274** | 0.005 |

| s | | aporta el prior | aporta la profundidad | |
|---|---|---:|---:|---|
| 0.6 | raycast + oracle (con fuga) | 0.144 | 0.026 | 0.416→0.272→0.246 |
| 0.6 | **método (todo legal)** | **0.135** | **0.005** | 0.416→0.281→0.276 |
| 0.9 | raycast + oracle (con fuga) | 0.094 | 0.043 | 0.363→0.269→0.226 |
| 0.9 | **método (todo legal)** | **0.089** | **0.005** | 0.363→0.274→0.269 |

1. **La cadena legal conserva el 94-95 % de lo que aporta el prior** (0.135/0.144 y 0.089/0.094) y
   cuesta 0.009 / 0.005 de LPIPS. Es la cifra central del capítulo: **quitar la malla, la
   calibración de TACO y `Object_Poses` sale casi gratis.**
   ⚠ **Corrige al piloto**: con n=40 el coste salía 0.017-0.019. Los 40 eran 10 secuencias
   (6 `(brush, roller, plate)`, 4 `(cut, knife, bowl)`); manda el n=704.
2. **El condicionamiento por profundidad legal aporta 0.005 en LOS DOS strengths.**
   ⚠ **Corrige al piloto otra vez**: allí a s0.9 empataba o perdía (0.347 vs 0.344). Con 704
   ejemplos gana también a s0.9. La contribución 3 se redacta ya como «ayuda en los dos
   strengths», no como «solo a strength bajo».
3. **El peso 0.2 se confirmó sobre el conjunto grande.** Se fijó mirando 40 ejemplos y aquí gana
   sobre 704 sin haberse tocado.
   ⚠ **CORREGIDO (12/09/2026): NO es fuera de muestra.** `examples_pilot10.txt` es `head -10` de
   `examples_cam2.txt`, y el lote del método se lanzó con `examples_cam2.txt`: **los 40 del piloto
   están DENTRO de los 704** (el 6 %). Lo defendible es "fijado en un piloto de 40 y confirmado sobre
   los 704", **nunca** "validado en un conjunto independiente". La meseta ancha 0.1-0.2 sigue
   quitándole peso a la objeción.
4. **La profundidad estimada rinde el 19 % (s0.6) y el 12 % (s0.9) de lo que rinde la exacta**
   (0.005 frente a 0.026 y 0.043). Esa es la forma honesta de reportar el oracle: no como un
   resultado del método sino como la cota que dice cuánto habría si la profundidad ego fuese buena.
5. **Tamaño relativo dentro del método**: prior 0.135, profundidad 0.005 ⇒ el prior es el **96 %**
   de la mejora a s0.6 y el **95 %** a s0.9. Coherente con el 95 % del piloto.
6. **CLIP es la excepción y es llamativa**: el cnet legal da 0.913 / 0.914, prácticamente el mismo
   salto sobre su base (+0.022) que el oracle sobre la suya (+0.019), y **por encima del `base` de
   malla** (0.898). O sea que en la métrica semántica el mapa estimado vale tanto como el exacto;
   es en las de estructura donde se queda corto. Dato para el 5.5.

#### Qué métricas gana y cuáles no (protocolo, n=704)

`cnet` peso 0.2 contra su `base`: gana **LPIPS, DISTS y CLIP en los dos strengths**; PSNR empata a
s0.6 (17.27 vs 17.27) y pierde a s0.9 (17.96 vs 18.29); SSIM empata a s0.6 (−0.001) y pierde a s0.9
(0.763 vs 0.769).
⚠ **No repetir el «gana las cinco» del piloto**: eso era n=40. Con n=704 y el protocolo son tres de
cinco, y las dos que pierde son las de píxel. **Sexta instancia** del desacuerdo entre familias de
métricas (con la tabla 5 de Ego-Exo4D, el caso adverso de la 21218078, las dos variantes del prior
del 05/09 y los barridos del peso).

**Región `object`** (la estricta, mismo lote): void 0.789 → base 0.565 → cnet **0.551** (s0.6) y
0.719 → 0.554 → **0.539** (s0.9). Mismo signo y algo más de margen para el cnet (0.014-0.015), que
es lo esperable midiendo solo sobre el objeto. Ahí sí gana SSIM a s0.6 (0.581 vs 0.576).

**Los contrastes (hechos, ver la seccion siguiente).** La diferencia `cnet` − `base` es 0.005 sobre n=704 y hay
que decir si es significativa antes de escribirla. `stats_cap5.py` ya empareja sola cualquier
variante `cnet_*` con nombre nuevo contra `base` y contra `void` (parche del 12/09/2026: la lista
fija de pares no podía contener el peso en el nombre).
```bash
"$TACO_PY_DA3" stats_cap5.py --tsv taco_out_metodo_22139908_d20231020/eval_cnet_r256_bench3lift1_22139908.tsv     --out taco_out_metodo_22139908_d20231020/stats_metodo_22139908.txt
```

### CONTRASTES DEL MÉTODO (12/09/2026) — `stats_metodo_22139908.txt`

Wilcoxon pareado + Holm, d_z y tasa de victorias sobre el TSV del lote del método (n=704 ejemplo,
n=176 secuencia). **Positivo = gana la primera variante.**

**Ablación del prior (`base` vs `void`).** Igual de sólida que en todos los conjuntos anteriores:
**p<1e-12 en las cinco métricas y los dos strengths**, victorias del **91-100 %**, d_z de 0.35 a
1.97. En LPIPS, +0.1345 (s0.6) y +0.0894 (s0.9) con d_z 1.74 / 1.15 y 99 % / 92 % de victorias.
El método completo contra `void` es todavía mejor: d_z **1.97** en LPIPS a s0.6, 99-100 % de
victorias en las cinco métricas.

**Aportación de la profundidad (`cnet` peso 0.2 vs `base`), nivel de ejemplo:**

| s | métrica | dif. media | d_z | gana | p Holm | lectura |
|---|---|---:|---:|---:|---:|---|
| 0.6 | PSNR | −0.0005 | −0.00 | 49 % | 0.90 | **empate limpio** |
| 0.6 | SSIM | −0.0012 | −0.05 | 46 % | 0.040 | empate (ver abajo) |
| 0.6 | LPIPS | **+0.0056** | +0.17 | 60 % | 4.7e-10 | gana |
| 0.6 | DISTS | **+0.0059** | +0.30 | 62 % | <1e-12 | gana |
| 0.6 | CLIP | **+0.0216** | +0.54 | 72 % | <1e-12 | gana |
| 0.9 | PSNR | −0.334 | −0.16 | 40 % | 7.4e-06 | **pierde** |
| 0.9 | SSIM | −0.0061 | −0.16 | 40 % | 7.9e-09 | **pierde** |
| 0.9 | LPIPS | **+0.0053** | +0.13 | 56 % | 0.0002 | gana |
| 0.9 | DISTS | **+0.0057** | +0.24 | 58 % | 5.3e-09 | gana |
| 0.9 | CLIP | **+0.0215** | +0.50 | 69 % | <1e-12 | gana |

1. **A s0.6 el condicionamiento es una mejora estricta: tres victorias y dos empates.** El PSNR
   empata sin discusión (p=0.90, 49 % de victorias, d_z 0.00) y el SSIM, aunque a nivel de ejemplo
   sale p=0.040 en contra, **no aguanta el análisis conservador** (nivel secuencia p Holm 0.13) ni
   el t-test (0.22): es un empate, no una pérdida. **Ese es el punto de operación que se
   recomienda para el ControlNet.**
2. **A s0.9 es un compromiso, no una mejora**: gana LPIPS, DISTS y CLIP y **pierde PSNR (−0.33 dB)
   y SSIM (−0.006) con p<1e-5**. Hay que escribirlo así, con las dos direcciones.
3. **Significativo no es grande.** Las victorias son del **56-62 %** en LPIPS/DISTS y los d_z de
   0.13 a 0.30. Comparar con la ablación del prior en el mismo lote (d_z 1.15-1.74, 92-99 %) y con
   el oracle del cap. 5 (76-95 % de victorias en LPIPS, d_z 0.3-1.5). ⇒ **el efecto es real,
   consistente y pequeño**, coherente con que la profundidad estimada rinda el 12-19 % de lo que
   rinde la exacta. No venderlo como un salto.
4. **El nivel de SECUENCIA no cambia ningún signo y sube los tamaños de efecto** (LPIPS d_z 0.17 →
   0.29 a s0.6, victorias 60 % → 68 %; DISTS 0.30 → 0.52, 62 % → 75 %). Mismo comportamiento que en
   los seis conjuntos del 01/09: el análisis conservador confirma en vez de rebajar.
5. Shapiro rechaza la normalidad en casi todo ⇒ Wilcoxon como test principal, con el t-test
   coincidiendo en signo salvo en los dos empates de s0.6 (donde ambos dicen lo mismo: nada).

**Mejor configuración del método, para el titular del capítulo:** `cnet` peso 0.2 a **s0.9**
(LPIPS 0.269, DISTS 0.178, CLIP 0.914), que es el mejor valor absoluto de todo lo legal; y a
**s0.6** es donde el condicionamiento no cuesta nada en las métricas de píxel. Las dos lecturas son
compatibles y conviene dar las dos.

### ESTRUCTURA DEL CAP. 4 QUE PIDEN LOS DIRECTORES (12/09/2026) — `Pictures/pipeline.pdf`

Boceto anotado a mano sobre las dos figuras que ya existian. Dice dos cosas:

- **4.1 "Adaptation of the benchmark to TACO" = SOLO la construccion del dataset.** Tachan en rojo
  DA3, `object depth`, `lift to 3D`, `project to ego camera`, `prior`+`void`, `exo reference crop`
  y `ego control depth map`. Dejan en pie `allocentric frame`, `exo silhouette` y `ego silhouette`,
  y anaden a mano una caja, *"egocentric frame con agujero"*, alimentada con una flecha azul desde
  el frame ego. ⇒ Es exactamente `fig_dataset.tex`, que ya estaba hecha el 07/09.
- **4.2 + 4.3 = "Pipeline para resolver el benchmark"**, UNA figura que parte de esas cuatro
  entradas. ⇒ Es `fig_pipeline.tex`. La rotulan asi, o sea que la figura pertenece al 4.2, no al 4.1.
- El `void` tachado del *starting canvas* **fue sin querer** (Luis, 12/09/2026): se queda.

⚠⚠ **El boceto de ellos Y la figura actual dibujan los dos el mapa de control COMPUESTO**
(`projected object depth` + `ego scene depth` → `fill the hole` → `ego control depth map`), que es
la fuente `bench3lift1`, medida el 08/09 y **descartada** (0.384 / 0.379 contra 0.371 / 0.344 de
`base`). El metodo cerrado el 09/09 usa `priorbench3lift1`: **una segunda pasada de DA3 sobre el
prior**. El boceto es anterior a ese resultado. ⇒ **La figura del pipeline todavia NO dibuja el
metodo**, y es lo mas urgente que queda del capitulo 4.

**HECHO el 12/09/2026:**
- **`fig_pipeline.tex` recableada.** Antes las tres salidas de `allocentric frame(s)` nacian del
  mismo punto y compartian tramo, las tres de DA3 subian y bajaban por la MISMA vertical (x=8.3)
  atravesando el carril de la silueta y el del color, una bajada le pasaba por dentro a la caja
  DA3, y el subtitulo de DA3 se salia de la caja por los dos lados. Ahora cada senal tiene su
  pasillo vertical y su altura; DA3 saca sus tres productos por tres caras distintas (norte la
  pose, este la depth, sur la escena ego); la pose baja de (22.6, 3.6) a (12.0, 3.4), pegada a
  DA3, en vez de cruzar la figura entera por arriba; y quedan **4 cruces**, todos perpendiculares
  y marcados con el estilo nuevo **`salto`** (halo blanco bajo la linea que pasa por encima, para
  que un cruce no se lea como una union).
  **Regla que ordena los carriles**: entre dos lineas que van en la misma direccion, la que NACE
  mas a la izquierda va por el carril de FUERA. Los 4 cruces que quedan son los que la regla no
  puede evitar, porque el destino de una cae dentro del tramo de la otra.
- **La figura del pipeline y sus dos parrafos de recorrido BAJAN de 4.1 a la cabecera de 4.2**, y
  en el 4.1 queda un puntero de tres lineas. Pasa a ser la **figura 4.5** (pag. 28) en vez de la
  4.2. Compila sin referencias sin resolver y el capitulo encoge una pagina.

**PENDIENTE del capitulo 4**, por orden (actualizado el 13/09/2026, ver la seccion de la 3a vuelta):
1. El mapa de control de la figura y del 4.3.3: **ESPERA al barrido de los 704** (compuesto frente a
   DA3 sobre el prior). Luis: no tocarlo hasta tener los datos.
2. Peso del ControlNet 0.7 → el que salga del barrido, en `40_Metodo.tex` ("The conditioning scale
   is $0.7$...") y `A2_Hiperparametros.tex`. Tambien espera al barrido.
3. La **multivista no aparece en el capitulo**: hace falta una subseccion en el 4.2 ("estimar con
   varias vistas, levantar de una", `--lift first`). Espera al cribado de vistas.
4. ~~Una frase en el 4.2.3 diciendo con que prior se midio el capitulo 5 (`raycast`).~~ OBSOLETO:
   `raycast` salio del texto el 12/09 y el cap. 5 se mide con el prior del metodo.

**Gotcha de edicion**: `40_Metodo.tex` esta en **CRLF** y `Images/diagramas/*.tex` en **LF**. Al
parchear con Python hay que normalizar al leer y restaurar al escribir, o los reemplazos no casan.
Previsualizar el pipeline a tamano natural:
`pdflatex "\def\FIG{fig_pipeline}\input{preview_big.tex}"` desde `Images/diagramas`.
Copia de la version anterior de la figura: `Memoria/_bak_fig_pipeline_11sep.tex.txt`.

### FALLOS DE LOS CAPITULOS 1-3 TRAS EL GIRO (revisados el 12/09/2026; CORREGIDOS el mismo dia, ver la seccion de decisiones)

**Abstract** (3 reales):
1. *"...projected onto the egocentric camera, which produces a colour prior ... **and a depth of it
   in that view**"*: describe el mapa compuesto, el que se descarto.
2. `02_Abstract.tex:44` *"only an estimated depth map improves the result, which it does **in all
   five metrics and at both strengths**"*: eso es el oracle. Con n=704 el mapa legal gana LPIPS,
   DISTS y CLIP en los dos strengths, **empata PSNR a s0.6 y pierde PSNR y SSIM a s0.9**.
3. *"repeated from **six allocentric viewpoints** and on **three recording days**"*: ese es el
   diseno de las ablaciones. **El metodo esta medido en UNA camara y UN dia.**
4. (matiz) *"as the source of the prior it turns out to be interchangeable with the estimate"*:
   cierto para `raycast` vs `estimated` (≤0.003), pero ahora se lee como el prior del metodo, y
   ahi el coste es 0.009 / 0.005.

**Capitulo 1** (3):
5. `10_Introduccion.tex:115` *"estimated ... by a **monocular** depth model"*: el metodo es
   multivista, y es por serlo por lo que sale la pose. Contradice al abstract ("multi-view depth
   model") y al 3.3 ("accepts an arbitrary number of views").
6. Contribucion 1: no menciona estimar con varias vistas y levantar de una.
7. Contribucion 4: sigue siendo el resultado del oracle (ya lleva su aviso en el fuente).

**Capitulo 2**: limpio. El 2.3 esta mejor alineado con el metodo nuevo que el capitulo 1 (ya dice
que el benchmark descarta la calibracion y que DA3 predice desde un numero arbitrario de vistas con
las poses en un marco comun). Dos mejoras opcionales: (a) **EgoWorld** se presenta como el trabajo
mas cercano y *"anchors its scale with the 3D hand pose"*, con su esqueleto declarado como el que
sigue este trabajo — y el metodo ya **no ancla nada**: falta la frase que los diferencia; (b) el
2.3 abre pidiendo *"a depth map of the egocentric view"* y ahora ese mapa es DA3 sobre el prior.

**Capitulo 3** (1): `30_Fundamentos.tex:277` *"It is called **once per frame** in this work, on the
**allocentric frame** and the egocentric frame with the object removed together"*. Son frames
alocentricos **en plural**, y DA3 se llama **dos veces** por frame: una para la geometria y otra
sobre el prior para el mapa de control. El 3.2 y el resto del 3.3 estan limpios, y el build no
tiene ninguna referencia sin resolver.

### DECISIONES Y CAMBIOS DEL 12/09/2026 (2a vuelta) — mapa de control único, caps. 1-3 corregidos

**DECIDIDO (Luis, 12/09/2026) sobre el mapa de control:**
- El método tiene **UN** mapa de control: DA3 sobre el prior (`priorbench3lift1`). En la memoria **no
  se afirma que un mapa de control sea mejor que otro**: al peso final (0.2) solo se midió ese.
- La ablación de profundidad del cap. 5 es **DA3 sobre el frame ego real** (el oracle, `da3`), como
  cota superior. Las comparaciones con la malla como señal de control (`mesh`, `meshfull`) salen del
  abstract, del cap. 1 y del cap. 2.

**La diferencia `bench3lift1` / `priorbench3lift1`, que se confunde** (Luis preguntó el 12/09):
los dos son legales y parten de la MISMA pasada multivista de DA3 y del MISMO prior.
- `bench3lift1` (compuesto): la profundidad que DA3 estimó para la **escena ego sin el objeto** (el
  void, con el agujero), con el agujero **rellenado por la z de los puntos proyectados** desde la exo
  (vecino más cercano + gaussiana). Dos fuentes cosidas. **Es lo que dibuja la figura 4.5** y lo que
  describe el 4.3.3 (`ego scene depth` + `projected object depth` → `fill the hole`).
- `priorbench3lift1`: **DA3 otra vez, sobre la imagen del prior** (el frame ego con el objeto
  repintado con el color de la exo). Una sola pasada, objeto incluido. **Es lo que se midió con n=704.**
- Comparados solo en el piloto (n=40, peso 0.7): compuesto 0.384/0.379, prior 0.375/0.367, base
  0.371/0.344. Por eso se eligió el prior y solo a él se le barrió el peso. **El compuesto nunca se
  probó a 0.2**, y por eso no se puede decir en la memoria que uno sea mejor.
⇒ **PENDIENTE (espera el OK de Luis): la figura 4.5 y el 4.3.3 describen el compuesto y hay que
cambiarlos al prior** (fuera `ego scene depth`, `projected object depth`, `fill the hole`; dentro
`prior` → DA3 → `ego control depth map`).

**Matiz del oracle, para el cap. 5 y el 2.3.** La única cifra que hay (profundidad del oracle
0.026 / 0.043 frente a 0.005 del método) **mezcla dos cosas más**: el oracle se midió sobre el prior
de **malla** y a peso **0.7**, y el método sobre su prior legal y a **0.2**. Además el estimador es
el MISMO en los dos (DA3); lo que cambia es la imagen que ve (el prior frente a la ego real). ⇒ Lo
que limita es la **exactitud de la geometría transferida**, no DA3 como estimador. La ablación limpia
es **el mapa `da3` sobre el prior del método y a peso 0.2** (y quizá también a 0.7). Hasta que exista,
el abstract no da número de la cota superior (a propósito).

**Multivista ≠ "seis vistas".** Lo de "repeated from six allocentric viewpoints" eran seis réplicas
ENTERAS del experimento, cada una con otra cámara principal. La multivista del método son tres
cámaras dentro de UNA medida (22139908 principal, 22070938 y 22139905 solo para DA3). El método está
medido en **un día**; Luis va a lanzar más.
⚠ Para lanzarlo en otros días hacen falta las TRES cámaras extraídas ese día (`batch_cnet_full.sh`
corre `load_mask`+`project_mesh` para las extra, y `load_mask` es fallo duro). Según lo apuntado: en
el **20231027 faltaban las máscaras de la 22070938**, y en el **20231005 solo se extrajo la
22139908**. Comprobar con `check_dataset.py --cam <cam> --pattern <dia>` antes de lanzar.

**Nombres del prior, que también se confunden.** El prior del método (profundidad y pose estimadas)
se llama **`benchmark`** en la tabla 4.1 de la memoria. **`estimated`** es OTRA cosa: la ablación con
la profundidad de DA3 anclada con la pose del objeto y las cámaras de TACO. La frase del abstract
"estimating its geometry instead of reading it off the dataset keeps 94-95 % of that gain" compara
`benchmark` con `raycast` (malla), y se deja porque es la cifra central del cap. 5.

**HECHO el 12/09/2026 (2a vuelta):**
- **Figura 4.1** (`fig_dataset.tex`): fuera las notas "not used to pose the task" y "also the reference".
- **Figura 4.5** (`fig_pipeline.tex`), redistribuida: DA3 sin subtítulo y en x=10.4 (antes 5.8) para
  que quepan cinco pasillos verticales a 1.2 cm; `exo silhouette` y `egocentric frame` separados (la
  caja del frame ego mide ~6 cm, no ~4); `prior` y `void` ya NO se solapan (26 mm de ancho cada una y
  un "or" entre las dos); el bloque del generador, más apretado. Quedan 5 cruces con `salto`, que
  ahora se recorta 1.5 mm en los extremos para no morder los bordes de las cajas. Ninguna caja se
  solapa (verificado en el PDF, pág. 29).
- **Abstract**: método multivista y mapa de control = DA3 sobre el prior; "704 paired examples from
  one recording session" (con comentario ACTUALIZAR para los otros días); resultados del lote del
  método (prior 94-95 % de su ganancia, cnet gana LPIPS/DISTS/CLIP en los dos strengths, píxel igual a
  s0.6 y algo peor a s0.9); cota superior sin cifra.
- **Cap. 1**: 1.1 "monocular" → multivista y fuera "once"; **objetivo 2** (varias vistas); **objetivo
  5** (ablaciones: sin prior, prior con la geometría del dataset, mapa sobre la ego real);
  **contribuciones 1, 2 y 4** reescritas. La **2 no estaba en la revisión** y tenía el mismo fallo
  (mapa compuesto + comparación con malla e híbrido).
- **Cap. 2**: EgoWorld diferenciado, **verificado en `Papers/egoworld_egox.txt`**: parte de una imagen
  exo, fija la escala con la mano (s* = mediana de D_hand/D_exo) y lleva la nube a la ego con la
  transformación entre las poses 3D de la mano en las dos vistas. 2.3: tres señales (depth exo, pose,
  mapa de control) en vez de dos; "the views" en vez de "the two views"; el último párrafo motiva la
  cota superior (DA3 sobre la ego real) en vez de la comparación con la malla.
- **Cap. 3**: DA3 se llama **dos veces** por frame (geometría multivista + mapa sobre el prior).
- Compila con 0 errores y 0 referencias sin resolver.

**PENDIENTE que depende del cap. 5 (señalado, sin tocar):**
- 1.5 *Structure of this document* describe el cap. 5 viejo ("the effect of depth conditioning and of
  its source, and how far the results reach across allocentric viewpoints and recording days").
- Objetivo 6 ("Check that the conclusions hold from more than one allocentric viewpoint"): depende de
  si se replica por días o por cámaras.
- Cap. 3, párrafo de ControlNet: remite a `sec:res-ablacion` para comparar mapas que difieren en el
  formato (objeto sobre negro vs frame completo), que es la ablación de `mesh`/`meshfull` que ya no va.

### DECISIONES DEL 12-13/09/2026 (3a vuelta) — el mapa de control se decide en los 704; prior solo estimado

**DECIDIDO (Luis):**
1. **El mapa de control NO se fija todavia.** Antes, un barrido sobre los 704 compara el mapa
   **compuesto** (`bench3lift1`: escena del void + z del objeto proyectado) con **DA3 sobre el prior**
   (`priorbench3lift1`), cada uno en su MEJOR peso de la MISMA rejilla (0.1 / 0.2 / 0.4, y 0.7 desde el 13/09). La figura
   4.5 y el 4.3.3 **no se tocan** hasta tener los datos.
   ⚠ El abstract y los caps. 1-3 YA describen el mapa sobre el prior (se cambiaron en la 2a vuelta).
   Si gana el compuesto hay que tocar: abstract (parrafos 2 y 4), 1.1, objetivo 5, contribuciones 2
   y 4, ultimo parrafo del 2.3 y el "dos llamadas" de DA3 del 3.3. Cada sitio lleva un comentario
   PENDIENTE en el fuente.
2. **Los 704 (20231020, 176 seqs x 4 frames, cam 22139908 + 22070938 + 22139905) son el conjunto de
   VALIDACION**: ahi se eligen el mapa, su peso y el numero de vistas. Los otros dias, mas adelante,
   son el TEST. ⇒ Las cifras de los 704 son de validacion (la mejor de varias configuraciones: algo
   optimistas); las limpias seran las de los otros dias, que hay que lanzar con la configuracion
   CONGELADA. Deja sin objeto el aviso de que el piloto de 40 esta dentro de los 704, y la frase de la
   contribucion 4 ("fixed on a pilot of 40 ... confirmed on the full set") se reescribe tras el barrido.
3. **Ablacion de profundidad = el mejor caso de cada uno** (propuesta de Luis): el mapa del metodo en
   su mejor peso frente al oracle (`da3`, DA3 sobre la ego REAL) en el suyo, con la misma rejilla y
   **sobre el mismo prior, el del metodo**. Tres matices que se le dieron y hay que respetar al redactar:
   - el 0.7 del oracle **nunca se barrio** (es el heredado): "con el mapa bueno lo mejor es 0.7" hay que
     medirlo. Rejilla del oracle: 0.2 / 0.4 / 0.7 / 1.0;
   - el oracle **no es GT**: es el mismo estimador viendo el frame real. El mapa GT de verdad (malla,
     `cnet_mesh`/`meshfull`) no mejoraba a `base` y a s0.9 perdia. En la memoria: "oracle" o "upper
     bound", nunca "GT";
   - la unica cifra que habia (0.026/0.043 frente a 0.005) se midio sobre el prior de MALLA, que ha
     salido del texto: no vale para el cap. 5.
   Hipotesis a comprobar, NO a afirmar antes: un mapa mas exacto aguanta (y aprovecha) mas peso.
4. **Mas vistas: se puede.** El 20231020 se midio con seis camaras (21218078, 22070938, 22139905,
   22139906, 22139908, 22139909), asi que se llega a 6 vistas. VERIFICADO el 13/09: video + mascaras de las tres nuevas en las 176 seqs (antes: NO verificado
   que sigan en disco: `check_dataset.py` antes de lanzar). Cada camara extra necesita su
   silueta exo aunque con `--lift first` no se levante de ella (`denseDA3_taco.py` la exige para el
   diagnostico por vista; `bench_pilot.sh` la genera sola). **Va ANTES del barrido de mapas**: cambiar
   el numero de vistas cambia el prior, y con el el `base` y todos los mapas.
5. **El prior solo usa geometria estimada** (punto 4 de Luis): FUERA del texto las variantes
   `estimated` y `raycast` — el 4.2.2 entero (tab:variantes, eq:escala, eq:oclusion, fig:oclusion,
   fig:variantes), la fila de epsilon del A2, la frase del 94-95 % del abstract y de la contribucion 4,
   las dos ablaciones de la contribucion 1, el prior con geometria del dataset del objetivo 5 y dos
   menciones del cap. 3. **Integro en `Memoria/_aparcado_variantes_prior.tex`** (13 bloques, cada uno
   con su procedencia y como restaurarlo). Las 3 referencias a `sec:met-variantes` de los caps. 5 y 6
   son ahora `\pend{variantes del prior aparcadas}` (salen en rojo: esos capitulos se reescriben).
   De paso: "monocular depth model" del A2 → "depth model", y "from the two images alone" del 4.2 →
   "from the images alone". Compila con 0 errores y 0 referencias sin resolver (65 paginas).
   ⚠ Con esto la cifra "estimar la geometria conserva el 94-95 % del prior" desaparece de la memoria.
   Si vuelve la ablacion, esta en el aparcado con sus numeros (0.135/0.144 y 0.089/0.094).

**Propuesta de criterio para el barrido (FIJARLO ANTES de ver los numeros; pendiente del OK de Luis):**
el peso de cada mapa es el de menor LPIPS (r256) promediando los dos strengths; gana el mapa con menor
LPIPS en su mejor peso; si la diferencia en LPIPS no es significativa a nivel de SECUENCIA, es empate y
se queda **DA3 sobre el prior**, porque asi el oracle difiere del metodo en una sola cosa (la imagen que
ve DA3: el prior o la ego real). Con el compuesto difieren en dos (compuesto frente a una pasada, y de
donde sale el objeto).

**HECHO en las figuras (12/09/2026):**
- **Figura 4.1**: los dos rotulos de grupo ("given by TACO", "what the task is posed on") CENTRADOS
  sobre su caja. Luis pidio el segundo; el primero, por coherencia (y la 4.5 ya los centra).
- **Figura 4.5**: `projected object depth` pasa a 48 mm (rotulo en 2 lineas) y a y=-4.14, centrada
  entre `project to ego camera` y `fill the hole`: **13.4 mm de flecha a cada lado** (antes 0.24 mm).
  `ego control depth map` tambien a 48 mm y 2 lineas, y la fila crop / exo reference crop / IP-Adapter
  baja de -11.0 a -11.23 (con sus dos pasillos de entrada): 8.2 mm por encima y por debajo de
  `exo reference crop`.
- ⚠⚠ **GOTCHA que causo un fallo**: `ego control depth map` y `exo reference crop` se MONTABAN 0.45 mm
  en la memoria y la revision de la 2a vuelta no lo vio. Causa: `preview_big.tex` y `pv_dataset.tex`
  compilan a **11 pt** y la memoria a **12 pt**, y con `\huge` las cajas crecen; en el PDF, a escala
  de pagina, 0.45 mm son 0.16 mm. **Medir, no mirar**: `Memoria/Images/diagramas/check_overlap.py
  <figura> <cajas de grupo>` saca la caja de cada nodo a 12 pt y lista los pares a menos de 3 mm
  (`python check_overlap.py fig_pipeline.tex in out canvas`; `... fig_dataset.tex in out`). Los
  rotulos puestos a 1-2 mm de su caja salen en la lista a proposito.

**Herramientas nuevas (13/09/2026), en `server_scripts/` (en el servidor, planas):**
- **`sweep_ctrl.sh`**: barrido MAPA x PESO sobre un arbol que ya tiene el lote del metodo, SIN rehacer
  DA3 del prior ni el `base` (con `batch_cnet_full.sh` una fuente nueva rehace la etapa 1 entera y la
  2). Genera los mapas que falten, una pasada de `batch_cnet_depth.py` por (fuente, peso), UNA pasada
  de `eval_cnet.py` con todas las variantes (crop r256, pareadas) y `stats_cap5.py` con las fuentes
  emparejadas entre si al mismo peso (positivo = gana la que va ANTES en `SWEEP`). Variables `SWEEP`
  ("fuente:peso,peso ..."), `TAG`, `ORACLE_FROM` (copia `depthctrl_da3.png` de otro arbol de los
  mismos frames: es el mismo calculo, `depth_da3` y el letterbox no han cambiado desde el 20/08, y
  ahorra ~2 h), `CAM`/`SETUP`/`EX`. Probado en seco con herramientas falsas (nombres de variante,
  `c1` para 1.0, sin sufijo para 0.7, copia del oracle, pares solo a pesos comunes).
- **`stats_cap5.py --pairs A:B ...`**: pares a mano, anadidos DESPUES del emparejado automatico (A y B
  siguen contrastandose contra base y void). Avisa si alguna variante no esta en el TSV. Columna de
  comparacion a 52 caracteres.

**Coste estimado** (de lo medido: etapa 3 con una fuente = 2 h 03 para 1408 imagenes; metricas ~16 min
por variante): cada (fuente, peso) nuevo ~2 h; los mapas compuestos, del orden de 1 h de CPU (sin
medir); el oracle copiado, segundos.

**Recetas (servidor), EN ESTE ORDEN:**
```bash
# 0) subir sweep_ctrl.sh y stats_cap5.py; sed -i 's/\r$//' *.sh; chmod +x *.sh
#    comprobar la subida:  grep -c SWEEP sweep_ctrl.sh ; grep -c -- '--pairs' stats_cap5.py
# 1) CRIBADO DE VISTAS: ya NO sobre el piloto de 40 sino EN LOS 704 (Luis, 13/09). Receta completa en la
#    seccion siguiente, "DECISIONES DEL 13/09/2026 (4a vuelta)".
# 2) BARRIDO DE MAPAS en los 704 (~17 h): compuesto y prior a 0.1 / 0.2 / 0.4 / 0.7 (prior 0.2 ya existe).
#    El 0.7 entra (13/09) porque "el peso heredado era la causa" solo esta medido en el piloto de 40.
TACO_OUT=$PWD/taco_out_metodo_22139908_d20231020 TAG=mapas SWEEP="bench3lift1:0.1,0.2,0.4,0.7 priorbench3lift1:0.1,0.2,0.4,0.7" nohup ./sweep_ctrl.sh > sweep_mapas.out 2>&1 &
# 3) ORACLE sobre el prior del metodo (~10 h), con el mapa que gane en el paso 2 (aqui, el del prior;
#    sus pasadas ya existen y batch_cnet_depth.py las salta)
TACO_OUT=$PWD/taco_out_metodo_22139908_d20231020 TAG=oracle SWEEP="da3:0.2,0.4,0.7,1.0 priorbench3lift1:0.1,0.2,0.4,0.7" ORACLE_FROM=$PWD/taco_out_22139908_d20231020 nohup ./sweep_ctrl.sh > sweep_oracle.out 2>&1 &
```
Salidas: `<arbol>/eval_cnet_r256_<TAG>_22139908.tsv` y `<arbol>/stats_<TAG>_22139908.txt`. El contraste
"mejor contra mejor" (pesos distintos) se pide despues a mano con `stats_cap5.py --pairs`.
⚠ Si en el paso 1 cambia el numero de vistas, en los pasos 2 y 3 cambian `SETUP` y los nombres de las
fuentes (`bench<N>lift1`, `priorbench<N>lift1`) y el arbol.
⚠ `21218078` como vista extra: su calibracion falla en ~25 % de los frames de ese dia, pero con estimacion
de poses la calibracion no entra; solo su silueta (diagnostico) puede salir desplazada. Va la ULTIMA en
la curva, y ademas es la de media resolucion. Si DA3 da OOM con 7 imagenes, la curva se queda en 5 vistas.

### DECISIONES DEL 13/09/2026 (4a vuelta) — nada de n=40 en la memoria; titulos sin pregunta; oracle

**DECIDIDO (Luis):**
1. **Nada medido en el piloto de 40 se escribe en la memoria sin repetirlo en los 704.** Consecuencias:
   - el **cribado de vistas** se lanza directamente en los 704 (receta abajo);
   - la tabla **1 vs 3 vistas y `--lift first`** (`bench1` / `bench3` / `bench3lift1`, n=40 del 08/09) se
     repite en los 704 dentro del mismo cribado: es la que justifica "estimar con varias, levantar de una";
   - el **peso 0.7 heredado** solo esta medido en 40 para el mapa sobre el prior ⇒ 0.7 entra en la
     rejilla del barrido de mapas (receta de la seccion anterior, ya cambiada);
   - lo que NO se repite y por tanto **NO entra en la memoria** salvo que se relance: `--ref ego`,
     `bench3auto` (filtro por silueta) y las tablas de inpainting del piloto (08-09/09).
2. **Ningun titulo ni rotulo empieza como una pregunta** (What, When, Which, How, Why, Where...).
   Aplicado: el rotulo de grupo "what the task is posed on" de las figuras 4.1 y 4.5 pasa a
   **"task inputs"** (el termino del pie de la 4.1), y tres `\subsection*` de `50_Validacion_full.tex` y
   `50_Validacion_stub.tex` (no se compilan, pero son la base del cap. 5) pasan a "Measurement region",
   "Metrics" y "Statistical testing". El cap. 5 compilado ya los tenia bien. Solapes medidos a 12 pt:
   ninguno. Compila, 0 errores, 65 paginas.
3. **"oracle", nunca "GT"**, para el mapa `da3` (DA3 sobre la ego real). La memoria ya lo llamaba asi
   (40_Metodo, 1.3); "upper bound" vale como descripcion.
4. **El 4.2.2 aparcado se guarda para una posible ablacion final** (que variante del prior es mejor, o si
   leer la geometria del dataset mejora algo). La cabecera de `Memoria/_aparcado_variantes_prior.tex`
   dice como hacerla con cifras validas: solo el `base`, con el prior de la configuracion final.

**`check_dataset.py --examples` dio 0 seqs en el servidor** (13/09, con `examples_pilot10.txt`); en local
con el mismo formato `acc|seq|obj` funciona. **Causa no encontrada.** Anadido un aviso que dice cuantas
seqs del examples no casan con `Object_Poses` y ensena tres con `repr` (espacios, BOM...). Para comprobar
camaras de los 704 se usa el bucle directo de la receta, que no depende del script.

**Gotcha (13/09)**: `sed -i` desde el Bash de Git en Windows **quita el CRLF** del fichero, y como la
herramienta parte `\\` en `\`, un patron con `\subsection` no casa: el fichero queda con otros finales de
linea y sin el reemplazo. En Windows, parchear siempre con un script de Python escrito con Write.

**Receta del cribado de vistas en los 704** (arbol del metodo: ya tiene `bench3lift1` en los 704 y las
siluetas exo de la 22070938 y la 22139905):
```bash
# a) las tres camaras nuevas, extraidas para las 176 seqs (video + mascaras): tiene que salir 176
#    HECHO el 13/09/2026: 176 de 176 en la 22139909, la 22139906 y la 21218078
for c in 22139909 22139906 21218078; do n=0; while IFS='|' read -r A S O; do [ -f "$TACO_DATASET/2D_Segmentation/$A/$S/${c}_masks.npy" ] && [ -f "$TACO_DATASET/Allocentric_RGB_Videos/$A/$S/$c.mp4" ] && n=$((n+1)); done < taco_out/examples_cam2.txt; echo "$c: $n de 176"; done
# b) copiar las siluetas exo que ya existen en los arboles de esas camaras (bench_pilot.sh salta
#    load_mask + project_mesh si la silueta esta). Probado con un arbol falso.
T=$PWD/taco_out_metodo_22139908_d20231020; while IFS='|' read -r A S O; do for F in 15 45 75 105; do for c in 22139909:taco_out_22139909_d20231020 21218078:taco_out_21218078_d20231020 22139906:taco_out; do C=${c%%:*}; f="exo_${C}_${F}_${O}_meshmask.png"; [ -f "$T/$A/$S/$F/$f" ] || cp "$PWD/${c#*:}/$A/$S/$F/$f" "$T/$A/$S/$F/" 2>/dev/null; done; done; done < taco_out/examples_cam2.txt; for C in 22139909 22139906 21218078; do echo "$C: $(ls "$T"/*/*/*/exo_${C}_*_meshmask.png 2>/dev/null | wc -l) de 704"; done
# c) cribado. Primero la referencia (bench3lift1, solo CPU), luego las que deciden (4-6 vistas) y al
#    final las de la curva y la justificacion del --lift first (2 vistas, 1 vista, 3 levantando de las 3)
T=$PWD/taco_out_metodo_22139908_d20231020 L=taco_out/examples_cam2.txt nohup bash -c '
TACO_OUT=$T "$TACO_PY_DA3" eval_depthctrl.py --examples $L --frames 15 45 75 105 --setups bench3lift1
LIFT=first SETUPS=bench4lift1 ./bench_pilot.sh 22139908 $L $T 22070938 22139905 22139909
LIFT=first SETUPS=bench5lift1 ./bench_pilot.sh 22139908 $L $T 22070938 22139905 22139909 22139906
LIFT=first SETUPS=bench6lift1 ./bench_pilot.sh 22139908 $L $T 22070938 22139905 22139909 22139906 21218078
LIFT=first SETUPS=bench2lift1 ./bench_pilot.sh 22139908 $L $T 22070938
SETUPS=bench1 ./bench_pilot.sh 22139908 $L $T
LIFT=all SETUPS=bench3 ./bench_pilot.sh 22139908 $L $T 22070938 22139905
TACO_OUT=$T "$TACO_PY_DA3" eval_depthctrl.py --examples $L --frames 15 45 75 105 --setups bench1 bench2lift1 bench3 bench3lift1 bench4lift1 bench5lift1 bench6lift1
' > vistas704.out 2>&1 &
```
**Coste ESTIMADO, ~1 dia (20-25 h):** del piloto, 1 vista ~12 s por ejemplo, 3 vistas ~15 s, y cada silueta
extra ~6.6 s por camara y ejemplo (sale por diferencia, no cronometrada); 4-6 vistas y `eval_depthctrl`
en 704 NO estan medidos. Si el paso b copia las 704 x 3 siluetas se ahorran del orden de 4 h.
Todo es GPU (DA3): **no solapar con el barrido de mapas** (dos lotes en la misma GPU ya mataron frames).
Cada `bench_pilot.sh` deja su resumen al acabar, asi que las tres primeras se pueden leer antes del final.

**Criterio de vistas propuesto (pendiente del OK de Luis; sustituye al `inside_main >= 0.83`, que salio
del piloto):** frente a `bench3lift1` en los mismos 704, mas vistas solo si bajan MAE y AbsRel del objeto
sin bajar `inside_main`. Si no, se quedan 3 (menos coste). Si gana otra: lote completo de los 704 con ese
setup (`SETUP=bench<N>lift1 SOURCES=priorbench<N>lift1 CNET=0.2 CAMS=...`) ANTES del barrido de mapas.

### REVISIÓN DE LA MEMORIA CON MARCAS + ESQUELETO DE LOS CAPS. 5 Y 6 (13/09/2026, 5a vuelta)

**Marcas en el fuente** (macros en `Memoria/main.tex`; salen en color en el PDF y no se entrega nada con
una dentro): `\cambiar{}` azul = reescribir · `\eliminar{}` rojo = sobra con el método actual ·
`\depende{}` naranja = espera datos (cribado de vistas, barrido de mapas, oracle, días de test) ·
`\pend{}` rojo = falta un dato o una sección. Listarlas desde `Memoria/`:
`grep -n 'cambiar{\|eliminar{\|depende{\|pend{' *.tex`.
Primera pasada, tras leer la memoria entera: **30 CAMBIAR, 9 ELIMINAR, 18 ESPERA DATOS** en el abstract,
los caps. 1-4, los anexos A y B, la portada y la lista de símbolos.
Respaldo de TODO lo tocado en `Memoria/_bak_13sep/` (`*.tex.txt` y `main_antes_marcas.pdf`).
⚠ `Memoria/` NO está en git: respaldar siempre antes de un cambio grande.

**Caps. 5 y 6 pasan a ESQUELETO** (el texto viejo, íntegro en el respaldo). Cap. 5:
5.1 setup y protocolo (validación y test, descartes, región de medida y métricas copiadas literal,
medidas de la geometría, estadística comentada) · 5.2 geometría estimada (coste frente a la del dataset,
número de vistas, levantar de una o de todas) · 5.3 elección del mapa y su peso · 5.4 ablaciones (prior,
profundidad, cota superior; hueco comentado para la ablación de variantes del prior) · 5.5 días de test ·
5.6 discusión (benchmark, familias de métricas, casos). Cap. 6: seis conclusiones, seis limitaciones y
seis líneas de trabajo futuro, todo en `\pend`, con comentarios de qué texto viejo se aprovecha. Cada
sección dice de qué TSV sale. Etiquetas citadas desde fuera conservadas (`sec:res-ablacion` queda de alias
en el 5.3). Compila: 0 errores, 0 referencias sin resolver, 63 páginas.

**HALLAZGO: las entradas del benchmark (decidir con Jesús).** El paper de Ego-Exo4D (arXiv 2311.18259,
sec. 5.1.2, `Papers/2311.18259v4.pdf`) dice que Ego Clip Generation genera el RGB dentro de la máscara ego
GT "by making use of the exo clip and the object masks", que "we restrict the input to include only the
exo view and the object masks", que excluye depth, nubes de puntos, IMU y SLAM, y que la pose ego solo
entra en la variante "upper bound". El clip exo son 5 frames en 5 s.
⇒ **La ego SIN el objeto no es una entrada del benchmark**, y el paper habla de UN clip exo (no dice nada
de varias cámaras a la vez: comprobarlo). El método usa las dos cosas: la ego sin el objeto (DA3 y lienzo)
y tres alocéntricas. La memoria afirma "under the inputs of the reference benchmark" (abstract, objetivo 2,
contribuciones 1 y 4) y "the four things the benchmark gives" (1.1 y 4.1). La marca maestra está en el
4.1. Dos salidas: declararlo como diferencia (la tarea es inpainting dentro del frame real, cosa que el
último párrafo del 2.2 ya apunta) o matizar esas frases.

**Otras cosas encontradas al leer:**
- El criterio propuesto para el barrido **promedia los dos strengths**, y el cap. 5 dice "Strengths are
  never mixed". Hay que decidir cuál manda (marcado en el 4.3.1 y en el 5.1).
- Las 176 seqs de la validación las **seleccionó el diagnóstico de la 22070938**, no el de la principal
  22139908. Declararlo en el 5.1.
- Figura 4.6 (`05_inpainting/fig4_4_procedencia.png`, 26/08): lleva el prior de MALLA (el `--setup` por
  defecto de `gen_figs_metodo.py` es `meshdepth`) y el rótulo "(b) mask", que el 4.1.1 reserva para la
  anotación. `diagramas/mini_result.png` (figura 4.5) también es del pipeline viejo, y las demás
  miniaturas son de la prueba local con una sola vista (07/09).
- La portada nombra a dos directores y los agradecimientos a tres: falta Alejandro Pérez Yus.
- Lista de símbolos: sobra `$s$` (la escala anclada) y faltan las magnitudes con sombrero del 4.2.1.
- `main_sin5.tex` ya estaba roto: hace `\input{A3_Reproducibilidad.tex}` y ese anexo está aparcado.

**Primer dato del cribado de vistas en los 704** (`bench3lift1`, `eval_depthctrl`, media / std / mediana):
sesgo +2.9 / 5.5 / +2.8 cm · MAE 5.0 / 4.4 / 4.4 cm · ctrl_mae 5.98 / 5.09 / 4.92 (de 255). Cuadra con el
piloto (+1.5 cm, 5.0 cm, 5.45). Es el mapa COMPUESTO: el mapa DA3 sobre el prior no tiene medida geométrica.

### DECISIONES DEL 14/09/2026 (6a vuelta) — entradas, strength y limpieza de lo desfasado

**DECIDIDO (Luis):**
1. **Las entradas se quedan como están planteadas** (frame(s) alocéntrico(s), silueta exo, silueta ego y
   ego sin el objeto), sabiendo que las seis de Ego-Exo4D (sec. 5.1.2: exo frame, exo mask, exo object
   crop, cropped exo mask, ego mask y cropped ego mask, a 256×256) no incluyen la ego sin el objeto.
   Quitadas las marcas que lo cuestionaban (abstract, 1.1, objetivo 2, contribución 1 y 4.1). Al poner
   sus cifras al lado en el 5.6, citar sus seis entradas.
2. **Strength: se elige con el prior SIN ControlNet (`base`) y se fija; después, a ese strength, el mapa
   de control y su peso.** Resuelve el choque con "Strengths are never mixed".
   Dato actual (lote del método, 3 vistas, n=704): **`base` a s0.9 gana a s0.6 en las cinco métricas**
   (LPIPS 0.274 / 0.281, DISTS 0.183 / 0.185, PSNR 18.29 / 17.27, SSIM 0.769 / 0.760, CLIP 0.892 / 0.891)
   ⇒ con esa regla sale **0.9**; confirmarlo con el prior final si el cribado cambia el número de vistas.
   El contraste pareado entre strengths no está hecho (stats_cap5.py contrasta variantes dentro de un
   strength). Ojo para lo siguiente: a s0.9, en los 704, el cnet a peso 0.2 gana LPIPS/DISTS/CLIP y
   pierde PSNR/SSIM.
   **El peso NO está decidido**: 0.2 salió del piloto de 40 y solo para el mapa sobre el prior; en los
   704 solo se ha corrido 0.2. Lo decide el barrido, ya a un solo strength.
3. **Número de vistas: según los resultados del cribado.**
4. **Eliminado todo lo desfasado** (respaldo previo en `Memoria/_bak_14sep/`):
   - 3.3: el párrafo del entrenamiento del ControlNet que remitía a la comparación de formatos de mapa;
   - 3.2: "That is why the whole work turns on which depth to use";
   - 4.1.2: la remisión a la cámara de calibración mala del cap. 5 viejo;
   - 4.2: "compares it with three alternatives";
   - 4.3.2: la "second property" (versión exacta de la malla);
   - 4.3.3: los párrafos de la malla, del híbrido, la contraposición oracle/malla, las tres diferencias,
     "the hybrid exists to separate" y las hipótesis; las filas `mesh`/`meshfull` de tab:fuentes (pie
     ajustado a "the one built with information the task does not give"); "the other three ways ... the
     mesh" → "the other way";
   - contribución 4: la frase del piloto de 40 y "provided its conditioning weight is lowered well below
     the usual value" (también salía del piloto);
   - anexo A: "the scale of a monocular depth estimate to be anchored";
   - lista de símbolos: `$s$` (regenerado `main.nls` con `makeindex main.nlo -s nomencl.ist -o main.nls`,
     que latexmk NO corre solo);
   - anexo C: la batería estadística vieja que estaba en `\iffalse` (mesh/meshfull con el prior raycast).
   Quedan **25 CAMBIAR, 0 ELIMINAR, 18 ESPERA DATOS y 37 `\pend`** (1 en el 4.2 y el resto en los
   esqueletos). Compila: 0 errores, 0 referencias sin resolver, 61 páginas.
   ⚠ La **figura 4.7 sigue con cuatro paneles** (malla e híbrido incluidos) y su pie los nombra: se
   regenera tras el barrido, no antes.
5. Esqueleto del cap. 5: el 5.3 pasa a **"Choice of the generation settings"** con dos apartados
   (Strength; Control map and conditioning weight). Fuera el alias `sec:res-ablacion`: ya nadie lo cita.

**Código (14/09/2026):** `eval_cnet.py --strengths` (def. `0.6 0.9`) y `sweep_ctrl.sh` con `STR=` (def.
`"0.6 0.9"`; la comprobación del `base` mira el primero) y `SWEEP` por defecto ya con 0.7. Con un solo
strength el barrido de mapas baja de ~17 h a **~9 h (estimado, no medido)**. Receta, tras el cribado:
```bash
TACO_OUT=$PWD/taco_out_metodo_22139908_d20231020 TAG=mapas STR=0.9 SWEEP="bench3lift1:0.1,0.2,0.4,0.7 priorbench3lift1:0.1,0.2,0.4,0.7" nohup ./sweep_ctrl.sh > sweep_mapas.out 2>&1 &
# despues, con el mapa que gane (aqui el del prior; sus pasadas ya existen y se saltan)
TACO_OUT=$PWD/taco_out_metodo_22139908_d20231020 TAG=oracle STR=0.9 SWEEP="da3:0.2,0.4,0.7,1.0 priorbench3lift1:0.1,0.2,0.4,0.7" ORACLE_FROM=$PWD/taco_out_22139908_d20231020 nohup ./sweep_ctrl.sh > sweep_oracle.out 2>&1 &
```
Subir `eval_cnet.py` y `sweep_ctrl.sh`; comprobar con `grep -c -- '--strengths' eval_cnet.py sweep_ctrl.sh` (tiene que dar 1 y 2).

**Aclaraciones que pidió Luis (14/09), para no volver a explicarlas:**
- **El prior** es una IMAGEN RGB: el frame ego sin el objeto con su región repintada con el COLOR de los
  puntos 3D (levantados de la exo principal con la profundidad de DA3 y llevados a la ego con la pose de
  DA3), con los huecos cerrados. La misma proyección deja, por píxel, la DISTANCIA del punto a la ego
  (`_objdepth.npy`, z-buffer).
- **`bench3lift1` (compuesto)**: la profundidad que la 1a pasada de DA3 da para la ego sin el objeto
  (`_scenedepth.npy`) y, dentro de la silueta, esa distancia de los puntos proyectados, rellena por vecino
  más cercano y suavizada. No hay segunda pasada.
- **`priorbench3lift1`**: 2a pasada de DA3, monocular, sobre la IMAGEN del prior. La profundidad del objeto
  es la que DA3 interpreta en el parche repintado, no la distancia de los puntos.
- **Oracle `da3`**: DA3 sobre el frame ego REAL, con el objeto. "Sobre el prior del método" se refiere al
  LIENZO del que parte el SDXL (el mismo del `base`), no a lo que ve DA3. En las tablas viejas ese lienzo
  era el prior de malla.
- **Contraste por secuencia**: las 704 filas son 176 secuencias × 4 frames y los frames de una secuencia
  se parecen, así que no son independientes. Se promedia la diferencia de los 4 frames de cada secuencia
  y el test (Wilcoxon pareado) se hace sobre las 176. Es la versión conservadora; `stats_cap5.py` saca las
  dos.
- **Por qué no se prueba el peso ya**: esa prueba ES el barrido; la GPU está con el cribado (dos lotes a
  la vez ya mataron frames) y en local no hay `controlnet-depth-sdxl-1.0` ni las cámaras auxiliares.

### AFINADO EN LOCAL del mapa de control y su peso (14/09/2026) — TERMINADO (resultados abajo)

**Pedido (Luis):** fijar los parámetros con pocas pruebas y en local, mientras el servidor acaba el cribado
de vistas. Estado del cribado a esa hora: `bench4lift1` y `bench5lift1` terminados (1485 `[ok]`, 0 fallos),
`bench6lift1` en marcha. Sus resúmenes ya están en el log: `grep -A20 '^=== bench' vistas704.out`.

**Diseño:**
- **Conjunto de afinado: 40 SECUENCIAS distintas de las 704, un frame (45) cada una**, repartidas por
  tripletes (sale una de cada uno de los 23 y luego segunda vuelta; semilla 1024), evitando las del piloto.
  El piloto (10 seqs, 2 tripletes) ya se equivocó dos veces frente a los 704; con una seq por ejemplo los
  40 son independientes y el contraste por ejemplo ya es el conservador.
- **Strength 0.9** (la regla del 14/09). Rejilla: peso 0 (referencia sin control, común a los dos mapas),
  y 0.2, 0.1, 0.4, 0.7 para el compuesto (`bench3lift1`) y DA3 sobre el prior (`priorbench3lift1`), en
  ese orden: 9 configuraciones, 360 imágenes.
- **Todo lo comparado se genera en local**: el efecto buscado (~0.005 de LPIPS) es del orden del desfase
  que puede meter mezclar dos GPUs. Control: el cnet del prior a 0.2 del servidor viene en el paquete
  (`pruebas_cnet_servidor/`) y se mide igual que el local.
- ⚠ **Límite de resolución**: en el lote del método la desviación de la diferencia por ejemplo
  cnet−base en LPIPS es ~0.033-0.041 (dif. 0.0056 con d_z 0.17; 0.0053 con 0.13). Con n=40 el error
  típico es ~0.006 ⇒ **solo se distinguen diferencias de ~0.012 o más**. Sirve para descartar lo que va
  claramente mal (mapa o pesos) y recortar la rejilla del servidor, NO para elegir entre valores
  cercanos (0.1 frente a 0.2) ni para decir que el ControlNet ayuda (0.005). Y por la regla de n=40,
  sus cifras no van a la memoria: la configuración elegida se mide después en los 704 y en test.

**Scripts** (en `server_scripts/`):
- `pack_tuning.sh` (SERVIDOR, solo CPU, compatible con el cribado): elige las 40, genera los mapas
  compuestos que falten (`make_depth_control.py`, sin DA3) y empaqueta ego, máscara, prior, `cond`, los
  dos mapas, `base`/`void` a s0.9 y el cnet del prior a 0.2 (renombrado a `pruebas_cnet_servidor/`).
  `TACO_OUT=$PWD/taco_out_metodo_22139908_d20231020 ./pack_tuning.sh` → `tuning40_bench3lift1_f45.tar`.
  Probado en seco con un árbol falso: 40 seqs, 23 tripletes, 361 ficheros, 0 faltan.
- `tuning_local.sh` (LOCAL, Git Bash desde `Taco/`): una carga del pipeline por peso, medida solo con las
  variantes completas, control local/servidor y contrastes (cada una contra el peso 0; compuesto contra
  prior al mismo peso). Reanudable y se puede cortar tras cualquier peso; `SOLO_MEDIR=1` solo mide.
  `TACO_OUT=$PWD/taco_out_tuning40 bash server_scripts/tuning_local.sh`. Probado con intérpretes falsos.
- **Faltan en local**: los pesos de `diffusers/controlnet-depth-sdxl-1.0` (en la caché solo está el
  `config.json`) y los de VGG16 que usa DISTS. SDXL-inpainting, IP-Adapter, CLIP y AlexNet sí están.
  Disco libre en C: ~30 GB. GPU local: RTX 5070 Laptop, 8 GB (el pipeline va con `enable_model_cpu_offload`).
- ✅ **Descargados el 14/09** (con permiso de Luis): `diffusion_pytorch_model.fp16.safetensors` del
  ControlNet (2 502 139 134 bytes, en la caché HF) y `vgg16-397923af.pth` (528 MB, caché de torch).
  Paquete del servidor descomprimido en `Taco/taco_out_tuning40` (361 ficheros, 40 seqs, 23 tripletes).
- **Lanzado el 14/09 a las 01:41**: `TACO_OUT=$PWD/taco_out_tuning40 bash server_scripts/tuning_local.sh
  > taco_out_tuning40/tuning_run.out`. Velocidad local: ~87 s por imagen con `OFFLOAD=group` (ver abajo).

**Inpainting con ControlNet en la GPU local (14/09/2026):**
- Con `enable_model_cpu_offload` NO va: durante la difusión coinciden en la GPU el UNet (~5.1 GB), el
  ControlNet (~2.5 GB, fuera de `model_cpu_offload_seq`, con su propio gancho) y el codificador del
  IP-Adapter (~1.3 GB). Medido: 7.6 GB dedicados + **3.5 GB en memoria compartida** y 17 min sin una
  sola imagen. La primera tanda se paró.
- `batch_cnet_depth.py --offload model|group|unetgpu` (def. `model`, el servidor no cambia);
  `tuning_local.sh` pasa `OFFLOAD=group` por defecto. Medido con una imagen (s0.9, 27 pasos):
  - `group` (por bloques, sin streams): **111 s por imagen, 2.76 s/paso, pico 3.9 GB, 0 GB compartidos**;
    en la tanda, ~87 s por imagen (sin la carga);
  - `unetgpu` (UNet fijo): 527 s, 17.5 s/paso, pico 8.1 GB → vuelve a desbordar;
  - con `use_stream=True`, `pin_memory` falla en Windows (`CUDA error: resource already mapped`).
- `group` y `unetgpu` dan **exactamente la misma imagen**: el modo de offload no cambia el cálculo.
- Local frente a servidor, misma configuración (seq `20231020_015`, prior a 0.2): diferencia media
  **2.27/255** dentro de la máscara, p99 16, 6 % de píxeles idénticos. Parecidas pero no iguales
  (otra GPU y otros kernels): de ahí que todo lo comparado se genere en local.
- Relanzada el 14/09 a las 02:10 con `OFFLOAD=group`; terminó a las 11:21 (generación 543 min).

### RESULTADOS DEL AFINADO LOCAL (14/09/2026) — n=40, s0.9, frame 45, UNA secuencia por ejemplo

⚠ **n=40: por la regla de Luis, nada de esto va a la memoria.** Sirve para recortar la rejilla del
servidor y para decidir qué hay que medir en los 704.
Generación 02:10 → 11:13 (**543 min, 360 imágenes, ~90 s/imagen** con `OFFLOAD=group`).
TSV `taco_out_tuning40/eval_cnet_r256_tuning40_22139908.tsv` (440 filas = 40 × 11 variantes),
control `..._servidor_22139908.tsv`, contrastes `stats_tuning40_22139908.txt` (familia de 155: Holm muy
conservador, leer los pares a mano). El resumen por pantalla de `eval_cnet.py` petó por las flechas en
cp1252 (los TSV están bien); arreglado con `PYTHONIOENCODING=utf-8` en `tuning_local.sh`.

Medias pareadas (crop r256):

| variante | LPIPS↓ | DISTS↓ | PSNR↑ | SSIM↑ | CLIP↑ |
|---|---:|---:|---:|---:|---:|
| void (servidor, pipeline DDIM) | 0.315 | 0.216 | 14.89 | 0.665 | 0.884 |
| base (servidor, pipeline DDIM) | 0.256 | 0.180 | 18.01 | 0.771 | 0.890 |
| **c0** (pipeline cnet, ControlNet anulado) | 0.252 | 0.173 | 17.99 | 0.765 | 0.919 |
| prior 0.1 | 0.249 | 0.172 | 17.91 | 0.766 | 0.919 |
| prior 0.2 | 0.252 | 0.176 | 17.87 | 0.764 | 0.916 |
| prior 0.4 | 0.262 | 0.179 | 17.47 | 0.757 | 0.916 |
| prior 0.7 | 0.275 | 0.180 | 17.21 | 0.752 | 0.917 |
| compuesto 0.1 | 0.251 | 0.173 | 17.96 | 0.765 | 0.921 |
| compuesto 0.2 | 0.255 | 0.176 | 17.93 | 0.764 | 0.914 |
| compuesto 0.4 | 0.267 | 0.178 | 17.87 | 0.759 | 0.914 |
| compuesto 0.7 | 0.280 | 0.181 | 17.48 | 0.751 | 0.911 |

1. **Control local/servidor (prior a 0.2): idénticos.** LPIPS 0.2516 frente a 0.2516 (desv. de la
   diferencia por ejemplo 0.0019), DISTS +0.0003, SSIM +0.0001, PSNR +0.007 dB; solo CLIP −0.0016
   (p=0.04). ⇒ las tablas locales valen: la GPU no mete nada del tamaño de lo que se busca.
2. **Peso contra `c0` (Wilcoxon, positivo = gana el ControlNet), LPIPS:**
   prior 0.1 +0.003 (p 0.75) · 0.2 +0.000 (p 0.33) · 0.4 **−0.010** (p 0.01) · 0.7 **−0.023** (p 2e-4);
   compuesto 0.1 +0.001 (p 0.85) · 0.2 −0.003 (p 0.49) · 0.4 **−0.015** (p 0.001) · 0.7 **−0.028** (p 2e-6).
   ⇒ **monótono en los dos mapas: a más peso, peor.** 0.4 y 0.7 pierden con claridad (también en
   DISTS y SSIM); **0.1 y 0.2 no se distinguen de no usar ControlNet.** A 0.2 el prior pierde además
   DISTS (−0.003, p 0.008).
3. **Compuesto frente a prior, al mismo peso: empate en todos** (|ΔLPIPS| ≤ 0.006, p ≥ 0.53). Con
   n=40 no se puede elegir mapa.
4. ⚠⚠ **El confundido del pipeline, medido: `c0` frente a `base`** (sin ControlNet en ninguno):
   LPIPS +0.004 (p 0.29), DISTS **+0.007** (p 0.05), CLIP **+0.029** (p 4e-5, gana el 78 %),
   PSNR −0.02, SSIM −0.006 (p 0.17). Es **el mismo patrón** que en los 704 se atribuyó a la
   profundidad (cnet 0.2 frente a `base` a s0.9: LPIPS +0.005, DISTS +0.006, CLIP +0.022, PSNR −0.33,
   SSIM −0.006). Y aquí `cnet 0.2` frente a `c0` da LPIPS +0.000, DISTS −0.003, CLIP −0.004.
   ⇒ **Hipótesis fuerte, NO comprobada en los 704: la "aportación de la profundidad" del lote del
   método es, en todo o en gran parte, el cambio de pipeline** (scheduler, prompt con el nombre del
   objeto, negativo, `guidance_rescale`, máscaras del IP-Adapter), no el ControlNet. Cuál de los
   cinco cambios explica el salto de CLIP no está medido (el prompt con el nombre del objeto es el
   candidato obvio, sin probar).
5. `base` frente a `void` (mismo pipeline, limpio): LPIPS +0.060, gana el 90 %. El prior sigue siendo
   la aportación sólida.

**Consecuencias para el servidor (propuesta, pendiente de Luis):**
- El contraste que decide si el ControlNet entra en el método es **cnet frente a `c0` en los 704**.
- Rejilla recortada a s0.9: `SWEEP="priorbench3lift1:0,0.1,0.2 bench3lift1:0.1,0.2"` (el prior a 0.2 ya
  existe; son 4 pasadas nuevas, ~4-5 h estimadas sin medir). 0.4 y 0.7 fuera: pierden en los dos mapas.
  `sweep_ctrl.sh` ya contrasta todas las variantes contra `c0` si la rejilla lleva peso 0 (probado en
  seco). Espera al final del cribado de vistas (misma GPU).
- Si en los 704 el ControlNet tampoco se separa de `c0`, sale del método (o se reporta como resultado
  negativo) y hay que reescribir la contribución de la profundidad del abstract y los caps. 1-4.
- El strength (0.9) se eligió con `base`, que es el otro pipeline: comprobarlo con `c0` a s0.6.

### ⚠⚠ `base` y las variantes con ControlNet NO salen del mismo pipeline (14/09/2026)

Encontrado al comparar el peso 0 local con el `base` del servidor: el peso 0 se parece al ControlNet
a 0.2 del servidor (dif. media 15-21/255 en dos ejemplos) y **nada al `base` (36-80/255)**, que es
otra generación. Verificado en el código y en el `scheduler_config.json` del modelo:

| | `base` y `void` (`compare_taco.py` → `AutoInpainting_taco.py`) | variantes `cnet_*` (`batch_cnet_depth.py`) |
|---|---|---|
| scheduler | **DDIM** (fijado en `cargar_pipeline`) | **EulerDiscrete** (el del repo del modelo) |
| prompt | "alta resolución, render 8k, obra maestra fotográfica, hiperrealista" | "a {objeto}, photorealistic, sharp focus, top-down view" |
| negativo | "baja calidad, artefactos, deforme, geometría pobre, peor calidad, resolución baja" | "bad quality, blurry, distorted geometry, extra objects, duplicate" |
| `guidance_rescale` | 0.7 | 0 (por defecto) |
| máscaras de atención del IP-Adapter | sí (`ip_adapter_masks`) | no |
| iguales | seed 1024, 30 pasos, guidance 7.5, IP-Adapter 0.9, `_fit_size` 1024 | |

**Consecuencia:** todo contraste `cnet_* vs base` mide el ControlNet **más** cinco cambios de
configuración. Afecta a la "aportación de la profundidad" del lote del método (0.005 de LPIPS), a la
cota superior (`cnet_da3` vs `base`) y a "`cnet_mesh` pierde contra `base` a s0.9". **Lo que sigue
limpio**: `base` vs `void` (la ablación del prior, mismo pipeline) y los contrastes entre variantes
`cnet_*` (mismo pipeline). `void` → `cnet_*` también está confundido.
- **Referencia limpia**: el mismo pipeline con `--cnet 0` (`cnet_<fuente>c0`). Con
  `controlnet_conditioning_scale=0` los residuos del ControlNet se multiplican por 0, así que es SDXL +
  IP-Adapter con la configuración de las variantes cnet. El afinado local ya la usa como referencia.
- El afinado local mide al lado el `base` y el `void` del servidor, así que da de paso el tamaño del
  confundido (`c0` local frente a `base` del servidor, n=40; mezcla también la GPU, ~2/255).
- **También toca a la decisión del strength del 14/09**: se eligió 0.9 con `base`, que usa DDIM y el
  prompt genérico, y el método genera con el pipeline de las variantes cnet. En rigor el strength se
  elige con `c0`. No está medido si con ese pipeline también gana 0.9.
- **Pendiente de decidir con Luis**: meter el peso 0 en el barrido del servidor
  (`SWEEP="priorbench3lift1:0,..."`, ~2 h más a un strength) y contrastar contra él, o unificar los dos
  pipelines. Y revisar qué frases del abstract y los caps. 1-4 se apoyan en `cnet vs base`.

### CRIBADO DE VISTAS EN LOS 704: 3, 4 y 5 vistas (14/09/2026) — y un fallo de la medida en metros

Resúmenes de `vistas704.out` (`eval_depthctrl.py` por setup, n=704, poses estimadas, `--lift first`,
exo principal 22139908). Extras: 4 vistas = +22139909; 5 vistas = +22139909 +22139906. Media (mediana):

| métrica | 3 vistas | 4 vistas | 5 vistas | lectura |
|---|---:|---:|---:|---|
| rot_deg / tdir_deg (principal) | 3.23 / 5.40 | 3.57 / 5.33 | **2.95 / 3.87** | con 5 mejora la pose de la principal |
| tscale (principal) / fx_ratio | 1.161 / 1.072 | 1.155 / 1.066 | **1.068 / 0.973** | escala y focal más cerca de 1 |
| inside_main | 0.745 (0.812) | 0.755 (0.817) | **0.775 (0.847)** | |
| iou_solid | 0.609 | 0.615 | **0.675** | colocación: +0.066 con 5 vistas |
| absrel / d125 / rmse_log | 0.033 / 0.993 / 0.047 | 0.033 / 0.993 / 0.047 | 0.033 / 0.992 / 0.049 | la forma NO cambia |
| bias_m / mae_m | +2.9 / 5.0 cm | +5.7 / 6.7 cm | −7.8 / 8.3 cm | ⚠ NO comparable, ver abajo |
| ctrl_mae (0-255) | 5.98 | 7.53 | 9.65 | ⚠ NO comparable, ver abajo |

Tiempos: 4 vistas 10 848 s, 5 vistas 11 059 s (cada `bench_pilot.sh` entero, 704 ejemplos).
**Cribado TERMINADO (15/09/2026)**: 4224 `[ok]` (6 setups × 704), 0 fallos. ⚠ La pasada comparativa final
corrió con el `eval_depthctrl.py` VIEJO (la tabla acaba en `ctrl_mae`, sin las filas `*_main`): hay que
relanzarla con el nuevo (solo CPU). Filas vistas hasta ahora de esa pasada (`tail -5`, medias, n=704):

| métrica | 1 vista | 2 lift1 | 3 levanta de 3 | 3 lift1 | 4 lift1 | 5 lift1 | 6 lift1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| d125 | 0.987 | 0.992 | **0.947** | 0.993 | 0.993 | 0.992 | 0.993 |
| rmse_log | 0.057 | 0.047 | **0.097** | 0.047 | 0.047 | 0.049 | 0.049 |
| bias_m ⚠ | −0.104 | −0.051 | −0.016 | +0.029 | +0.057 | −0.078 | −0.050 |
| mae_m ⚠ | 0.112 | 0.063 | 0.058 | 0.050 | 0.067 | 0.083 | 0.059 |
| ctrl_mae ⚠ | 18.85 | 8.81 | 7.05 | 5.98 | 7.53 | 9.65 | 6.56 |

(⚠ = no comparable entre números de vistas, ver abajo; en 1 vista `s_metric` = `s_main`, así que esa
columna sí vale por sí sola.) Limpio: levantar de las 3 vistas rompe la forma (d125 0.947, rmse_log 0.097
frente a 0.993 / 0.047) y la 2a vista mejora la forma frente a 1 (rmse_log 0.057 → 0.047); de 2 a 6 vistas
la forma no cambia. Pose y colocación de 1, 2 y 6 vistas: pendientes de la tabla completa.

- ⚠⚠ **FALLO DE LA MEDIDA (encontrado el 14/09): `bias_m`, `mae_m` y `ctrl_mae` no se pueden comparar
  entre números de vistas.** `eval_depthctrl.py` pasa el mapa compuesto a metros con
  `s_metric = 1/mediana(escala de TODAS las cámaras)`, incluidas las extra, que con `--lift first` no
  se levantan. Las escalas por vista no coinciden (piloto: 1.229 / 1.022 / 0.912), así que añadir una
  cámara cambia el factor aunque el objeto sea el mismo. `ctrl_mae` también depende: `ctrl8(est)` es
  invariante a la escala, pero la referencia (`scene*s` con el objeto GT en metros) no.
  El salto de +5.7 a −7.8 cm con una forma idéntica es sospechoso por eso, pero **no está comprobado**.
- **Arreglo (14/09, local)**: columnas nuevas `s_main`, `bias_main`, `mae_main`, `ctrl_main`, igual
  pero con la escala de la principal sola. Las columnas viejas no cambian. Verificado en local con
  1 vista: coinciden con las de siempre (f10 validada: −3.3 cm / 4.1 cm / 3.0, como el 07/09).
  Subir `eval_depthctrl.py` antes de que la cadena de `vistas704.out` llegue a su pasada final
  (`grep -c s_main eval_depthctrl.py` → 5); si ya pasó, relanzar solo esa pasada (CPU).
- Lo limpio de la tabla: con 5 vistas mejoran la pose de la principal y la colocación (lo que decide
  dónde cae el prior RGB) y la forma no cambia. La profundidad métrica del mapa compuesto está por medir.
- El criterio de vistas propuesto (MAE y AbsRel sin bajar `inside_main`) sigue pendiente del OK de
  Luis y, en todo caso, tiene que leerse con `mae_main`. El mapa del prior (`priorbench*`) no tiene
  medida geométrica: si gana ese mapa, lo que cuenta de las vistas es la colocación del prior.

### CRIBADO DE VISTAS COMPLETO, con `*_main` (15/09/2026) — 1 vista coloca MEJOR que varias

TSV `eval_depthctrl_bench1_bench2lift1_bench3_bench3lift1_bench4lift1_bench5lift1_bench6lift1.tsv`
(4928 filas, 704 ejemplos con los 7 setups; copia local en `Taco/`). Análisis pareado con
`scratchpad/views704.py` (Wilcoxon a nivel ejemplo y secuencia, n_seq=176). Media:

| métrica | 1 | 2 lift1 | 3 levanta 3 | 3 lift1 | 4 lift1 | 5 lift1 | 6 lift1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| tdir (°) | 2.75 | 5.13 | 5.40 | 5.40 | 5.33 | 3.87 | **2.02** |
| rot (°) | 3.26 | 3.55 | 3.23 | 3.23 | 3.57 | **2.95** | 3.35 |
| \|tscale−1\| | 0.102 | 0.088 | 0.164 | 0.164 | 0.157 | 0.071 | **0.060** |
| inside_main | 0.755 | 0.747 | 0.745 | 0.745 | 0.755 | **0.775** | 0.756 |
| **iou_solid** | **0.723** | 0.657 | 0.337 | 0.609 | 0.615 | 0.675 | 0.674 |
| absrel | 0.041 | 0.033 | 0.069 | 0.033 | 0.033 | 0.033 | 0.033 |
| rmse_log | 0.057 | 0.047 | 0.097 | 0.047 | 0.047 | 0.049 | 0.049 |
| bias_main (m) | −0.104 | −0.109 | −0.127 | −0.089 | −0.069 | −0.096 | **−0.051** |
| mae_main (m) | 0.112 | 0.118 | 0.139 | 0.103 | 0.080 | 0.107 | **0.066** |
| ctrl_main (0-255) | 18.8 | 17.8 | 19.6 | 14.5 | 11.1 | 12.5 | **7.1** |

1. **Levantar de todas las vistas está descartado en los 704** (bench3 frente a bench3lift1: IoU
   0.337 vs 0.609, absrel 0.069 vs 0.033; el lift1 gana el 95-97 %). Confirma `--lift first`.
2. ⚠⚠ **1 vista COLOCA MEJOR que cualquier número de vistas**: IoU 0.723 frente a 0.609 (3 vistas,
   gana 1 vista el 83 %, p secuencia 3e-26) y frente a 0.674 (6 vistas, gana el 70 %, p 1e-16);
   `inside_main` empata con todas salvo 5 vistas (+0.019). Ya se veía en el piloto (0.694 vs 0.666) y se
   pasó por alto porque el criterio miraba `ctrl_mae`.
3. **Lo que SÍ dan las vistas extra: forma y profundidad métrica.** absrel 0.041 → 0.033 desde 2
   vistas (gana el 73-79 %) y plano de 2 a 6. `mae_main`/`ctrl_main` mejoran con 6 vistas (0.066 m / 7.1
   frente a 0.112 / 18.8 con 1). ⚠ Estas dos dependen de la escala del par principal (`s_main`): la
   referencia mete el objeto GT en metros sobre la escena × s, así que un `s` malo ensucia la propia
   referencia. Solo importan para el mapa COMPUESTO.
4. **La pose de la principal no es monótona**: tdir 2.75 (1) → 5.1-5.4 (2-4) → 3.87 (5) → 2.02 (6).
5. ⇒ **"Estimar con varias vistas, levantar de una" NO está justificado para el prior**: más vistas
   mejoran forma y metros pero empeoran la colocación, que es lo que decide dónde cae el prior (la
   aportación grande). Queda como hipótesis que 1 vista dé mejor imagen. **Lo decide el inpainting**:
   `c0` (pipeline cnet, peso 0) con los priors de `bench1`, `bench3lift1` y `bench6lift1`, s0.9 —
   `bench3lift1` sale del `sweep_c0`; los otros dos con `batch_cnet_depth.py --setup <S> --sources
   priorbench3lift1 --cnet 0` (a peso 0 el mapa no cuenta). Antes, comprobar con `cmp` que las máscaras
   `ego_*_<setup>_mask.png` son idénticas entre setups (si no, la región medida cambia).

### POR QUÉ EL ORACLE APORTA Y LOS MAPAS LEGALES NO — hipótesis y prueba de oclusión (15/09/2026)

**Hecho que descarta la explicación fácil:** `meshfull` es DA3 sobre la ego REAL (frame completo, con
las manos) con el objeto sustituido por la malla GT, o sea geometría exacta, y NO aporta (≡ `mesh`),
mientras `cnet_da3` le gana el 84-100 % (mismo pipeline, lienzo y peso). ⇒ Lo que ayuda no es la
exactitud de la profundidad ni el frame completo: es que la región del objeto salga de la imagen
objetivo. ⚠ Corrige la frase del 09/09 "lo que separa al oracle es la exactitud de la profundidad".

Hipótesis (ninguna comprobada):
1. **Redundancia**: los mapas legales (compuesto y sobre el prior) salen de los MISMOS puntos 3D que
   pintan el lienzo; no dan información nueva y con peso alto obligan a copiar los errores del prior.
   En los lotes viejos `mesh`/`meshfull` repetían la geometría del prior de malla del lienzo.
2. **Oclusión**: la máscara ego es la silueta COMPLETA de la malla (`project_mesh_taco.py`, fillPoly,
   sin recortar por la mano). Con la mano delante, la imagen objetivo tiene la mano dentro de la
   máscara, el void la borra y solo el oracle la ve.
3. Fuera de distribución (secundaria: el mapa sobre el prior tiene el histograma del oracle y empata
   con el compuesto).

**Prueba de la 2, solo CPU:** `server_scripts/occlusion_split.py`. Cruza el TSV de métricas con las
columnas EGO de `diag_ego_sam.py` (`iou_sam`, `contain`, `cdist`; no dependen de la cámara exo) y separa
la ganancia de cada par por grupos (visible / dudosa / ocluida, umbrales de la cascada; desplazadas
fuera) y por visibilidad = |SAM∩proy|/|proy| = 1/(1/iou − 1/contain + 1). Criterio fijado antes de ver
datos: apoya la hipótesis si la ganancia de `cnet_da3` sobre `cnet_meshfull` en LPIPS es mayor en
`ocluida` que en `visible` (Mann-Whitney p<0.05, los dos strengths) y Spearman visibilidad×ganancia es
negativo por secuencia. Probado con datos sintéticos.
```bash
"$TACO_PY_DA3" occlusion_split.py --eval taco_out_22139908_d20231020/eval_cnet_r256_void_22139908.tsv --diag taco_out/diag_ego_sam_cam22070938_20231020.tsv --out taco_out_22139908_d20231020/occlusion_split_22139908.txt
```
Prueba de la 1 (sin hacer): lienzo `void` + mapa legal frente a `void` (necesita un `--canvas` en
`batch_cnet_depth.py`, que ahora siempre parte del prior).

### c0 EN LOS 704 (15/09/2026) — el ControlNet legal NO aporta: lo que se atribuía a la profundidad era el pipeline

`sweep_ctrl.sh` TAG=c0 (generación 2 h 09, 1408 imágenes, 5.5 s/imagen; la etapa de métricas falló por el
`eval_cnet.py` viejo del servidor y se relanzó a mano). TSV
`taco_out_metodo_22139908_d20231020/eval_cnet_r256_c0_22139908.tsv`, contrastes `stats_c0_22139908.txt`.
Medias (n=704, crop r256):

| s | variante | PSNR | SSIM | LPIPS | DISTS | CLIP |
|---|---|---:|---:|---:|---:|---:|
| 0.6 | void | 11.64 | 0.545 | 0.416 | 0.271 | 0.861 |
| 0.6 | base (pipeline DDIM) | 17.27 | 0.760 | 0.281 | 0.185 | 0.891 |
| 0.6 | **c0** (pipeline cnet, peso 0) | 17.39 | 0.761 | **0.273** | **0.178** | 0.913 |
| 0.6 | cnet prior peso 0.2 | 17.27 | 0.759 | 0.276 | 0.179 | 0.913 |
| 0.9 | void | 13.50 | 0.618 | 0.363 | 0.238 | 0.875 |
| 0.9 | base | 18.29 | 0.769 | 0.274 | 0.183 | 0.892 |
| 0.9 | **c0** | 18.05 | 0.763 | 0.271 | 0.178 | 0.913 |
| 0.9 | cnet prior peso 0.2 | 17.96 | 0.763 | 0.269 | 0.178 | 0.914 |

1. **cnet 0.2 frente a c0 (lo único que cambia es el ControlNet):**
   - **s0.6: el ControlNet EMPEORA** en PSNR (−0.12), SSIM (−0.002), LPIPS (−0.0028) y DISTS (−0.0015),
     todos significativos también a nivel de secuencia (p Holm ≤5e-5, gana c0 el 62-72 % de las seqs);
     CLIP empata.
   - **s0.9: empate en las cinco** (p Holm ≥0.2 ejemplo, ≥0.05 secuencia; LPIPS +0.0018, 51 %).
   ⇒ Confirma en los 704 el afinado local. Por el criterio fijado el 14/09 ("si no se separa de c0, sale
   del método"), **el ControlNet con el mapa legal sale del método** (decisión formal: Luis).
2. **Lo que se había atribuido a la profundidad (base → cnet 0.2, 0.005 LPIPS, +0.022 CLIP) es el
   pipeline**: c0 frente a base da LPIPS +0.0084 / +0.0035, DISTS +0.007 / +0.005, CLIP +0.022 / +0.021
   (s0.6 / s0.9); PSNR/SSIM empatan a s0.6 y pierden a s0.9 (−0.25 dB, −0.006). A s0.9 el LPIPS de
   c0 vs base no aguanta a nivel de secuencia (p Holm 0.10). Cuál de los cinco cambios (scheduler,
   prompt con el objeto, negativo, guidance_rescale, máscaras del IP-Adapter) lo causa: sin medir.
3. **El prior sigue siendo sólido** con cualquier pipeline: base vs void y c0 vs void p<1e-12, 92-100 %.
4. Strength con c0 (medias, sin contraste pareado entre strengths): s0.9 igual o algo mejor
   (LPIPS 0.271 vs 0.273, PSNR 18.05 vs 17.39, SSIM 0.763 vs 0.761; DISTS y CLIP iguales).
5. Consecuencias: la "contribución de la profundidad" del abstract y los caps. 1-4 no se sostiene con el
   mapa legal; el generador del método pasa a ser la configuración c0; el barrido de mapas (compuesto vs
   prior) deja de tener objeto; el oracle solo tiene sentido como cota contrastada contra c0 y sobre el
   prior del método (hoy solo existe sobre el de malla y contra base); el número de vistas se decide con
   c0 (priors de 1, 3 y 6 vistas).

### RESULTADO DE LA PRUEBA DE OCLUSIÓN (15/09/2026) — la oclusión explica PARTE de la ventaja del oracle

`occlusion_split_22139908.txt` (árbol viejo 22139908, prior de malla, peso 0.7, n=704; diag de la
22070938). Grupos: visible 404 · dudosa 32 · ocluida 196 · desplazada 72 (fuera).

**Criterio fijado antes: SE CUMPLE en los dos strengths.** Ganancia LPIPS de `cnet_da3` sobre `cnet_meshfull`:

| s | visible | ocluida | dif. (Mann-Whitney) | Spearman vis×gan. secuencia | vis ≥0.85 |
|---|---:|---:|---:|---:|---:|
| 0.6 | +0.0325 (96 %) | +0.0462 (99 %) | +0.014 (p 2e-8) | −0.343 (p 3e-6) | +0.019 |
| 0.9 | +0.0544 (96 %) | +0.0956 (99 %) | +0.041 (p 1e-29) | −0.378 (p 3e-7) | +0.030 |

1. **La ventaja del oracle crece al bajar la visibilidad** (y con `cnet_mesh` igual; DISTS igual).
2. **Pero NO es la única causa**: en los frames visibles el oracle sigue ganando el 96 % y por 0.033 /
   0.054, y con visibilidad ≥0.85 aún gana 0.019 / 0.030. La parte atribuible al exceso en los ocluidos
   es del orden del 10-20 % de la ventaja total (cuenta aproximada, no medida).
3. **A s0.9 `cnet_da3` va MEJOR en ocluidos que en visibles** (0.212 vs 0.222) mientras `mesh`/`meshfull`
   empeoran mucho (0.276 → 0.308 meshfull; `base` apenas, 0.263 → 0.267). Un mapa con la geometría
   exacta pero sin la mano empuja a pintar objeto donde está la mano; el oracle ve la mano.
4. **Control**: `base` vs `void` NO depende de la oclusión (Spearman ≈ 0, p 0.5-0.7). La aportación
   del prior no está sesgada por esto.
5. Implicaciones: parte de la cota superior es **recuperar el oclusor**, que ningún mapa legal (hecho
   desde el void) puede ver; y la máscara de evaluación incluye la mano. Posibles (sin hacer): medir
   solo la parte visible, o reportar la cota por grupo. El resto de la ventaja (frames visibles) sigue
   sin explicar: hipótesis de redundancia pendiente (lienzo void + mapa legal).
   ⚠ Todo con `cnet_da3`/`meshfull` a peso 0.7 sobre el prior de MALLA: el oracle sobre el prior del
   método no está medido.

### NUMERO DE VISTAS DECIDIDO EN LOS 704 (20/09/2026) — 3 vistas es la PEOR; 1 y 6 empatan

Inpainting con el generador del metodo (configuracion `c0`, sin ControlNet), **s0.9**, sobre los mismos
704 ejemplos, con los priors de `bench1`, `bench3lift1` y `bench6lift1`. Comprobado antes de lanzar que
las mascaras `ego_*_<setup>_mask.png` son **identicas en los tres setups** (0 distintas de 704), asi que
la region medida no cambia y el contraste es pareado de verdad. TSV:
`eval_cnet_r256_c0_bench1_22139908.tsv`, `eval_cnet_r256_c0_bench6lift1_22139908.tsv` y el de 3 vistas
dentro de `eval_cnet_r256_c0_22139908.tsv`. Analisis local con `scratchpad/vistas_c0.py`
(Wilcoxon pareado a nivel ejemplo, n=704, y a nivel secuencia, n=176).

| vistas | PSNR | SSIM | LPIPS | DISTS | CLIP |
|---|---:|---:|---:|---:|---:|
| 1 | 18.25 | 0.7647 | 0.2672 | 0.1767 | 0.9138 |
| 3 | 18.05 | 0.7629 | 0.2706 | 0.1783 | 0.9128 |
| 6 | **18.32** | **0.7662** | **0.2654** | **0.1761** | 0.9132 |

Contrastes (positivo = gana la primera; p por ejemplo / por secuencia):

| par | PSNR | SSIM | LPIPS | DISTS | CLIP |
|---|---|---|---|---|---|
| 6 vs 3 | +0.27 dB, 4e-10 / 2e-09 | +0.0033, 2e-08 / 4e-08 | +0.0052, 3e-11 / 5e-10 | +0.0022, 3e-06 / 9e-07 | empate (0.57) |
| 1 vs 3 | +0.20 dB, 2e-03 / 6e-04 | +0.0018, 6e-03 / 9e-03 | +0.0034, 3e-03 / 5e-04 | +0.0015, 0.12 / 0.020 | empate (0.19) |
| 6 vs 1 | +0.07 dB, 0.013 / **0.14** | +0.0014, 0.019 / 0.024 | +0.0018, 7e-03 / **0.050** | +0.0007, 0.025 / **0.18** | empate (0.29) |

1. **3 vistas es el peor de los tres**, y los dos extremos le ganan. No es un ruido: 6 vs 3 sale con
   p<=3e-06 en cuatro metricas y en los dos niveles de agregacion.
2. **6 vistas y 1 vista empatan a efectos practicos.** A nivel de secuencia (el conservador) solo
   aguanta SSIM (p 0.024); LPIPS queda en el filo (0.050) y PSNR y DISTS no separan. Victorias 53-55 %.
3. **Encaja con la geometria del cribado** y por eso es coherente: 1 vista es la que mejor COLOCA
   (IoU huella 0.723 frente a 0.609 de 3 vistas), 6 vistas la que mejor POSE y FORMA tiene a la vez
   (tdir 2.02 grados, escala 1.06, frente a 5.40 y 1.164 de 3 vistas), y el punto intermedio no es
   bueno en ninguna de las dos cosas. Los dos extremos ganan por motivos distintos.
4. **Tamano del efecto: pequeno.** d_z de 0.05 a 0.25 y diferencias de 0.002-0.005 de LPIPS, frente a
   los **0.14** que aporta el prior. El numero de vistas es una decision de segundo orden.
5. ⚠ Corrige la lectura del cribado geometrico del 15/09: alli se dijo que "mas vistas empeoran la
   colocacion, que es lo que decide donde cae el prior" y se dejo como hipotesis que 1 vista diera
   mejor imagen. Medido: 1 vista NO gana a 6; empatan. La colocacion no es lo unico que manda.

**DECISION PROPUESTA (pendiente del OK de Luis): 1 VISTA.** Empata con 6 en el analisis conservador y
deja el metodo en **dos imagenes** (una alocentrica + la ego sin el objeto), sin camaras auxiliares.
Ventaja operativa grande: los dias de test dejan de necesitar tres camaras extraidas por dia, que era
lo caro (el 20231027 no tenia la 22070938 y el 20231005 solo tenia la 22139908).
⚠ Con 1 vista desaparece del metodo el "estimar con varias vistas, levantar de una": `--lift first`
pasa a ser irrelevante en el metodo y queda como **ablacion** (levantar de 3 frente a levantar de 1
sigue siendo un resultado claro: IoU 0.337 vs 0.609, gana el 95-97 %).

### STRENGTH CONFIRMADO EN 0.9 CON EL GENERADOR DEL METODO (20/09/2026)

Contraste pareado s0.9 frente a s0.6 sobre `cnet_priorbench3lift1c0` (configuracion `c0`), n=704:
PSNR **+0.66 dB** (p 6e-20 ejemplo, 2e-14 secuencia, gana el 65 %), LPIPS **+0.0023** (p 3.6e-03 /
2.6e-03), SSIM +0.0022 (p 0.014 / **0.084**, marginal), DISTS y CLIP **empate** (p >= 0.39).
⇒ **s0.9**. Importa porque la decision del 14/09 se habia tomado con `base`, que usa el generador
antiguo (DDIM y prompt generico); ahora esta medida con el del metodo y en pareado, no con medias.

### FIGURAS CUALITATIVAS: `fig_compare.py` (20/09/2026)

`server_scripts/fig_compare.py` (en el servidor, plano en `tacoScripts`; solo CPU, entorno `da3`).
Monta una fila por ejemplo con las celdas que se le pidan, recortadas a la bbox de la mascara ego
con 40 px de margen y etiquetadas solo en la primera fila. Columnas: `ego`, `canvas:<setup>:prior|void`,
`ctrl:<setup>:<fuente>`, `res:<setup>:base|void|cnet_<tag>`. Presets `--fig prior|vistas|mapas`.
Los ejemplos se eligen por metrica de un TSV (`--rank-tsv`, `--pick spread|best|worst`) o a mano
(`--seqs`), asi que la seleccion no es interesada. Las rutas de las celdas replican las de
`eval_cnet.py` (`results_cnet_base/.../result_<setup>_{withprior,negro}_7.5_<s>.png` y
`pruebas_cnet/result_cnetdepth_<seq>_f<F>_<setup>_ctrl<tag>_prior_7.5_<s>.png`).

**Tres figuras generadas y revisadas** (frame 45, s0.9, `--pick spread`; copias en `Taco/visualization/`):

- **`fig_prior.png`** (arbol del metodo): ego | lienzo sin objeto | resultado sin prior | lienzo con
  el prior | resultado del metodo. **Es la mejor figura del trabajo**: sin prior el modelo pinta
  **un cucharon dorado** donde va una espatula perforada (caso mediano) y **un telefono movil** donde
  va una tabla ranurada (peor caso). ⇒ sin prior el fallo es **de identidad y pose del objeto**, no de
  acabado; encaja con el d_z 1.7 y el 99 % de victorias de la ablacion.
  ⚠ **Declarar al usarla**: la columna "sin prior" sale del generador ANTIGUO (DDIM) y la del metodo
  del actual; es la mezcla de pipelines del 14/09. La version limpia necesitaria el lienzo negro por
  el pipeline del metodo, que hoy no existe (`batch_cnet_depth.py` siempre parte del prior: es el
  `--canvas` pendiente).
- **`fig_vistas.png`**: ego | metodo con 1, 3 y 6 vistas. Las tres columnas son **indistinguibles a
  ojo**, coherente con los 0.002-0.005 de LPIPS. **Es el argumento visual para quedarse con 1 vista.**
  Ademas ensena una limitacion comun a las tres: el metodo **pinta objeto por encima de los dedos** y
  pierde los agujeros de un escurridor, porque la mascara es la silueta completa e incluye la mano.
- **`fig_oracle.png`** (arbol viejo `taco_out_22139908_d20231020`, prior de malla y peso 0.7 — hay que
  declararlo): ego | sin condicionar | mapa con geometria exacta | oracle. El mapa exacto **se come
  los dedos**; el oracle mantiene la mano. Apoya visualmente la prueba de oclusion: parte de lo que
  gana el oracle es **saber donde esta el oclusor**, invisible para cualquier mapa hecho desde el void.

Los extremos del ranking se repiten en las tres figuras: el mejor caso es siempre
`(scrape off, spatula, pan)/20231020_027` y los peores, tripletes `(cut, knife, plate)`. Los platos
con ranuras y los escurridores (detalle fino de alta frecuencia) son el caso dificil del conjunto.

### LA COTA SUPERIOR, MEDIDA SOBRE EL PRIOR CONGELADO (21/09/2026) — el peso manda si el mapa es exacto

Primera medida del oracle (`da3`: DA3 sobre el frame ego REAL) **sobre el prior del metodo y contra el
generador del metodo**, que es lo que faltaba: hasta ahora solo existia sobre el prior de MALLA, a peso
0.7 y contra `base` (el generador antiguo). Lote: `--setup bench1 --sources da3 --cnet 0.2 0.4 0.7`,
s0.9, 704 ejemplos, arbol `taco_out_metodo_22139908_d20231020`. TSV
`eval_cnet_r256_oracle_bench1_22139908.tsv`; analisis local con `scratchpad/oracle_bench1.py`.

⚠ Antes de copiar los `ego_<F>_<obj>_depthctrl_da3.png` (704) del arbol viejo al del metodo: es el mismo
calculo (DA3 sobre la ego real, sin dependencia del setup), asi que se reusan y se ahorran ~2 h de GPU.

**La referencia `cnet_priorbench3lift1c0` de este lote sale en 18.25 / 0.765 / 0.267 / 0.177 / 0.914,
identica a la fila `bench1` de la prueba de vistas** ⇒ el oracle esta medido sobre el prior de **1 vista**,
el de la configuracion que se congela, con el mismo generador y el mismo strength. Comparacion limpia.

| peso del oracle | PSNR | SSIM | LPIPS | DISTS | CLIP |
|---|---:|---:|---:|---:|---:|
| sin condicionar (`c0`) | 18.25 | 0.765 | 0.267 | 0.177 | 0.914 |
| 0.2 | 18.90 | 0.776 | 0.250 | 0.171 | 0.917 |
| 0.4 | 19.53 | 0.786 | 0.237 | 0.166 | 0.920 |
| **0.7** | **20.02** | **0.794** | **0.228** | **0.163** | **0.921** |

Contrastes pareados contra `c0` (Wilcoxon, n=704 ejemplo / n=176 secuencia):

| peso | dif. LPIPS | d_z | gana | dif. PSNR | p ej / p seq |
|---|---:|---:|---:|---:|---|
| 0.2 | +0.0174 | 0.82 | 84.5 % | +0.65 dB | 2e-84 / 4e-30 |
| 0.4 | +0.0304 | 1.02 | 90.5 % | +1.28 dB | 4e-100 / 1e-30 |
| 0.7 | **+0.0396** | **1.17** | **93.3 %** | **+1.77 dB** | 3e-107 / 1e-30 |

1. **Gana las CINCO metricas con los TRES pesos y en los DOS niveles de agregacion**, sin una sola
   excepcion y con todos los p por debajo de 1e-10 tambien por secuencia. **Es la unica variante de
   todo el trabajo en la que las cinco metricas coinciden**: el desacuerdo pixel/perceptual, que ha
   aparecido seis veces, aqui no sale.
2. **La curva del peso es monotona CRECIENTE y cada escalon es significativo por separado**: 0.4 gana a
   0.2 (LPIPS +0.0129, 77 %, p 2e-63) y 0.7 gana a 0.4 (+0.0093, 75 %, p 1e-48). Es la **contraimagen
   exacta** del mapa legal, cuya curva bajaba (0.1→0.7 empeoraba en los dos strengths).
   ⇒ Frase para la memoria, ya medida y no conjeturada: **un mapa de profundidad aguanta y aprovecha
   tanto peso como exacto sea; el que se puede estimar desde las entradas de la tarea no aguanta
   ninguno.** Esto sustituye a la redaccion vieja ("lo que separa al oracle es la exactitud"), que estaba
   matizada por `meshfull` (geometria exacta que NO aporta): lo que hace falta es exactitud **procedente
   de la imagen objetivo**, y con ella el peso alto deja de ser danino.
3. **Tamano del efecto: d_z 1.17 en LPIPS**, del mismo orden que la ablacion del prior en este mismo lote
   (d_z 1.15-1.74). ⇒ la profundidad exacta vale casi tanto como el prior entero; la estimable, cero.
   En absoluto: 0.040 de LPIPS frente a los ~0.14 del prior, o sea un **28 %**.
4. **CLIP es la unica pequena** (+0.007, 62 % de victorias): `c0` ya da 0.914 y ahi el generador esta
   saturado. La ganancia del oracle es de ESTRUCTURA, no de semantica.
5. ⚠ **El 0.7 no esta acotado por arriba**: sigue siendo el mejor y la curva no se ha aplanado (los
   tramos dan +0.0174, +0.0129, +0.0093: crece menos, pero crece). **Falta el peso 1.0** (~1 h 15 de
   GPU) para poder escribir "el optimo esta en X" en vez de "el mayor que se probo". Va detras del dia
   de test, que ya esta ocupando la GPU.

### EL PRIOR COMO IMAGEN, POR NUMERO DE VISTAS, Y EL COSTE (22-25/09/2026) — pregunta de Jesus

Jesus pregunto, a la vista del empate 1 = 6 vistas en el resultado: cuanto mejora el PRIOR (no el
resultado) frente a la ego real con 1, 3 y 6 vistas, y cuanto cuesta cada una en tiempo.

**Medida del prior**: `eval_prior.py`, generalizado el 22/09 (`--setups`, `--tag`, interseccion de
N mascaras). Mide el `_prior.png` contra el frame ego real, en la region del objeto y con el MISMO
protocolo que el resultado (crop r256 + PAD 20; importa las metricas de `eval_cnet.py`). Es limpio:
el prior parte del void (objeto a negro) y lo no pintado se rellena con `densify`, asi que dentro de
la mascara ningun pixel es la ego original. IoU entre las tres mascaras: **1.000 en los 704**.
TSV `taco_out_metodo_22139908_d20231020/eval_prior_r256_vistas_22139908.tsv`, contrastes
`stats_prior_vistas_22139908.txt` (`stats_cap5.py --pairs`).

| vistas | PSNR | SSIM | LPIPS | DISTS | CLIP |
|---|---:|---:|---:|---:|---:|
| 1 | 16.62 | 0.736 | 0.284 | 0.186 | 0.887 |
| 3 | 16.11 | 0.729 | 0.296 | 0.194 | 0.886 |
| 6 | 17.04 | 0.742 | 0.266 | 0.187 | 0.880 |

Contrastes a nivel de SECUENCIA (n=176, el conservador; positivo = gana la primera):

| par | PSNR | SSIM | LPIPS | DISTS | CLIP |
|---|---|---|---|---|---|
| 6 vs 1 | +0.42 dB, 68 %, p 6e-07 | +0.006, 62 %, p 1e-04 | **+0.0178, d_z 0.58, 74 %, p 1e-11** | empate (p 0.17) | **pierde** −0.0074, 40 %, p 6e-04 |
| 6 vs 3 | +0.93 dB, 93 % | +0.013, 84 % | **+0.0302, d_z 1.27, 91 %** | +0.006, 77 % | **pierde** −0.0066, p 7e-04 |
| 1 vs 3 | +0.51 dB, 72 % | +0.006, 65 % | +0.0124, 69 % | +0.008, 74 % | empate (p 0.44) |

(p < 1e-12 donde no se indica. A nivel de ejemplo, mismos signos; el DISTS de 6 vs 1 sale ahi
p 0.02 a favor de 1 vista y no aguanta por secuencia.)

1. **El prior ordena igual que el resultado: 3 vistas la peor, 6 la mejor, 1 en medio.** La imagen
   intermedia y el resultado final coinciden en el orden de los tres setups.
2. **El generador ATENUA la diferencia entre priors** (ΔLPIPS prior → resultado): 6 vs 1 0.0178 →
   0.0018 (/10), 6 vs 3 0.0302 → 0.0052 (/6), 1 vs 3 0.0124 → 0.0034 (/4). ⇒ con 6 vistas el prior es
   clara y significativamente mejor como imagen, pero casi nada de eso llega al resultado.
   Mecanismo visible en las medias: el LPIPS del resultado se queda en 0.265-0.271 para los tres;
   el generador mejora mucho el prior de 3 vistas (0.296 → 0.271), algo el de 1 (0.284 → 0.267) y
   **casi nada el de 6 (0.266 → 0.265)**. Tres puntos: no afirmar una ley, solo que atenua.
3. **CLIP va al reves: el prior de 6 vistas es el PEOR semanticamente** (0.880 frente a 0.887 de 1
   vista, significativo por secuencia). Septima instancia del desacuerdo entre familias de metricas,
   y la primera medida SIN generador de por medio. En el resultado CLIP empata en los tres (el
   generador lo satura en 0.913-0.914).
4. Refuerza 1 vista en vez de debilitarla: el prior de 6 vistas es mejor, pero el generador lo
   absorbe, y 6 vistas cuestan 3 camaras extraidas mas por dia y un 29 % mas de GPU.

**Coste** (`geometria:` de cada `bench_pilot.sh` en `vistas704.out`, / 704 ejemplos; `bench3` es
proxy exacto de `bench3lift1`: misma pasada de DA3, solo cambia de que vistas se levanta):

| vistas | geometria (s) | por ejemplo | sobre 1 vista |
|---|---:|---:|---:|
| 1 | 8 523 | 12.1 s | — |
| 2 | 9 092 | 12.9 s | +7 % |
| 3 | 9 744 | 13.8 s | +14 % |
| 4 | 10 611 | 15.1 s | +25 % |
| 5 | 10 829 | 15.4 s | +27 % |
| 6 | 10 982 | 15.6 s | +29 % |

- Crece **sublineal**: 6 vistas cuestan un 29 % mas, no 6 veces. DA3 procesa el lote junto.
- ⚠ Incluye `make_depth_control` (el mapa compuesto, ya fuera del metodo): sesga el absoluto hacia
  arriba, no las diferencias (su coste no depende del numero de vistas).
- El coste que de verdad pesa no es la GPU sino **tener las camaras extraidas** (~9 GB de mascaras
  por camara y dia + video): es lo que bloqueaba los dias de test con varias vistas.

**Cobertura directa** (fraccion de la mascara con color proyectado de la exo; el resto lo rellena
`densify`), del TSV del cribado, n=704: 59.1 / 59.5 / 57.9 / 59.2 / 59.5 / 58.4 % para 1-6 vistas
con `--lift first` ⇒ **plana**: se levanta siempre de la principal, las vistas extra no anaden
puntos, solo cambian donde caen y a que profundidad. `bench3` levantando de las tres llega a 70.4 %
y es el peor en todo: mas cobertura no es mejor prior.

### TABLA PARA LOS DIRECTORES Y DIAS DE TEST (25/09/2026)

**Metodo congelado** (validacion = 20231020): DA3 sobre `[exo, ego void]` con **1 vista** (`bench1`),
s0.9, generador de las variantes cnet con **ControlNet a peso 0** (`c0`). Multivista = ablacion.
Tabla pedida (columnas SSIM, PSNR, DISTS, LPIPS, CLIP x100): pix2pix-pix y DiT-pix (Ego-Exo4D, citados),
sin prior, metodo CN 0 / 0.2 / 0.7 (mapa `priorbench1`), cota superior oracle CN 0.7 (`da3`). Varios
dias de test y media (en relativo tambien: el LPIPS absoluto no es comparable entre dias).

**"Sin prior" LIMPIO: `--canvas void`** (`batch_cnet_depth.py`, def. `prior`). Parte de
`ego_<F>_<obj>_<setup>_void.png` con el MISMO generador que el metodo; el resultado acaba en
`_ctrl<tag>_void_7.5_<s>.png` (el de lienzo prior no cambia de nombre). Variante `cnetvoid_<tag>` en
`eval_cnet.py`. `sweep_ctrl.sh VOIDC0=1` la genera a peso 0 con la 1a fuente del SWEEP y la contrasta
contra el `c0` del metodo (positivo = gana el metodo). Quita la mezcla de pipelines del 14/09 en la
ablacion del prior; el `void` viejo (DDIM) se sigue midiendo al lado.
`batch_cnet_full.sh` acepta `STR=` (def. "0.6 0.9"; en test se usa 0.9).

**Dias con la 22139908 extraida en el servidor (25/09)**: solo **20231005** (87 seqs), **20231020**
(235) y **20231027** (154). Los otros 21 dias tienen el ego pero ni mascaras ni video de esa camara.
- 20231005: lote del metodo (`taco_out_metodo_22139908_d20231005`) + sweep `TAG=tabla` lanzado el 25/09.
- 20231027: pendiente, cadena `batch_cnet_full.sh` (bench1, priorbench1, CNET=0, STR=0.9) + sweep.
- Un tercer dia de test exige extraer mascaras + video de la 22139908 (~9 GB por dia).
- **Tercer dia de test: 20230927** (propuesto 25/09). Tripletes que NO estan en 20231005/20231020/
  20231027, por dia: 20230927 **22 de 47 con solo 48 seqs** (el mejor cociente con muchos nuevos);
  20231031 23 de 23 pero 182 seqs (caro); 20230928 15 de 24 (27 seqs, 4o candidato); 20230930 16 de 35
  (63 seqs); 20231103 y 20231104 11. El lote del metodo del 20231005 termino el 22/09 05:14 (e5).
- **DECIDIDO (Luis, 25/09/2026): dias de test = 20231005, 20231027, 20230927 y 20231031.** Los dos
  ultimos hay que extraerlos (mascaras + video de la 22139908) y pasarles la cadena diag geo -> juez SAM
  -> `select_accs.py` -> lote del metodo -> barrido `TAG=tabla`.
- Diagnostico y seleccion hechos el 26-27/09 (`diag_test.out`; geo+SAM: 20230927 ~27 min,
  20231031 ~1 h 35 de juez SAM): **20230927 -> 34 de 48 seqs (70.8 %)**, **20231031 -> 170 de 182
  (93.4 %)**. Listas `taco_out/examples_22139908_<dia>.txt`; arboles de diagnostico
  `taco_out_22139908_d<dia>`.
- **20230927: los 14 descartes tienen `plate` de objetivo** (13 tripletes distintos). IoU medio 0.711
  (192 frames, <0.4: 5). Veredictos: OK 126, EXO_CALIB_MALA 37 (**25 artefacto del juez, 12 reales**,
  `cross_diag.py`), EXO/POSE_MALA 12 (3 seqs `bowl->plate`, 0/4: sospecha de "sin dato"), OCLUIDO 5,
  EGO_DESPLAZADA 3, DUDOSO 1. `select_accs.py` vio 46 seqs de 48: faltan las 2 `(smear, soap, plate)`
  (sin filas de diagnostico; causa sin mirar). ⇒ el filtro sesga el test CONTRA `plate`.
- `select_accs.py --geo diag_align_...tsv --iou-guard 0.6` (27/09): la guarda de IoU pendiente desde
  el 31/08. EXO_CALIB_MALA con IoU exo >= 0.6 cuenta como bueno; ademas cuenta los EXO/POSE_MALA sin
  recall. Sin la opcion, la regla es la de siempre. Probado con TSV sinteticos.
  Pendiente de Luis: aplicarla a los dias de test (ninguno lanzado salvo 20231005, con 1 descarte).

**PRIMER DIA DE TEST, 20231005 (26/09/2026)**, n=320 pareado, s0.9, crop r256 + PAD 20, prior de
1 vista. TSV `taco_out_metodo_22139908_d20231005/eval_cnet_r256_tabla_22139908.tsv` (2240 filas =
320 x 7), contrastes `stats_tabla_22139908.txt`. Barrido: 4 pasadas de ~31 min (320 imagenes) + 25 min
de metricas.

| variante | PSNR | SSIM | LPIPS | DISTS | CLIP |
|---|---:|---:|---:|---:|---:|
| void (generador viejo, DDIM) | 10.83 | 0.559 | 0.415 | 0.286 | 0.851 |
| **sin prior LIMPIO** (`cnetvoid_priorbench1c0`) | 15.29 | 0.741 | 0.325 | 0.221 | 0.888 |
| base (prior, generador viejo) | 18.08 | 0.805 | 0.297 | 0.202 | 0.879 |
| **metodo CN 0** | 17.15 | 0.806 | 0.292 | 0.196 | 0.901 |
| metodo CN 0.2 | 17.29 | 0.809 | 0.287 | 0.194 | 0.902 |
| metodo CN 0.7 | 17.08 | 0.806 | 0.295 | 0.197 | 0.898 |
| oracle CN 0.7 (`da3`) | 18.25 | 0.828 | 0.255 | 0.183 | 0.908 |

- El `void` viejo reproduce el del lote anterior de este dia (0.415 a s0.9): control OK.
- ⚠⚠ **Con el "sin prior" limpio la aportacion del prior ENCOGE ~3.5x**: LPIPS 0.325 -> 0.292 (0.033)
  frente a 0.415 -> 0.297 (0.118) con el void viejo. El generador del metodo SIN prior ya pinta mucho
  mejor que el viejo (0.325 vs 0.415, +4.5 dB). Hipotesis NO medida: el prompt con el nombre del objeto
  (`tgt(acc)` = objetivo del triplete) le da la identidad que el void viejo no tenia (el "telefono" de
  `fig_prior.png`). ⇒ Pregunta abierta para Jesus: ¿el nombre del objeto es una entrada legal?
  Las cifras de la ablacion del prior de todo lo anterior (d_z 1.0-3.7) usan el void viejo: mezclan pipeline.
- CN 0.2 algo mejor que CN 0 (0.287 vs 0.292) en este dia; significancia pendiente de `stats_tabla`.
- Oracle a 0.7 frente a CN 0: 0.037 de LPIPS, como en validacion (0.040).
- **Contrastes** (`stats_tabla_22139908.txt`, ejemplo n=320 / secuencia; positivo = gana la 1a):
  prior limpio (CN 0 vs `cnetvoid`): gana las cinco, LPIPS +0.033, d_z 0.52 / 0.65, 70 %; SSIM d_z
  0.78 / 0.90. Oracle vs CN 0: LPIPS +0.038, d_z 1.04 / 1.51, 89 % / 97 %. **CN 0.2 vs CN 0 en este dia
  de test gana SSIM/LPIPS/DISTS** (LPIPS +0.0049, d_z 0.21, 61 %, p Holm 0.0007 ejemplo y 0.013
  secuencia), PSNR y CLIP empatan. En validacion (s0.9, prior de 3 vistas) empataban. El metodo ya
  estaba congelado en CN 0: no se cambia mirando test; se reporta.

**`--prompt old` (26/09/2026, pedido por el director)**: `batch_cnet_depth.py --prompt obj|old` (def.
`obj`). `old` = prompt Y negativo literales del generador viejo (AutoInpainting_taco.py), sin el nombre
del objeto; `--neg` los sigue pudiendo sobrescribir. Nombre `..._<canvas>_pold_<g>_<s>.png`, variantes
`cnetpold_<tag>` / `cnetvoidpold_<tag>` en `eval_cnet.py`. `sweep_ctrl.sh` con `PROMPT=old`, y
`EXTRA_VARS` / `EXTRA_PAIRS` para medir en la misma pasada las variantes ya generadas con el prompt del
objeto y contrastarlas pareadas (positivo = gana el prompt con el objeto). Sigue sin aislarse lo demas
del generador viejo (DDIM, guidance_rescale, mascaras del IP-Adapter): solo cambia el texto.

**RESULTADO `--prompt old` en el 20231005 (27/09/2026)**, n=320, s0.9, crop r256 + PAD 20. TSV
`taco_out_metodo_22139908_d20231005/eval_cnet_r256_tablapold_22139908.tsv` (3841 = 320 x 12),
contrastes `stats_tablapold_22139908.txt`. 4 pasadas nuevas, 3 h 20 en total con las metricas.

| variante | prompt objeto (PSNR/SSIM/LPIPS/DISTS/CLIP) | prompt antiguo |
|---|---|---|
| sin prior limpio (c0, lienzo void) | 15.29 / 0.741 / 0.325 / 0.221 / 0.888 | 14.73 / 0.735 / 0.336 / 0.229 / 0.881 |
| metodo CN 0 | 17.15 / 0.806 / 0.292 / 0.196 / 0.901 | 17.06 / 0.809 / 0.298 / 0.199 / 0.894 |
| metodo CN 0.2 | 17.29 / 0.809 / 0.287 / 0.194 / 0.902 | 17.21 / 0.813 / 0.294 / 0.198 / 0.895 |
| metodo CN 0.7 | 17.08 / 0.806 / 0.295 / 0.197 / 0.898 | 17.06 / 0.811 / 0.300 / 0.201 / 0.891 |
| oracle CN 0.7 | 18.25 / 0.828 / 0.255 / 0.183 / 0.908 | 18.20 / 0.831 / 0.265 / 0.188 / 0.900 |
| (void viejo DDIM / base viejo) | 10.83 / 0.559 / 0.415 / 0.286 / 0.851 · 18.08 / 0.805 / 0.297 / 0.202 / 0.879 | |

- **El nombre del objeto NO explica el salto del sin prior**: con el prompt antiguo el sin prior limpio
  sale en 0.336, a 0.011 del 0.325 y a 0.079 del 0.415 del void viejo. ⇒ ~12 % del salto es el texto;
  ~88 % es otra cosa del generador viejo (DDIM, guidance_rescale 0.7 o mascaras del IP-Adapter; sin
  aislar cual).
- **Esa otra cosa solo pesa con el lienzo negro**: con prior, `base` (generador viejo) 0.297 y CN 0
  con prompt antiguo 0.298 empatan en LPIPS (DISTS 0.202 / 0.199). El generador viejo falla mucho mas
  que el nuevo cuando no tiene prior. ⇒ el tamano de la ablacion del prior depende de con que
  generador se haga el "sin prior": la limpia es con el mismo del metodo.
- **Prompt con objeto frente a antiguo, mismas variantes**: gana LPIPS (+0.005 a +0.011), DISTS y CLIP
  en todas (p<1e-4), **pierde SSIM en todas las que llevan prior** (−0.003 a −0.005, 31-38 % de
  victorias; en el sin prior GANA SSIM, +0.005), PSNR empata salvo en el sin prior (+0.56 dB). Octava instancia del desacuerdo pixel/perceptual. Efecto pequeno
  (d_z 0.25-0.52).
- **Ninguna conclusion cambia con el prompt antiguo**: prior limpio CN 0 vs sin prior +0.0385 LPIPS
  (d_z 0.63, 72 %; con el objeto 0.033); oracle vs CN 0 +0.033 (d_z 1.01, 88 %); CN 0.2 vs CN 0
  +0.0042 LPIPS y +0.0044 SSIM (p Holm 0.008), mismo patron que con el objeto; CN 0.7 empata con CN 0.
- Pendiente (Luis + Jesus): si el nombre del objeto es entrada legal (el benchmark no da texto). Quitarlo
  cuesta ~0.005 de LPIPS al metodo. Si se quita, la validacion (20231020) se midio con el prompt del
  objeto: repetir CN 0 con `--prompt old` en los 704 para que validacion y test usen el mismo generador.

**DECIDIDO (28/09/2026, Luis tras hablar con el director): METODO = prompt GENERICO (`--prompt old`) +
6 VISTAS (`bench6lift1`).** Sustituye al congelado del 25/09 (1 vista, prompt con el objeto).
- Argumento del director: se vende el **IP-Adapter con el recorte exo como la informacion semantica**
  del metodo. El nombre del objeto en el prompt pasa a **comparativa** ("cuanta semantica le falta al
  recorte de imagen"), no al metodo. Que la mejora con el nombre sea pequena (~0.005 LPIPS con prior)
  se lee como que el recorte ya aporta casi toda la semantica.
- ⚠ Para AFIRMAR que el IP-Adapter aporta la semantica falta la ablacion sin el (`--ip-scale 0`);
  hoy `ip_scale` NO va al nombre del resultado de `batch_cnet_depth.py` y pisaria el del metodo.
- 6 vistas = 22139908 (principal) + 22070938 22139905 22139909 22139906 21218078. En validacion
  (20231020, 704) el prior de 6 vistas existe; el c0 con prompt del objeto tambien (empata con 1 vista).
- Consecuencias: (1) los dias de test necesitan las 6 camaras (hoy solo esta la 22139908 en los
  cuatro); las extra piden video + mascaras porque `project_mesh_taco.py` carga el labelmap para la
  IoU exo; (2) `batch_cnet_full.sh` no pasa `--prompt`; (3) el `tablapold` del 20231005 es de 1 vista
  y hay que rehacerlo con `bench6lift1`.
- **HECHO (29/09/2026)**: (1) las 6 camaras estan extraidas (video + mascaras) en los 4 dias de test:
  87 / 154 / 48 / 182 seqs en 20231005 / 20231027 / 20230927 / 20231031, todas iguales a la 22139908.
  (2) `batch_cnet_full.sh` acepta `PROMPT=obj|old` (a `--prompt` y a las variantes `cnetpold_*` de la
  etapa 5), `IP=` (escala del IP-Adapter) y `SKIP_BASE=1` (salta la etapa 2, base/void del generador
  viejo, y la 4, montajes: el metodo no los usa). (3) `--ip-scale` va al NOMBRE del resultado si no es
  0.9 (`..._<canvas>[_pold]_ip<x>_...`), variante `cnet[void][pold]ip<x>_<tag>` en `eval_cnet.py`
  (regex) y `IP=` en `sweep_ctrl.sh`. Con 0.9 no cambia ningun nombre. Ablacion sin IP-Adapter: `IP=0`.
- **VALIDACION del metodo nuevo (29/09/2026)**, 704, s0.9, prior de 6 vistas, c0 (sin ControlNet), crop r256.
  TSV `taco_out_metodo_22139908_d20231020/eval_cnet_r256_c0pold_bench6lift1_22139908.tsv`
  (mapa `priorbench3lift1`: a peso 0 no cuenta). PSNR/SSIM/LPIPS/DISTS/CLIP:
  prompt objeto 18.32 / 0.766 / 0.265 / 0.176 / 0.913 · **prompt generico (METODO) 18.32 / 0.770 / 0.272 /
  0.179 / 0.907**. Mismo patron que en el 20231005 con 1 vista: el nombre gana LPIPS (0.007), DISTS y
  CLIP, pierde SSIM, empata PSNR. Contraste pareado: pendiente (`stats_cap5.py --pairs`).
- **TEST 20230927 con el metodo (29/09/2026)**: 136/136 ejemplos, 0 fallos. `taco_out_metodo_22139908_d20230927`,
  TSV `eval_cnet_r256_bench6lift1_22139908.tsv`: 17.26 / 0.775 / 0.289 / 0.197 / 0.899. **2 h 44** (e1 2 h 24 =
  63 s/ejemplo con 6 vistas y 5 siluetas extra; e3 13 min; e5 7 min). Faltan las filas de la tabla
  (sin prior limpio, CN 0.2/0.7, oracle): `sweep_ctrl.sh` con `SKIP_BASE=1` (anadido el 29/09: sin el,
  mide `void`/`base`, que no existen en estos arboles, y las medias pareadas salen vacias).
- **TABLA DEL 20230927 (29/09/2026)**, `sweep_ctrl.sh TAG=tabla6 PROMPT=old SKIP_BASE=1 VOIDC0=1 STR=0.9`,
  n=136 pareado (34 seqs), crop r256 + PAD 20. TSV `taco_out_metodo_22139908_d20230927/eval_cnet_r256_tabla6_22139908.tsv`,
  contrastes `stats_tabla6_22139908.txt`. **1 h 23** (mapas oracle 22 min = 9.8 s/frame; cada pasada de 136
  imagenes 13 min 15 s; metricas 7 min 40 s). PSNR / SSIM / LPIPS / DISTS / CLIP:

  | fila | variante | PSNR | SSIM | LPIPS | DISTS | CLIP |
  |---|---|---:|---:|---:|---:|---:|
  | sin prior limpio | `cnetvoidpold_priorbench6lift1c0` | 15.73 | 0.717 | 0.314 | 0.218 | 0.893 |
  | **metodo CN 0** | `cnetpold_priorbench6lift1c0` | 17.26 | 0.775 | 0.289 | 0.197 | 0.899 |
  | metodo CN 0.2 | `cnetpold_priorbench6lift1c0.2` | 17.06 | 0.775 | 0.287 | 0.199 | 0.898 |
  | metodo CN 0.7 | `cnetpold_priorbench6lift1` | 16.64 | 0.769 | 0.300 | 0.203 | 0.899 |
  | oracle CN 0.7 | `cnetpold_da3` | 18.34 | 0.796 | 0.258 | 0.188 | 0.906 |

  - **Prior** (CN 0 vs sin prior): gana SSIM/LPIPS/DISTS en los dos niveles (LPIPS +0.026, d_z 0.49 / 0.73,
    74 % / 79 %); PSNR gana por ejemplo (p Holm 6e-5) y queda marginal por secuencia (0.062); CLIP no separa.
    Mejora relativa LPIPS **8.2 %** (en el 20231005 con prompt generico y 1 vista: 0.336 -> 0.298, 11.4 %).
  - **CN 0.2 vs CN 0: empate en las cinco** en los dos niveles (p Holm >= 0.45). En el 20231005 (1 vista)
    CN 0.2 ganaba SSIM/LPIPS/DISTS; aqui no.
  - **CN 0.7 vs CN 0: pierde** LPIPS (-0.0115, 41 %), DISTS y PSNR (p Holm <= 0.01 en los dos niveles);
    SSIM y CLIP empatan. Mismo signo que la curva del mapa legal en validacion.
  - **Oracle vs CN 0**: gana PSNR/SSIM/LPIPS/DISTS (LPIPS +0.031, d_z 0.97 / 1.77, 85 % / 94 %); CLIP
    marginal (Holm 0.078 ejemplo, 0.018 secuencia). Contra el mapa legal al mismo peso (0.7): +0.0425 LPIPS,
    gana el 90 % / 97 %. Del sin prior al oracle, LPIPS -17.8 %; del sin prior al metodo, -8.2 %.
  - n=34 secuencias: el nivel secuencia tiene poca potencia; lo que empata aqui puede separarse en los
    dias grandes.
- **TABLAS DEL 20231005 Y DEL 20231027 (30/09/2026)**, mismo barrido (`TAG=tabla6 PROMPT=old SKIP_BASE=1
  VOIDC0=1 STR=0.9`), prior de 6 vistas, crop r256 + PAD 20. TSV y contrastes con el mismo nombre dentro de
  `taco_out_metodo_22139908_d20231005` (n=320, 86 seqs) y `..._d20231027` (n=525, 132 seqs).
  PSNR / SSIM / LPIPS / DISTS / CLIP:

  | fila | 20231005 | 20231027 |
  |---|---|---|
  | sin prior limpio | 14.73 / 0.735 / 0.336 / 0.229 / 0.881 | 13.09 / 0.648 / 0.425 / 0.256 / 0.860 |
  | **metodo CN 0** | 16.97 / 0.808 / 0.298 / 0.199 / 0.893 | 17.77 / 0.776 / 0.347 / 0.206 / 0.884 |
  | metodo CN 0.2 | 17.08 / 0.813 / 0.294 / 0.199 / 0.892 | 17.91 / 0.781 / 0.342 / 0.206 / 0.885 |
  | metodo CN 0.7 | 16.94 / 0.810 / 0.303 / 0.202 / 0.889 | 17.86 / 0.783 / 0.346 / 0.208 / 0.882 |
  | oracle CN 0.7 | 18.14 / 0.830 / 0.266 / 0.188 / 0.898 | 19.10 / 0.804 / 0.305 / 0.196 / 0.889 |

  - **Control**: el sin prior del 20231005 sale IDENTICO al del barrido `tablapold` de 1 vista
    (14.73 / 0.735 / 0.336 / 0.229 / 0.881): el lienzo negro no depende del numero de vistas. Y el CN 0
    de 6 vistas empata con el de 1 vista con prompt generico (LPIPS 0.298 los dos; sin contraste pareado).
  - **Prior** (CN 0 vs sin prior): gana las CINCO metricas en los dos dias y los dos niveles.
    LPIPS +0.038 (d_z 0.63 / 0.78, 72 % / 77 %) y +0.078 (d_z 0.95 / 1.10, 87 % / 92 %).
    Mejora relativa LPIPS: **11.3 %** (20231005) y **18.4 %** (20231027); 8.2 % en el 20230927.
  - **Oracle vs CN 0**: gana las cinco en los dos dias y niveles. LPIPS +0.033 (d_z 1.02 / 1.65,
    85 % / 95 %) y +0.042 (d_z 1.05 / 1.78, 90 % / 98 %). CLIP es la floja (57 % de victorias).
    Mejora relativa sin prior -> oracle: 20.8 % y 28.2 %. El metodo cubre el **54 %** y el **65 %** del
    camino sin prior -> oracle en LPIPS (45 % en el 20230927).
  - **CN 0.2 vs CN 0: NO es un empate en todos los dias.** 20230927: empate en las cinco. 20231005: gana
    SSIM (+0.0044, Holm 4e-9 / 2e-5) y LPIPS (+0.0040, Holm 0.009 ejemplo, **0.062 secuencia**).
    20231027: gana PSNR (+0.14 dB), SSIM (+0.0051) y LPIPS (+0.0051) en los dos niveles (Holm <= 0.0015);
    DISTS y CLIP empatan siempre. Efecto pequeno (d_z 0.2-0.5). El metodo esta congelado en CN 0 y no se
    cambia mirando test; ⚠ el CN 0.2 del metodo NUEVO (6 vistas + prompt generico) **no esta medido en
    validacion**: la decision CN 0 salio del generador con el prompt del objeto y 3 vistas.
  - **CN 0.7 vs CN 0**: 20231005 empate tras Holm (LPIPS -0.0046, Holm 0.09); 20231027 gana SSIM
    (+0.0066) y pierde DISTS solo por ejemplo (Holm 0.035); LPIPS empata. En el 20230927 perdia LPIPS.
    Mismo signo general que la curva del mapa legal: a peso alto no ayuda.
  - Coste: metodo 20231005 **4 h 15**, su tabla ~2 h 23; metodo 20231027 **~10 h 03** (528 ejemplos),
    su tabla **3 h 54** (pasadas de 525 imagenes ~51 min, 5.8 s/img; metricas 29.5 min).
  - Fallos del lote del 20231005: 24 = 23 en f105 + 1 en f75, **todos por video corto**. El de f75 es una
    seq cuyo video exo tiene **74 frames** (`IndexError: frame 75 no leido (video tiene 74)` en
    `load_mask` -> `extract_frames_taco`), asi que pierde f75 y f105. 344 - 24 = 320 ejemplos medidos.

- **TABLA DEL 20231031 (01/10/2026, cadena `metodo_y_tabla6.out`)**, mismo barrido, n=675 de 680 (170 seqs),
  `taco_out_metodo_22139908_d20231031`. PSNR / SSIM / LPIPS / DISTS / CLIP:
  sin prior 13.20 / 0.685 / 0.394 / 0.244 / 0.858 · **CN 0 16.77 / 0.775 / 0.325 / 0.199 / 0.884** ·
  CN 0.2 16.86 / 0.779 / 0.320 / 0.198 / 0.884 · CN 0.7 16.70 / 0.778 / 0.328 / 0.202 / 0.878 ·
  oracle 18.07 / 0.802 / 0.281 / 0.187 / 0.892.
  - Prior: gana las cinco en los dos niveles; LPIPS +0.069 (d_z 1.01 / 1.45, 88 % / 96 %), **17.5 %** relativo.
  - Oracle vs CN 0: gana las cinco; LPIPS +0.044 (d_z 1.03 / 1.63, 90 % / 99 %). El metodo cubre el **61 %**
    del camino sin prior -> oracle.
  - CN 0.2 vs CN 0: gana SSIM (+0.0040) y LPIPS (+0.0051) en los dos niveles; PSNR y DISTS no tras Holm;
    CLIP empata. ⇒ **CN 0.2 da mejoras pequenas en 3 de 4 dias de test** (empata en el 20230927).
  - CN 0.7 vs CN 0: gana SSIM (+0.003), pierde DISTS (-0.003) y CLIP (-0.006); LPIPS empata.
  - Las 90 lineas `[fail` del log cubren la cadena ENTERA (varios dias y etapas): no son fallos del 20231031.
    Lo que cuenta es n=675 de 680 (5 sin medir; causa sin mirar, probablemente video corto en f105).
- **MEDIA DE LOS CUATRO DIAS DE TEST** (calculada de las medias por dia redondeadas; error < 0.0005).
  Por ejemplos (n=1656) | por dias. PSNR / SSIM / LPIPS / DISTS / CLIP x100:

  | fila | por ejemplos | por dias |
  |---|---|---|
  | sin prior | 13.67 / 0.686 / 0.386 / 0.243 / 86.6 | 14.19 / 0.696 / 0.367 / 0.237 / 87.3 |
  | **metodo CN 0** | 17.17 / 0.782 / 0.324 / 0.201 / 88.7 | 17.19 / 0.784 / 0.315 / 0.200 / 89.0 |
  | CN 0.2 | 17.25 / 0.786 / 0.319 / 0.201 / 88.7 | 17.23 / 0.787 / 0.311 / 0.201 / 89.0 |
  | CN 0.7 | 17.11 / 0.785 / 0.327 / 0.204 / 88.3 | 17.04 / 0.785 / 0.319 / 0.204 / 88.7 |
  | oracle 0.7 | 18.43 / 0.808 / 0.284 / 0.190 / 89.3 | 18.41 / 0.808 / 0.278 / 0.190 / 89.6 |

  Mejora relativa del prior en LPIPS por dia: 8.2 / 11.3 / 18.4 / 17.5 % (20230927 / 1005 / 1027 / 1031).
  Del sin prior al oracle: 17.8 / 20.8 / 28.2 / 28.7 %. El metodo cubre 45 / 54 / 65 / 61 % de ese camino.
- **DECIDIDO (Luis, 03/10/2026): los contrastes estadisticos NO van a la memoria** (los directores no los
  pidieron). Fuera "Statistical testing" del 5.1, las filas de significancia del B.3 y el anexo C.2. Al
  redactar, las diferencias de ~0.005 de LPIPS (CN 0.2 vs CN 0) no se presentan como mejoras: se dan
  las cifras y se dice que son pequenas frente al prior y al oracle.
- **Decisiones frente a ablaciones (03/10/2026).** Las decisiones (5.3) se toman en validacion con la
  configuracion vigente en cada momento y se declara; las ablaciones (5.5) se hacen con la configuracion
  congelada y se leen en test, salvo la semantica (prompt, IP=0) y la curva del peso del oracle, que van
  en validacion. Resultados finales = test. La tabla6 completa en validacion deja de hacer falta; lo que
  falta es CN 0.2 con 6 vistas y prompt generico en los 704 (para que la decision CN 0 se tome con el
  metodo final; receta `TAG=cn02val` con `sweep_ctrl.sh`, ~3 h estimadas porque hay que generar los
  mapas `priorbench6lift1`), `IP=0` y el oracle a 1.0.

### DECISIONES DEL 03/10/2026 — plan de la memoria en `Memoria/PLAN_memoria_03oct.md`

El plan completo (indice, cambios por apartado SEGURO / ESPERA / [RAMA], cifras y figuras) esta en
`C:\Users\Luis\Documents\TFM\Memoria\PLAN_memoria_03oct.md`, escrito para pasarlo a otra instancia.
**DECIDIDO (Luis):**
1. Alejandro Perez Yus solo en los agradecimientos; la portada no se toca.
2. **Media de test POR DIAS** (cada dia = una sesion de grabacion). Tablas por dia al C.2.
3. Criterio de las 6 vistas: algo mejores en validacion (prior 0.266 vs 0.284 LPIPS; resultado 0.265 vs
   0.267), y la ablacion de vistas ensena que con 1 exo + 1 ego sale casi igual (el metodo no necesita
   multivista).
4. Guarda de IoU: se DECLARA (filtro conservador, sesgo contra `plate`) y NO se aplica.
5. Anexo A.1: calendario hasta octubre de 2026 (14 meses); solo se mueven las filas de Jul-Oct con
   hechos conocidos (pipeline +S, experimentos J-O, redaccion A-O).
6. **RAMA PENDIENTE DEL CN 0.2 — criterio fijado ANTES de ver `cn02val`:** CN 0.2 entra en el metodo si
   en los 704 (6 vistas, prompt generico, s0.9) su LPIPS medio < 0.272 (CN 0) y no bajan ni SSIM (0.770)
   ni PSNR (18.32); comprobacion interna por secuencia (no va al texto). Rama A = ControlNet 0.2 con el
   mapa DA3 sobre el prior en el metodo y la ablacion de profundidad pasa a ser CN 0 / 0.7 / oracle;
   rama B = CN 0, el ControlNet es solo ablacion. En test (media por dias) CN 0.2 da LPIPS 0.311 vs 0.315.
- `fig_compare.py` reescrito (03/10): rutas del generador del metodo con la sintaxis de eval_cnet
  (`cnet[void][pold][ip<x>]_<tag>`), celdas exo (`exo`, `sil`, `annot`, `exodepth`, `ref`), `mask`,
  sufijo `*` = frame completo, rotulos negros sobre blanco a 1.6 % del ancho total, ranking filtrado por
  frame (antes cogia el minimo de los 4 frames), `--minis DIR` para las miniaturas de los diagramas, y
  presets `galeria`, `prior`, `procedencia`, `control`, `oracle`, `minis` (los viejos: `vistas`,
  `prior_ddim`, `mapas`). Default `--setup bench6lift1`. Probado con un arbol falso. Copia de la version
  del 20/09 en el scratchpad de la sesion del 03/10.
- `exodepth` (mini_depth) no lo escribe el lote: hay que correr denseDA3 con `--dump-depth` sobre una
  COPIA del frame (`exo_<F>_<obj>_benchdepth_vis.png`), para no tocar el arbol medido.

### ✅ RAMA A DECIDIDA (03/10/2026, noche): el metodo lleva ControlNet-depth a 0.2

`cn02val` (704, s0.9, 6 vistas, prompt generico), PSNR / SSIM / LPIPS / DISTS / CLIP:
CN 0 18.3153 / 0.7703 / 0.2720 / 0.1793 / 0.9074 · **CN 0.2 18.3825 / 0.7725 / 0.2697 / 0.1784 / 0.9103**.
Criterio fijado antes (LPIPS < 0.272, SSIM y PSNR sin bajar): **se cumple** en las tres; por secuencia
LPIPS se sostiene (p Holm 0.033, 57 %), SSIM y CLIP tambien; PSNR y DISTS no separan. El CN 0 de este
TSV reproduce el de la validacion del 29/09 (control).
- **METODO CONGELADO = 6 vistas + prompt generico + s0.9 + ControlNet 0.2 con el mapa DA3 sobre el
  prior** (`cnetpold_priorbench6lift1c0.2`; mapa `depthctrl_priorbench6lift1`). Supersede el "CN 0" del 28/09.
- Cadena de aportaciones (media por dias de test, LPIPS), todo con el mismo generador: sin prior 0.368 ->
  prior sin profundidad (CN 0) 0.315 -> metodo (CN 0.2) 0.311 -> oracle 0.7 0.277. La ablacion del prior
  se lee CN 0 vs sin prior (los dos sin ControlNet); no comparar sin prior con el metodo como "el prior".
- `IP=0` (lanzado 03/10) va a CN 0 contra CN 0: ablacion semantica sin profundidad, como la del prompt.
- `fig_compare.py`: METODO = `cnetpold_prior{S}c0.2`, SIN_PROF = `...c0`; galeria = ego | sin prior |
  prior sin profundidad | metodo | oracle; preset `prior` compara a CN 0; `minis` anade `mini_ctrl`.
  Probado en el arbol falso. Copia de la version CN 0 en el scratchpad (`fig_compare_03oct_c0.py`).
- Veredictos y cruce IoU x juez de los dias de test: en el plan (§4.7). En test, 79 de 107 marcas
  EXO_CALIB_MALA (74 %) son artefacto del juez (25/37, 1/1, 31/33, 22/36). El 20230927 tiene 48 seqs y
  solo 46 diagnosticadas (las 2 `(smear, soap, plate)` sin filas).

### IP=0 Y ORACLE A 1.0 EN VALIDACION (04/10/2026)

Validacion 704, s0.9. TSV `taco_out_metodo_22139908_d20231020/eval_cnet_r256_{ip0val,oracle10}_22139908.tsv`.
- **Sin IP-Adapter** (`cnetpoldip0_priorbench6lift1c0`, 6 vistas, prompt generico, CN 0), PSNR / SSIM /
  LPIPS / DISTS / CLIP: 17.80 / 0.745 / 0.283 / 0.197 / 0.864, frente a CN 0 con IP-Adapter 18.32 / 0.770 /
  0.272 / 0.179 / 0.907 (identico a `cn02val`: control). Empeoran las cinco, sobre todo CLIP (-0.043).
  Quitar el nombre del prompt costaba ~0.007 LPIPS y poco CLIP ⇒ **la semantica la lleva el recorte exo**.
- **Oracle a peso 1.0** (lote del 21/09: prior de 1 vista, prompt con objeto; referencia 18.25 / 0.765 /
  0.267): 1.0 → 20.03 / 0.795 / **0.226** / 0.163 / 0.921, frente a 0.7 → 20.02 / 0.794 / 0.228 / 0.163 /
  0.921. **La curva se aplana entre 0.7 y 1.0**: optimo en 0.7-1.0; la cota se da a 0.7 (el de test).
- `--prompt en` (04/10): `batch_cnet_depth.py` acepta el prompt generico traducido al ingles (sufijo
  `_pen`, variante `cnetpen_<tag>` en `eval_cnet.py`). El del metodo es castellano literal y los
  codificadores de SDXL son CLIP en ingles. Comprobacion rapida en marcha: f45 de los 704 (176), CN 0.2,
  contra `cnetpold_priorbench6lift1c0.2`. Si el ingles no gana > ~0.005 de LPIPS, se queda el castellano y
  se declara en el anexo B.
  **HECHO (04/10):** Resultado (f45, 176 seqs, CN 0.2, 6 vistas, s0.9), PSNR / SSIM / LPIPS / DISTS / CLIP: castellano (metodo) 18.42 / 0.774 / 0.267 / 0.180 / 0.912 · ingles 18.31 / 0.769 / 0.263 / 0.178 / 0.912. El ingles gana LPIPS por 0.003 (64 % de seqs) y DISTS por 0.002 (no tras Holm), pierde SSIM por 0.005 (70 % gana el castellano) y empata PSNR y CLIP. Por debajo del umbral fijado antes (0.005 de LPIPS) y mismo desacuerdo pixel/perceptual que el nombre del objeto ⇒ **se queda el castellano**; se declara en el anexo B. n=176 de un frame: no va a la memoria como cifra.
  ⚠ Al relanzar, exportar `TACO_OUT` en la misma linea: sin el, el script salta
  todo ("generados=0 ya existian=0").

### RESULTADOS CPU DEL 03/10/2026 (tarde) — oclusion en test, tripletes, medias exactas

- **`cn02val` TERMINADO** (17:53, 704 generados). Faltan sus medias para aplicar el criterio fijado
  (CN 0.2 entra si LPIPS < 0.272 y SSIM >= 0.770 y PSNR >= 18.32). Luis prefiere la rama A; decide el
  criterio.
- **Oclusion en test** (`occlusion_test4_22139908.txt`, 4 dias, s0.9, n=1656; visible 1408, dudosa 36,
  ocluida 143, desplazada 69). Cuanto empeora el LPIPS de visible a ocluida: sin prior +0.044, CN 0
  +0.027, CN 0.2 +0.028, CN 0.7 +0.041, **oracle +0.014**. El oracle es el que menos sufre la mano; el
  mapa estimable a peso alto, el que mas. Criterio del 15/09 (oracle vs CN 0.7: ocluida 0.068 > visible
  0.041, Spearman secuencia -0.31) se cumple, PERO el control (prior vs sin prior) tampoco sale plano
  (+0.017 en ocluidos, Spearman -0.17), y con visibilidad >= 0.85 el oracle sigue ganando al metodo
  0.033. ⇒ la mano explica una parte PEQUENA de la ventaja del oracle (si los ocluidos ganasen como los
  visibles, la media bajaria de 0.041 a 0.040). No escribir "la ventaja del oracle es la mano".
- **Tripletes** (`conjuntos_tripletes.txt`): validacion 176 seqs / 23 tripletes; test 34/34, 86/32,
  132/11, 170/23 (0927/1005/1027/1031); **test 90 tripletes distintos, 74 no estan en validacion**;
  97 distintos en total de 151 en disco.
- **Medias exactas por dias** (`medias_dia.tsv`): corrigen CN 0 DISTS 0.201, CN 0.7 PSNR 17.03,
  oracle LPIPS 0.277, sin prior LPIPS 0.368. Plan actualizado (§4.5-4.7).
- Gantt: OK de Luis tal como esta en el plan. Guarda de IoU: se declara (confirmado).

### ESTRUCTURA DE LA MEMORIA REVISADA (01/10/2026) — propuesta, pendiente del OK de Luis

Revision de todos los .tex que compila main.tex frente a lo decidido del 14/09 al 30/09. Lo que obliga a
cambiar la estructura: el ControlNet sale del metodo (15/09); el metodo queda congelado en 6 vistas +
prompt generico + s0.9 + CN 0 (28/09); el "sin prior" limpio pasa por el mismo generador (25/09); y el
diseno es validacion (20231020) + test (20230927, 20231005, 20231027, 20231031).

Indice propuesto (solo lo que cambia):
- 4.2.2 NUEVA "Estimating from several views, lifting from one" (resuelve el \pend del 4.2.1).
- 4.3 = 4.3.1 "Prior and visual reference" + 4.3.2 NUEVA "Generation settings" (prompt generico,
  strength 0.9, guidance, resize y compositado). Las antiguas 4.3.2 (ControlNet) y 4.3.3 (fuentes del
  mapa) se MUEVEN al 5.5.2. El mapa compuesto (`projected`/`bench3lift1`) desaparece de la memoria: solo
  se comparo con el otro en n=40. Figura 4.5 sin la rama del mapa de control ni el ControlNet.
- Cap. 5: 5.1 setup (SIN "Statistical testing": decidido 03/10) · 5.2 geometria estimada (sin ctrl_mae) · 5.3
  "Configuration chosen on the validation set" (strength, vistas, prompt, peso del ControlNet,
  configuracion congelada) · 5.4 "Results on the test days" (SUBE) · 5.5 Ablations (BAJA): prior, mapa
  estimable, cota superior y NUEVA 5.5.4 "Semantic conditioning: text prompt and visual reference" ·
  5.6 Discussion.
- Anexo C: + C.2 tablas completas por dia de test (sin contrastes, 03/10); + C.3 geometria de 1 a 6
  vistas (opcional).
- Orden del cap. 5 (test antes que ablaciones): el sin prior limpio y el oracle con la configuracion
  congelada solo existen en los dias de test; en validacion el sin prior es el del generador viejo.
- B.1 (verificado 03/10 en denseDA3_taco.py): la fila de solidificacion SIGUE valiendo, se aplica a la
  silueta ego (solidify_mask, cierre eliptico 15x15) en todos los setups que no son `da3`; falta la fila
  del relleno del prior: cv2.inpaint TELEA, radio 3, en los pixeles de la mascara sin color proyectado.

Hechos encontrados en la revision (verificados en el codigo):
- El prompt generico del metodo es LITERALMENTE castellano: OLD_PROMPT = "alta resolución, render 8k,
  obra maestra fotográfica, hiperrealista" y OLD_NEG = "baja calidad, artefactos, deforme, geometría
  pobre, peor calidad, resolución baja" (batch_cnet_depth.py). Citarlo literal en el anexo B.
- Todas las variantes de las tablas actuales pasan por el MISMO generador (pipeline ControlNet; a escala
  0 el denoiser queda intacto): sobra la fila "Not shared: sampler" del anexo B.
- fig_compare.py no monta resultados `pold` ni el lienzo void del generador del metodo (la ruta de
  `res:` lleva `_prior_` fijo y no admite `_pold`): ampliarlo antes de rehacer las figuras.
- occlusion_split.py acepta --pairs: la prueba de oclusion se puede rehacer en CPU sobre los dias de
  test con la configuracion congelada (oracle vs CN 0; control CN 0 vs sin prior).
- Mover 4.3.2-4.3.3 solo rompe remisiones dentro de 40_Metodo.tex (lineas 443, 543 y 676), en
  parrafos que se reescriben igualmente.
- El abstract dice que quitar el prior degrada "by the largest margin measured": con el sin prior
  limpio ya no es cierto (20230927: prior 0.026 de LPIPS, oracle 0.031).

Pendiente de Luis: el criterio escrito de las 6 vistas (el resultado empata con 1 y no esta apuntado
por que se eligen 6); media de test ponderada por ejemplos o por dias; si se lanza la tabla6 en la
validacion (~7 h estimadas) para tener la configuracion congelada tambien en los 704.

### Trayectoria del proyecto tras el giro (07/09/2026) — qué ha cambiado y qué queda

**Decisiones firmes (Luis + Jesús):**
- El método parte de **las cuatro entradas de la figura 4.1**: frame(s) alocéntrico(s), silueta exo,
  silueta ego, frame ego sin el objeto. Malla, poses y calibración: solo construcción del dataset
  y ablaciones. Poses exo↔ego **estimadas por DA3**. La ego que ve DA3 es el void.
- Primero 1 vista exo, luego varias (`--cams`), para ver si la estimación mejora.
- Lo medido hasta ahora (cap. 5) **no se borra**: es ablación (`raycast`, `estimated`) y cota
  superior (`cnet_da3` = oracle). Se reescribirá cuando existan las cifras del método.

**Hecho el 07/09/2026:**
- Código: `denseDA3 --depth-source bench`, `make_depth_control --source bench*`,
  `eval_depthctrl.py`, `batch_cnet_full.sh` (SETUP/SOURCES/CAMS bench), `bench_pilot.sh`,
  `project_mesh_taco.py --cond-from mesh|label` (**def. `mesh`**: el recorte de referencia sale de
  la bbox de la silueta, no de la anotación, que ya no es entrada. ⚠ Los `cond` de los árboles
  antiguos son de la anotación y `[done]` no los regenera: para el lote definitivo del método,
  árbol nuevo o FORCE).
- Figura del pipeline: `fig_pipeline.tex` = versión benchmark con las cuatro entradas
  (`fig_pipeline_bench.tex`; v1 en `fig_pipeline_v1_gt.tex`; PNG `fig_pipeline_bench.png`).
  `fig4_5_control.png` tiene ahora 4 paneles: projected | oracle | mesh | meshfull
  (`gen_figs_metodo.py --solo control --setup bench_est`).
- Memoria alineada con el método (compila, 0 errores):
  - **Cap. 4**: 4.1 (uso de la geometría del dataset, párrafo del pipeline, cinco señales),
    4.2.1 reescrito (DA3 da depth + poses + intrínsecas en una escala común; ecuaciones con
    sombrero; sin anclaje; párrafo nuevo del z-buffer), 4.2.2 = "Variants built on the dataset
    geometry" con **tres** filas (`benchmark` = método, `estimated` = anclada + calibrada,
    `raycast` = malla; eq:escala vive ahí), 4.3.3 con la fuente `projected` (método) + `da3`
    renombrada **oracle** en el texto (nombre de fichero sin cambiar) + tabla de 4 fuentes.
  - **Cap. 1**: objetivo 2 y contribuciones 1, 2 y 4 (la 4 con comentario: su "estimated" es el
    oracle). **Abstract**: párrafo del método y matiz del resultado de profundidad.
  - **Cap. 2** (COLMAP/DUSt3R y escala) y **Cap. 3** (conventions + DA3 llamado una vez).
  - **Caps. 5 y 6**: intactos, con **cabecera comentada** que dice qué hay que reescribir y con
    qué nombres.
  - Nombres en la memoria: prior `benchmark`/`estimated`/`raycast`; control `projected`/`oracle`
    (`da3`)/`mesh`/`meshfull`. En código: setup `bench*`; fuente `bench*`; `da3`, `mesh`, `meshfull`.

**Lo que queda, en orden:**
1. ✅ **CERRADO el 08/09/2026**: geometría del método medida contra la GT, 1 vs 3 vistas, n=40
   pareado. El método es `bench3lift1` (DA3 con N vistas, nube levantada de la principal). La
   tabla del cap. 5 sale de `eval_depthctrl_bench1_bench3_bench3lift1_bench3auto.tsv`. Descartados
   por medida: `--ref ego` y el filtro por silueta.
2. Inpainting pareado del método sobre esos 10 (`SETUP=bench3lift1 SOURCES=bench3lift1
   LIFT=first CAMS="22070938 22139905" GEOM_FROM=…`, receta completa arriba) y comparación con
   `void/base/cnet_da3/cnet_mesh` del mismo árbol → decide si `cnet_projected` mejora a `base` y
   cuánto se queda por debajo del oracle. **Es lo siguiente que hay que lanzar.**
3. Si funciona: lote completo de una cámara/día con el método (nuevo árbol, conds de silueta),
   y multivista (`benchN`) si el piloto dice que las vistas extra ayudan.
4. Reescribir cap. 5 (nueva sección de geometría estimada vs GT + tablas con el método) y cap. 6
   (la limitación "requires calibrated cameras and a mesh" desaparece; la del oracle entra).
5. Presentación (20 min, inglés): estructura ya propuesta; figuras nuevas cuando haya resultados.

## Operativa en el servidor (consolidado 30/08/2026)

### Estructura y entorno
Todo **aplanado** en `/mnt/HHD8TB/shared_HHD/datasets_luis/tacoScripts`: **NO hay `server_scripts/`**
en el servidor, aunque en el repo local sí. `run_camara.sh` lo tolera porque busca `denseDA3_taco.py`
en su carpeta y en la de arriba.

```
TACO_PY_DA3=/mnt/HHD8TB/envs/egox-egoprior/bin/python
TACO_PY_TFM=/mnt/HHD8TB/envs/tfm_luis/bin/python
TACO_DATASET=/mnt/HHD8TB/shared_HHD/datasets_luis/taco
DA3_MODEL=/mnt/HHD8TB/shared_HHD/datasets_luis/depth-anything-3/DA3NESTED-GANT-LARGE
```

### Aislamiento por cámara: `TACO_OUT` sustituye a `FORCE`
14 ficheros honran `TACO_OUT`; `run_camara.sh` lo fija en **absoluto** a `taco_out_<cam>_<tag>`. Con
eso **ya no hay que respaldar nada ni pasar `FORCE=1`** al reejecutar las mismas seqs con otra cámara.
✅ **CORREGIDO (31/08/2026): `diag_day.sh` ya NO es una excepción.** Su bloque Python lee
`os.environ.get('TACO_OUT','taco_out')` (línea 41), así que honra la variable como los demás.
Verificado en el 20231027: con `TACO_OUT` puesto salieron solo **8 `recall` NA de 616**. La
advertencia anterior ("no le pases TACO_OUT o todos los recall salen NA") describía una versión
antigua del script y **ya no aplica**.

### Trampas verificadas (todas nos han mordido al menos una vez)
- **CRLF**: tras cada subida, `sed -i 's/\r$//' *.sh; chmod +x *.sh`. Si no: `bash\r: No such file`
  o `syntax error near unexpected token`.
- **`sed` sobre la copia del servidor NO es subir el fichero.** Pasó dos veces. Verificar siempre con
  un grep de una marca del cambio (`grep -c SOURCES batch_cnet_full.sh`), no con la fecha.
- **`eval_depthctrl.py` / `bench_views.py` a mano SIN `TACO_OUT`** miran `taco_out` (el árbol
  compartido) y sueltan un muro de `[skip] faltan ficheros` que parece un fallo del lote. No lo es:
  es el árbol equivocado. `bench_pilot.sh` no se entera porque exporta `TACO_OUT` él mismo.
  Desde el 08/09/2026 los dos imprimen `[TACO_OUT] <ruta>` al arrancar.
- **`awk` sin `LC_ALL=C`**: la locale española parsea `0.688` como 0 y todas las medias salen a 0.000.
- **`diag_4cams.sh` tiene `flock`**: una sola instancia; la segunda sale sola.
- **`pgrep -f <patrón>` dentro de un `bash -c` que contiene el patrón** se encuentra a sí mismo y el
  bucle no termina nunca. Para esperar a un proceso, usar `kill -0 <pid>`.
- **OOM de CUDA en `diag_ego_sam.py` (31/08/2026)**: murió a las 78 filas de 607 al hacer
  `masks > threshold` sobre la exo de 4096×3000 (pidió 8.79 GiB con 9.58 GiB *reservados pero sin
  asignar*: fragmentación, no falta de VRAM). Arreglo, sin tocar código:
  `PYTORCH_ALLOC_CONF=expandable_segments:True`. Con eso completó las 607 del tirón.
- **`diag_ego_sam.py` NO reanuda**: abre el TSV de salida en modo `"w"`, así que una pasada cortada
  se rehace entera. No confundir un fichero corto con "va por ahí".
- **`diag_4cams.sh` con `MIN_ROWS`**: su valor por defecto (900) está pensado para los 936 frames del
  20231020. En un día más corto (el 20231027 tiene 616) hay que pasar **`MIN_ROWS=600`** o repite el
  diagnóstico geométrico entero. Aquí `TACO_OUT` **sí** se le pasa (la excepción es `diag_day.sh`,
  y se salta con `MIN_ROWS`).

### Limpieza de disco (29/09/2026)
Para extraer las 4 cámaras extra en los 4 días de test (~78 GB) se liberaron ~139 GB del HHD:
- **Borrados** (re-generables): los `.npy` de `bench2lift1`, `bench3`, `bench4lift1` y `bench5lift1` del
  árbol del método (43.5 G; se conservan los de `bench1`, `bench3lift1` y `bench6lift1`) y las máscaras
  de la 21218078 de todos los días salvo 20231020/20231005/20231027/20230927/20231031 (36.6 G; se
  re-extraen de `2D_Segmentation.zip`).
- **Movidos a `/mnt/shared_dir/scratch/tfm_luis/archivo_tfm/`**: `taco_out_22139908_d20231020_est`
  (36 G, el lote `estimated` del 05/09) y `Egocentric_RGB_Videos.zip` (23 G). Ya NO están en
  `tacoScripts/` ni en `$TACO_DATASET`.
- Tras la limpieza: HHD 315 G libres, scratch 178 G.

### Descargar más cámaras (Dropbox)
```bash
curl -L -C - --retry 5 --retry-delay 10 -o <cam>.zip "<URL con dl=1>"
```
- Cambiar `dl=0` por **`dl=1`** y **entrecomillar** la URL (los `&`).
- El token `st=` **caduca**: copiar el enlace justo antes de lanzar. Verificar con
  `unzip -l x.zip | tail -3` → deben salir **2317** ficheros; si dice *cannot find zipfile directory*,
  bajó una página HTML de error.
- ⚠ El enlace de `Allocentric_RGB_Videos` es **solo vídeo**. Sin las máscaras el batch muere en la
  etapa B (`load_mask_taco.py` es fallo duro). Las máscaras están en un **único**
  `taco/2D_Segmentation.zip` que ya contiene **las 12 cámaras** (verificado: `grep -c 22139908` → 2317).
- Extracción (dos pasadas, una por directorio de zips), ~**9 GB** de máscaras por día y cámara:
```bash
python extract_acc_taco.py --zips <dir_zips> --dest $TACO_DATASET --pattern 20231020 --cam <cam>
```
- Comprobar con `check_dataset.py --cam <cam> --pattern <dia>` (el aviso de artefactos COMUNES que
  siempre sale es `(cut, spatula, pan)/20231020_021`, sin `color.mp4`; no entra en `examples_cam2.txt`).

### Recetas
```bash
# diagnostico geometrico solo (CPU, se puede solapar con la GPU)
CAM=<cam> DAY=20231020 nohup ./diag_day.sh > diag_day_<cam>.out 2>&1 &
# diagnostico completo (geo + juez SAM en GPU); salta la etapa 1 si ya hay >=900 filas
CAMS=<cam> DAY=20231020 nohup ./diag_4cams.sh > diag_cam<cam>.out 2>&1 &
# lote completo de una camara, aislado (SOURCES=da3 recorta la etapa 3 a un tercio)
SOURCES=da3 nohup ./run_camara.sh <cam> taco_out/examples_cam2.txt d20231020 > batch_<cam>.out 2>&1 &
# metricas sueltas sobre imagenes ya generadas
TACO_OUT=$PWD/taco_out_<cam>_d20231020 "$TACO_PY_TFM" eval_cnet.py --examples taco_out/examples_cam2.txt \
    --frames 15 45 75 105 --region crop --resize 256 --cam <cam> --variants void base cnet_da3 \
    --out taco_out_<cam>_d20231020/eval_cnet_r256_<cam>.tsv
# encadenar un trabajo al final de otro (sin vigilarlo)
nohup bash -c 'while kill -0 <PID> 2>/dev/null; do sleep 60; done; <COMANDO>' > x.out 2>&1 &
```
Progreso: una pasada de métricas son **5632** líneas `DISTS=` (704 × 2 strengths × 4 variantes);
`grep -c 'DISTS=' <log>`. La etapa 3 escribe en `pruebas_cnet` 704 × strengths × fuentes resultados
**más 1408 montajes**, así que el recuento de PNG sale por encima de lo esperado.

### Cambios de código de esta tanda (30/08/2026)
- **`eval_cnet.py`**: `SIN_CNET = {"base": "withprior", "void": "negro"}` → la variante **`void`** se
  mide sin generar ni una imagen, porque `compare_taco.py` tiene
  `VARIANTS = [("prior","_withprior"), ("negro","_negro")]` fijas y la etapa 2 siempre escribe las dos.
- **`batch_cnet_full.sh`**: variable **`SOURCES`** (def. `mesh da3 meshfull`), la condición de
  reanudación `[done]` mira solo las fuentes pedidas, y las variantes de la etapa 5 se derivan de
  `SOURCES` **añadiendo `void`**.

### Coste medido (para el anexo A3)
| tanda | e1 artefactos | e2 base | e3 ControlNet | e4 montajes | e5 métricas | total |
|---|---|---|---|---|---|---|
| 22139908, 3 fuentes | 6 h 37 | 5 h 43 | 6 h 12 | 10 min | — | **~19 h 50** |
| 22139909, 1 fuente | 4 h 05 | 5 h 44 | **2 h 03** | 7 min | 2 h 24 | **14 h 23** |

(La 22139909 es la única con las cinco etapas cronometradas; su `coste_*.txt` lleva marca de tiempo
por etapa.) La etapa 5 son **tres pasadas** de `eval_cnet.py` → ~48 min cada una con 3 variantes.

Con `SOURCES=da3` el lote baja de ~20 h a **14 h 23** (2816 imágenes, **18 s/imagen**): lo que se
recorta es la etapa 3, que pasa de tres fuentes de control a una.

Una pasada de `eval_cnet.py` ≈ **1 h** y ~3 GB de VRAM (LPIPS + DISTS + CLIP), o sea que caben dos
trabajos a la vez en la 4090 de 24 GB.

---

### Administrativo
Directores: Jesús Bermúdez, María Santos Villafranca, Alejandro Pérez Yus. Servidor: **RTX 4090
(24 GB VRAM) + 78 GB RAM** (corregido 27/08/2026; antes decía 5090 + 64 GB, que era falso).
Local: 8.5 GB VRAM (de ahí `low_vram`). Memoria escrita en `../Memoria/` (LaTeX, ver README allí).

---

## Limitaciones conocidas

- **Calib EXO mala en las seqs `cut-*` (día 20231020)** (test cruzado decisivo): la MISMA malla/objeto
  proyecta bien en dust-bowl/`20231005_187` (IoU 0.79) y desplazada a la mano en cut-bowl/`20231020_254`
  (IoU 0.35). No es del objeto ni del pipeline. En **ego** la malla cae bien (poses y calib ego
  correctas). El IoU malla→GT NO lo detecta porque la GT 2D se renderiza con la misma calib mala.
  ⚠ **PRECISADO (26/08/2026) por la comparativa de 4 cámaras**: el fallo NO es del día entero sino de
  la **calibración de la 21218078 en ese día** — sobre los mismos 936 frames esa cámara da 238 con
  IoU<0.4 y la 22070938 da 8. Y ni siquiera es uniforme: la distribución es bimodal, falla en ~25%
  de los frames. No escribir "el día 20231020 es inservible". **Implicación:** con la 21218078 en
  cut-20231020 la máscara ego es correcta pero el cond y el muestreo de color exo caen en la mano →
  prior NO fiable. **Excluir cut-20231020 con la 21218078**; con otra cámara esas seqs se recuperan,
  y eso es exactamente el conjunto de replicación.

- **Desplazamiento ego por desfase de índice/tracking:** en algunas seqs el exo sale clavado (recall
  exo alto) pero el **void ego** aparece corrido → falla la cámara ego de ese frame (la exo es estática
  y sólida; la ego es egocéntrica, con extrínseca por-frame). Diagnóstico masivo sin GT: proyección vs
  segmentación **independiente** de SAM3 sobre la ego, con métricas `contain` (separa oclusión de
  desplazamiento) y `cdist` (ver la línea de scripts `diag_*` en el servidor).

- **Prior disperso:** el splatting deja huecos en el prior; se cierra con morfología pero el interior
  puede tener agujeros (el ControlNet-depth ayuda a compensarlo).
- **Viewpoint mismatch:** exo ve el objeto desde arriba/lateral, ego de frente/abajo; el lifting monocular
  de 1 vista no resuelve la oclusión del reverso.
- **Solo frames múltiplos de 5:** stride de las máscaras = 5. `frame_to_maskidx` lanza assert si no.
- **`tool_035`:** objeto fino/ocluido, mapeo de label no fiable. Pipeline validado con `target_024`.
