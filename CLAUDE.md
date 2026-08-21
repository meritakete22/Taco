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

| Hecho | Valor |
|---|---|
| Frames exo | 262 (2048×1500, 30fps) |
| Frames ego | 260 (1920×1080, 30fps) |
| Máscaras anotadas | 53 (stride 5: frames 0,5,10,...,260) |
| Mapeo frame↔máscara | `mask_idx = frame // 5` |
| Convención extrínsecos | **world→cam** para exo y ego |
| Máscara exo | mapa de etiquetas (uint8, valores 0-4), NO binaria |
| Cámara exo | pinhole + distCoeff 5-coef OpenCV estándar |
| Cámara ego | pinhole puro (sin distorsión apreciable) |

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
fuera de distribución del ControlNet) y por post-procesados distintos (aspecto/compositado). Pendiente:
regenerar con `--source meshfull` + los arreglos y re-evaluar si la GT gana; probar casos
complejos/ocluidos.

---

## Limitaciones conocidas

- **Calib EXO mala en las seqs `cut-*` (día 20231020)** (test cruzado decisivo): la MISMA malla/objeto
  proyecta bien en dust-bowl/`20231005_187` (IoU 0.79) y desplazada a la mano en cut-bowl/`20231020_254`
  (IoU 0.35). El fallo es del **día 20231020** (extrínseca/world-frame exo inconsistente con las poses),
  no del objeto ni del pipeline. En **ego** la malla cae bien (poses y calib ego correctas). El IoU
  malla→GT NO lo detecta porque la GT 2D se renderiza con la misma calib mala. **Implicación:** en
  cut-20231020 la máscara ego es correcta pero el cond y el muestreo de color exo caen en la mano →
  prior NO fiable. **Excluir cut-20231020**; usar seqs bien calibradas.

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
