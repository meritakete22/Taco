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
  load_mask_taco.py              # FASE B: máscara exo del labelmap (llama a FASE A; el cond lo hace denseDA3)
  project_mesh_taco.py           # FASE C1: máscara ego por proyección de la malla 3D + pose
  denseDA3_taco.py               # FASE C: máscara+prior exo→ego de DA3 (setups da3/mesh) ★
  AutoInpainting_taco.py         # FASE D: SDXL inpainting + IP-Adapter Plus
  run_taco.py                    # ★ runner general: cualquier ejemplo, compara máscara malla vs DA3
  validation/                    # validación y diagnóstico
    explore_acc_taco.py          #   lista acc/seq con datos completos (vídeo ego+máscaras)
    batch_mesh_taco.py           #   IoU exo de la máscara malla en varios frames
    sanity_sam_ego.py            #   máscara ego vs SAM3 (no hay GT ego)
  visualization/                 # comparación y visualización
    compare_taco.py              #   barrido inpainting prior/negro × setups (da3/mesh)
    prior_provenance_taco.py     #   montaje EXO→COND→void→mask→PRIOR (procedencia del prior)
    prior_object_taco.py         #   extrae el prior del objeto aislado (prior ∩ máscara)
  taco_out/                      # salidas (generadas al ejecutar)
    <seq>/<frame>/
      exo_<cam>_<frame>.png  exo_<cam>_<frame>_<obj>_mask.png  exo_<cam>_<frame>_<obj>_cond.png
      ego_<frame>.png  ego_<frame>_<obj>_mask.png        ← lienzo + máscara ego (malla)
      ego_<frame>_<obj>_<setup>_{mask,prior,void,check}.png  ← prior por setup (da3|mesh)
    results[_*]/<seq>/frame_<F>/<setup>/result_<setup>_{withprior,negro}_<g>_<s>.png + _input.png
```

> **Objetivo actual:** comparar la **máscara ego de la malla 3D** (setup `mesh`) contra la
> **máscara ego de DA3** (setup `da3`). Ambos los produce `denseDA3_taco.py`.
> Entrada única: `run_taco.py` (cualquier acc/seq/obj/frame).
>
> **Nota setups:** ambos usan la **misma** proyección densa exo→ego (nube del objeto exo con depth
> DA3 + cámaras GT, estilo egoexo4d); solo cambia la **máscara ego** del inpainting: **`da3`** =
> huella de la propia proyección (solidificada), **`mesh`** = silueta de la malla 3D (project_mesh).
> **Ninguno es ground-truth.** El gather ego→exo se eliminó (el setup `mesh` actual es el antiguo
> `mesh_splat`). Se quitó "egoexo" de todos los nombres. Validación/visualización se ejecutan **desde
> la raíz** (p.ej. `python visualization/prior_object_taco.py ...`); llevan shim de `sys.path`.

---

## Dataset TACO

**Ruta base:** `C:\Users\Luis\Documents\TFM\Data\TacoDataset`

### Estructura de carpetas relevante

```
TacoDataset/
  Allocentric_RGB_Videos/<acc>/<seq>/<cam>.mp4        # vídeo exo (1 descargado: 21218078.mp4)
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
**cm**. `target_024`→`024_cm.obj` (50001 vért, 99998 caras, ~20×20×10 cm). Pose `object→world`
con traslación en **metros** y malla centrada en origen (`t_pose` = centro del objeto en mundo).

### Nombre de carpeta `acc` = triplete (paper TACO, arXiv:2401.08399)

El nombre de la `acc` es el **triplete de comportamiento** `(acción, herramienta, objeto_objetivo)`
— p.ej. `(cut, knife, bowl)` = acción *cut*, tool *knife*, target *bowl*; `(brush, brush, bowl)` =
acción *brush*, tool *brush*, target *bowl*. **Es semántico, no decorativo:** dice qué objeto es el
*tool* y cuál el *target* (el que inpaintamos). El `seq` (`YYYYMMDD_NNN`) es solo fecha + nº de toma
(identificador, sin información de etiquetas).

### Esquema de segmentación (paper §3.2)

Las máscaras 2D se renderizan de las mallas 3D de **4 entidades** (mano izq, mano der, tool, target)
y se refinan con SAM. El labelmap tiene por tanto valores `{0=fondo, 1, 2, 3, 4}`. Mapeo de enteros
(verificado por IoU malla→exo en seqs **bien calibradas**): **1,2 = manos, 3 = tool, 4 = target** →
por eso `--label 4` (el objeto a inpaintar) es el default correcto. El nombre de la `acc` confirma
*qué* objeto físico es ese target (bowl/box/pan…), pero el **número** de label lo fija el orden de
canales del dataset, no el nombre. (El paper no tabula el entero→entidad; la numeración es empírica.)

### Secuencia validada

- **acc:** `(brush, brush, bowl)`  → (acción brush, tool brush, target bowl)
- **seq:** `20230919_036`
- **cam exo:** `21218078`
- **obj:** `target_024` (label 4 en el mapa de etiquetas)

### Hechos validados del dataset

| Hecho | Valor |
|---|---|
| Frames exo | 262 (2048×1500, 30fps) |
| Frames ego | 260 (1920×1080, 30fps) |
| Máscaras anotadas | 53 (stride 5: frames 0,5,10,...,260) |
| Mapeo frame↔máscara | `mask_idx = frame // 5` |
| Convención extrínsecos | **world→cam** para exo y ego |
| Máscara exo | mapa de etiquetas (uint8, valores 0-4), NO binaria |
| `target_024` | label 4 (100% hit rate, 53/53 frames) |
| Cámara exo | pinhole + distCoeff 5-coef OpenCV estándar |
| Cámara ego | pinhole puro (sin distorsión apreciable) |

### Advertencia sobre distorsión exo

`distCoeff` de la cámara exo tiene **k3 ≈ -19** (patológico). `cv2.undistort` sobre la imagen completa produce un círculo de ojo de pez. La imagen RAW ya es prácticamente rectilínea (~0.1px de distorsión en el centro). **No des-distorsionar** — usar RAW + K raw.

---

## Pipeline paso a paso

### FASE A — `extract_frames_taco.py`

Lee frame del vídeo exo (RAW, sin undistort) y del vídeo ego. Guarda imágenes PNG y matrices K.

**Entradas:** vídeo exo, vídeo ego, calibration.json, egocentric_intrinsic.txt  
**Salidas:** `exo_<cam>_<frame>.png`, `exo_<cam>_<frame>_calib.txt`, `ego_<frame>.png`, `ego_<frame>_calib.txt`

### FASE B — `load_mask_taco.py`

Carga el labelmap de máscaras exo (1024×750), extrae binaria del label del objeto, reescala ×2 (NEAREST) a la resolución exo (2048×1500). (El recorte RGB del objeto / cond crop para IP-Adapter lo genera la FASE C1 a partir de la silueta de la malla, no este script.)

**Entradas:** `<cam>_masks.npy`, exo PNG de FASE A  
**Salidas:** `exo_<cam>_<frame>_<obj>_mask.png`, `overlay.png`

### FASE C1 — `project_mesh_taco.py` (máscara ego por proyección de malla GT) ★

El dataset incluye la **malla 3D** del objeto (`object_models_released/<NNN>_cm.obj`) y su
**pose** por frame (`Object_Poses`, object→world). Se proyecta la malla para obtener **solo la
máscara ego** (en egoexo4d venía de anotaciones; en TACO no hay máscara ego, la da la malla).
El recoloreo lo hace la FASE C2 (DA3), no este script.

1. Carga malla `<NNN>_cm.obj` (vértices en **cm** → `/100` a metros) y pose `object→world`.
2. `X_world = R_pose @ (V/100) + t_pose`
3. **Validación exo:** proyecta a exo (`X_cam = R_exo X_world + T_exo`, K_exo) → rasteriza la
   silueta (`cv2.fillPoly`) → **IoU contra la máscara exo GT** (autovalidación de la geometría).
4. **Máscara ego:** misma proyección a ego (R_ego, T_ego, K_ego) → máscara ego densa.

**IoU exo validado (target_024):** 0.80–0.98 según frame. La predicción es ~0–17% mayor que la
GT porque la silueta es el objeto **completo**, mientras la GT 2D excluye lo ocluido por la mano.

**Naming malla:** `target_024 → 024_cm.obj`, `tool_035 → 035_cm.obj` (número tras `_`, 3 dígitos).

**Entorno:** `da3`  
**Salidas:** `exo_<cam>_<frame>_<obj>_mesh_iou.png` (verde=TP, rojo=FP, azul=FN),
`exo_<cam>_<frame>_<obj>_meshmask.png` (objeto exo para C2),
`exo_<cam>_<frame>_<obj>_cond.png` (recorte RGB del objeto para IP-Adapter, FASE D),
`ego_<frame>_<obj>_mask.png` (**máscara canónica** que consumen C2 y FASE D),
`ego_<frame>_<obj>_meshmask_overlay.png`

Lote: `batch_mesh_taco.py --start 10 --step 5 --count 10` → JSON `mesh_batch_<obj>_f<a>-<b>.json`.

### FASE C2 — `denseDA3_recolor_mv_taco.py` (prior recoloreado DA3 multivista) ★

Port de `denseDA3ModelExtractor_masked_args.py` de egoexo4d (rescalado a resolución nativa,
NO la `_proc` de 504), con **cámaras GT de TACO**. Usa la máscara ego de C1 y la profundidad
DA3 de la ego para generar el **prior denso** (lienzo no-negro). Alimenta a DA3 **ego + exo**
(multivista) y opcionalmente los frames vecinos:

- `--win 0` → **mv**: exo(t)+ego(t) (multivista espacial)
- `--win 1` → **mvt1**: exo/ego en t−1, t, t+1 (multivista + temporal)

Solo se usa la depth de la **ego(t)**. Flujo de recoloreo idéntico a egoexo4d (mismos helpers
`depth_2_pointcloud` / `real_coord_2_index` / `coord_2_index`):
1. **Letterbox-pad** de cada imagen a cuadrado → todas 504×504 (TACO tiene tamaños distintos;
   sin esto DA3 hace center-crop al menor). Se pasan **intrínsecos** GT a DA3, **no extrínsecos**
   (disparan `align_poses_umeyama`, degenerado con pocas vistas → crash); DA3 auto-registra.
2. Depth ego(t) → resize a nativo → recorte del pad.
3. Ancla escala métrica con la profundidad GT del objeto: `scale = z_obj_ego_GT / median(depth[mask])`.
4. Nube densa ego (`depth_2_pointcloud`) → objeto por máscara → `ego→world→exo` (extrínsecos GT)
   → proyección por índices (`real_coord_2_index`) → muestreo de color exo → recolor (100% cobertura).

**mono eliminado** (no aportaba; daba resultado de inpainting casi idéntico a mv/mvt1).
mono estimaba el objeto más lejos (~0.90 m), mv/mvt1 más cerca (~0.73 m); tras anclar a la
escala GT, el inpainting final salía casi igual en las tres. Sin GT ego no hay ganador
cuantitativo entre mv y mvt1; juez final = resultado FASE D (`compare_results_taco.py`).

**Entorno:** `da3`  
**Salidas:** `ego_<frame>_<obj>_recolored.png` (**prior canónico** para FASE D, = última corrida),
`ego_<frame>_<obj>_recolored_<tag>.png` (tag mv/mvt1, para comparar),
`ego_<frame>_<obj>_recolor_check_<tag>.png` (rojo=máscara, verde=recoloreado)

**Export 3D de DA3 (`--export-glb`):** exporta la nube multivista que reconstruye DA3 (con las
poses/intrínsecos que **estima DA3**, no los GT) → `ego_<frame>_<obj>_da3_<tag>.glb` +
`da3glb_<tag>/` (`scene.glb`, `scene.jpg`, `depth_vis/`). Sirve para **comparar el 3D de DA3
entre mv y mvt1** (abrir los dos `.glb` en un visor 3D). `--glb-maxpoints` controla el downsample.
La nube se construye a la resolución de proceso (504, cuadrado letterbox); `filter_black_bg` quita
el relleno negro del pad. Nota: el recoloreo del prior usa las **cámaras GT** (esto es independiente).

### FASE C (alternativa egoexo4d-style) — `denseDA3_egoexo_taco.py` ★

Réplica fiel de `denseDA3ModelExtractor_masked_args.py` de egoexo4d, **camino independiente del de
malla** (C1+C2). En vez de la malla, la **máscara ego y el prior** salen de **proyectar la máscara
exo a la ego con el 3D de DA3**:
1. DA3 multivista [exo(t), ego(t)] (letterbox a cuadrado; **sin pasar intrínsecos** → DA3 estima
   depth+K+poses), con `--export-glb` opcional.
2. Se levantan a 3D los píxeles del objeto **exo** con la depth exo, y se **proyectan a la ego**
   (splat) → de ahí la **máscara ego** y, llevando el color exo, el **prior = solo el objeto** sobre
   la ego enmascarada. Cierre morfológico (`--close-kernel`) + `cv2.inpaint` rellenan el splat disperso.
   ⚠ **El objeto exo sale de la SILUETA DE LA MALLA** (`exo_<f>_<obj>_meshmask.png` de project_mesh),
   NO del labelmap GT: en muchas seqs el labelmap GT no marca el objeto completo (labels diminutos
   <0.7%, a menudo la mano) → `find_label` por IoU elegía la mano. La malla SÍ localiza bien el
   objeto (verificado en ego/exo). El **cond crop** (IP-Adapter) también se recorta de la malla.
3. **Void/negro** = ego con la región del objeto a negro (entrada SIN prior; el inpainting genera
   solo el objeto). Equivale a `save_void_egoimg` de egoexo4d.

**Diseño por setups (`--setups`):** un tag combina 3 ejes →
- `mask`: **splat** (proyección exo→ego, sale "a puntos" → cierre morfológico `--close-kernel`) vs
  **mesh** (usa la máscara de `project_mesh_taco.py`, silueta **sólida "forma completa"**; el prior se
  rellena por **gather denso** ego→exo, sin goteo de puntos).
- `cams`: **da3** (poses/K estimadas por DA3, egoexo4d puro) vs **gt** (cámaras GT + escala anclada a
  la z GT del objeto).
- `k`: pasar los intrínsecos GT a DA3 o no.

Tags: `da3 gt da3k gtk mesh_da3 mesh_gt mesh_da3k mesh_gtk`. Los `mesh_*` requieren correr antes
`project_mesh_taco.py` (máscara malla `ego_<f>_<obj>_mask.png`).

**Entorno:** `da3`  
**Salidas:** `ego_<frame>_<obj>_egoexo_<setup>_{mask,prior,void,check}.png`,
`ego_<frame>_<obj>_egoexo_da3.glb` (`--export-glb`).

**Comparativa FASE D — `compare_egoexo_taco.py`:** por (frame, setup) corre **prior vs negro** ×
strength × guidance (SDXL 1 vez), a resolución nativa, guarda el **input** (pre) y copia máscara+prior.
Carpeta nueva `taco_out/<outdir>/`: `<setup>/result_<setup>_withprior_<g>_<s>.png` + `_negro_<g>_<s>.png`
+ `_input.png`; `overview_frame_<F>.png` (cabecera fina + ego original como columna izquierda; sin
celdas negras). Nombres **sin** el doble `negro`.
Uso: `python compare_egoexo_taco.py --frames 10 50 --setups gt mesh_gt --strengths 0.6 0.9 --guidances 7.5 --steps 30 --outdir results_egoexo/meshmask`.

**Hallazgos (frames 10/50, diff de píxeles del prior):**
- **Pasar intrínsecos a DA3 = irrelevante**: da3 vs da3k y gt vs gtk ≈0% de píxeles distintos (priors
  casi idénticos). DA3 ya estima la geometría consistente con la GT.
- **Las cámaras sí importan**: da3 vs gt ~4-4.5% (mesh_da3 vs mesh_gt ~2-3%).
- prior ≫ negro; **mesh (gather denso)** da prior de "forma completa" sin el goteo del splat; strength
  manda (0.6 fiel al prior, 0.9 más regenerado).

### Sanity check ego — `sanity_sam_ego.py`

**No hay máscara GT ego** en TACO (`2D_Segmentation` solo trae cámaras exo). Para validar la
máscara ego proyectada se compara contra una segmentación **independiente** de SAM3 sobre el RGB
ego: prompt `box` (bbox de la proyección, ancla geométrica) y prompt `text` (concepto, p.ej.
"bowl", 100% independiente). IoU alto SAM-vs-proyección ⇒ la proyección ego cae sobre el objeto
real. **Cruzar siempre con el IoU exo:** si exo es alto pero SAM box baja, suele ser artefacto de
SAM (textura interior / oclusión por mano), no error geométrico — el `text` IoU es más robusto.

**Resultado (target_024, frames 10–55):** media box IoU 0.68, text IoU 0.74; frames con bol plano
y visible 0.81–0.89; caídas en frames de manipulación/oclusión (bol levantado), no por geometría.

**Entorno:** `tfm` (transformers 5.3 con `Sam3Model`).  **Modelo SAM3:** `C:\Users\Luis\Documents\TFM\Sam3`
(local, `Sam3VideoModel`/`Sam3Model`; cargar en fp16, castear `pixel_values`/`input_boxes` a half).  
**Salidas:** `ego_<frame>_<obj>_sam_sanity.png` (verde=proyección, contorno amarillo=SAM),
`sam_sanity_<obj>_f<a>-<b>.json`.

### FASE D — `AutoInpainting_taco.py`

SDXL inpainting + IP-Adapter Plus. Usa el prior de FASE C2 (`ego_<frame>_<obj>_recolored.png`).

**Entorno:** `tfm` (`C:\Users\Luis\miniconda3\envs\tfm\python.exe`)  
**Modelos (caché HF):** `diffusers/stable-diffusion-xl-1.0-inpainting-0.1`, `h94/IP-Adapter` (ip-adapter-plus_sdxl_vit-h.safetensors)  
**Salidas:** `taco_out/results/<seq>/<frame>/result_<cam>_<obj>_withprior_<guidance>_<strength>.png`

**⚡ VRAM/velocidad (8.5GB):** SDXL+IP-Adapter (~8.7GB) NO cabe en 8.5GB → Windows desborda
a RAM del sistema → **~44s/step**. La solución (`cargar_pipeline(low_vram=True)`, por defecto):
`enable_model_cpu_offload()` + `enable_vae_slicing()` → cada componente va a GPU solo al usarse
(el UNet cabe) → **~1.8s/step** (≈25× más rápido). Además `ejecutar_inpainting(out_size=1024)`
reescala el lienzo (la ego nativa 1920×1080 es enorme para SDXL). **strength≈0.99 regenera
desde ruido** (el prior apenas influye); usar **strength<1** (~0.75) para que el prior se vea.

`ejecutar_inpainting` devuelve el resultado a **resolución NATIVA** (aunque corra a `out_size`),
para que sea comparable con la ego/el prior, y guarda el **input** (`..._input.png`, el lienzo
que ve el inpainting) junto al resultado → permite ver pre/post.

### Comparativa de priors — `compare_faseD_taco.py` + `compare_results_taco.py`

`compare_faseD_taco.py`: barrido de inpainting por variante (`negro`/`mv`/`mvt1`) × **strength ×
guidance**, cargando SDXL **una sola vez**. Corre a `--size 1024` y devuelve a resolución NATIVA
(comparable con ego/prior). Salida en carpeta nueva `taco_out/<outdir>/<seq>/frame_<F>/`:
`<variante>/result_..._<g>_<s>.png` (post) + `..._input.png` (lienzo pre) y
`overview_frame_<F>.png` (grid: filas=variante con su PRE, cols=(guidance,strength)).
Uso: `python compare_faseD_taco.py --frames 5 100 --strengths 0.6 0.75 0.9 --guidances 5.0 7.5 --steps 30 --outdir results_sweep`.
**Hallazgo (frames 5/100):** sin prior (`negro`) el inpainting no reconstruye el objeto (oscuro/moteado,
peor a strength baja); `mv`≈`mvt1` (indistinguibles); **strength** es el parámetro clave (0.6=más fiel
al prior, 0.9=más regenerado).

`compare_results_taco.py`: grid **pre/post** recortado al objeto (filas input/resultado,
columnas ego/mv/mvt1) → `frame_<F>/compare_prepost_<F>.png`.

**mv vs mvt1** (solo cambia qué ve DA3 para la depth ego; el resto idéntico): mv = ego(t)+exo(t)
(multivista espacial); mvt1 = ego/exo en t-1,t,t+1 (temporal). Diferencias visuales mínimas en el
inpainting final (el temporal aporta poco con el objeto en movimiento).

---

## Comandos de ejecución

### Pipeline completo ★ — `run_pipeline_taco.bat`

Encadena A+B → C1 máscara malla → C2 recolor DA3 → D inpainting. Edita las variables al
inicio (`FRAME`, `OBJ`, `WIN`, …) o inyéctalas: `set FRAME=50 && run_pipeline_taco.bat`. Orden:
`load_mask_taco.py` (da3) → `project_mesh_taco.py` (da3) → `denseDA3_recolor_mv_taco.py`
(da3) → `AutoInpainting_taco.py --use-prior` (tfm).

### FASE C1 (da3 env) — máscara ego por proyección de malla GT ★

```bash
C:\Users\Luis\miniconda3\envs\da3\python.exe project_mesh_taco.py \
  --seq 20230919_036 --frame 100 --label 4 --obj target_024 --cam 21218078
```

### FASE C2 (da3 env) — prior recoloreado DA3 multivista (estilo egoexo4d) ★

```bash
# multivista espacial: exo(t) + ego(t)  (mvt1 temporal descartado: cámaras estáticas)
C:\Users\Luis\miniconda3\envs\da3\python.exe denseDA3_recolor_mv_taco.py \
  --seq 20230919_036 --frame 100 --obj target_024 --cam 21218078
```

### Sanity check ego con SAM3 (tfm env) — valida la máscara ego proyectada

```bash
C:\Users\Luis\miniconda3\envs\tfm\python.exe validation\sanity_sam_ego.py \
  --start 10 --step 5 --count 10 --text bowl
# (requiere haber corrido antes project_mesh_taco/batch_mesh_taco para esos frames)
```

### FASE D (tfm env) — inpainting

```bash
C:\Users\Luis\miniconda3\envs\tfm\python.exe AutoInpainting_taco.py \
  --seq 20230919_036 --frame 100 --obj target_024 --cam 21218078 \
  --use-prior --steps 60
```

> Ejecutar FASE C antes que FASE D (D consume las salidas de C).

---

## Entornos Python

| Entorno | Ejecutable | Contiene |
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
# lift
X_cam_exo = K_exo_inv @ [u, v, 1] * depth_metric  # (3,)

# exo→world
X_world = R_exo.T @ (X_cam_exo - T_exo)

# world→ego
X_ego = R_ego @ X_world + T_ego

# proyectar
x = K_ego @ X_ego
u_ego = x[0] / x[2]
v_ego = x[1] / x[2]
```

### Anclaje de escala DA3

```python
z_obj_exo_GT = (R_exo @ obj_center_world + T_exo)[2]  # de Object_Poses
scale = z_obj_exo_GT / median(DA3_depth[mask])
depth_metric = DA3_depth * scale
```

---

## Limitaciones conocidas

- **Calib EXO mal en las seqs `cut-*` (día 20231020)** (confirmado 2026-06-15 con test cruzado
  decisivo; revierte el "es oclusión, no calib" que escribí ese mismo día por error).
  - **Test decisivo (mismo objeto, distinto día):** la MISMA malla/objeto `target_022` proyecta a
    exo **bien** en dust-bowl/`20231005_187`@50 (IoU **0.79**, malla sobre el bol verde real) y
    **desplazada a la mano** en cut-bowl/`20231020_254`@10/65 (IoU **0.35**). Misma malla + misma
    pose ⇒ el fallo es del **día 20231020**, no del objeto ni del pipeline.
  - **El lado exo es el malo, no el ego/pose:** en **ego** la malla cae sobre el objeto real en ambos
    días ⇒ poses object→world y calib ego correctas. La **extrínseca/world-frame exo de 20231020**
    es inconsistente con el world de las poses. No es bug de selección de cámara (`taco_io` indexa por
    serial) ni swap entre seqs (todas las 20231020 comparten la MISMA calib; por eso el swap no cambia
    nada — no probaba que fuera correcta).
  - **Por qué el IoU malla→GT NO lo detecta:** la GT 2D se renderiza de las mallas (paper §3.2) con la
    **misma** calib exo mala → GT y nuestra proyección se desplazan IGUAL → `IoU(malla,GT)≈0.4` parece
    "consistente" y engaña. Por eso el **cond de label 4 cae en la MANO** (la propia GT exo está
    desplazada a la mano, aunque en ego el objeto sea el bol).
  - **Implicación:** en cut-20231020 la máscara **ego** es correcta, pero el **cond y el muestreo de
    color exo del prior caen en la mano** → prior NO fiable. Excluir cut-20231020 del prior; usar seqs
    bien calibradas (brush 0.93-0.98, dust-bowl/20231005 0.79). Salvar cut requeriría re-estimar la
    extrínseca exo (p.ej. PnP con una segmentación independiente del objeto en exo).
    Overlays: `taco_out/20231005_187/50/...mesh_iou.png` (bien) vs `taco_out/20231020_254/65/...mesh_iou.png` (mal).

- **Prior disperso:** el splatting de ~12k puntos deja huecos en el prior. La máscara se cierra con morfología (5×5) pero el interior del prior recoloreado puede tener huecos.
- **Viewpoint mismatch:** la exo ve el objeto desde arriba/lateral, la ego lo ve de frente/desde abajo. El lifting monocular de 1 vista no puede resolver la oclusión del reverso del objeto.
- **Solo frames múltiplos de 5:** el stride de las máscaras es 5. Solo hay máscaras para frames 0, 5, 10, ..., 260. `frame_to_maskidx` lanza assert si el frame no es múltiplo de 5.
- **`tool_035`:** objeto fino/ocluido, su centro proyectado cae en el fondo en 51/53 frames → mapeo de label no fiable. Pipeline validado solo con `target_024`.
