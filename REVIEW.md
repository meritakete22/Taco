# Revisión de código — pipeline TACO (2026-06-12)

Checklist priorizada. Marca `[x]` lo que vayas aplicando.

## 🔴 Crítico

- [ ] **S3. No hay git.** Hoy se borraron/renombraron 11 scripts y ~400 ficheros sin red de seguridad.
  `git init` + `.gitignore` con `taco_out/` y commit inicial. Es lo más valioso de toda esta lista
  para un TFM (historial = argumentos para la memoria).

- [ ] **P1. `run_taco.py` recarga SDXL por cada frame** ([run_taco.py:33-47](run_taco.py#L33-L47)).
  `compare_taco` carga SDXL una vez **por invocación**, pero el runner lo invoca dentro del bucle de
  frames → N frames = N cargas (~1-2 min + thrash de VRAM cada una). Fix: correr B/C por frame en el
  bucle y llamar a `compare_taco` **una sola vez al final** con `--frames <todos>`.

- [ ] **B1. `AutoInpainting` standalone corre a resolución nativa** ([AutoInpainting_taco.py:71](AutoInpainting_taco.py#L71)).
  `out_size=None` por defecto y el CLI no lo expone → SDXL a 1920×1080 = el caso documentado de
  ~44 s/step por desborde de VRAM. Fix: `--size 1024` en el CLI y pasarlo a `ejecutar_inpainting`.

## 🟠 Bugs probables

- [ ] **B2. Máscara IP-Adapter con aspecto fijo 1024×1024** ([AutoInpainting_taco.py:95](AutoInpainting_taco.py#L95)).
  `processor.preprocess([mask_proc], height=1024, width=1024)` mientras la generación corre al
  tamaño del lienzo (p.ej. 1024×576) → la máscara de atención se "achata". Usar `height=nh, width=nw`
  del lienzo procesado.

- [ ] **B3. `strength=0.99` por defecto en el standalone** ([AutoInpainting_taco.py:138](AutoInpainting_taco.py#L138)).
  Documentado en CLAUDE.md como "regenera desde ruido, el prior apenas influye" — y aun así es el
  default. Trampa para cualquier corrida `--use-prior`. Sugerencia: default 0.75.

- [ ] **B6. `run_taco` no aborta el frame si un paso falla** ([run_taco.py:23-29](run_taco.py#L23-L29)).
  `run()` solo hace WARN → si `project_mesh` falla, `denseDA3` revienta con FileNotFoundError y
  `compare` salta — logs confusos y trabajo perdido. Fix: `if rc != 0: continue` al siguiente frame.

## 🟡 Calidad / código muerto

- [ ] **Q1. Código muerto en `denseDA3_taco.py`** tras fijar cámaras GT:
  `resolve_setup` siempre devuelve `cams="gt", k=False` ([denseDA3_taco.py:166-180](denseDA3_taco.py#L166-L180))
  → `need_k`/`preds` dict/`run_da3(pass_k=True)` ([:234-256](denseDA3_taco.py#L234-L256)), la rama
  `cams == "da3"` ([:277-281](denseDA3_taco.py#L277-L281)) y `scale_K`/`to_4x4` son inalcanzables.
  Simplificar: una sola predicción, sin dict, sin ramas.

- [ ] **Q2. 5 funciones sin uso en `taco_io.py`**: `undistort_maps`, `apply_maps`, `maskidx_to_frame`,
  `exo_T_world_cam`, `cam_center_world` (verificado por grep: solo aparecen sus definiciones).
  Borrarlas (o mover las 2 de undistort a un comentario: ya está documentado POR QUÉ no se usa undistort).

- [ ] **Q3. Tres nombres de máscara casi idénticos** en `taco_out/<seq>/<frame>/`:
  `ego_<f>_<obj>_mask.png` (canónica malla, de project_mesh), `ego_<f>_<obj>_meshmask.png` (legacy,
  duplicado byte a byte) y `ego_<f>_<obj>_mesh_mask.png` (setup `mesh` de denseDA3). Riesgo alto de
  confusión humana y de globs. Sugerencia: eliminar el legacy `meshmask.png` (sanity_sam es su único
  lector → apuntarlo a `_mask.png`).

- [ ] **Q4. El `cond` se escribe dos veces**: `load_mask` lo recorta del label GT y `denseDA3` lo
  sobrescribe con el recorte de la malla ([denseDA3_taco.py:209-214](denseDA3_taco.py#L209-L214)).
  Intencional (la malla manda) pero sorprende al depurar. Sugerencia: que `load_mask` no escriba cond,
  o nombre distinto para el de label.

- [ ] **Q5. API en dos idiomas**: `cargar_pipeline`/`ejecutar_inpainting` vs `build_splat`/`solidify_mask`.
  Cosmético; si unificas, hazlo hacia inglés (es lo que domina).

- [ ] **Q6. `validation/explore_acc_taco.py` duplica `BASE` y `CAM`** en vez de importar `taco_io.BASE_DEFAULT`.

## 🟢 Estructura / mantenimiento

- [ ] **S1. Rutas absolutas dispersas**: `BASE_DEFAULT` (taco_io), `DA3_MODEL` (denseDA3), pythons de
  conda (run_taco), `SAM3_DIR` (sanity_sam). Un `config.py` único (o variables de entorno con esos
  defaults) facilita mover el proyecto de máquina.

- [ ] **S2. Colisión suave de carpetas de resultados**: el standalone escribe `taco_out/results/<seq>/<frame>/`
  y `compare_taco` escribe `taco_out/results/<seq>/frame_<F>/<setup>/`. No se pisan, pero mezclan dos
  layouts en la misma raíz. Sugerencia: standalone → `results_single/`.

- [ ] **S4. El bbox del overview se calcula solo con la máscara del primer setup**
  ([compare_taco.py:134-135](visualization/compare_taco.py#L134-L135)); si `da3` y `mesh` difieren
  mucho, el recorte puede cortar el objeto del otro. `pad=60` lo mitiga; opción: unión de bboxes.

## 📝 Limitaciones conocidas (documentadas, no acción)

- `build_splat` sin z-buffer (último escribe gana) y `build_gather` sin test de oclusión → artefactos
  de viewpoint-mismatch inherentes al método (ya recogido en CLAUDE.md).
- `solidify_mask` rellena agujeros reales (p.ej. el hueco del mango de la sartén) — tradeoff asumido.
- `read_frame` reabre el vídeo y hace seek en cada llamada (3-4 aperturas por frame entre fases) — coste
  menor frente a DA3/SDXL.

## ✅ Cosas que están bien (para que no las "arregles")

- Separación limpia por fases con artefactos en disco entre ellas (reanudable, depurable).
- `low_vram` + `out_size` + volver a resolución nativa en `ejecutar_inpainting` (compare): correcto y rápido.
- Validación geométrica en cadena: IoU exo (malla→exo) + SAM3 (ego) — defendible en la memoria.
- `solidify_mask` y `densify`: soluciones simples y eficaces a problemas reales observados.
- Docstrings de módulo concisos y homogéneos tras la limpieza; shim de imports en subcarpetas funciona.
