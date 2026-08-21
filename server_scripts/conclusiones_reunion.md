# Comparativa ControlNet-depth (TFM TACO) — resultados y conclusiones

## Setup
- 134 seqs válidas (diag SAM ego+exo, regla >=2 frames buenos), frames 15/45/75/105, guidance 7.5.
- Eval **pareada** por strength: un (ejemplo,strength) solo cuenta si existen TODAS las variantes.
- Cada resultado se composita sobre la ego con la máscara antes de medir -> la métrica solo ve la región inpaintada (no el roundtrip VAE/resize).
- Flechas: PSNR↑ SSIM↑ CLIP↑ mejor alto; LPIPS↓ mejor bajo. (media ± std, n entre paréntesis).

### Región de medida (protocolo)
| protocolo | región | quién lo usa |
|---|---|---|
| full-image | imagen completa a 256×256, sin crop ni máscara | ego-exo4d/translation (eval_subtask2) |
| **crop** | bbox del objeto + 20 px (fondo composited = idéntico) | **este trabajo (tablas "crop")** |
| **object** | SOLO píxeles de la máscara (PSNR/SSIM/LPIPS enmascarados, CLIP objeto aislado) | **este trabajo (tablas "object")** |

Nuestro protocolo es más estricto que el de ego-exo4d: en full-image el ~90% de píxeles idénticos
infla PSNR/SSIM y entierra las diferencias. Reportamos crop Y object: el ranking es el mismo en ambos.

### Por qué hay varios n (531 / 333 / 332 / 704)
La eval pareada solo cuenta un (ejemplo,strength) si existen TODAS las variantes comparadas:
- **n=531**: batch principal, 3 variantes (base, cnet_mesh, cnet_da3) — de 134 seqs × 4 frames ≈ 536, faltan 5 (vídeos más cortos que el frame 105).
- **n=333 (s0.6) / 332 (s0.9)**: mismo batch exigiendo 4 variantes (+cnet_meshfull); solo cuentan los ejemplos donde meshfull se generó, y a s0.9 hay 1 fichero menos.
- **n=704**: validación independiente (cam 22070938, día 20231020), 3 variantes, 176 seqs × 4 frames **sin ninguna pérdida**.
No es inconsistencia: garantiza que todas las variantes se miden sobre exactamente los mismos ejemplos. El ranking es idéntico en los cuatro conjuntos.

## Variantes
| variante | máscara/depth de control |
|---|---|
| **base** | sin ControlNet (solo prior + IP-Adapter, mesh mask) |
| **cnet_mesh** | ControlNet-depth, control = GT de malla (objeto sobre negro) |
| **cnet_da3** | ControlNet-depth, control = DA3 full-frame (depth estimada) |
| **cnet_meshfull** | ControlNet-depth, control = escena DA3 con el objeto sustituido por la GT de malla (full-frame) |

---

## Tabla completa — ablación 4 variantes × 4 métricas, región CROP (n=333/332 pareado)

### strength 0.6  (n=333)
| variante       | PSNR↑        | SSIM↑         | LPIPS↓        | CLIP↑         |
|----------------|:-----------:|:------------:|:------------:|:------------:|
| base           | 16.27±2.87  | 0.806±0.066  | 0.374±0.090  | 0.861±0.046  |
| cnet_mesh      | 16.36±2.67  | 0.807±0.064  | 0.367±0.095  | 0.881±0.044  |
| **cnet_da3**   | **17.16±2.89** | **0.823±0.062** | **0.337±0.094** | **0.885±0.044** |
| cnet_meshfull  | 16.42±2.62  | 0.807±0.065  | 0.366±0.095  | 0.880±0.046  |

### strength 0.9  (n=332)
| variante       | PSNR↑        | SSIM↑         | LPIPS↓        | CLIP↑         |
|----------------|:-----------:|:------------:|:------------:|:------------:|
| base           | 17.05±3.34  | 0.804±0.069  | 0.360±0.095  | 0.857±0.052  |
| cnet_mesh      | 17.00±3.05  | 0.811±0.060  | 0.362±0.094  | 0.878±0.047  |
| **cnet_da3**   | **18.62±3.10** | **0.835±0.055** | **0.313±0.088** | **0.886±0.044** |
| cnet_meshfull  | 17.15±2.95  | 0.812±0.062  | 0.360±0.095  | 0.882±0.046  |

### Mejora de cnet_da3 vs base (Δ, crop)
| strength | ΔPSNR  | ΔSSIM  | ΔLPIPS | ΔCLIP |
|---------:|:------:|:------:|:------:|:-----:|
| 0.6      | +0.89  | +0.017 | -0.037 | +0.024 |
| 0.9      | +1.57  | +0.031 | -0.047 | +0.029 |

---

## Tabla completa — región OBJECT (solo píxeles de la máscara; n=333/332 pareado)

### strength 0.6  (n=333)
| variante       | PSNR↑        | SSIM↑         | LPIPS↓        | CLIP↑         |
|----------------|:-----------:|:------------:|:------------:|:------------:|
| base           | 13.76±2.69  | 0.665±0.121  | 0.552±0.105  | 0.856±0.052  |
| cnet_mesh      | 13.85±2.55  | 0.669±0.119  | 0.532±0.113  | 0.870±0.047  |
| **cnet_da3**   | **14.65±2.71** | **0.695±0.112** | **0.494±0.116** | **0.875±0.046** |
| cnet_meshfull  | 13.91±2.45  | 0.670±0.119  | 0.528±0.112  | 0.870±0.048  |

### strength 0.9  (n=332)
| variante       | PSNR↑        | SSIM↑         | LPIPS↓        | CLIP↑         |
|----------------|:-----------:|:------------:|:------------:|:------------:|
| base           | 14.54±3.15  | 0.659±0.121  | 0.534±0.112  | 0.859±0.054  |
| cnet_mesh      | 14.49±2.94  | 0.676±0.115  | 0.521±0.113  | 0.868±0.048  |
| **cnet_da3**   | **16.11±2.92** | **0.715±0.104** | **0.459±0.115** | **0.879±0.046** |
| cnet_meshfull  | 14.64±2.78  | 0.679±0.116  | 0.517±0.116  | 0.869±0.046  |

### Mejora de cnet_da3 vs base (Δ, object)
| strength | ΔPSNR  | ΔSSIM  | ΔLPIPS | ΔCLIP |
|---------:|:------:|:------:|:------:|:-----:|
| 0.6      | +0.89  | +0.030 | -0.058 | +0.019 |
| 0.9      | +1.57  | +0.056 | -0.075 | +0.020 |

Lectura: al medir SOLO el objeto los valores absolutos empeoran (ya no hay fondo idéntico que
diluya la métrica), pero el **ranking es idéntico** y la **ventaja de cnet_da3 crece**
(ΔLPIPS -0.047 -> -0.075 a s0.9): cuanto más estricta la medida, más claro el resultado.

---

## Comparativa principal a mayor escala (n=531 pareado, base/mesh/da3) — LPIPS↓
| strength | base  | cnet_mesh | cnet_da3 |
|---------:|:-----:|:---------:|:--------:|
| 0.6      | 0.368 | 0.360     | **0.330** |
| 0.9      | 0.349 | 0.353     | **0.304** |

(mismo ranking que la ablación; la n mayor confirma que da3 gana de forma estable.)

---

## Conclusiones

1. **cnet_da3 gana en las CUATRO métricas y en los dos strengths.** No es un efecto de una sola
   métrica: mejora fidelidad de píxel (PSNR), estructura (SSIM), percepción (LPIPS) y semántica (CLIP).

2. **La ganancia crece con el strength.** A s0.9 (más regeneración desde ruido) la depth guía más:
   ΔLPIPS pasa de -0.037 a -0.047 y ΔPSNR de +0.89 a +1.57. El ControlNet aporta justo cuando el
   modelo tiene más libertad para inventar.

3. **La GT no gana ni con formato justo (meshfull).** meshfull (GT de malla incrustada en la escena
   DA3, full-frame, escala anclada) queda **empatado con base/mesh** (~0.36 LPIPS), lejos de da3
   (~0.31-0.34). Sustituir la depth del objeto por la GT **borra la ventaja de da3** -> la **depth
   estimada de DA3 en la región del objeto es MEJOR señal de condicionamiento que la GT métrica**
   (más coherente con el campo de profundidad de la escena; la GT introduce una discontinuidad de
   silueta fuera de distribución del ControlNet, entrenado con depth de escena completa). **No era un
   problema de formato.**

4. **cnet_mesh y cnet_meshfull suben CLIP pero NO LPIPS/PSNR/SSIM.** Todas las variantes con
   ControlNet elevan CLIP a ~0.88 (base ~0.86): el mero hecho de condicionar con depth mejora la
   coherencia semántica. Pero solo da3 mejora además la fidelidad perceptual/estructural. A s0.9,
   cnet_mesh incluso empeora LPIPS frente a base (0.362 vs 0.360). => **el ControlNet ayuda a "qué"
   objeto se genera (semántica) con cualquier depth; el "cómo" de bien (fidelidad) solo con da3.**

5. **La mejora correlaciona con la dificultad del caso base** (montajes_top): los TOP tienen base
   LPIPS >=0.45; los "peor" tienen base <=0.31. El ControlNet-depth actúa como **red de seguridad**
   en los casos difíciles y apenas toca los fáciles (donde el base ya acierta).

---

## VALIDACIÓN INDEPENDIENTE — 2ª cámara exo, otro día (n=704, región crop)
Repetición completa del experimento sobre datos **disjuntos**: cámara **22070938** (no la 21218078)
y día **20231020** (no usado en el batch principal), 176 seqs × 4 frames = **704 pareados sin pérdidas**.

### strength 0.6
| variante     | PSNR↑        | SSIM↑        | LPIPS↓       | CLIP↑        |
|--------------|:-----------:|:-----------:|:-----------:|:-----------:|
| base         | 16.57±3.54  | 0.782±0.070 | 0.343±0.101 | 0.878±0.049 |
| cnet_mesh    | 16.72±3.28  | 0.786±0.064 | 0.343±0.095 | 0.886±0.046 |
| **cnet_da3** | **17.97±3.92** | **0.807±0.066** | **0.303±0.095** | **0.898±0.044** |

### strength 0.9
| variante     | PSNR↑        | SSIM↑        | LPIPS↓       | CLIP↑        |
|--------------|:-----------:|:-----------:|:-----------:|:-----------:|
| base         | 17.28±4.00  | 0.786±0.078 | 0.325±0.108 | 0.879±0.055 |
| cnet_mesh    | 16.89±3.13  | 0.774±0.072 | 0.340±0.097 | 0.885±0.046 |
| **cnet_da3** | **19.55±3.69** | **0.813±0.064** | **0.278±0.089** | **0.904±0.041** |

**Los tres patrones del batch principal se replican:** (1) cnet_da3 gana las 4 métricas en ambos
strengths; (2) la ganancia crece con el strength (ΔLPIPS -0.040 -> -0.047; ΔPSNR +1.40 -> +2.27);
(3) cnet_mesh empata con base a s0.6 y **pierde** a s0.9 (0.340 vs 0.325).
=> La conclusión no depende del subconjunto, del día ni de la cámara exo.

### Misma validación, región OBJECT (solo píxeles de la máscara; n=704)
| strength | variante | PSNR↑ | SSIM↑ | LPIPS↓ | CLIP↑ |
|---:|---|:--:|:--:|:--:|:--:|
| 0.6 | base | 13.08±3.22 | 0.537±0.104 | 0.617±0.084 | 0.865±0.047 |
| 0.6 | cnet_mesh | 13.23±3.15 | 0.546±0.107 | 0.602±0.083 | 0.867±0.045 |
| 0.6 | **cnet_da3** | **14.48±3.65** | **0.590±0.104** | **0.545±0.083** | **0.883±0.043** |
| 0.9 | base | 13.79±3.55 | 0.547±0.106 | 0.592±0.087 | 0.868±0.051 |
| 0.9 | cnet_mesh | 13.40±3.07 | 0.520±0.131 | 0.593±0.088 | 0.865±0.046 |
| 0.9 | **cnet_da3** | **16.06±3.45** | **0.601±0.114** | **0.500±0.081** | **0.893±0.041** |

Cuatro tablas en total (batch original y cam2, × crop y object): **el ranking es idéntico en las
cuatro** y la ventaja de cnet_da3 siempre crece al medir solo el objeto (aquí ΔLPIPS -0.047 crop ->
-0.092 object a s0.9). A s0.9 en object, cnet_mesh incluso pierde en las 4 métricas frente a base.

### Dónde ayuda y dónde no (análisis por tipo de objeto, cam2)
- **Más gana** (top ΔLPIPS): `(cut, knife, plate/pan/bowl)` y `(scrape off, knife, plate)` — vajilla
  de geometría definida, parcialmente ocluida por el cuchillo: la depth resuelve la forma que el
  base inventa mal.
- **Menos gana / pierde**: `(put out|stir-fry, spatula, pan)` — la sartén es grande, oscura y de
  textura plana; el base ya acierta y la depth no aporta (coherente con el efecto "red de seguridad":
  la mejora correlaciona con la dificultad del caso base).

## Qué mide cada métrica
- **PSNR** (↑, dB): fidelidad píxel a píxel (MSE). Estricta y "ciega": un objeto perfecto pero
  desplazado 5 px puntúa mal. *¿Reproduce los valores exactos?*
- **SSIM** (↑, 0-1): similitud estructural local (luminancia/contraste/estructura por ventanas).
  *¿Se conservan bordes, texturas y formas?*
- **LPIPS** (↓): distancia perceptual aprendida (activaciones de AlexNet, correlaciona con juicio
  humano). Tolera pequeños desplazamientos si "se ve igual". **Métrica principal** para inpainting.
  *¿Un humano diría que se parecen?*
- **CLIP-sim** (↑, coseno): similitud semántica de embeddings. No mira píxeles: puntúa alto si en
  ambas hay "un bol azul", aunque el bol sea distinto. *¿Se ha generado el objeto correcto?*

Juntas cubren fidelidad -> percepción -> semántica. De ahí la conclusión 4: cualquier depth sube
CLIP (el objeto correcto); solo da3 mejora además LPIPS/PSNR/SSIM (generarlo bien).

## Criterio de decisión SAM (umbrales)
Sin GT ego, se cruza la proyección de la malla con una segmentación **independiente** (SAM3) en ego
y en exo. El veredicto se decide **en cascada** (gana la primera regla que se cumple):

| Orden | Condición | Veredicto | Interpretación |
|---|---|---|---|
| 1 | `recall < 0.50` | EXO/POSE_MALA | la proyección exo no cubre el objeto GT -> pose/geometría mala |
| 2 | `contain_exo < 0.30` | EXO_CALIB_MALA | la malla no cae sobre el objeto real en exo -> calib exo mala |
| 3 | SAM no detecta nada | SAM_NULO | sin juez independiente |
| 4 | `contain ≥ 0.60` | OK (si `iou_sam ≥ 0.55`) / OCLUIDO | la máscara ego cae sobre el objeto real |
| 5 | `contain < 0.30` o `cdist > 0.40` | EGO_DESPLAZADA | la máscara ego está en otro sitio |
| 6 | resto | DUDOSO | zona gris (0.30 ≤ contain < 0.60) |

Métricas: `contain` = |SAM ∩ proyección| / |SAM| (robusto a oclusión: si el objeto está tapado SAM ve
poco, pero lo que ve cae dentro) · `cdist` = distancia entre centroides / √área · `contain_exo` = lo
mismo en la vista exo · `recall` = cobertura de la GT exo. El orden importa: primero se descarta por
**exo** (fallo de raíz) y solo si está bien se juzga la **ego**.

**Regla de selección de seq:** entra al batch si tiene **≥2 de sus 4 frames** con veredicto bueno
(OK / OCLUIDO / DUDOSO).

## Filtrado SAM global (diagnóstico sin GT ego)
De **147 seqs** diagnosticadas por SAM (proyección de malla vs segmentación independiente, ego+exo),
la regla ≥2 frames buenos selecciona **134** y descarta **13**:

| veredicto (descartadas) | N |
|---|:--:|
| EXO_CALIB_MALA   | 7 |
| EGO_DESPLAZADA   | 4 |
| EXO/POSE_MALA    | 2 |
| **total descartadas** | **13** |

El diagnóstico SAM permite filtrar sin ground-truth ego, y el **check SAM-exo** caza los casos de
calibración/pose exo mala que el IoU-vs-GT no detecta (la GT 2D se renderiza con la misma calib mala).

### Filtrado SAM del día 20231020 con la cam 22070938 (936 frames)
IoU exo medio **0.642** (solo 8 frames <0.4). Veredictos: OK 415 / OCLUIDO 224 / DUDOSO 34
(= **72% buenos**) · EGO_DESPLAZADA 248 · EXO/POSE_MALA 10 · EXO_CALIB_MALA 5.
Regla ≥2 buenos: **176 seqs seleccionadas de 234**. Dos lecturas:
- Solo **15 frames con veredicto EXO_*** (vs el día entero inservible con la 21218078) -> confirmación
  a escala de que el problema era aquella cámara.
- Las 248 EGO_DESPLAZADA se concentran en un bloque contiguo de tomas (~142-187): fallo de la
  **extrínseca ego por-frame**, que **ninguna cámara exo puede arreglar**. El diagnóstico separa las
  dos causas en vez de mezclarlas.

## Relato "cut" (recuperación + fallos diagnosticados por SAM)
- 9 accs cut -> **6 recuperadas**, 3 descartadas con causa distinta y diagnosticada:
  - 2x día 20231020: calibración/pose exo mala (EXO_CALIB_MALA / EXO-POSE_MALA).
  - 1x 20230926_036: cámara ego desplazada (EGO_DESPLAZADA).
- El **check SAM-exo caza lo que el IoU-vs-GT NO puede**: la GT 2D se renderiza con la misma calib
  mala, así que un IoU alto no garantiza nada. SAM, segmentación independiente, sí lo detecta.

### Cierre: causa demostrada y recuperación con una 2ª cámara exo (22070938)
La misma malla+pose que con la cam 21218078 daba IoU exo **0.35** (proyección sobre la mano) en
`(cut, knife, bowl)/20231020_254`, con la cam **22070938** da IoU exo **0.75** y el diag SAM pasa a
bueno (**contain_exo 0.77**, contain_ego 0.87; antes contain_exo ~0.00 -> EXO_CALIB_MALA).
=> El fallo del día 20231020 era **la calibración de la cámara 21218078 ese día** — no las poses,
ni el world-frame, ni el pipeline. Las seqs descartadas por exo son **recuperables** usando la
cámara 22070938 como fuente exo (la EGO_DESPLAZADA no: su fallo es de la extrínseca ego).
Imagen: `cut_story/d4_recuperada_cam2.png`.
