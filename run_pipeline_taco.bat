@echo off
REM ===========================================================================
REM Pipeline completo TACO: exo -> mascara ego (malla) -> recolor DA3 -> inpainting.
REM   A+B  load_mask_taco.py        (da3)  -> ego_<frame>.png + cond crop + mask exo
REM   C1   project_mesh_taco.py     (da3)  -> MASCARA EGO (proyeccion malla 3D + pose)
REM   C2   denseDA3_recolor_mv_taco.py (da3) -> PRIOR recoloreado DA3 multivista (exo+ego en t)
REM   D    AutoInpainting_taco.py   (tfm)  -> resultado inpainting (--use-prior)
REM
REM NOTA: load_mask_taco.py llama internamente a extract_frames_taco (FASE A),
REM       asi que cubre A y B en un solo paso (genera el lienzo ego y el cond crop).
REM       C1 da la mascara ego desde la malla 3D; C2 la usa para levantar la nube
REM       desde la ego (DA3 depth) y recolorearla con la exo (camaras GT).
REM
REM Edita las variables de abajo y lanza:  run_pipeline_taco.bat
REM ===========================================================================

REM --- Parametros de la secuencia ---
if not defined ACC     set "ACC=(brush, brush, bowl)"
if not defined SEQ     set "SEQ=20230919_036"
if not defined CAM     set "CAM=21218078"
if not defined FRAME   set "FRAME=10"
if not defined LABEL   set "LABEL=4"
if not defined OBJ     set "OBJ=target_024"

REM --- Parametros FASE D (inpainting) ---
if not defined STEPS     set "STEPS=60"
if not defined GUIDANCE  set "GUIDANCE=7.5"
if not defined STRENGTH  set "STRENGTH=0.99"
if not defined SCALE     set "SCALE=0.9"
if not defined SEED      set "SEED=1024"
if not defined USE_PRIOR set "USE_PRIOR=--use-prior"

echo ===========================================================================
echo  TACO pipeline
echo  SEQ=%SEQ%  CAM=%CAM%  FRAME=%FRAME%  OBJ=%OBJ%  LABEL=%LABEL%
echo ===========================================================================

echo.
echo [A+B] load_mask_taco.py  (da3 env)  -^> ego_%FRAME%.png + cond crop + mask exo
call conda activate da3
python load_mask_taco.py ^
    --acc "%ACC%" --seq %SEQ% --cam %CAM% --frame %FRAME% ^
    --label %LABEL% --obj %OBJ%
if errorlevel 1 goto :error

echo.
echo [C1] project_mesh_taco.py  (da3 env)  -^> mascara ego (proyeccion malla 3D + pose)
python project_mesh_taco.py ^
    --acc "%ACC%" --seq %SEQ% --cam %CAM% --frame %FRAME% ^
    --label %LABEL% --obj %OBJ%
if errorlevel 1 goto :error

echo.
echo [C2] denseDA3_recolor_mv_taco.py  (da3 env)  -^> prior recoloreado DA3 multivista (egoexo4d)
python denseDA3_recolor_mv_taco.py ^
    --acc "%ACC%" --seq %SEQ% --cam %CAM% --frame %FRAME% --obj %OBJ%
if errorlevel 1 goto :error

@REM echo.
@REM echo [D] AutoInpainting_taco.py  (tfm env)
@REM call conda activate tfm
@REM python AutoInpainting_taco.py ^
@REM     --seq %SEQ% --frame %FRAME% --obj %OBJ% --cam %CAM% ^
@REM     %USE_PRIOR% --steps %STEPS% --guidance %GUIDANCE% ^
@REM     --strength %STRENGTH% --scale %SCALE% --seed %SEED%
@REM if errorlevel 1 goto :error

echo.
echo ===========================================================================
echo  Pipeline completado.
echo  Prior:     taco_out\%SEQ%\%FRAME%\ego_%FRAME%_%OBJ%_recolored.png
echo  Resultado: taco_out\results\%SEQ%\%FRAME%\result_%CAM%_%OBJ%_withprior_*.png
echo ===========================================================================
goto :eof

:error
echo.
echo [ERROR] el paso anterior fallo. Abortando pipeline.
exit /b 1
