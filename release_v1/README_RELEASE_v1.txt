PINTOS-DEA – RELEASE v1
=======================

Fecha de liberación: 2025-11-20

Contenido incluido:
-------------------
1. Motor DEA actual:
   - engine_v3_0.py
     * Umbral SHOCK por ventana = 0.50
     * Latch activado
     * Guardas espectrales (VF/VT ratios)
     * Ruido (var > 25)
     * Asistolia por amplitud

2. Modelos:
   - pintos_shock_global_rf.joblib
     * Entrenado con bases: MITBIH, VFDB, CUDB, Fantasia, NSRDB, INCART
     * + Hard negatives 200/207
     * + LTAFDB
     * + SDDB
     * Total: ~4.48M ventanas
     * Threshold óptimo estimado: ≈ 0.36

   - pintos_shock_global_xgb.joblib
     * Entrenado con XGBoost subsampleado
     * AUC ≈ 0.96
     * F1 óptimo ≈ 0.65

3. Métricas:
   - metrics_SHOCK_GLOBAL.json
   - metrics_SHOCK_GLOBAL_XGB.json

4. Validaciones:
   - base_MITBIH.json
   - base_VFDB.json
   - base_CUDB.json
   - base_LTAFDB.json
   - base_SDDB.json

Estado del sistema en esta versión:
-----------------------------------
- Todos los MITBIH NO_SHOCK salvo el 205 (falso positivo leve).
- Todas las VFs de VFDB detectadas (puro SHOCK).
- Todas las CUDB detectadas correctamente (alta robustez).
- LTAFDB → 0 falsos positivos (perfecto).
- SDDB → 0 falsos positivos (perfecto).

Pendientes:
-----------
1. Integrar CNN (TinyShockCNN con GAP).
2. Data augmentation con NSTDB (ruido ma, em, bw a 24/12/6/0 dB).
3. Entreno híbrido RF + XGB + CNN.
4. Evaluación cruzada con Hard Records:
   - MITBIH: 100, 102, 104, 105, 106, 107 (Shock)
   - MITBIH: 200, 205, 207 (Casos frontera)

Notas:
------
Esta release es estable, segura y válida como baseline.
El paso siguiente es añadir robustez espectral y ruido para certificación FDA/CE.
