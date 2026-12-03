# Protocolo preespecificado N1–N4 (`post_informe_n1_n4_v1`)

Estado: **propuesto, preespecificado antes de ejecutar**; la autora lo versiona. Rama: `exp/optimizacion-post-informe`. Alcance: ampliación **exploratoria** posterior al informe entregado; mapeo v2; partición provisional `phash_le8_v1` (post hoc, sin validación humana, no equivale a separación por paciente); solo desarrollo; test cerrado; sistema congelado D-060 sin cambios. Conformidad del asesor: PENDIENTE (no otorgada).

## 1. Entradas y salvaguardas
- Entradas: las 45 corridas `completa` de G2 (`results/r4_v2/phash_le8_v1/g2_baseline_v1/completa/`; solo `run_config.json`, `historial.json`, `probabilidades_por_epoca.csv`, `predicciones_oof.csv`) y la partición `configs/splits/v2_auto/cv_folds_phash_le8_v1.csv` (SHA-256 `b28badc4…a145e`, verificado).
- No se leen checkpoints, imágenes, test ni las 180 normales; no hay entrenamiento ni inferencia. Salidas solo en directorios nuevos bajo `results/experimental_post_informe/<id>/`; nunca se sobrescribe. Todo se detiene ante un fallo de N1.
- Bootstrap: unidad `group_id`, estratificado por clase del grupo, B = 10 000, semilla 20261121 (la de G2; mismos remuestreos para todos los sistemas y criterios), sensibilidad no estratificada; IC por percentiles.

## 2. N1 — Integridad (bloqueante)
Partición: hash, 820/782/38, categoría 5 ausente, `label_v2` = mapeo v2, sin rutas `test`, grupos con una sola clase y un solo fold, ≥ 4 positivas por fold. Cada corrida: un único intento `completada`, `modo = completa`, sin invalidez de integridad, misma partición; OOF con exactamente las imágenes del fold, una vez, `y_true = label_v2`, probabilidades en [0,1]; épocas 1..n con las mismas imágenes; el OOF es exactamente la probabilidad de la época elegida; la época elegida es el mínimo estricto de `val_loss_unweighted` y el historial sigue la regla de parada; cada (arquitectura, semilla) cubre las 820 imágenes una vez. No bloqueante (advertencia): AP del historial frente al recalculado.

## 3. N2 — Ensambles (promedios simples, igual peso por arquitectura)
Sistemas (siempre los 7): D, R, C, D+R, D+C, R+C, D+R+C. Puntaje = media entre arquitecturas de la media de sus 3 semillas (probabilidades). Referencia: D (arquitectura del sistema congelado).
- Contraste **primario único**: (D+R+C) − D en ΔAP. **Secundarios**: D+R − D, D+C − D. **Exploratorios** (se reportan todos, sin selección): R − D, C − D, R+C − D.
- Multiplicidad: familia de 3 (primario + secundarios) con IC al nivel 1 − 0.05/3 (Bonferroni); se reportan también los IC al 95 % sin ajustar. Los exploratorios usan el mismo ajuste y no se interpretan como confirmatorios.
- Controles de tamaño: para cada sistema, todos los ensambles de 3 miembros con ≥ 1 miembro de cada arquitectura del sistema (peso igual por miembro): 1 (una arquitectura), 18 (dos), 27 (tres). Separan «más modelos» de «más diversidad». Además se reporta la media de las métricas por semilla sin ensamblar y el promedio en logits (única variante de sensibilidad).
- Sin optimización de pesos. Métricas: AP (primaria), ROC-AUC, sensibilidad a especificidad 0.90 y 0.95 (descriptivas, sin umbral), sensibilidad/especificidad a 0.5 solo por continuidad; AP por fold con n⁺.
- **Criterio de éxito exploratorio** (propuesta, no es regla congelada): ΔAP > 0; ΔAP > 0 en ≥ 4 de 5 folds y ≥ 2 de 3 semillas; límite inferior del IC ajustado > 0 (estratificado y no estratificado); ΔROC-AUC ≥ −0.02. Si no se cumple todo: «sin mejora respaldada».
- Verificación informativa: el AP del ensamble de 3 semillas por arquitectura reproduce los valores de R4-03 (0.736658, 0.657595, 0.553657).

## 4. N3 — Complementariedad
Correlación de puntajes (Pearson, en logit y Spearman) global, solo positivas y solo negativas; correlación entre semillas de una misma arquitectura (referencia de ruido). Detecciones y falsos positivos comunes/exclusivos a **especificidades nominales 0.90, 0.95 y 0.99** (umbral = puntaje > el (k+1)-ésimo mayor negativo, k = ⌊(1 − esp)·N⁻⌋) y a 0.5 por continuidad; unión de detecciones (cota descriptiva, no es un sistema); prueba de signos exacta sobre discordantes (descriptiva, sin ajuste); positivas no detectadas por ninguna arquitectura; positivas ganadas y perdidas por cada sistema frente a D a cada especificidad. Los umbrales se fijan sobre el mismo OOF: **no son umbrales operativos**.

## 5. N4 — Trayectorias
Épocas elegidas y de parada; curvas (mediana e IQR) por época absoluta y relativa a la elegida de pérdida de entrenamiento, pérdida de validación sin ponderar, AP y ROC-AUC; indicadores observables por corrida (empeora tras el mínimo; elegida última o ≤ 3; AP máximo posterior a la elegida; brecha de AP frente al máximo) y su resumen por arquitectura. Criterios de época reproducidos sobre las probabilidades guardadas: pérdida sin ponderar (G2, primario), pérdida ponderada con los pesos del fold, ROC-AUC máx. (oráculo), AP máx. (oráculo), última época, épocas fijas 4/6/8/10 (o la última), promedio de probabilidades en e*±1, promedio de las 3 épocas hasta e*, promedio de las 3 de menor pérdida. Para cada uno: AP, ROC-AUC y sensibilidades a especificidad fija (media entre semillas por arquitectura), ΔAP frente al primario con IC bootstrap pareado (descriptivo; sin ajuste).
**Lectura obligatoria:** todos los criterios usan directa o indirectamente (vía la parada anticipada) las etiquetas del fold evaluado (columna `dependencia_del_fold`); son sensibilidad, **no evidencia independiente**, y no sirven para elegir la época de un sistema nuevo. Una época fija solo puede evaluarse limpiamente reentrenando con longitud fija. Las interpretaciones se escriben después de ejecutar.

## 6. Reglas de interpretación
Exploratorio ≠ confirmatorio. Con 38 positivas (36 grupos) el poder es ≈ ±0.10 de AP; los IC no capturan variación de partición ni más de 3 semillas. Ninguna cifra se usa para elegir retrospectivamente un ganador: se reportan los siete sistemas y todos los criterios. Una mejora observada no modifica D-060 ni puede confirmarse en el test (ya consumido en R8).

## 7. Decisión posterior (criterios para entrenar)
Ver el informe de entrega: se entrena solo si (a) N1 pasa, (b) N2 o N4 señalan una palanca concreta que un entrenamiento puede aislar, y (c) el diseño se preespecifica y se congela antes de la primera corrida, con ≤ 45 corridas nuevas y una referencia comparable.
